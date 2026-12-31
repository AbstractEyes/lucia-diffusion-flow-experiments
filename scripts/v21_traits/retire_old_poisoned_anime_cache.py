#!/usr/bin/env python3
"""Idempotent, zero-desync retirement of poisoned old synth anime/cartoon & broken power_grasp rows in `core_v2_1_traits`.

Preserves all 116 GB `vision_v21/` tensors intact while excluding:
  1. All `domain in {"anime", "cartoon"}` rows across old synthetic splits (`v21_synth_*_apache`),
     which are cleanly replaced by Phil's human-squashed `v21_anime_clean_divA_solidbg` +
     `v21_anime_clean_divB_compbg` + `v21_3d_controlled_qwen_gaps`.
  2. All broken `trie_leaf == "power_grasp"` rows in old `v21_synth_hands_apache` (Phil's audit:
     "Power grip is not functional as a prompt; synth variances grabble at nothing or broken objects").
  3. Any explicit human-squashed `sample_id` / `(split, shard, row)` entries from Phil's JSON exports
     (e.g. `v21_synth_squash_20261230_0433.json`).

Updates `<cache_root>/quarantine_rows.json` idempotently (read natively by `V21TraitWindowedStore`)
and optionally zeroes `base_weight[row_index] = 0.0` in `<cache_root>/text_v21/sXXXX.pt`.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set

import pyarrow.parquet as pq
import torch

OLD_SYNTH_SPLITS = frozenset({
    "v21_synth_hands_apache",
    "v21_synth_fullbody_poses_apache",
    "v21_synth_multi_entity_apache",
    "v21_synth_race_mst_light_apache",
    "v21_synth_niche_ocr_apache",
})
RETIRED_OLD_DOMAINS = frozenset({"anime", "cartoon"})
RETIRED_OLD_LEAVES = frozenset({"power_grasp"})


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_torch(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), prefix=path.stem + "_", suffix=".pt.tmp", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        torch.save(obj, tmp_p)
        os.replace(tmp_p, path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--extra-squash-json", action="append", default=[], help="Optional Phil squash JSON(s) with `removals` list")
    ap.add_argument("--zero-text-weights", action="store_true", help="Also atomically zero base_weight[row] in text_v21/sXXXX.pt")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cache_root = Path(args.cache_root)
    specs_p = cache_root / "shard_specs.json"
    if not specs_p.is_file():
        raise FileNotFoundError(f"Missing {specs_p}")
    specs = json.loads(specs_p.read_text(encoding="utf-8"))

    cq_path = cache_root / "quarantine_rows.json"
    cq: Dict[str, Any] = json.loads(cq_path.read_text(encoding="utf-8")) if cq_path.is_file() else {}
    ex_shard_rows: Dict[int, Set[int]] = {
        int(k): {int(r) for r in (v or ())}
        for k, v in (cq.get("excluded_shard_rows") or {}).items()
    }
    ex_sample_ids: Set[str] = {str(s).strip() for s in (cq.get("excluded_sample_ids") or ()) if str(s).strip()}

    # 1. Fail-closed preflight & merge of explicit human-squash JSON exports (per bmo 20261231T045555Z)
    import hashlib
    requested_squash_files = [str(jp) for jp in (args.extra_squash_json or ())]
    missing_squash_files = [jp for jp in requested_squash_files if not Path(jp).is_file()]
    if missing_squash_files:
        raise FileNotFoundError(
            f"Refusing to publish quarantine_rows.json because explicitly requested --extra-squash-json "
            f"audit file(s) are missing: {missing_squash_files}"
        )
    loaded_squash_files: List[Dict[str, Any]] = []
    extra_added = 0
    extra_rows_resolved = 0
    spec_by_key = {(str(sp["split_name"]), Path(str(sp["parquet_path"])).name): int(sp["shard_id"]) for sp in specs}
    for jp in requested_squash_files:
        p = Path(jp)
        raw_b = p.read_bytes()
        obj = json.loads(raw_b.decode("utf-8"))
        rems = list(obj.get("removals") or ())
        file_added = 0
        for rem in rems:
            sid_s = str(rem.get("sample_id") or "").strip()
            jid_s = str(rem.get("job_id") or "").strip()
            for cand in ([sid_s] if sid_s else []) + ([f"v21_3dg_{jid_s}", f"v21_3dgB_{jid_s}"] if jid_s else []):
                if cand and cand not in ex_sample_ids:
                    extra_added += 1
                    file_added += 1
                    ex_sample_ids.add(cand)
            key = (str(rem.get("split_name") or ""), str(rem.get("shard_file") or ""))
            sh_id = spec_by_key.get(key)
            if sh_id is None and rem.get("cache_shard_id") is not None:
                sh_id = int(rem["cache_shard_id"])
            if sh_id is not None and rem.get("row_index") is not None:
                ex_shard_rows.setdefault(sh_id, set()).add(int(rem["row_index"]))
                extra_rows_resolved += 1
        loaded_squash_files.append({
            "path": str(p),
            "sha256": hashlib.sha256(raw_b).hexdigest(),
            "removals_in_file": len(rems),
            "newly_added_sample_ids": file_added,
        })

    # 2. Scan meta/sXXXX_seg_cap.parquet for OLD_SYNTH_SPLITS + floating floor-seated Div B cutouts in v21_3d_controlled_qwen_gaps
    counts_by_reason = collections.Counter()
    counts_by_split = collections.Counter()
    newly_retired_by_shard: Dict[int, Set[int]] = {}

    for sp in specs:
        split_name = str(sp["split_name"])
        if split_name not in OLD_SYNTH_SPLITS and split_name != "v21_3d_controlled_qwen_gaps":
            continue
        sid = int(sp["shard_id"])
        meta_pq = cache_root / "meta" / f"s{sid:04d}_seg_cap.parquet"
        if not meta_pq.is_file():
            continue
        pf = pq.ParquetFile(meta_pq)
        cols = [c for c in ("sample_id", "row_index", "domain", "trie_leaf") if c in pf.schema_arrow.names]
        tbl = pq.read_table(meta_pq, columns=cols)
        n = tbl.num_rows
        for i in range(n):
            dom = str(tbl["domain"][i].as_py() or "").strip().lower() if "domain" in cols else ""
            leaf = str(tbl["trie_leaf"][i].as_py() or "").strip().lower() if "trie_leaf" in cols else ""
            ridx = int(tbl["row_index"][i].as_py()) if "row_index" in cols else i
            samp_id = str(tbl["sample_id"][i].as_py() or "").strip() if "sample_id" in cols else ""
            reason = None
            if split_name in OLD_SYNTH_SPLITS:
                if dom in RETIRED_OLD_DOMAINS:
                    reason = f"retired_old_{dom}"
                elif split_name == "v21_synth_hands_apache" and leaf in RETIRED_OLD_LEAVES:
                    reason = f"retired_old_{leaf}"
            elif split_name == "v21_3d_controlled_qwen_gaps":
                if samp_id.startswith("v21_3dgB_") and leaf in {"leg_seated_floor_or_cross", "leg_reclining_lying"}:
                    reason = "floating_floor_seated_divB"
                elif samp_id and samp_id in ex_sample_ids:
                    reason = "human_squashed_3d_gap"
            if reason is not None:
                counts_by_reason[reason] += 1
                counts_by_split[split_name] += 1
                ex_shard_rows.setdefault(sid, set()).add(ridx)
                newly_retired_by_shard.setdefault(sid, set()).add(ridx)
                if samp_id:
                    ex_sample_ids.add(samp_id)

    total_rows_excluded = sum(len(v) for v in ex_shard_rows.values())
    summary = {
        "dry_run": bool(args.dry_run),
        "cache_root": str(cache_root),
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requested_extra_squash_files": requested_squash_files,
        "loaded_extra_squash_files": loaded_squash_files,
        "extra_squash_sample_ids_added": extra_added,
        "extra_squash_rows_resolved": extra_rows_resolved,
        "retired_old_synth_by_reason": dict(sorted(counts_by_reason.items())),
        "retired_old_synth_by_split": dict(sorted(counts_by_split.items())),
        "total_excluded_shard_rows": total_rows_excluded,
        "total_excluded_sample_ids": len(ex_sample_ids),
        "shards_affected": len(ex_shard_rows),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return 0

    cq["schema"] = "v21_cache_quarantine_v2"
    cq["updated_at_utc"] = summary["updated_at_utc"]
    cq["excluded_shard_rows"] = {str(k): sorted(v) for k, v in sorted(ex_shard_rows.items()) if v}
    cq["excluded_sample_ids"] = sorted(ex_sample_ids)
    cq["loaded_extra_squash_files"] = loaded_squash_files
    cq["retirement_policy"] = {
        "old_synth_splits": sorted(OLD_SYNTH_SPLITS),
        "retired_domains": sorted(RETIRED_OLD_DOMAINS),
        "retired_old_leaves": sorted(RETIRED_OLD_LEAVES),
        "clean_replacements": [
            "v21_anime_clean_divA_solidbg",
            "v21_anime_clean_divB_compbg",
            "v21_megalith_cc0_traits_v2",
            "v21_megalith_cc0_hand_crops",
            "v21_megalith_cc0_skeleton_poses",
            "v21_3d_controlled_qwen_gaps",
        ],
    }
    _atomic_write_json(cq_path, cq)
    cq_sha = hashlib.sha256(cq_path.read_bytes()).hexdigest()
    print(f"[RETIRED] Wrote {cq_path} (sha256={cq_sha[:16]}, {total_rows_excluded} shard-rows, {len(ex_sample_ids)} sample_ids)", flush=True)

    if args.zero_text_weights:
        updated_pts = 0
        for sid, rset in sorted(ex_shard_rows.items()):
            txt_p = cache_root / "text_v21" / f"s{sid:04d}.pt"
            if not txt_p.is_file():
                continue
            obj = torch.load(txt_p, map_location="cpu", weights_only=False)
            bw = obj.get("base_weight")
            if isinstance(bw, torch.Tensor):
                changed = False
                for r in rset:
                    if 0 <= r < bw.shape[0] and float(bw[r].item()) != 0.0:
                        bw[r] = 0.0
                        changed = True
                if changed:
                    _atomic_write_torch(txt_p, obj)
                    updated_pts += 1
        print(f"[RETIRED] Zeroed base_weight in {updated_pts} text_v21 shard .pt files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
