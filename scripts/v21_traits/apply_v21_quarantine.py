#!/usr/bin/env python3
"""Zero-desync sample/row quarantine utility for `core_v2_1_traits` datasets and latent caches.

Given one or more target specifiers (`<split>/<shard_file>:<row_index>` or `--sample-ids-json`):
  1. Reads the exact target row(s) from `<dataset_root>/<split>/<shard_file>`, records full
     provenance (`sample_id`, `dhash64`, `domain`, `trie_leaf`, `qc_json`), and optionally writes
     1:1 verification crops + full images to `--verify-dir` for human visual confirmation.
  2. Idempotently merges quarantined `sample_id`s into `<dataset_root>/<split>/_quarantine_sample_ids.json`
     so future cache builds and HuggingFace exports strictly omit those rows.
  3. Maps each target `(split, shard_file, row_index)` via `<cache_root>/shard_specs.json` to its
     exact `shard_id`, cross-checks `sample_id` against `<cache_root>/meta/sXXXX_seg_cap.parquet`
     (when present), atomically sets `base_weight[row_index] = 0.0` inside
     `<cache_root>/text_v21/sXXXX.pt` (preserving exact latent tensor alignment for all other rows!),
     and idempotently updates `<cache_root>/quarantine_rows.json` (read automatically by
     `V21TraitWindowedStore`).
  4. Never mutates raw parquet row counts unless `--rewrite-parquets` is explicitly passed, so
     existing 116 GB `vision_v21/` shard indices can never silently drift out of sync.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import torch
from PIL import Image


def parse_row_target(spec: str) -> Tuple[str, str, int]:
    """Parse `<split>/<shard_file>:<row_index>` -> `(split, shard_file, row_index)`."""
    if ":" not in spec or "/" not in spec:
        raise ValueError(f"Invalid target spec {spec!r}; expected '<split>/<shard_file>:<row_index>'")
    left, row_s = spec.rsplit(":", 1)
    split_name, shard_file = left.split("/", 1)
    row_idx = int(row_s)
    if not split_name or not shard_file or row_idx < 0:
        raise ValueError(f"Invalid target spec {spec!r}")
    return split_name.strip(), shard_file.strip(), row_idx


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_torch(path: Path, obj: Dict[str, Any]) -> None:
    """Save via local temp file first (safe on RunPod FUSE mounts) then atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), prefix=path.stem + "_", suffix=".pt.tmp", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        torch.save(obj, tmp_p)
        os.replace(tmp_p, path)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise


def _load_existing_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def apply_quarantine(
    *,
    dataset_root: Path,
    cache_root: Optional[Path],
    targets: Sequence[Tuple[str, str, int]],
    reason: str = "human_audit_extra_finger_polydactyly",
    verify_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    dataset_root = Path(dataset_root)
    cache_root = Path(cache_root) if cache_root is not None else None
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Build lookup from (split_name, parquet_basename) -> shard_spec when cache_root exists
    spec_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if cache_root is not None and (cache_root / "shard_specs.json").is_file():
        specs = json.loads((cache_root / "shard_specs.json").read_text(encoding="utf-8"))
        for sp in specs:
            pq_name = Path(str(sp.get("parquet_path") or "")).name
            spec_by_key[(str(sp["split_name"]), pq_name)] = sp

    if verify_dir is not None:
        verify_dir.mkdir(parents=True, exist_ok=True)

    resolved_records: List[Dict[str, Any]] = []
    by_split_records: Dict[str, List[Dict[str, Any]]] = {}
    by_cache_shard: Dict[int, List[Dict[str, Any]]] = {}

    for split_name, shard_file, row_idx in targets:
        pq_path = dataset_root / split_name / shard_file
        if not pq_path.is_file():
            raise FileNotFoundError(f"Missing dataset shard: {pq_path}")
        pf = pq.ParquetFile(pq_path)
        n_rows = int(pf.metadata.num_rows)
        if row_idx >= n_rows:
            raise IndexError(f"row_index={row_idx} out of bounds for {pq_path} (n_rows={n_rows})")

        # Read minimal columns + image_webp only if verify_dir is requested
        avail_cols = set(pf.schema_arrow.names)
        want_cols = [
            c for c in ("sample_id", "dhash64", "domain", "trie_leaf", "trie_pillar", "helper_caption", "qc_json")
            if c in avail_cols
        ]
        if verify_dir is not None and "image_webp" in avail_cols:
            want_cols.append("image_webp")
        tbl = pq.read_table(pq_path, columns=want_cols)
        row = {c: tbl[c][row_idx].as_py() for c in want_cols}
        sid = str(row.get("sample_id") or "").strip()
        if not sid:
            raise ValueError(f"Empty sample_id at {pq_path}:{row_idx}")

        sp = spec_by_key.get((split_name, shard_file))
        cache_shard_id = int(sp["shard_id"]) if sp is not None else None
        meta_match: Optional[bool] = None
        if cache_root is not None and cache_shard_id is not None:
            meta_pq = cache_root / "meta" / f"s{cache_shard_id:04d}_seg_cap.parquet"
            if meta_pq.is_file():
                mt = pq.read_table(meta_pq, columns=["sample_id"])
                meta_sid = str(mt["sample_id"][row_idx].as_py() or "").strip()
                meta_match = (meta_sid == sid)
                if not meta_match:
                    raise RuntimeError(
                        f"sample_id mismatch between {pq_path}:{row_idx} ({sid!r}) and "
                        f"{meta_pq}:{row_idx} ({meta_sid!r})"
                    )

        verify_crop_path = ""
        verify_full_path = ""
        if verify_dir is not None and row.get("image_webp"):
            with Image.open(io.BytesIO(row["image_webp"])) as im0:
                im = im0.convert("RGB")
            stem = f"{split_name}__{Path(shard_file).stem}__r{row_idx:04d}__{sid}"
            full_p = verify_dir / f"{stem}_full.png"
            im.save(full_p, format="PNG")
            verify_full_path = str(full_p)
            qobj = json.loads(str(row.get("qc_json") or "{}"))
            cbox = qobj.get("hand_crop_box")
            if isinstance(cbox, list) and len(cbox) == 4:
                crop = im.crop(tuple(int(v) for v in cbox))
                crop_p = verify_dir / f"{stem}_hand_crop.png"
                crop.save(crop_p, format="PNG")
                verify_crop_path = str(crop_p)

        rec = {
            "split_name": split_name,
            "shard_file": shard_file,
            "row_index": int(row_idx),
            "sample_id": sid,
            "dhash64": str(row.get("dhash64") or ""),
            "domain": str(row.get("domain") or ""),
            "trie_leaf": str(row.get("trie_leaf") or ""),
            "trie_pillar": str(row.get("trie_pillar") or ""),
            "helper_caption": str(row.get("helper_caption") or "")[:300],
            "cache_shard_id": cache_shard_id,
            "cache_meta_sample_id_match": meta_match,
            "reason": str(reason),
            "quarantined_at_utc": now_utc,
            "verify_crop_path": verify_crop_path,
            "verify_full_path": verify_full_path,
        }
        resolved_records.append(rec)
        by_split_records.setdefault(split_name, []).append(rec)
        if cache_shard_id is not None:
            by_cache_shard.setdefault(cache_shard_id, []).append(rec)

    # 1) Update per-split dataset quarantine manifest: `<dataset_root>/<split>/_quarantine_sample_ids.json`
    updated_split_manifests: List[str] = []
    for split_name, recs in by_split_records.items():
        q_path = dataset_root / split_name / "_quarantine_sample_ids.json"
        cur = _load_existing_json(q_path)
        sids_set = {str(x).strip() for x in (cur.get("sample_ids") or ()) if str(x).strip()}
        entries_map: Dict[str, Dict[str, Any]] = {
            str(e["sample_id"]): e for e in (cur.get("entries") or ()) if isinstance(e, dict) and e.get("sample_id")
        }
        for rec in recs:
            sids_set.add(rec["sample_id"])
            entries_map[rec["sample_id"]] = {
                "sample_id": rec["sample_id"],
                "shard_file": rec["shard_file"],
                "row_index": rec["row_index"],
                "dhash64": rec["dhash64"],
                "domain": rec["domain"],
                "trie_leaf": rec["trie_leaf"],
                "reason": rec["reason"],
                "quarantined_at_utc": rec["quarantined_at_utc"],
            }
        payload = {
            "schema": "v21_split_quarantine_v1",
            "split_name": split_name,
            "updated_at_utc": now_utc,
            "count": len(sids_set),
            "sample_ids": sorted(sids_set),
            "entries": [entries_map[k] for k in sorted(entries_map.keys())],
        }
        if not dry_run:
            _atomic_write_json(q_path, payload)
        updated_split_manifests.append(str(q_path))

    # 2) Zero out `base_weight[row_index] = 0.0` in `text_v21/sXXXX.pt` + update `<cache_root>/quarantine_rows.json`
    updated_cache_shards: List[Dict[str, Any]] = []
    cache_quarantine_path = ""
    if cache_root is not None and by_cache_shard:
        cq_path = cache_root / "quarantine_rows.json"
        cur_cq = _load_existing_json(cq_path)
        excl_rows: Dict[str, set[int]] = {
            str(k): {int(r) for r in (v or ())} for k, v in (cur_cq.get("excluded_shard_rows") or {}).items()
        }
        excl_sids = {str(x).strip() for x in (cur_cq.get("excluded_sample_ids") or ()) if str(x).strip()}
        cq_entries: Dict[str, Dict[str, Any]] = {
            str(e["sample_id"]): e for e in (cur_cq.get("entries") or ()) if isinstance(e, dict) and e.get("sample_id")
        }

        for cache_sid, recs in sorted(by_cache_shard.items()):
            txt_p = cache_root / "text_v21" / f"s{cache_sid:04d}.pt"
            if not txt_p.is_file():
                raise FileNotFoundError(f"Missing cached text shard: {txt_p}")
            # Copy from FUSE to local temp before torch.load for speed/safety
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as ltf:
                local_tmp = Path(ltf.name)
            try:
                shutil.copyfile(txt_p, local_tmp)
                txt_obj = torch.load(local_tmp, map_location="cpu", weights_only=False)
            finally:
                local_tmp.unlink(missing_ok=True)

            bw = txt_obj["base_weight"].clone().float()
            prev_weights: Dict[int, float] = {}
            for rec in recs:
                ridx = int(rec["row_index"])
                if ridx >= int(bw.shape[0]):
                    raise IndexError(f"row_index={ridx} >= base_weight len {bw.shape[0]} in {txt_p}")
                prev_weights[ridx] = float(bw[ridx].item())
                bw[ridx] = 0.0
                excl_rows.setdefault(str(cache_sid), set()).add(ridx)
                excl_sids.add(rec["sample_id"])
                cq_entries[rec["sample_id"]] = {
                    "sample_id": rec["sample_id"],
                    "split_name": rec["split_name"],
                    "shard_file": rec["shard_file"],
                    "cache_shard_id": cache_sid,
                    "row_index": ridx,
                    "prev_base_weight": prev_weights[ridx],
                    "reason": rec["reason"],
                    "quarantined_at_utc": rec["quarantined_at_utc"],
                }

            txt_obj["base_weight"] = bw
            if not dry_run:
                _atomic_write_torch(txt_p, txt_obj)
            updated_cache_shards.append({
                "cache_shard_id": cache_sid,
                "text_pt": str(txt_p),
                "zeroed_rows": {str(k): v for k, v in sorted(prev_weights.items())},
                "verified_post_weights": {str(k): float(bw[k].item()) for k in sorted(prev_weights.keys())},
            })

        cq_payload = {
            "schema": "v21_cache_quarantine_v1",
            "updated_at_utc": now_utc,
            "excluded_shard_rows": {k: sorted(v) for k, v in sorted(excl_rows.items(), key=lambda kv: int(kv[0]))},
            "excluded_sample_ids": sorted(excl_sids),
            "entries": [cq_entries[k] for k in sorted(cq_entries.keys())],
        }
        if not dry_run:
            _atomic_write_json(cq_path, cq_payload)
        cache_quarantine_path = str(cq_path)

    return {
        "schema": "v21_quarantine_receipt_v1",
        "dry_run": bool(dry_run),
        "applied_at_utc": now_utc,
        "dataset_root": str(dataset_root),
        "cache_root": str(cache_root) if cache_root is not None else "",
        "resolved_count": len(resolved_records),
        "records": resolved_records,
        "updated_split_manifests": updated_split_manifests,
        "updated_cache_shards": updated_cache_shards,
        "cache_quarantine_path": cache_quarantine_path,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", default="/workspace/datasets/core_v2_1_traits")
    ap.add_argument("--cache-root", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target row in '<split>/<shard_file>:<row_index>' format (repeatable).",
    )
    ap.add_argument("--reason", default="human_audit_extra_finger_polydactyly")
    ap.add_argument("--verify-dir", default="")
    ap.add_argument("--receipt-out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.target:
        raise SystemExit("Provide at least one --target '<split>/<shard_file>:<row_index>'")
    parsed = [parse_row_target(t) for t in args.target]
    receipt = apply_quarantine(
        dataset_root=Path(args.dataset_root),
        cache_root=Path(args.cache_root) if args.cache_root else None,
        targets=parsed,
        reason=str(args.reason),
        verify_dir=Path(args.verify_dir) if args.verify_dir else None,
        dry_run=bool(args.dry_run),
    )
    if args.receipt_out:
        _atomic_write_json(Path(args.receipt_out), receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
