"""Core v2 Unified Multi-Aspect Triple-Depth Cache Index & Windowed Rolling-RAM Store.

Supports progressive training across Stage 1 (`256px`), Stage 2 (`512px`), and Stage 3 (`1024px`)
from ONE single unified cache (`/workspace/caches/core_v2_unified/`) built over the audited
417,207-row commercial-clean Core v2 corpus (`AbstractPhil/lucia-diffusion-train-set` +
`AbstractPhil/synth-image`) with:
  - Exact 1:1 `sample_id` join against `sample_weights_v2.parquet` (fail-closed cryptographic
    manifest verification against `sample_weights_v2_manifest.json` + frozen leak-free holdout IDs).
  - Live prompt/caption trigger sanitizer (`saturd4ym0rning` -> 0 triggers verified fail-closed).
  - Resolution-independent `text_3depth/s{0000..0721}.pt` (Qwen3.5-2B + Lucia 2B prompt +
    all 3 SceneDoc depths: `quick`, `medium`, `deep`).
  - Shared `512px`-grid 3D undertones (`vision/s{0000..0721}_geo512.pt`: `u_l0`, `u_l2`, `cm_l0`,
    `cm_l2`, `depth_std`), resized cleanly on-the-fly for `256px` / `1024px` so depth gradients
    and canonical `(+X, +Y, -Z)` normals are exact `1.000x` resolution-invariant by construction.
  - Per-resolution multi-aspect FLUX.2 latents (`lat256`, `lat512`, `lat1024` with `min_side >= 768`
    native-resolution safety gate for Stage 3 `1024px`).
  - Memory-bounded rolling shard window (`CoreV2WindowedStore`) with async background rotation so
    network-volume (`/workspace`) reads are 100% sequential with zero random IOPS stalls and
    bounded host RAM even at `1024px`.
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import random
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from geofractal.model.unified_flow_dit.lucia_scene import PROVENANCE_TO_ID
from .corpus import (
    ALL_CHICKEN_BUCKETS,
    BUCKETS_256,
    BUCKETS_512,
    BUCKETS_1024,
    BucketSpec,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    STAGE_BUCKETS,
    assign_stage_bucket,
)
from .reasoning_crucible import (
    REASONING_DEPTH_TO_LEVEL,
    ThreeLevelModalityMix,
    sample_modality_and_depth,
    sanitize_prompt_text,
)
from ..imprint_3d.metrics_3d import coarsen_undertone_to_soft_blob

# Flat 2D lineart / typography splits excluded from Blind RGB 3D Spine supervision
CORE_V2_FLAT_2D_SPLITS: frozenset[str] = frozenset({
    "bw_lineart_apache_v2",
    "synth_glyph_cards_v2",
    "wave_d_synth_glyph_cards",
})

# Production 3-Level Reasoning Modality Mix (exact blueprint contract):
#   10% uncond | 10% text_only | 80% SceneDoc active (8% scene-only + 72% dual;
#   25% quick [=20%], 31.25% medium [=25%], 43.75% deep [=35%]; 15% facet-only dropout).
CORE_V2_PRODUCTION_MIX = ThreeLevelModalityMix(
    p_uncond=0.10,
    p_text_only=0.10,
    p_scene_only=0.08,
    p_dual=0.72,
    p_depth_quick=0.25,
    p_depth_medium=0.3125,
    p_depth_deep=0.4375,
    p_facet_only=0.15,
)
CORE_V2_PRODUCTION_MIX.validate()

BUCKET_LIST_BY_STAGE: Dict[str, Tuple[BucketSpec, ...]] = {
    "256": BUCKETS_256,
    "512": BUCKETS_512,
    "1024": BUCKETS_1024,
}


def bucket_index_for_stage(orig_w: int, orig_h: int, stage: str) -> int:
    """Return integer bucket index `0..len(STAGE_BUCKETS[stage])-1`, or `-1` if ineligible."""
    spec = assign_stage_bucket(int(orig_w), int(orig_h), stage)
    if spec is None:
        return -1
    for idx, b in enumerate(BUCKET_LIST_BY_STAGE[stage]):
        if b.name == spec.name:
            return idx
    return -1


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            ch = f.read(1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def verify_rebalance_v2_manifest_against_files(
    *,
    sw2_manifest: Mapping[str, Any],
    sw2_parquet: Path,
    triple_depth_parquet: Path,
    corpus_parquet: Path,
    holdout_ids_file: Optional[Path] = None,
    sw2_holdout_ids: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Fail-closed cryptographic check binding actual on-disk Parquets & holdout IDs to `sample_weights_v2_manifest.json`."""
    actual_sw2 = _sha256_file(sw2_parquet)
    actual_td = _sha256_file(triple_depth_parquet)
    actual_corp = _sha256_file(corpus_parquet)

    outs = sw2_manifest.get("outputs") or {}
    inps = sw2_manifest.get("inputs") or {}

    exp_sw2 = str(outs.get("sample_weights_v2_parquet_sha256") or "")
    exp_td = str(inps.get("all_417k_triple_depth_parquet_sha256") or "")
    exp_corp = str(inps.get("corpus_text_columns_parquet_sha256") or "")

    if not exp_sw2 or actual_sw2 != exp_sw2:
        raise ValueError(
            f"sample_weights_v2.parquet SHA-256 mismatch vs manifest: actual={actual_sw2[:16]} expected={exp_sw2[:16]}"
        )
    if not exp_td or actual_td != exp_td:
        raise ValueError(
            f"all_417k_triple_depth.parquet SHA-256 mismatch vs manifest: actual={actual_td[:16]} expected={exp_td[:16]}"
        )
    if not exp_corp or actual_corp != exp_corp:
        raise ValueError(
            f"corpus_text_columns.parquet SHA-256 mismatch vs manifest: actual={actual_corp[:16]} expected={exp_corp[:16]}"
        )

    if holdout_ids_file is not None:
        if not holdout_ids_file.is_file():
            raise FileNotFoundError(f"Missing frozen holdout file: {holdout_ids_file}")
        file_hids = {ln.strip() for ln in holdout_ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if sw2_holdout_ids is not None:
            table_hids = {str(x).strip() for x in sw2_holdout_ids}
            if file_hids != table_hids:
                raise ValueError(
                    f"Frozen holdout ID mismatch vs sample_weights_v2 is_holdout column: "
                    f"file={len(file_hids)} table={len(table_hids)} diff={len(file_hids ^ table_hids)}"
                )

    return {
        "sample_weights_v2_sha256": actual_sw2,
        "triple_depth_sha256": actual_td,
        "corpus_text_columns_sha256": actual_corp,
    }


# --------------------------------------------------------------------------- Master Corpus Index Builder

def build_master_core_v2_index(
    *,
    balancer_v1_dir: Path,
    balancer_v2_dir: Path,
    triple_depth_parquet: Path,
    out_dir: Path,
    holdout_ids_file: Optional[Path] = None,
    exclude_splits: Sequence[str] = (),
) -> Dict[str, Any]:
    """Verify cryptographic provenance and build deterministic shard-grouped master index for 417,207 rows.

    Writes:
      - `out_dir / "cache_index.json"` (global provenance, split table, bucket weights per stage)
      - `out_dir / "shard_specs.json"` (ordered list of 722 shard specs with exact row counts & bucket stats)
      - `out_dir / "holdout_rows.json"` (the frozen leak-free validation rows for all 3 stages)
      - `out_dir / "shard_rows" / "s{sid:04d}_meta.json"` (per-shard row list for parallel text/vision encoding)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_meta_dir = out_dir / "shard_rows"
    shard_meta_dir.mkdir(parents=True, exist_ok=True)

    sw2_pq = Path(balancer_v2_dir) / "sample_weights_v2.parquet"
    sw2_man_p = Path(balancer_v2_dir) / "sample_weights_v2_manifest.json"
    corp_pq = Path(balancer_v1_dir) / "corpus_text_columns.parquet"
    if holdout_ids_file is None:
        cand_h = Path(balancer_v2_dir) / "crucible_holdout_ids.txt"
        holdout_ids_file = cand_h if cand_h.is_file() else None

    if not sw2_pq.is_file() or not sw2_man_p.is_file():
        raise FileNotFoundError(f"Missing sample_weights_v2 artifacts in {balancer_v2_dir}")
    if not corp_pq.is_file():
        raise FileNotFoundError(f"Missing corpus_text_columns.parquet at {corp_pq}")
    if not Path(triple_depth_parquet).is_file():
        raise FileNotFoundError(f"Missing all_417k_triple_depth.parquet at {triple_depth_parquet}")

    sw2_man = json.loads(sw2_man_p.read_text(encoding="utf-8"))
    t_sw2 = pq.read_table(
        sw2_pq,
        columns=["sample_id", "split_name", "is_holdout", "sample_weight_v2", "wf_quick", "wf_medium", "wf_deep"],
    )
    sw2_ids = [str(x).strip() for x in t_sw2["sample_id"].to_pylist()]
    sw2_splits = [str(x or "").strip() for x in t_sw2["split_name"].to_pylist()]
    sw2_hold = [bool(x) for x in t_sw2["is_holdout"].to_pylist()]
    sw2_w = np.asarray(t_sw2["sample_weight_v2"].to_numpy(zero_copy_only=False), dtype=np.float64)
    sw2_wf_q = [bool(x) for x in t_sw2["wf_quick"].to_pylist()]
    sw2_wf_m = [bool(x) for x in t_sw2["wf_medium"].to_pylist()]
    sw2_wf_d = [bool(x) for x in t_sw2["wf_deep"].to_pylist()]

    verified_hashes = verify_rebalance_v2_manifest_against_files(
        sw2_manifest=sw2_man,
        sw2_parquet=sw2_pq,
        triple_depth_parquet=Path(triple_depth_parquet),
        corpus_parquet=corp_pq,
        holdout_ids_file=holdout_ids_file,
        sw2_holdout_ids=[sw2_ids[i] for i, h in enumerate(sw2_hold) if h],
    )

    # Hard leakage gate: EVERY holdout row MUST have sample_weight_v2 == 0.0
    bad_hold = [sw2_ids[i] for i, h in enumerate(sw2_hold) if h and sw2_w[i] != 0.0]
    if bad_hold:
        raise RuntimeError(f"Holdout leakage detected: {len(bad_hold)} holdout rows have non-zero sample_weight_v2!")

    if len(set(sw2_ids)) != len(sw2_ids):
        raise ValueError("Duplicate sample_id detected in sample_weights_v2.parquet!")
    sw2_map = {
        sid: (sp, h, float(w), wq, wm, wd)
        for sid, sp, h, w, wq, wm, wd in zip(
            sw2_ids, sw2_splits, sw2_hold, sw2_w.tolist(), sw2_wf_q, sw2_wf_m, sw2_wf_d
        )
    }

    # Read corpus_text_columns (exact metadata + prompt + caption + dimensions)
    corp_schema = set(pq.ParquetFile(corp_pq).schema_arrow.names)
    corp_cols = ["sample_id", "prompt", "caption", "width", "height"]
    for opt_c in ("repo_id", "split_name", "shard_path", "row_index"):
        if opt_c in corp_schema:
            corp_cols.append(opt_c)
    t_corp = pq.read_table(corp_pq, columns=corp_cols)
    corp_ids = [str(x).strip() for x in t_corp["sample_id"].to_pylist()]
    if len(set(corp_ids)) != len(corp_ids) or set(corp_ids) != set(sw2_ids):
        raise ValueError("Exact 1:1 sample_id mismatch between corpus_text_columns and sample_weights_v2!")
    corp_map = {
        sid: (str(p or ""), str(c or ""), int(w or 0), int(h or 0))
        for sid, p, c, w, h in zip(
            corp_ids,
            t_corp["prompt"].to_pylist(),
            t_corp["caption"].to_pylist(),
            t_corp["width"].to_pylist(),
            t_corp["height"].to_pylist(),
        )
    }

    # Read triple-depth SceneDocs (all 3 depths + repo/shard/row pointers)
    td_schema = set(pq.ParquetFile(triple_depth_parquet).schema_arrow.names)
    td_cols = [
        "sample_id", "repo_id", "split_name", "shard_path", "row_index",
        "scenedoc_quick", "scenedoc_medium", "scenedoc_deep",
    ]
    if "existing_depth" in td_schema:
        td_cols.append("existing_depth")
    t_td = pq.read_table(triple_depth_parquet, columns=td_cols)
    td_rows = t_td.to_pylist()
    if len(td_rows) != len(sw2_ids):
        raise ValueError(f"Row count mismatch: triple_depth={len(td_rows)} vs sw2={len(sw2_ids)}")

    excl_set = {s.strip() for s in exclude_splits if s and s.strip()}
    by_shard: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_td_ids: set = set()
    triggers_sanitized = 0

    for r in td_rows:
        sid = str(r["sample_id"]).strip()
        if sid in seen_td_ids or sid not in sw2_map:
            raise ValueError(f"Exact 1:1 triple-depth join failed on sample_id={sid!r}")
        seen_td_ids.add(sid)
        sp_sw2, is_h, w2, wq, wm, wd = sw2_map[sid]
        sp_td = str(r["split_name"] or "").strip()
        if sp_td != sp_sw2:
            raise ValueError(f"Split mismatch on {sid}: td={sp_td!r} vs sw2={sp_sw2!r}")

        raw_p, raw_c, orig_w, orig_h = corp_map[sid]
        if "saturd4ym0rning" in raw_p.lower() or "saturd4ym0rning" in raw_c.lower():
            triggers_sanitized += 1
        clean_p = sanitize_prompt_text(raw_p)
        clean_c = sanitize_prompt_text(raw_c)
        if "saturd4ym0rning" in clean_p.lower() or "saturd4ym0rning" in clean_c.lower():
            raise RuntimeError(f"Sanitizer boundary violation on {sid}!")

        eff_w2 = 0.0 if (is_h or sp_td in excl_set) else float(w2)
        b256 = bucket_index_for_stage(orig_w, orig_h, "256")
        b512 = bucket_index_for_stage(orig_w, orig_h, "512")
        b1024 = bucket_index_for_stage(orig_w, orig_h, "1024")

        repo_id = str(r["repo_id"]).strip()
        shard_path = str(r["shard_path"]).strip()
        by_shard[(repo_id, shard_path)].append({
            "sample_id": sid,
            "repo_id": repo_id,
            "split_name": sp_td,
            "shard_path": shard_path,
            "row_index": int(r["row_index"]),
            "existing_depth": str(r.get("existing_depth") or "unknown"),
            "width": int(orig_w),
            "height": int(orig_h),
            "b256": int(b256),
            "b512": int(b512),
            "b1024": int(b1024),
            "sample_weight_v2": float(eff_w2),
            "is_holdout": bool(is_h),
            "wf_quick": bool(wq),
            "wf_medium": bool(wm),
            "wf_deep": bool(wd),
            "prompt": clean_p,
            "caption": clean_c,
            "scenedoc_quick": str(r["scenedoc_quick"] or ""),
            "scenedoc_medium": str(r["scenedoc_medium"] or ""),
            "scenedoc_deep": str(r["scenedoc_deep"] or ""),
        })

    if len(seen_td_ids) != len(sw2_ids):
        raise ValueError(f"Incomplete join: {len(seen_td_ids)} != {len(sw2_ids)}")

    # Assign deterministic shard_id 0..S-1 sorted by (repo_id, shard_path) and sort rows by row_index inside each shard
    shard_keys = sorted(by_shard.keys())
    split_names = sorted({sp for sp in sw2_splits})
    split_to_id = {sp: i for i, sp in enumerate(split_names)}

    shard_specs: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []
    stage_bucket_counts: Dict[str, Dict[str, int]] = {
        st: {b.name: 0 for b in BUCKET_LIST_BY_STAGE[st]} for st in ("256", "512", "1024")
    }
    stage_bucket_weights: Dict[str, Dict[str, float]] = {
        st: {b.name: 0.0 for b in BUCKET_LIST_BY_STAGE[st]} for st in ("256", "512", "1024")
    }
    split_train_counts: Dict[str, int] = collections.Counter()
    split_train_weights: Dict[str, float] = collections.defaultdict(float)
    eligible_1024_train = 0

    for sh_id, (repo_id, shard_path) in enumerate(shard_keys):
        rows = sorted(by_shard[(repo_id, shard_path)], key=lambda x: (int(x["row_index"]), x["sample_id"]))
        sh_b_counts = {
            st: {b.name: 0 for b in BUCKET_LIST_BY_STAGE[st]} for st in ("256", "512", "1024")
        }
        sh_train_n = 0
        sh_hold_n = 0
        sh_w_sum = 0.0
        for loc_i, rec in enumerate(rows):
            rec["shard_id"] = int(sh_id)
            rec["local_idx"] = int(loc_i)
            rec["split_id"] = int(split_to_id[rec["split_name"]])
            if rec["is_holdout"]:
                sh_hold_n += 1
                holdout_rows.append(rec)
            elif rec["sample_weight_v2"] > 0.0:
                sh_train_n += 1
                w = float(rec["sample_weight_v2"])
                sh_w_sum += w
                split_train_counts[rec["split_name"]] += 1
                split_train_weights[rec["split_name"]] += w
                for st_key, b_field in (("256", "b256"), ("512", "b512"), ("1024", "b1024")):
                    bi = int(rec[b_field])
                    if bi >= 0:
                        bname = BUCKET_LIST_BY_STAGE[st_key][bi].name
                        stage_bucket_counts[st_key][bname] += 1
                        stage_bucket_weights[st_key][bname] += w
                        sh_b_counts[st_key][bname] += 1
                if int(rec["b1024"]) >= 0:
                    eligible_1024_train += 1

        meta_p = shard_meta_dir / f"s{sh_id:04d}_meta.json"
        meta_p.write_text(json.dumps(rows), encoding="utf-8")

        shard_specs.append({
            "shard_id": int(sh_id),
            "repo_id": repo_id,
            "split_name": rows[0]["split_name"],
            "shard_path": shard_path,
            "n_rows": len(rows),
            "n_train": int(sh_train_n),
            "n_holdout": int(sh_hold_n),
            "train_weight_sum": round(sh_w_sum, 4),
            "bucket_counts": sh_b_counts,
        })

    holdout_rows.sort(key=lambda r: r["sample_id"])
    (out_dir / "shard_specs.json").write_text(json.dumps(shard_specs, indent=2), encoding="utf-8")
    (out_dir / "holdout_rows.json").write_text(json.dumps(holdout_rows), encoding="utf-8")

    tot_train_w = sum(split_train_weights.values()) or 1.0
    index_summary = {
        "schema_version": 2,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_rows": len(td_rows),
        "total_shards": len(shard_specs),
        "train_rows": int(sum(split_train_counts.values())),
        "holdout_rows": len(holdout_rows),
        "eligible_1024_train_rows": int(eligible_1024_train),
        "eligible_1024_pct": round(100.0 * eligible_1024_train / max(1, sum(split_train_counts.values())), 2),
        "excluded_splits": sorted(excl_set),
        "triggers_sanitized_count": int(triggers_sanitized),
        "sanitizer_verified_zero_triggers": True,
        "verified_hashes": verified_hashes,
        "split_to_id": split_to_id,
        "split_train_counts": dict(sorted(split_train_counts.items())),
        "split_train_weight_pct": {
            sp: round(100.0 * split_train_weights[sp] / tot_train_w, 3)
            for sp in sorted(split_train_weights)
        },
        "stage_bucket_counts": stage_bucket_counts,
        "stage_bucket_weights": {
            st: {bn: round(wv, 3) for bn, wv in d.items()} for st, d in stage_bucket_weights.items()
        },
    }
    (out_dir / "cache_index.json").write_text(json.dumps(index_summary, indent=2), encoding="utf-8")
    return index_summary


# --------------------------------------------------------------------------- Rolling-Window Multi-Aspect Triple-Depth Store

def _resize_undertone_and_cm(
    u_512: torch.Tensor,
    cm_512: torch.Tensor,
    target_lat_h: int,
    target_lat_w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resize `[16, H512, W512]` undertone + `[gh512, gw512]` cluster map to target stage grid."""
    if int(u_512.shape[-2]) == int(target_lat_h) and int(u_512.shape[-1]) == int(target_lat_w):
        return u_512.float(), cm_512.long()
    u_out = F.interpolate(
        u_512.float().unsqueeze(0),
        size=(int(target_lat_h), int(target_lat_w)),
        mode="bilinear",
        align_corners=False,
    )[0]
    gh, gw = int(target_lat_h) // 2, int(target_lat_w) // 2
    cm_out = F.interpolate(
        cm_512.float().unsqueeze(0).unsqueeze(0),
        size=(gh, gw),
        mode="nearest",
    )[0, 0].long()
    return u_out, cm_out


class _LoadedShardBundle:
    """In-RAM bundle of one shard's stage latents + 512px 3D geo + triple-depth text embeddings."""

    __slots__ = ("shard_id", "split_name", "lat", "geo", "txt", "b_ids", "weights", "holdout", "lat_row_pos")

    def __init__(
        self,
        shard_id: int,
        split_name: str,
        lat: Dict[str, Any],
        geo: Dict[str, Any],
        txt: Dict[str, Any],
        stage: str,
    ) -> None:
        self.shard_id = int(shard_id)
        self.split_name = str(split_name)
        self.lat = lat
        self.geo = geo
        self.txt = txt
        self.b_ids: np.ndarray = np.asarray(lat["bucket_ids"].tolist(), dtype=np.int32)
        self.weights: np.ndarray = np.asarray(txt["sample_weight_v2"].tolist(), dtype=np.float64)
        self.holdout: np.ndarray = np.asarray(txt["is_holdout"].tolist(), dtype=np.bool_)
        # Map local_row_idx -> position inside `lat["latents_by_bucket"][bname]`
        self.lat_row_pos: Dict[int, Tuple[str, int]] = {}
        for bname, pos_t in lat["row_indices_by_bucket"].items():
            for pos_i, loc_r in enumerate(pos_t.tolist()):
                self.lat_row_pos[int(loc_r)] = (str(bname), int(pos_i))


_LIBC_HANDLE: Any = None


def _drop_file_page_cache(path: Path) -> None:
    """Advise the Linux kernel not to retain read-once `.pt` shards in container cgroup page cache."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _reclaim_host_memory() -> None:
    """Run Python GC and glibc malloc_trim(0) so evicted shard buffers & VMAs return to the OS immediately."""
    global _LIBC_HANDLE
    import gc
    gc.collect()
    try:
        if _LIBC_HANDLE is None:
            import ctypes
            _LIBC_HANDLE = ctypes.CDLL("libc.so.6")
        _LIBC_HANDLE.malloc_trim(0)
    except Exception:
        pass


def safe_torch_load_from_fuse(
    src_path: Path,
    *,
    weights_only: bool = True,
    persist_nvme_subdir: Optional[str] = None,
    chunk_bytes: int = 4 * 1024 * 1024,
    max_retries: int = 6,
) -> Any:
    """Load a `.pt` file without issuing unchunked concurrent C++ `pread()` calls directly against `/workspace` FUSE.

    When `V21_NVME_CACHE_DIR` is set (or `src_path` lives under `/workspace/`), this helper:
      1. If `persist_nvme_subdir` is provided and the verified file already exists in local NVMe cache,
         loads straight from local NVMe with ZERO FUSE traffic and ZERO lock contention.
      2. Otherwise acquires a cross-rank `fcntl.flock` (`/content/nvme_cache/.fuse_io.lock`) so at most
         ONE calm sequential 4 MiB reader touches `/workspace` FUSE across all 4 DDP ranks at any instant,
         copies the file in bounded 4 MiB chunks (with 6x retry + backoff on transient FUSE `ENOMEM`/`EIO`),
         drops source page cache via `posix_fadvise`, then runs `torch.load` strictly on local NVMe.
    """
    import fcntl
    import time as _time

    src = Path(src_path)
    nvme_env = os.environ.get("V21_NVME_CACHE_DIR", "").strip()
    is_ws = str(src).startswith("/workspace/")
    if not nvme_env and not is_ws:
        obj = torch.load(src, map_location="cpu", weights_only=weights_only)
        _drop_file_page_cache(src)
        return obj

    nvme_root = Path(nvme_env or "/content/nvme_cache")
    nvme_root.mkdir(parents=True, exist_ok=True)
    lock_path = nvme_root / ".fuse_io.lock"

    if persist_nvme_subdir:
        cache_dir = nvme_root / persist_nvme_subdir
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Preserve parent/name to avoid collisions across vision/ and text/ subdirs
        cache_key = f"{src.parent.name}__{src.name}"
        local_target = cache_dir / cache_key
    else:
        tmp_dir = nvme_root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        local_target = tmp_dir / f"p{os.getpid()}_t{threading.get_ident()}_{src.parent.name}__{src.name}"

    expected_size = src.stat().st_size

    def _copy_chunked_locked(dst: Path, *, is_persistent: bool) -> Path:
        last_exc: Optional[BaseException] = None
        for attempt in range(1, max_retries + 1):
            cur_chunk = chunk_bytes if attempt <= 2 else max(1024 * 1024, chunk_bytes // 4)
            tmp_dst = dst.with_suffix(dst.suffix + f".part.{os.getpid()}.{threading.get_ident()}")
            try:
                with open(lock_path, "a+") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    try:
                        if is_persistent and dst.is_file() and dst.stat().st_size == expected_size:
                            return dst
                        copied = 0
                        with open(src, "rb", buffering=0) as sf, open(tmp_dst, "wb", buffering=0) as df:
                            while True:
                                buf = sf.read(cur_chunk)
                                if not buf:
                                    break
                                df.write(buf)
                                copied += len(buf)
                        _drop_file_page_cache(src)
                        if copied != expected_size:
                            raise OSError(f"Short read from {src}: got {copied} bytes, expected {expected_size}")
                        os.replace(tmp_dst, dst)
                        return dst
                    finally:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            except OSError as exc:
                last_exc = exc
                try:
                    tmp_dst.unlink(missing_ok=True)
                except OSError:
                    pass
                wait_s = min(45.0, 2.5 * (2 ** (attempt - 1)))
                print(
                    f"[FUSE-RETRY] {src} attempt={attempt}/{max_retries} errno={getattr(exc, 'errno', None)} "
                    f"({exc}) — sleeping {wait_s:.1f}s",
                    flush=True,
                )
                if attempt < max_retries:
                    _time.sleep(wait_s)
        raise RuntimeError(f"Failed chunked FUSE copy for {src} after {max_retries} attempts: {last_exc}") from last_exc

    # Fast path for persistent NVMe cache hit (no lock, no FUSE touch)
    if persist_nvme_subdir and local_target.is_file() and local_target.stat().st_size == expected_size:
        try:
            obj = torch.load(local_target, map_location="cpu", weights_only=weights_only)
            _drop_file_page_cache(local_target)
            return obj
        except Exception:
            try:
                local_target.unlink(missing_ok=True)
            except OSError:
                pass

    staged = _copy_chunked_locked(local_target, is_persistent=bool(persist_nvme_subdir))
    try:
        obj = torch.load(staged, map_location="cpu", weights_only=weights_only)
        _drop_file_page_cache(staged)
        return obj
    finally:
        if not persist_nvme_subdir:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass


def _load_one_shard_bundle(
    cache_root: Path,
    shard_id: int,
    split_name: str,
    stage: str,
    *,
    persist_nvme_subdir: Optional[str] = None,
) -> _LoadedShardBundle:
    lat_p = cache_root / "vision" / f"s{shard_id:04d}_lat{stage}.pt"
    geo_p = cache_root / "vision" / f"s{shard_id:04d}_geo512.pt"
    txt_p = cache_root / "text_3depth" / f"s{shard_id:04d}.pt"
    lat = safe_torch_load_from_fuse(lat_p, weights_only=True, persist_nvme_subdir=persist_nvme_subdir)
    geo = safe_torch_load_from_fuse(geo_p, weights_only=True, persist_nvme_subdir=persist_nvme_subdir)
    txt = safe_torch_load_from_fuse(txt_p, weights_only=True, persist_nvme_subdir=persist_nvme_subdir)
    return _LoadedShardBundle(shard_id, split_name, lat, geo, txt, stage)


class CoreV2WindowedStore:
    """Memory-bounded rolling-RAM shard window store for Core v2 (`256` / `512` / `1024`).

    Maintains `window_shards` active shards in RAM (~22-48 GB/rank) and rotates `rotate_count`
    shards asynchronously in a background I/O thread every `rotate_every` steps so every epoch
    sweeps 100% of all 722 shards sequentially with zero random network-volume page faults.
    """

    def __init__(
        self,
        cache_root: Path,
        *,
        stage: str,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2026,
        window_shards: int = 64,
        rotate_count: int = 8,
        modality_mix: ThreeLevelModalityMix = CORE_V2_PRODUCTION_MIX,
        active_3d_prob: float = 0.30,
        async_rotate: bool = True,
        split_weight_mults: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.stage = str(stage)
        if self.stage not in BUCKET_LIST_BY_STAGE:
            raise ValueError(f"Unsupported stage={stage!r}; expected one of {sorted(BUCKET_LIST_BY_STAGE)}")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.modality_mix = modality_mix
        self.active_3d_prob = float(active_3d_prob)
        self.async_rotate = bool(async_rotate)
        self.split_weight_mults: Dict[str, float] = {
            str(k).strip(): max(0.0, float(v))
            for k, v in (split_weight_mults or {}).items()
            if str(k).strip()
        }

        self.index = json.loads((self.cache_root / "cache_index.json").read_text(encoding="utf-8"))
        self.shard_specs: List[Dict[str, Any]] = json.loads(
            (self.cache_root / "shard_specs.json").read_text(encoding="utf-8")
        )
        u = safe_torch_load_from_fuse(
            self.cache_root / "text_3depth" / "uncond.pt",
            weights_only=True,
            persist_nvme_subdir="shared_meta",
        )
        self.uncond_emb: torch.Tensor = u["uncond_emb"]
        self.uncond_mask: torch.Tensor = u["uncond_mask"]

        # Filter to shards that exist on disk AND have >= 1 eligible training row for `stage`
        self.avail_specs: List[Dict[str, Any]] = []
        for sp in self.shard_specs:
            sid = int(sp["shard_id"])
            b_sum = sum(int(v) for v in sp["bucket_counts"][self.stage].values())
            if b_sum <= 0:
                continue
            if (
                (self.cache_root / "vision" / f"s{sid:04d}_lat{self.stage}.pt").is_file()
                and (self.cache_root / "vision" / f"s{sid:04d}_geo512.pt").is_file()
                and (self.cache_root / "text_3depth" / f"s{sid:04d}.pt").is_file()
            ):
                self.avail_specs.append(sp)
        if not self.avail_specs:
            raise RuntimeError(f"No completed stage={self.stage} shards found in {self.cache_root}")

        self.spec_by_id: Dict[int, Dict[str, Any]] = {int(sp["shard_id"]): sp for sp in self.avail_specs}
        self.all_shard_ids: List[int] = [int(sp["shard_id"]) for sp in self.avail_specs]
        self.window_shards = min(int(window_shards), len(self.all_shard_ids))
        self.rotate_count = min(int(rotate_count), max(1, len(self.all_shard_ids) - self.window_shards))
        self._full_resident = (self.window_shards >= len(self.all_shard_ids))

        # Full-corpus stage bucket probabilities (exact sample_weight_v2 shares!)
        bw = self.index["stage_bucket_weights"][self.stage]
        self.bucket_names: List[str] = [b.name for b in BUCKET_LIST_BY_STAGE[self.stage] if float(bw.get(b.name, 0.0)) > 0.0]
        raw_bw = [float(bw[bn]) for bn in self.bucket_names]
        tot_bw = sum(raw_bw) or 1.0
        self.bucket_probs: List[float] = [x / tot_bw for x in raw_bw]

        # Build stratified epoch order for this rank so every window spans diverse splits & all 5 aspect ratios
        self._epoch = 0
        self._order_rng = random.Random(self.seed * 7919 + self.rank * 104729)
        self._queue: collections.deque = collections.deque()
        self._refill_queue()

        # Load initial window sequentially via FUSE-safe chunked NVMe staging (zero concurrent FUSE storms!)
        init_ids = [self._pop_next_shard_id() for _ in range(self.window_shards)]
        self._lock = threading.Lock()
        self._active: collections.deque = collections.deque()
        for i_s, sid in enumerate(init_ids):
            self._active.append(
                _load_one_shard_bundle(self.cache_root, sid, self.spec_by_id[sid]["split_name"], self.stage)
            )
            if self.rank == 0 and ((i_s + 1) % 4 == 0 or (i_s + 1) == len(init_ids)):
                print(f"  [REPLAY-INIT rank=0] Loaded {i_s + 1}/{len(init_ids)} initial replay shards", flush=True)

        # Per-bucket flat index + cumulative weight table over active window
        self._pinned_donors: Dict[str, _LoadedShardBundle] = {}
        self._bucket_entries: Dict[str, List[Tuple[_LoadedShardBundle, int, int]]] = {}
        self._bucket_cdf: Dict[str, np.ndarray] = {}
        self._bucket_source: Dict[str, str] = {}
        self._tel_active_draws: int = 0
        self._tel_donor_draws: int = 0
        self._tel_sub_draws: int = 0
        self._tel_req_buckets: collections.Counter = collections.Counter()
        self._tel_deliv_buckets: collections.Counter = collections.Counter()
        self._tel_split_draws: collections.Counter = collections.Counter()
        self._ensure_bucket_donors()
        self._rebuild_active_tables()

        self._io_pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if (self.async_rotate and not self._full_resident) else None
        )
        self._pending_futs: List[concurrent.futures.Future] = []

    def _ensure_bucket_donors(self) -> None:
        """Pin 1 eligible donor shard per stage bucket with largest count when rolling windows are smaller than corpus."""
        if self._full_resident:
            return
        active_by_id = {b.shard_id: b for b in self._active}
        eligible_specs = [
            sp for sp in self.avail_specs
            if float(self.split_weight_mults.get(sp["split_name"], 1.0)) > 0.0
        ]
        if not eligible_specs:
            return
        for bname in self.bucket_names:
            cands = sorted(
                (sp for sp in eligible_specs if int(sp["bucket_counts"][self.stage].get(bname, 0)) > 0),
                key=lambda sp: int(sp["bucket_counts"][self.stage].get(bname, 0)),
                reverse=True,
            )
            for best_sp in cands:
                sid = int(best_sp["shard_id"])
                bdl = active_by_id.get(sid) or _load_one_shard_bundle(
                    self.cache_root, sid, best_sp["split_name"], self.stage,
                    persist_nvme_subdir="replay_donors",
                )
                d_mult = float(self.split_weight_mults.get(bdl.split_name, 1.0))
                has_elig = d_mult > 0.0 and any(
                    bn == bname and (not bdl.holdout[loc_r]) and (float(bdl.weights[loc_r]) * d_mult > 0.0)
                    for loc_r, (bn, _) in bdl.lat_row_pos.items()
                )
                if has_elig:
                    self._pinned_donors[bname] = bdl
                    break

    def _refill_queue(self) -> None:
        """Build a stratified-interleaved shard permutation covering all eligible splits evenly across every slice."""
        by_sp: Dict[str, List[int]] = collections.defaultdict(list)
        for sp in self.avail_specs:
            if float(self.split_weight_mults.get(sp["split_name"], 1.0)) <= 0.0:
                continue
            by_sp[sp["split_name"]].append(int(sp["shard_id"]))
        for sids in by_sp.values():
            self._order_rng.shuffle(sids)
        # Round-robin interleave proportional to split shard count so every 64-shard slice mirrors the full corpus!
        scored: List[Tuple[float, int]] = []
        for sp_name, sids in by_sp.items():
            n_s = len(sids)
            phase = self._order_rng.random()
            for j, sid in enumerate(sids):
                pos = (j + phase) / float(max(1, n_s))
                scored.append((pos + self._order_rng.uniform(-0.015, 0.015), sid))
        scored.sort(key=lambda x: x[0])
        self._queue.extend(sid for _, sid in scored)
        self._epoch += 1

    def _pop_next_shard_id(self) -> int:
        active_set = {b.shard_id for b in getattr(self, "_active", ())}
        for _ in range(len(self.all_shard_ids) + 4):
            if not self._queue:
                self._refill_queue()
            sid = int(self._queue.popleft())
            if sid not in active_set:
                return sid
        if not self._queue:
            self._refill_queue()
        return int(self._queue.popleft())

    def _rebuild_active_tables(self) -> None:
        b_entries: Dict[str, List[Tuple[_LoadedShardBundle, int, int]]] = collections.defaultdict(list)
        b_weights: Dict[str, List[float]] = collections.defaultdict(list)
        b_source: Dict[str, str] = {}
        for bdl in self._active:
            sp_mult = float(self.split_weight_mults.get(bdl.split_name, 1.0))
            if sp_mult <= 0.0:
                continue
            for loc_r, (bname, lat_pos) in bdl.lat_row_pos.items():
                if bdl.holdout[loc_r]:
                    continue
                w = float(bdl.weights[loc_r]) * sp_mult
                if w <= 0.0:
                    continue
                b_entries[bname].append((bdl, loc_r, lat_pos))
                b_weights[bname].append(w)
                b_source[bname] = "active"

        # Guarantee every stage bucket stays populated (for DDP rank shape lock!) via strictly eligible pinned donor fallback
        for bname, donor in self._pinned_donors.items():
            if len(b_entries.get(bname, ())) > 0:
                continue
            d_mult = float(self.split_weight_mults.get(donor.split_name, 1.0))
            if d_mult <= 0.0:
                continue
            for loc_r, (bn, lat_pos) in donor.lat_row_pos.items():
                if bn != bname or donor.holdout[loc_r]:
                    continue
                w = float(donor.weights[loc_r]) * d_mult
                if w <= 0.0:
                    continue
                b_entries[bname].append((donor, loc_r, lat_pos))
                b_weights[bname].append(w)
            if len(b_entries.get(bname, ())) > 0:
                b_source[bname] = "donor"

        b_cdf: Dict[str, np.ndarray] = {}
        for bname, ws in b_weights.items():
            arr = np.asarray(ws, dtype=np.float64)
            s = float(arr.sum())
            if s <= 0.0:
                continue
            arr = arr / s
            cdf = np.cumsum(arr)
            cdf[-1] = 1.0
            b_cdf[bname] = cdf

        self._bucket_entries = {bn: v for bn, v in b_entries.items() if bn in b_cdf}
        self._bucket_cdf = b_cdf
        self._bucket_source = b_source

    def active_bucket_counts(self) -> Dict[str, int]:
        with self._lock:
            return {bn: len(v) for bn, v in sorted(self._bucket_entries.items())}

    def realized_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            tot = self._tel_active_draws + self._tel_donor_draws + self._tel_sub_draws
            return {
                "rank": self.rank,
                "total_row_draws": tot,
                "active_draws": self._tel_active_draws,
                "donor_draws": self._tel_donor_draws,
                "bucket_sub_draws": self._tel_sub_draws,
                "donor_frac": round(self._tel_donor_draws / max(1, tot), 6),
                "sub_frac": round(self._tel_sub_draws / max(1, tot), 6),
                "requested_buckets": dict(self._tel_req_buckets),
                "delivered_buckets": dict(self._tel_deliv_buckets),
                "split_draws": dict(self._tel_split_draws.most_common()),
            }

    def start_async_rotation(self) -> None:
        """Kick off background prefetch of `rotate_count` fresh shards."""
        if self._full_resident or self._io_pool is None or self._pending_futs:
            return
        next_ids = [self._pop_next_shard_id() for _ in range(self.rotate_count)]
        self._pending_futs = [
            self._io_pool.submit(_load_one_shard_bundle, self.cache_root, sid, self.spec_by_id[sid]["split_name"], self.stage)
            for sid in next_ids
        ]

    def finish_rotation_if_ready(self, *, wait: bool = False) -> int:
        """Swap in prefetched shards (non-blocking unless `wait=True`) and evict oldest shards."""
        if self._full_resident or not self._pending_futs:
            return 0
        if (not wait) and (not all(f.done() for f in self._pending_futs)):
            return 0
        loaded = [f.result() for f in self._pending_futs]
        self._pending_futs = []
        evicted: List[_LoadedShardBundle] = []
        with self._lock:
            for bdl in loaded:
                if len(self._active) >= self.window_shards:
                    evicted.append(self._active.popleft())
                self._active.append(bdl)
            self._rebuild_active_tables()
        if evicted:
            evicted.clear()
            _reclaim_host_memory()
        return len(loaded)

    def rotate_sync(self) -> int:
        """Synchronous rotation helper (handy for tests and deterministic step triggers)."""
        if self._full_resident:
            return 0
        next_ids = [self._pop_next_shard_id() for _ in range(self.rotate_count)]
        loaded = [
            _load_one_shard_bundle(self.cache_root, sid, self.spec_by_id[sid]["split_name"], self.stage)
            for sid in next_ids
        ]
        evicted: List[_LoadedShardBundle] = []
        with self._lock:
            for bdl in loaded:
                if len(self._active) >= self.window_shards:
                    evicted.append(self._active.popleft())
                self._active.append(bdl)
            self._rebuild_active_tables()
        if evicted:
            evicted.clear()
            _reclaim_host_memory()
        return len(loaded)

    def close(self) -> None:
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=False, cancel_futures=True)
            self._io_pool = None
        self._pending_futs.clear()

    def sample_microbatch_cpu(
        self,
        bucket_name: str,
        batch_size: int,
        rng: random.Random,
        *,
        pin_memory: bool = False,
    ) -> Dict[str, Any]:
        """Assemble one homogeneous multi-aspect microbatch on CPU with exact `sample_weight_v2` draws,
        `ThreeLevelModalityMix` (`off / quick / medium / deep` + `10% uncond`), and resolution-invariant 3D."""
        with self._lock:
            use_bname = bucket_name
            substituted = False
            if use_bname not in self._bucket_entries or not self._bucket_entries[use_bname]:
                if not self._bucket_entries:
                    raise RuntimeError("CoreV2WindowedStore has zero eligible rows across all buckets")
                # Deterministic tie-break by canonical bucket name (rank-consistent!)
                use_bname = sorted(self._bucket_entries.keys(), key=lambda bn: (-len(self._bucket_entries[bn]), bn))[0]
                substituted = True
            entries = self._bucket_entries[use_bname]
            cdf = self._bucket_cdf[use_bname]
            src_kind = "sub" if substituted else self._bucket_source.get(use_bname, "active")
            chosen = [entries[min(int(np.searchsorted(cdf, rng.random(), side="right")), len(entries) - 1)] for _ in range(batch_size)]
            self._tel_req_buckets[bucket_name] += batch_size
            self._tel_deliv_buckets[use_bname] += batch_size
            if src_kind == "sub":
                self._tel_sub_draws += batch_size
            elif src_kind == "donor":
                self._tel_donor_draws += batch_size
            else:
                self._tel_active_draws += batch_size
            for bdl, _, _ in chosen:
                self._tel_split_draws[bdl.split_name] += 1

        spec = ALL_CHICKEN_BUCKETS[use_bname]
        lat_h, lat_w = spec.lat_h, spec.lat_w

        lats_list, u_ins, u_gts, cm_ins, cm_l2s = [], [], [], [], []
        looses, actives, valid_spine = [], [], []
        c_rows, s_rows = [], []
        lvl_ids, facet_only, is_uncond_row = [], [], []
        max_l, max_s = 1, 1

        # Active 3D sub-split ratios (preserving 50% L2 blobs, 33% soft L1, 17% exact L0 of active 3D rows)
        p3d_tot = float(self.active_3d_prob)
        p3d_l0 = p3d_tot * 0.17
        p3d_l1 = p3d_tot * 0.50  # cumulative: [0, p3d_l0)=L0, [p3d_l0, p3d_l1)=L1 soft, [p3d_l1, p3d_tot)=L2

        for bdl, loc_r, lat_pos in chosen:
            # 1. Stage target latent [32, lat_h, lat_w]
            lats_list.append(bdl.lat["latents_by_bucket"][use_bname][lat_pos].float())

            # 2. Shared 512px-grid 3D undertones -> resized cleanly to stage `(lat_h, lat_w)`
            g_bname = str(bdl.geo["bucket_names"][int(bdl.geo["row_bucket_idx"][loc_r].item())])
            g_pos = int(bdl.geo["row_bucket_pos"][loc_r].item())
            u0_raw = bdl.geo["u_l0_by_bucket"][g_bname][g_pos]
            u2_raw = bdl.geo["u_l2_by_bucket"][g_bname][g_pos]
            cm0_raw = bdl.geo["cm_l0_by_bucket"][g_bname][g_pos]
            cm2_raw = bdl.geo["cm_l2_by_bucket"][g_bname][g_pos]
            u0_i, cm0_i = _resize_undertone_and_cm(u0_raw, cm0_raw, lat_h, lat_w)
            u2_i, cm2_i = _resize_undertone_and_cm(u2_raw, cm2_raw, lat_h, lat_w)

            d_std = float(bdl.geo["depth_std"][loc_r].item())
            has_valid_3d = (bdl.split_name not in CORE_V2_FLAT_2D_SPLITS) and (d_std >= 0.06)

            # 3. 3-Level Reasoning Modality & Depth Selection
            txt = bdl.txt
            a0, a1 = int(txt["nat_offsets"][loc_r].item()), int(txt["nat_offsets"][loc_r + 1].item())
            c_i = txt["nat_cond"][a0:a1]

            has_q = int(txt["sec_quick_offsets"][loc_r + 1].item()) > int(txt["sec_quick_offsets"][loc_r].item())
            has_m = int(txt["sec_medium_offsets"][loc_r + 1].item()) > int(txt["sec_medium_offsets"][loc_r].item())
            has_d = int(txt["sec_deep_offsets"][loc_r + 1].item()) > int(txt["sec_deep_offsets"][loc_r].item())
            plan = sample_modality_and_depth(rng, self.modality_mix, available_depths=(has_q, has_m, has_d))

            r3d = rng.random()
            if (not has_valid_3d) or (not plan.use_3d) or (r3d >= p3d_tot):
                u_in_i, cm_in_i, loose_i, act_i = u0_i, cm0_i, 0.0, 0.0
            elif r3d < p3d_l0:
                u_in_i, cm_in_i, loose_i, act_i = u0_i, cm0_i, 0.0, 1.0
            elif r3d < p3d_l1:
                sig = rng.uniform(2.0, 4.5)
                u_in_i = coarsen_undertone_to_soft_blob(u0_i, sigma=sig, scale_to_resolution=True)
                cm_in_i = cm0_i
                loose_i = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
                act_i = 1.0
            else:
                u_in_i, cm_in_i, loose_i, act_i = u2_i, cm2_i, rng.uniform(0.60, 0.85), 1.0

            u_ins.append(u_in_i)
            u_gts.append(u0_i)
            cm_ins.append(cm_in_i)
            cm_l2s.append(cm2_i)
            looses.append(loose_i)
            actives.append(act_i)
            valid_spine.append(has_valid_3d and plan.use_3d)
            is_uncond_row.append(plan.mode == "uncond")

            if plan.use_text:
                c_rows.append(c_i)
                max_l = max(max_l, int(c_i.shape[0]))
            else:
                c_rows.append(None)

            if plan.use_scene:
                pref = f"sec_{plan.depth_name}"
                s0, s1 = int(txt[f"{pref}_offsets"][loc_r].item()), int(txt[f"{pref}_offsets"][loc_r + 1].item())
                s_rows.append((
                    txt[f"{pref}_embs"][s0:s1],
                    txt[f"{pref}_roles"][s0:s1],
                    txt[f"{pref}_facets"][s0:s1],
                    txt[f"{pref}_provs"][s0:s1],
                ))
                max_s = max(max_s, s1 - s0)
                lvl_ids.append(int(plan.reasoning_level))
                facet_only.append(bool(plan.facet_only))
            else:
                s_rows.append(None)
                lvl_ids.append(0)
                facet_only.append(False)

        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((batch_size, pad_l, 2048), dtype=torch.bfloat16)
        cmask = torch.zeros((batch_size, pad_l), dtype=torch.bool)
        u_emb_trim = self.uncond_emb[0, :pad_l]
        u_msk_trim = self.uncond_mask[0, :pad_l]
        if u_emb_trim.shape[0] < pad_l:
            pad_u = pad_l - u_emb_trim.shape[0]
            u_emb_trim = F.pad(u_emb_trim, (0, 0, 0, pad_u))
            u_msk_trim = F.pad(u_msk_trim, (0, pad_u), value=False)
        for bi, cr in enumerate(c_rows):
            if cr is None:
                cond[bi].copy_(u_emb_trim)
                cmask[bi].copy_(u_msk_trim)
            else:
                li = min(pad_l, int(cr.shape[0]))
                if li > 0:
                    cond[bi, :li].copy_(cr[:li])
                    cmask[bi, :li] = True

        pad_s = min(MAX_SCENE_SECTIONS, max(1, max_s))
        sec_embs = torch.zeros((batch_size, pad_s, 2048), dtype=torch.bfloat16)
        sec_roles = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_facets = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_provs = torch.full((batch_size, pad_s), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        sec_valid = torch.zeros((batch_size, pad_s), dtype=torch.bool)
        for bi, sr_tup in enumerate(s_rows):
            if sr_tup is None:
                continue
            se, sr, sf, sp = sr_tup
            si = min(pad_s, int(se.shape[0]))
            if si > 0:
                sec_embs[bi, :si].copy_(se[:si])
                sec_roles[bi, :si].copy_(sr[:si].long())
                sec_facets[bi, :si].copy_(sf[:si].long())
                sec_provs[bi, :si].copy_(sp[:si].long())
                sec_valid[bi, :si] = True

        out: Dict[str, Any] = {
            "spec": spec,
            "bucket_name": use_bname,
            "x0": torch.stack(lats_list, dim=0),
            "cond": cond,
            "cmask": cmask,
            "sec_embs": sec_embs,
            "sec_roles": sec_roles,
            "sec_facets": sec_facets,
            "sec_provs": sec_provs,
            "sec_valid": sec_valid,
            "reasoning_level": torch.tensor(lvl_ids, dtype=torch.long),
            "facet_only": torch.tensor(facet_only, dtype=torch.bool),
            "u_in": torch.stack(u_ins, dim=0),
            "u_gt": torch.stack(u_gts, dim=0),
            "cm_in": torch.stack(cm_ins, dim=0),
            "cm_l2": torch.stack(cm_l2s, dim=0),
            "valid_3d_spine": torch.tensor(valid_spine, dtype=torch.bool),
            "loose": torch.tensor(looses, dtype=torch.float32),
            "active": torch.tensor(actives, dtype=torch.float32),
        }
        if pin_memory:
            for k, v in out.items():
                if isinstance(v, torch.Tensor):
                    out[k] = v.pin_memory()
        return out


def move_v2_microbatch_to_device(cpu_batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    return {
        "spec": cpu_batch["spec"],
        "bucket_name": cpu_batch["bucket_name"],
        "x0": cpu_batch["x0"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cond": cpu_batch["cond"].to(device=device, dtype=cond_dt, non_blocking=True),
        "cmask": cpu_batch["cmask"].to(device=device, non_blocking=True),
        "sec_embs": cpu_batch["sec_embs"].to(device=device, dtype=cond_dt, non_blocking=True),
        "sec_roles": cpu_batch["sec_roles"].to(device=device, non_blocking=True),
        "sec_facets": cpu_batch["sec_facets"].to(device=device, non_blocking=True),
        "sec_provs": cpu_batch["sec_provs"].to(device=device, non_blocking=True),
        "sec_valid": cpu_batch["sec_valid"].to(device=device, non_blocking=True),
        "reasoning_level": cpu_batch["reasoning_level"].to(device=device, non_blocking=True),
        "facet_only": cpu_batch["facet_only"].to(device=device, non_blocking=True),
        "u_in": cpu_batch["u_in"].to(device=device, dtype=torch.float32, non_blocking=True),
        "u_gt": cpu_batch["u_gt"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cm_in": cpu_batch["cm_in"].to(device=device, dtype=torch.long, non_blocking=True),
        "cm_l2": cpu_batch["cm_l2"].to(device=device, dtype=torch.long, non_blocking=True),
        "valid_3d_spine": cpu_batch["valid_3d_spine"].to(device=device, non_blocking=True),
        "loose": cpu_batch["loose"].to(device=device, dtype=torch.float32, non_blocking=True),
        "active": cpu_batch["active"].to(device=device, dtype=torch.float32, non_blocking=True),
    }
