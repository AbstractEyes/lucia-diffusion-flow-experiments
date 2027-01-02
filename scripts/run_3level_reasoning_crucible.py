#!/usr/bin/env python3
"""Small-Scale (`256px` / `512px`) Three-Level Reasoning Strength Crucible (`Arm R0` vs `Arm R1`).

Tests Core v2's `quick / medium / deep` (+ `off / uncond`) reasoning-strength system using the
post-backfill triple-depth `Lucia 9B v1.2` corpus (`all_417k_triple_depth.parquet`) and holdout-safe
`sample_weights_v2.parquet` BEFORE launching full `1024px` `chicken-run-v2` foundation training.

Modes:
  1. `--mode select-holdout` (CPU, ~5s):
       Deterministically picks a balanced multi-domain shard roster (`~28-36` shards across real CC0
       photos, anime, cartoon, 3D PBR, typography/OCR, translated COCO, and grandfathered v1 deep)
       and writes disjoint stratified `crucible_holdout_ids.txt` (`wf_q & wf_m & wf_d == True`) +
       `crucible_shard_roster.json`. Feed `crucible_holdout_ids.txt` into `triple_depth_rebalance_v2.py`
       so training weights are fit with 100% ZERO holdout leakage.
  2. `--mode all | cache | train | eval` (DDP GPU):
       - Cache: downloads ONLY the ~32 roster shards via verified `curl` HTTP/2 + `PAR1` checks
         (`HF_HUB_DISABLE_XET=1`), verifies `sample_weights_v2_manifest.json` & exact `0.0` holdout
         weights, draws image-first weighted train rows strictly from `is_holdout == False`, enforces
         `sanitize_prompt_text` (`0` `saturd4ym0rning` matches) at the cache boundary, and encodes
         FLUX.2 VAE latents + Depth-Anything-V2-Small 3D undertones + Lucia 2B text/uncond + ALL 3
         aligned SceneDocs (`quick`, `medium`, `deep`) + val counterfactuals (`deep_trunc`,
         `deep_no_optics`), stamped with cryptographic `cache_provenance.json`.
       - Train: matched-seed `Arm R0` (unchanged content-only `use_reasoning_level=False`) vs
         `Arm R1` (zero-born `enable_reasoning_strength()`, verified bit-exact `0.0` birth delta +
         150-step `clear_frozen_grads_to_none` warmup with SHA-256 trunk freeze proof), using
         identical image-first batches, `ThreeLevelModalityMix`, timesteps, noise, and `pHEMA g=8`.
       - Eval: fail-closed paired validation MSE across strictly separated `3d_off` matched-geometry,
         `3d_on` matched-geometry, and `full_uncond` inference protocols, plus counterfactuals CF1–CF5
         (shuffled depth labels, truncated-`deep` vs `quick`, absent/inferred vs muted vs observed
         `OPTICS`, continuous `scene_scale` dose sweep, blind 3D `r_detrend`) and 5 visual contact
         sheets (`R1`–`R5`) covering 4-level toggle, dose/strength sweep, 3-branch vs 4-corner vs
         cross-depth contrast guidance, uncond + decoupled negative prompting zero-regression, and
         5-facet `OPTICS` manipulation.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import gc
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import safetensors.torch as st
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    PostHocEMA,
    UnifiedFlowDiT,
    apply_reasoning_strength_guidance,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
)
from geofractal.model.unified_flow_dit.imprint_3d import UNDERTONE_CHANNELS  # noqa: E402
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    FACET_TO_ID,
    PROVENANCE_TO_ID,
    ROLE_TO_FACET,
    LuciaSceneDocument,
    parse_lucia_document,
    render_with_section_spans,
)
from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    MAX_CLUSTERS,
    MAX_DOC_TOKENS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    _normalize_flux2_latents,
)
from lucia_flow_exp.chicken_run.reasoning_crucible import (  # noqa: E402
    SampledConditioningPlan,
    ThreeLevelModalityMix,
    build_full_uncond_eval_plan,
    build_matched_geometry_eval_plans,
    build_pairing_metadata,
    clear_frozen_grads_to_none,
    compute_cache_provenance_digest,
    compute_paired_delta_stats,
    compute_param_fingerprint,
    sample_modality_and_depth,
    sanitize_prompt_text,
    summarize_monotonic_depth_mse,
    verify_or_invalidate_cache_manifest,
)
from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import compute_depth_gauges, compute_laplacian_sharpness  # noqa: E402
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth  # noqa: E402

try:
    import run_core_imprint3d_stage_ab as ab
    import train_chicken_run_apache_ddp as td
except Exception:  # pragma: no cover - CPU unit-test environments without optional deps
    ab = None
    td = None

DEFAULT_INIT_CKPT_256 = (
    "AbstractPhil/lucia-diffusion-chicken-run::stages/stage_256px/chicken_run_apache_706m_stage256_phema_g8.safetensors"
)
DEFAULT_INIT_CKPT_512 = (
    "AbstractPhil/lucia-diffusion-chicken-run::stages/stage_512px/chicken_run_apache_706m_stage512_phema_g8.safetensors"
)
DEFAULT_HF_REPO = "AbstractPhil/lucia-diffusion-chicken-run"

from core_v2_factory.select_crucible_holdout import (  # noqa: E402
    DEFAULT_CRUCIBLE_SPLITS,
    select_crucible_shards_and_holdout,
)


# --------------------------------------------------------------------------- SceneDoc Counterfactual Builders

def render_scenedoc_truncated_to_quick_budget(
    deep_text: str,
    quick_text: str,
) -> Tuple[str, List[Tuple[Any, int, int]]]:
    """Build length-matched truncated `deep` SceneDoc matching `quick`'s exact thought/section budget.

    Directly tests `bmo`'s counterfactual CF2: distinguishes genuine `quick` summary structure from
    merely cutting off the tail of a `deep` extraction.
    """
    q_doc = parse_lucia_document(quick_text or "", depth="simple")
    d_doc = parse_lucia_document(deep_text or "", depth="deep")
    target_thoughts = max(1, len(q_doc.thoughts))
    trunc_doc = LuciaSceneDocument(
        thoughts=list(d_doc.thoughts[:target_thoughts]),
        wordings={k: v for k, v in d_doc.wordings.items() if k in q_doc.wordings},
        questions=list(d_doc.questions[: len(q_doc.questions)]),
        depth="simple",
    )
    rtxt, spans = render_with_section_spans(trunc_doc, include_unknown=False, exclude_wordings=("caption",))
    if not rtxt.strip():
        return "see: scene", []
    return rtxt, spans[:MAX_SCENE_SECTIONS]


def render_scenedoc_without_optics(deep_text: str) -> Tuple[str, List[Tuple[Any, int, int]]]:
    """Strip ALL `OPTICS` (`light`/`colour`) clauses BEFORE LLM encoding for true absent-OPTICS CF3."""
    d_doc = parse_lucia_document(deep_text or "", depth="deep")
    kept_thoughts = [
        t for t in d_doc.thoughts
        if ROLE_TO_FACET.get(t.step.strip().lower(), "entity") != "optics"
    ]
    kept_wordings = {
        k: v for k, v in d_doc.wordings.items()
        if ROLE_TO_FACET.get(k.strip().lower(), "entity") != "optics"
    }
    kept_questions = [
        q for q in d_doc.questions
        if ROLE_TO_FACET.get(q.key.strip().lower(), "entity") != "optics"
        and "light" not in q.key.lower()
        and "colo" not in q.key.lower()
    ]
    no_opt_doc = LuciaSceneDocument(
        thoughts=kept_thoughts,
        wordings=kept_wordings,
        questions=kept_questions,
        depth="deep",
    )
    rtxt, spans = render_with_section_spans(no_opt_doc, include_unknown=False, exclude_wordings=("caption",))
    if not rtxt.strip():
        return "see: scene", []
    return rtxt, spans[:MAX_SCENE_SECTIONS]


# --------------------------------------------------------------------------- Verified Curl Shard Downloader & Image Reader

def _verify_parquet_magic(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 12:
        return False
    with path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(-4, os.SEEK_END)
        tail = fh.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def download_hf_parquet_verified(
    repo_id: str,
    shard_path: str,
    dest_path: Path,
    *,
    hf_token: str = "",
    retries: int = 3,
) -> Path:
    """Download one HF dataset Parquet shard via HTTP/2 `curl` + `PAR1` magic validation (bypasses Xet stalls)."""
    if _verify_parquet_magic(dest_path):
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dest_path.with_suffix(".tmp.parquet")
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{shard_path}"
    for attempt in range(1, retries + 1):
        cmd = [
            "curl", "-fsSL", "--http2", "--retry", "3", "--retry-delay", "2",
            "--connect-timeout", "20", "--max-time", "300",
            "-o", str(tmp_p),
        ]
        if hf_token:
            cmd.extend(["-H", f"Authorization: Bearer {hf_token}"])
        cmd.append(url)
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if rc.returncode == 0 and _verify_parquet_magic(tmp_p):
            os.replace(tmp_p, dest_path)
            return dest_path
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
        time.sleep(min(5, attempt * 2))
    raise RuntimeError(f"Failed verified curl download for {repo_id}::{shard_path}")


def _extract_rgb_pil_from_cell(val: Any, res: int) -> Image.Image:
    if isinstance(val, dict):
        b = val.get("bytes")
        if b is None and val.get("path"):
            im = Image.open(val["path"]).convert("RGB")
        else:
            im = Image.open(io.BytesIO(b)).convert("RGB")
    elif isinstance(val, (bytes, bytearray, memoryview)):
        im = Image.open(io.BytesIO(bytes(val))).convert("RGB")
    else:
        raise TypeError(f"Unsupported Parquet image cell type: {type(val)}")
    if im.size != (res, res):
        im = ImageOps.fit(im, (res, res), method=Image.Resampling.BICUBIC)
    return im


def _pick_image_col(schema_names: Sequence[str]) -> str:
    for c in ("image", "image_bytes", "webp_bytes", "jpg_bytes", "png_bytes", "img"):
        if c in schema_names:
            return c
    raise KeyError(f"No recognized image column in Parquet schema: {list(schema_names)}")


# --------------------------------------------------------------------------- Multi-Depth Cache Builder (DDP)

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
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
            raise FileNotFoundError(f"Missing frozen holdout file referenced by roster: {holdout_ids_file}")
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


def read_verified_shard_images(
    parquet_path: Path,
    requests: Sequence[Tuple[int, str, str]],  # (row_index, expected_sample_id, split_name)
    resolution: int,
) -> List[Image.Image]:
    """Read RGB images from a Parquet shard while FAIL-CLOSED verifying exact `sample_id` per row before VAE/3D."""
    pf = pq.ParquetFile(parquet_path)
    schema_names = pf.schema_arrow.names
    img_col = _pick_image_col(schema_names)
    has_sid_col = "sample_id" in schema_names
    cols = [img_col, "sample_id"] if has_sid_col else [img_col]
    tbl = pf.read(columns=cols)
    img_arr = tbl[img_col]
    sid_arr = tbl["sample_id"] if has_sid_col else None
    n_rows = tbl.num_rows

    out_pils: List[Image.Image] = []
    for row_idx, expected_sid, split_name in requests:
        if row_idx < 0 or row_idx >= n_rows:
            raise IndexError(f"Row index {row_idx} out of range [0, {n_rows}) in {parquet_path}")
        if sid_arr is not None:
            raw_sid = sid_arr[row_idx].as_py()
            actual_sid = str(raw_sid).strip() if (raw_sid is not None and str(raw_sid).strip()) else f"{split_name}_{row_idx}"
        else:
            actual_sid = f"{split_name}_{row_idx}"
        if actual_sid != str(expected_sid).strip():
            raise ValueError(
                f"Parquet image/ID alignment MISMATCH in {parquet_path.name} row={row_idx}: "
                f"actual_sample_id={actual_sid!r} != expected_sample_id={expected_sid!r} "
                "(reordered or swapped Parquet rejected fail-closed before VAE encoding!)."
            )
        out_pils.append(_extract_rgb_pil_from_cell(img_arr[row_idx].as_py(), resolution))
    return out_pils


def build_or_load_3level_cache_ddp(
    *,
    balancer_v1_dir: Path,
    balancer_v2_dir: Path,
    triple_depth_parquet: Path,
    roster_json: Path,
    cache_root: Path,
    latent_stats_json: Path,
    resolution: int,
    max_train_rows: int,
    rank: int,
    world: int,
    device: torch.device,
    seed: int,
    hf_token: str = "",
    local_shards_dir: Optional[Path] = None,
    match_production_split_weights: bool = False,
) -> Tuple[Path, Path, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Build or verify a cryptographically-stamped multi-depth (`quick/medium/deep`) tensor cache."""
    cache_root.mkdir(parents=True, exist_ok=True)
    shards_dir = cache_root / f"shards_{resolution}px_3level"
    shards_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = local_shards_dir or (cache_root / "raw_parquet_shards")

    # Fetch latent_stats_apache.json if not already on disk (Rank 0)
    if rank == 0 and not latent_stats_json.is_file():
        from huggingface_hub import hf_hub_download
        import shutil
        latent_stats_json.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download("AbstractPhil/lucia-diffusion-chicken-run", "latent_stats_apache.json", token=hf_token or None)
        shutil.copyfile(p, latent_stats_json)
    if dist.is_initialized():
        dist.barrier()

    stats = json.loads(latent_stats_json.read_text(encoding="utf-8"))
    mean_32 = torch.tensor(stats["mean_32"], dtype=torch.float32)
    std_32 = torch.tensor(stats["std_32"], dtype=torch.float32)

    roster = json.loads(roster_json.read_text(encoding="utf-8"))
    roster_shard_keys = {(s["repo_id"], s["shard_path"]) for s in roster["shards"]}

    train_manifest_p = cache_root / "train_rows_selected.json"
    val_manifest_p = cache_root / "val_rows_selected.json"
    meta_manifest_p = cache_root / "selection_provenance.json"

    if rank == 0:
        sw2_pq = balancer_v2_dir / "sample_weights_v2.parquet"
        sw2_man_p = balancer_v2_dir / "sample_weights_v2_manifest.json"
        corp_pq = balancer_v1_dir / "corpus_text_columns.parquet"
        if not sw2_pq.is_file() or not sw2_man_p.is_file():
            raise FileNotFoundError(f"Missing rebalance-v2 artifacts in {balancer_v2_dir}")
        sw2_man = json.loads(sw2_man_p.read_text(encoding="utf-8"))

        # Verify holdout rows strictly have weight 0.0 and build exact roster join
        t_sw2 = pq.read_table(
            sw2_pq,
            columns=["sample_id", "split_name", "is_holdout", "sample_weight_v2", "wf_quick", "wf_medium", "wf_deep"],
        )
        sw2_ids = [str(x).strip() for x in t_sw2["sample_id"].to_pylist()]
        sw2_hold = t_sw2["is_holdout"].to_pylist()
        sw2_w = np.asarray(t_sw2["sample_weight_v2"].to_numpy(zero_copy_only=False), dtype=np.float64)
        sw2_wf_q = t_sw2["wf_quick"].to_pylist()
        sw2_wf_m = t_sw2["wf_medium"].to_pylist()
        sw2_wf_d = t_sw2["wf_deep"].to_pylist()

        # Fail-closed cryptographic verification of ALL Parquets & frozen holdout IDs against rebalance-v2 manifest!
        holdout_txt_p = Path(roster["holdout_ids_file"]) if roster.get("holdout_ids_file") else (balancer_v2_dir / "crucible_holdout_ids.txt")
        verified_hashes = verify_rebalance_v2_manifest_against_files(
            sw2_manifest=sw2_man,
            sw2_parquet=sw2_pq,
            triple_depth_parquet=triple_depth_parquet,
            corpus_parquet=corp_pq,
            holdout_ids_file=holdout_txt_p,
            sw2_holdout_ids=[sw2_ids[i] for i, h in enumerate(sw2_hold) if h],
        )
        sw2_sha = verified_hashes["sample_weights_v2_sha256"]
        td_sha = verified_hashes["triple_depth_sha256"]

        # Fail closed if ANY holdout row has non-zero training weight!
        bad_hold = [sw2_ids[i] for i, h in enumerate(sw2_hold) if h and sw2_w[i] != 0.0]
        if bad_hold:
            raise RuntimeError(f"Holdout leakage detected: {len(bad_hold)} holdout rows have non-zero sample_weight_v2!")
        sw2_map = {
            sid: (bool(h), float(w), bool(q), bool(m), bool(d))
            for sid, h, w, q, m, d in zip(sw2_ids, sw2_hold, sw2_w, sw2_wf_q, sw2_wf_m, sw2_wf_d)
        }

        t_corp = pq.read_table(corp_pq, columns=["sample_id", "prompt", "caption"])
        corp_prompt_map = {
            str(sid).strip(): (str(p or ""), str(c or ""))
            for sid, p, c in zip(t_corp["sample_id"].to_pylist(), t_corp["prompt"].to_pylist(), t_corp["caption"].to_pylist())
        }

        td_cols = [
            "sample_id", "repo_id", "split_name", "shard_path", "row_index",
            "scenedoc_quick", "scenedoc_medium", "scenedoc_deep",
        ]
        td_schema_names = set(pq.ParquetFile(triple_depth_parquet).schema_arrow.names)
        if "existing_depth" in td_schema_names:
            td_cols.append("existing_depth")
        t_td = pq.read_table(triple_depth_parquet, columns=td_cols)
        td_rows = t_td.to_pylist()

        train_pool: List[Dict[str, Any]] = []
        val_rows: List[Dict[str, Any]] = []
        missing_join_ids: List[str] = []
        for r in td_rows:
            rk = (str(r["repo_id"]), str(r["shard_path"]))
            if rk not in roster_shard_keys:
                continue
            sid = str(r["sample_id"]).strip()
            if sid not in sw2_map or sid not in corp_prompt_map:
                missing_join_ids.append(sid)
                continue
            is_h, w2, wq, wm, wd = sw2_map[sid]
            raw_p, raw_c = corp_prompt_map[sid]
            clean_p = sanitize_prompt_text(raw_p)
            clean_c = sanitize_prompt_text(raw_c)
            rec = {
                "sample_id": sid,
                "repo_id": str(r["repo_id"]),
                "split_name": str(r["split_name"]),
                "shard_path": str(r["shard_path"]),
                "row_index": int(r["row_index"]),
                "existing_depth": str(r.get("existing_depth") or "unknown"),
                "prompt": clean_p,
                "caption": clean_c,
                "scenedoc_quick": str(r["scenedoc_quick"] or ""),
                "scenedoc_medium": str(r["scenedoc_medium"] or ""),
                "scenedoc_deep": str(r["scenedoc_deep"] or ""),
                "wf_quick": wq,
                "wf_medium": wm,
                "wf_deep": wd,
                "sample_weight_v2": w2,
                "is_holdout": is_h,
            }
            if is_h:
                val_rows.append(rec)
            elif w2 > 0.0 and (wq or wm or wd):
                train_pool.append(rec)

        if missing_join_ids:
            raise ValueError(
                f"Fail-closed cache join: {len(missing_join_ids)} roster rows missing from sw2/corpus "
                f"(examples={missing_join_ids[:5]})!"
            )

        # Enforce zero trigger leaks across all selected prompts at cache input boundary!
        for rec in train_pool + val_rows:
            if "saturd4ym0rning" in rec["prompt"].lower() or "saturd4ym0rning" in rec["caption"].lower():
                raise RuntimeError(f"Sanitizer boundary violation on {rec['sample_id']}!")

        # Image-first weighted draw WITHOUT replacement via Gumbel-top-K using `sample_weight_v2`!
        # When `match_production_split_weights=True`, calibrate draw weights across splits so the selected
        # subset matches the exact full-corpus `sample_weights_v2` split proportions (e.g., ~56% real photos,
        # ~1% glyph cards) instead of raw shard-size bias across the 16-split roster.
        rng_np = np.random.default_rng(int(seed) + 17)
        train_pool.sort(key=lambda r: r["sample_id"])
        val_rows.sort(key=lambda r: r["sample_id"])
        if len(train_pool) > int(max_train_rows):
            if match_production_split_weights:
                # Compute exact full-corpus (non-holdout) weight share per split from sw2
                full_split_w: Dict[str, float] = collections.defaultdict(float)
                for sp_f, w_f, h_f in zip(
                    t_sw2["split_name"].to_pylist(),
                    sw2_w.tolist(),
                    sw2_hold,
                ):
                    if not bool(h_f) and float(w_f) > 0.0:
                        full_split_w[str(sp_f)] += float(w_f)
                # Restrict to splits present in train_pool and allocate exact integer quotas
                pool_by_sp: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
                for rec in train_pool:
                    pool_by_sp[rec["split_name"]].append(rec)
                active_sps = sorted(pool_by_sp.keys())
                raw_shares = {sp: max(1e-9, full_split_w.get(sp, 1.0)) for sp in active_sps}
                tot_sh = sum(raw_shares.values())
                quotas = {
                    sp: min(len(pool_by_sp[sp]), max(1, int(round(int(max_train_rows) * raw_shares[sp] / tot_sh))))
                    for sp in active_sps
                }
                # Redistribute surplus/deficit proportionally across uncapped splits (deterministic order)
                for _ in range(8):
                    diff = int(max_train_rows) - sum(quotas.values())
                    if diff == 0:
                        break
                    elig = [sp for sp in active_sps if (quotas[sp] < len(pool_by_sp[sp]) if diff > 0 else quotas[sp] > 1)]
                    if not elig:
                        break
                    elig_tot = sum(raw_shares[sp] for sp in elig)
                    step_sign = 1 if diff > 0 else -1
                    rem = abs(diff)
                    for sp in sorted(elig, key=lambda s: -raw_shares[s]):
                        if rem <= 0:
                            break
                        room = (len(pool_by_sp[sp]) - quotas[sp]) if step_sign > 0 else (quotas[sp] - 1)
                        take = min(room, max(1, int(round(abs(diff) * raw_shares[sp] / max(elig_tot, 1e-9)))), rem)
                        quotas[sp] += step_sign * take
                        rem -= take
                train_selected = []
                for sp in active_sps:
                    sub_p = pool_by_sp[sp]
                    q_n = quotas[sp]
                    if len(sub_p) <= q_n:
                        picked = list(sub_p)
                    else:
                        w_s = np.array([max(1e-6, r["sample_weight_v2"]) for r in sub_p], dtype=np.float64)
                        u_s = rng_np.uniform(1e-12, 1.0 - 1e-12, size=len(sub_p))
                        keys_s = np.log(w_s) - np.log(-np.log(u_s))
                        idx_s = np.argsort(-keys_s)[:q_n]
                        picked = [sub_p[int(i)] for i in sorted(idx_s.tolist())]
                    # Subset is already drawn proportionally to production split share * sample_weight_v2;
                    # set store draw weight to 1.0 so minibatch sampling does not double-square sample_weight_v2.
                    for r_pk in picked:
                        r_copy = dict(r_pk)
                        r_copy["sample_weight_v2"] = 1.0
                        train_selected.append(r_copy)
                train_selected.sort(key=lambda r: r["sample_id"])
            else:
                w_arr = np.array([max(1e-6, r["sample_weight_v2"]) for r in train_pool], dtype=np.float64)
                u_arr = rng_np.uniform(1e-12, 1.0 - 1e-12, size=len(train_pool))
                keys = np.log(w_arr) - np.log(-np.log(u_arr))  # exact weighted reservoir sampling!
                top_idx = np.argsort(-keys)[: int(max_train_rows)]
                train_selected = [train_pool[int(i)] for i in sorted(top_idx.tolist())]
        else:
            train_selected = list(train_pool)

        # Verify strict train/val disjointness!
        overlap = {r["sample_id"] for r in train_selected} & {r["sample_id"] for r in val_rows}
        if overlap:
            raise RuntimeError(f"Train/Val overlap detected ({len(overlap)} IDs)!")

        # Download/verify ALL roster shards FIRST so their exact on-disk SHA-256 digests bind into cache provenance!
        print(f"[CRUCIBLE-CACHE r0] Verifying/downloading {len(roster['shards'])} Parquet shards via HTTP/2...", flush=True)
        t_dl = time.monotonic()
        def _dl_and_hash(sh: Dict[str, Any]) -> Tuple[str, str]:
            rel = f"{sh['repo_id'].replace('/', '__')}/{sh['shard_path']}"
            p_loc = download_hf_parquet_verified(sh["repo_id"], sh["shard_path"], dl_dir / rel, hf_token=hf_token)
            return rel, _sha256_file(p_loc)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            shard_hashes = dict(sorted(ex.map(_dl_and_hash, roster["shards"])))
        print(f"[CRUCIBLE-CACHE r0] Verified {len(shard_hashes)} shards + SHA-256s in {time.monotonic()-t_dl:.1f}s", flush=True)

        # Hash exact sanitized prompt texts so any prompt change invalidates cache
        h_prompts = hashlib.sha256()
        for rec in train_selected + val_rows:
            h_prompts.update(f"{rec['sample_id']}\t{rec['prompt']}\t{rec['caption']}\n".encode("utf-8"))
        prompts_sha = h_prompts.hexdigest()

        ordered_ids = [r["sample_id"] for r in train_selected] + ["__VAL__"] + [r["sample_id"] for r in val_rows]
        extra_bindings = {
            "corpus_text_columns_sha256": verified_hashes["corpus_text_columns_sha256"],
            "sanitized_prompts_sha256": prompts_sha,
            "vae_model_id": "black-forest-labs/FLUX.2-klein-4B::vae",
            "depth_model_id": "depth-anything/Depth-Anything-V2-Small-hf",
            "shard_parquet_sha256s": shard_hashes,
        }
        if match_production_split_weights:
            extra_bindings["match_production_split_weights"] = True
        prov_digest = compute_cache_provenance_digest(
            ordered_sample_ids=ordered_ids,
            resolution=int(resolution),
            triple_depth_sha256=td_sha,
            weights_v2_sha256=sw2_sha,
            latent_mean=stats["mean_32"],
            latent_std=stats["std_32"],
            text_encoder_id="Qwen/Qwen3.5-2B+AbstractPhil/qwen3.5-2b-think-symbolic-image",
            scene_encoder_version="lucia_2b_v12_triple_depth_v1",
            cache_kind=f"crucible_3level_{resolution}px",
            extra_bindings=extra_bindings,
        )
        sel_meta = {
            "provenance_sha256": prov_digest,
            "resolution": int(resolution),
            "n_train": len(train_selected),
            "n_val": len(val_rows),
            "n_shards": len(roster["shards"]),
            "train_split_counts": dict(collections.Counter(r["split_name"] for r in train_selected)),
            "val_split_counts": dict(collections.Counter(r["split_name"] for r in val_rows)),
            "val_existing_depth_counts": dict(collections.Counter(r["existing_depth"] for r in val_rows)),
            "triple_depth_sha256": td_sha,
            "weights_v2_sha256": sw2_sha,
            "corpus_text_columns_sha256": verified_hashes["corpus_text_columns_sha256"],
            "sw2_manifest_ordered_ids_sha256": sw2_man.get("ordered_sample_ids_sha256", ""),
            "extra_bindings": extra_bindings,
            "sanitizer_verified_zero_triggers": True,
        }
        train_manifest_p.write_text(json.dumps(train_selected), encoding="utf-8")
        val_manifest_p.write_text(json.dumps(val_rows), encoding="utf-8")
        meta_manifest_p.write_text(json.dumps(sel_meta, indent=2), encoding="utf-8")

        if verify_or_invalidate_cache_manifest(shards_dir, prov_digest):
            print(f"[CRUCIBLE-CACHE] Cryptographic provenance HIT ({prov_digest[:16]}) -> reusing {shards_dir}", flush=True)
        else:
            # Invalidate stale READY & part files cleanly before rebuilding
            (shards_dir / "READY").unlink(missing_ok=True)
            for old_p in shards_dir.glob("part_r*.pt"):
                old_p.unlink(missing_ok=True)
            (shards_dir / "val_cache.pt").unlink(missing_ok=True)

    if dist.is_initialized():
        dist.barrier()

    sel_meta = json.loads(meta_manifest_p.read_text(encoding="utf-8"))
    prov_digest = sel_meta["provenance_sha256"]
    if verify_or_invalidate_cache_manifest(shards_dir, prov_digest):
        return shards_dir, shards_dir / "val_cache.pt", mean_32, std_32, sel_meta

    train_rows = json.loads(train_manifest_p.read_text(encoding="utf-8"))
    val_rows = json.loads(val_manifest_p.read_text(encoding="utf-8"))
    lat_h = int(resolution) // 8
    lat_w = int(resolution) // 8
    gh, gw = lat_h // 2, lat_w // 2
    t0 = time.monotonic()

    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import (
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForDepthEstimation,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    if rank == 0:
        print("[CRUCIBLE-CACHE r0] Pre-fetching FLUX.2 VAE, Depth-Anything-V2-Small, and Lucia 2B...", flush=True)
        _v = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32)
        del _v
        _dp = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        _dm = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        del _dp, _dm
        _t = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
        try:
            _b = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        except Exception:
            _b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        _b = PeftModel.from_pretrained(_b, "AbstractPhil/qwen3.5-2b-think-symbolic-image")
        del _b, _t
        gc.collect()
    if dist.is_initialized():
        dist.barrier()

    def _local_pq_path(repo_id: str, shard_path: str) -> Path:
        return dl_dir / f"{repo_id.replace('/', '__')}/{shard_path}"

    def _encode_visual_subset(items: Sequence[Dict[str, Any]], tag: str) -> Dict[str, torch.Tensor]:
        n_loc = len(items)
        lats = torch.empty((n_loc, 32, lat_h, lat_w), dtype=torch.float16)
        u_l0 = torch.empty((n_loc, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16)
        u_l2 = torch.empty((n_loc, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16)
        cm_l2 = torch.empty((n_loc, gh, gw), dtype=torch.uint8)

        # Group by shard path so every Parquet file is opened AT MOST ONCE, verifying exact sample_id per row!
        by_sh: Dict[Path, List[Tuple[int, int, str, str]]] = collections.defaultdict(list)
        for loc_i, it in enumerate(items):
            by_sh[_local_pq_path(it["repo_id"], it["shard_path"])].append(
                (loc_i, int(it["row_index"]), str(it["sample_id"]), str(it["split_name"]))
            )

        vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)
        da_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        da_mod = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval().requires_grad_(False)

        bs = 32 if resolution <= 256 else 12
        done_n = 0
        for p_pq, reqs in sorted(by_sh.items()):
            reqs_sorted = sorted(reqs, key=lambda x: x[1])
            all_pils = read_verified_shard_images(
                p_pq, [(r_idx, sid, sp) for _, r_idx, sid, sp in reqs_sorted], resolution
            )
            for s0 in range(0, len(reqs_sorted), bs):
                ch = reqs_sorted[s0 : s0 + bs]
                pils = all_pils[s0 : s0 + bs]
                arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in pils], axis=0)
                x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    z = _normalize_flux2_latents(vae.encode(x).latent_dist.mean, mean_32, std_32).to(dtype=torch.float16, device="cpu")
                inp = da_proc(images=pils, return_tensors="pt").to(device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = da_mod(**inp).predicted_depth
                d_r = F.interpolate(pred.float().unsqueeze(1), size=(lat_h, lat_w), mode="bilinear", align_corners=False)[:, 0]
                flat = d_r.reshape(d_r.shape[0], -1)
                lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
                hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
                d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)
                for bi, (loc_i, _, _, _) in enumerate(ch):
                    lats[loc_i].copy_(z[bi])
                    bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=lat_h, out_w=lat_w, patch_size=2)
                    u_l0[loc_i].copy_(bu0.undertone.to(dtype=torch.float16, device="cpu"))
                    bu2, _ = fit_primitive_blobs_from_masks_and_depth(
                        d_norm[bi].cpu(), None, out_h=lat_h, out_w=lat_w, patch_size=2,
                        max_instances=MAX_CLUSTERS, shape_policy="random", seed=seed + rank * 100000 + loc_i,
                    )
                    u_l2[loc_i].copy_(bu2.undertone.to(dtype=torch.float16, device="cpu"))
                    cm_l2[loc_i].copy_(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"))
                done_n += len(ch)
            if rank == 0 and (done_n % 512 < bs or done_n == n_loc):
                print(f"  [CACHE r0 {tag} VAE+3D] {done_n:,}/{n_loc:,} ({done_n/max(time.monotonic()-t0,1e-3):.1f} img/s)", flush=True)
        del vae, da_mod, da_proc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"latents": lats, "u_l0": u_l0, "u_l2": u_l2, "cm_l2": cm_l2}

    # Partition train items contiguously by shard across DDP ranks
    rows_sorted = sorted(train_rows, key=lambda r: (r["repo_id"], r["shard_path"], r["row_index"]))
    c0 = (len(rows_sorted) * rank) // max(world, 1)
    c1 = (len(rows_sorted) * (rank + 1)) // max(world, 1)
    my_train = rows_sorted[c0:c1]

    vis_train = _encode_visual_subset(my_train, "train")
    vis_val = _encode_visual_subset(val_rows, "val") if rank == 0 else None

    # Pass 2: Lucia 2B -> uncond + sanitized prompts + ALL 3 aligned SceneDocs (quick/medium/deep)
    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, lora_id).merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    if rank == 0:
        enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids_u, am_u = enc_u["input_ids"].to(device), enc_u["attention_mask"].to(device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            hu = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        mu = am_u.bool()
        torch.save({"uncond_emb": (hu * mu.unsqueeze(-1).to(hu.dtype)).cpu(), "uncond_mask": mu.cpu()}, shards_dir / "uncond.pt")

    def _encode_ragged(texts: Sequence[str], batch_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        chunks, offsets, tot = [], [0], 0
        for s0 in range(0, len(texts), batch_size):
            sub = [t if (t and t.strip()) else " " for t in texts[s0 : s0 + batch_size]]
            enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
            am_cpu = am.bool().cpu()
            for bi in range(len(sub)):
                vl = max(1, int(am_cpu[bi].sum().item()))
                chunks.append(h[bi, :vl].contiguous())
                tot += vl
                offsets.append(tot)
        return (
            torch.cat(chunks, dim=0) if chunks else torch.empty((0, 2048), dtype=torch.bfloat16),
            torch.tensor(offsets, dtype=torch.int64),
        )

    def _encode_rendered_scenedocs(
        rendered_and_spans: Sequence[Tuple[str, List[Tuple[Any, int, int]]]],
        batch_size: int = 32,
    ) -> Dict[str, torch.Tensor]:
        rendered = [x[0] for x in rendered_and_spans]
        span_lists = [x[1] for x in rendered_and_spans]
        se_l, sr_l, sf_l, sp_l, offsets, tot = [], [], [], [], [0], 0
        for s0 in range(0, len(rendered), batch_size):
            s1 = min(len(rendered), s0 + batch_size)
            enc = tok(
                rendered[s0:s1], padding=True, truncation=True, max_length=MAX_DOC_TOKENS,
                return_offsets_mapping=True, return_tensors="pt",
            )
            offs_b = enc.pop("offset_mapping")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
            am_c = am.bool().cpu()
            for bi in range(s1 - s0):
                gi = s0 + bi
                offs = offs_b[bi].tolist()
                vl = int(am_c[bi].sum().item())
                for sec, sc0, sc1 in span_lists[gi]:
                    if sec.provenance == "unknown":
                        continue
                    tidx = [ti for ti in range(vl) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > sc0) and (offs[ti][0] < sc1)]
                    if not tidx:
                        continue
                    sp_h = h[bi, tidx]
                    se_l.append((0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16))
                    sr_l.append(int(sec.role_id))
                    sf_l.append(int(sec.facet_id))
                    sp_l.append(int(sec.provenance_id))
                    tot += 1
                offsets.append(tot)
        return {
            "sec_embs": torch.stack(se_l, dim=0) if se_l else torch.empty((0, 2048), dtype=torch.bfloat16),
            "sec_roles": torch.tensor(sr_l, dtype=torch.uint8),
            "sec_facets": torch.tensor(sf_l, dtype=torch.uint8),
            "sec_provs": torch.tensor(sp_l, dtype=torch.uint8),
            "sec_offsets": torch.tensor(offsets, dtype=torch.int64),
        }

    def _parse_and_render(doc_texts: Sequence[str], depth_tag: str) -> List[Tuple[str, List[Tuple[Any, int, int]]]]:
        out_r = []
        for rd in doc_texts:
            if rd and rd.strip():
                doc = parse_lucia_document(rd, depth=depth_tag)
                rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
                out_r.append((rtxt if rtxt.strip() else "see: scene", spans[:MAX_SCENE_SECTIONS]))
            else:
                out_r.append(("see: scene", []))
        return out_r

    # Encode rank's training shard across all 3 aligned SceneDocs
    tr_texts = [it["prompt"] if it["prompt"].strip() else it["caption"] for it in my_train]
    tr_nat_c, tr_nat_off = _encode_ragged(tr_texts)
    tr_q = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_quick"] for it in my_train], "simple"))
    tr_m = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_medium"] for it in my_train], "medium"))
    tr_d = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_deep"] for it in my_train], "deep"))

    torch.save({
        **vis_train,
        "nat_cond": tr_nat_c,
        "nat_offsets": tr_nat_off,
        "weights_v2": torch.tensor([float(it["sample_weight_v2"]) for it in my_train], dtype=torch.float32),
        "wf_qmd": torch.tensor([[bool(it["wf_quick"]), bool(it["wf_medium"]), bool(it["wf_deep"])] for it in my_train], dtype=torch.bool),
        "sec_quick": tr_q,
        "sec_medium": tr_m,
        "sec_deep": tr_d,
    }, shards_dir / f"part_r{rank}.pt")

    # Rank 0 encodes full holdout val_cache.pt including counterfactuals `deep_trunc` & `deep_no_optics`!
    if rank == 0:
        assert vis_val is not None
        val_texts = [it["prompt"] if it["prompt"].strip() else it["caption"] for it in val_rows]
        val_nat_c, val_nat_off = _encode_ragged(val_texts)
        val_q = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_quick"] for it in val_rows], "simple"))
        val_m = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_medium"] for it in val_rows], "medium"))
        val_d = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_deep"] for it in val_rows], "deep"))
        val_d_trunc = _encode_rendered_scenedocs([
            render_scenedoc_truncated_to_quick_budget(it["scenedoc_deep"], it["scenedoc_quick"])
            for it in val_rows
        ])
        val_d_no_opt = _encode_rendered_scenedocs([
            render_scenedoc_without_optics(it["scenedoc_deep"])
            for it in val_rows
        ])
        torch.save({
            **vis_val,
            "sample_ids": [it["sample_id"] for it in val_rows],
            "repo_ids": [it["repo_id"] for it in val_rows],
            "split_names": [it["split_name"] for it in val_rows],
            "existing_depths": [it["existing_depth"] for it in val_rows],
            "prompts": val_texts,
            "scenedocs_quick": [it["scenedoc_quick"] for it in val_rows],
            "scenedocs_medium": [it["scenedoc_medium"] for it in val_rows],
            "scenedocs_deep": [it["scenedoc_deep"] for it in val_rows],
            "nat_cond": val_nat_c,
            "nat_offsets": val_nat_off,
            "sec_quick": val_q,
            "sec_medium": val_m,
            "sec_deep": val_d,
            "sec_deep_trunc": val_d_trunc,
            "sec_deep_no_optics": val_d_no_opt,
        }, shards_dir / "val_cache.pt")

    del lm, bm, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        (shards_dir / "cache_provenance.json").write_text(json.dumps(sel_meta, indent=2), encoding="utf-8")
        (shards_dir / "READY").write_text(json.dumps({"provenance_sha256": prov_digest, "wall_sec": round(time.monotonic() - t0, 1)}), encoding="utf-8")
        print(f"[CRUCIBLE-CACHE DONE in {time.monotonic()-t0:.1f}s] train={len(train_rows):,} val={len(val_rows):,} prov={prov_digest[:16]}", flush=True)
    if dist.is_initialized():
        dist.barrier()
    return shards_dir, shards_dir / "val_cache.pt", mean_32, std_32, sel_meta


# --------------------------------------------------------------------------- Multi-Depth Zero-Copy Store

class TripleDepthCrucibleStore:
    """Zero-copy image-first weighted multi-depth store (`uncond / text_only / scene_only / dual` x `q/m/d`)."""

    def __init__(self, shards_dir: Path, *, mix: ThreeLevelModalityMix = ThreeLevelModalityMix()) -> None:
        mix.validate()
        self.mix = mix
        u = torch.load(shards_dir / "uncond.pt", map_location="cpu", weights_only=True)
        self.uncond_emb: torch.Tensor = u["uncond_emb"]
        self.uncond_mask: torch.Tensor = u["uncond_mask"]
        self.shards = [
            torch.load(p, map_location="cpu", mmap=True, weights_only=True)
            for p in sorted(shards_dir.glob("part_r*.pt"))
        ]
        self.index: List[Tuple[int, int]] = []
        weights: List[float] = []
        for si, sh in enumerate(self.shards):
            w_sh = sh["weights_v2"].float().tolist()
            for li in range(int(sh["latents"].shape[0])):
                self.index.append((si, li))
                weights.append(max(1e-6, float(w_sh[li])))
        # Precompute CDF for O(log N) image-first weighted draws
        w_arr = np.asarray(weights, dtype=np.float64)
        self.cdf = np.cumsum(w_arr) / float(w_arr.sum())

    def _draw_image_index(self, rng: random.Random) -> Tuple[int, int]:
        u = rng.random()
        pos = int(np.searchsorted(self.cdf, u, side="right"))
        pos = min(pos, len(self.index) - 1)
        return self.index[pos]

    @staticmethod
    def _slice_scene(sh: Mapping[str, Any], depth_key: str, li: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sd = sh[f"sec_{depth_key}"]
        s0, s1 = int(sd["sec_offsets"][li].item()), int(sd["sec_offsets"][li + 1].item())
        return sd["sec_embs"][s0:s1], sd["sec_roles"][s0:s1], sd["sec_facets"][s0:s1], sd["sec_provs"][s0:s1]

    def sample_batch(
        self,
        batch_size: int,
        rng: random.Random,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        # 1. Image-first sampling (each image sampled ONCE using sample_weight_v2)
        chosen = [self._draw_image_index(rng) for _ in range(batch_size)]
        lats = torch.stack([self.shards[si]["latents"][li] for si, li in chosen], dim=0).float()
        u_l0 = torch.stack([self.shards[si]["u_l0"][li] for si, li in chosen], dim=0).float()
        u_l2 = torch.stack([self.shards[si]["u_l2"][li] for si, li in chosen], dim=0).float()
        cm_l2 = torch.stack([self.shards[si]["cm_l2"][li] for si, li in chosen], dim=0).long()

        u_len = max(1, int(self.uncond_mask[0].sum().item()))
        u_vec = self.uncond_emb[0, :u_len]

        c_rows: List[torch.Tensor] = []
        s_rows: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        levels = torch.zeros((batch_size,), dtype=torch.long)
        facet_only = torch.zeros((batch_size,), dtype=torch.bool)
        u_in = torch.zeros_like(u_l0)
        loose = torch.ones((batch_size,), dtype=torch.float32)
        active = torch.zeros((batch_size,), dtype=torch.float32)

        for bi, (si, li) in enumerate(chosen):
            sh = self.shards[si]
            wf = sh["wf_qmd"][li].tolist()
            plan = sample_modality_and_depth(rng, self.mix, available_depths=(bool(wf[0]), bool(wf[1]), bool(wf[2])))

            if plan.use_text:
                a0, a1 = int(sh["nat_offsets"][li].item()), int(sh["nat_offsets"][li + 1].item())
                c_rows.append(sh["nat_cond"][a0:a1])
            else:
                c_rows.append(u_vec)

            if plan.use_scene and plan.depth_name in ("quick", "medium", "deep"):
                sr = self._slice_scene(sh, plan.depth_name, li)
                if int(sr[0].shape[0]) > 0:
                    s_rows.append(sr)
                    levels[bi] = int(plan.reasoning_level)
                    facet_only[bi] = bool(plan.facet_only)
                else:
                    s_rows.append(None)
                    levels[bi] = 0
            else:
                s_rows.append(None)
                levels[bi] = 0

            # 3D curriculum (identical to base training: full_uncond forces 3D=off; others 40% blind / 60% active)
            if plan.use_3d:
                r3 = rng.random()
                if r3 >= 0.40:
                    active[bi] = 1.0
                    if r3 < 0.70:
                        u_in[bi].copy_(u_l2[bi])
                        loose[bi] = rng.uniform(0.65, 0.92)
                    elif r3 < 0.90:
                        u_in[bi].copy_(0.5 * u_l0[bi] + 0.5 * u_l2[bi])
                        loose[bi] = rng.uniform(0.32, 0.58)
                    else:
                        u_in[bi].copy_(u_l0[bi])
                        loose[bi] = rng.uniform(0.0, 0.14)

        cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        max_l = max(1, max(int(cr.shape[0]) for cr in c_rows))
        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((batch_size, pad_l, 2048), dtype=cond_dt)
        cmask = torch.zeros((batch_size, pad_l), dtype=torch.bool)
        for bi, cr in enumerate(c_rows):
            L_i = min(pad_l, int(cr.shape[0]))
            if L_i > 0:
                cond[bi, :L_i].copy_(cr[:L_i].to(dtype=cond_dt))
                cmask[bi, :L_i] = True

        max_s = max(1, max((int(sr[0].shape[0]) if sr is not None else 0) for sr in s_rows))
        pad_s = min(MAX_SCENE_SECTIONS, max_s)
        sec_embs = torch.zeros((batch_size, pad_s, 2048), dtype=cond_dt)
        sec_roles = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_facets = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_provs = torch.full((batch_size, pad_s), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        sec_valid = torch.zeros((batch_size, pad_s), dtype=torch.bool)
        for bi, sr in enumerate(s_rows):
            if sr is None:
                continue
            S_i = min(pad_s, int(sr[0].shape[0]))
            if S_i > 0:
                sec_embs[bi, :S_i].copy_(sr[0][:S_i].to(dtype=cond_dt))
                sec_roles[bi, :S_i].copy_(sr[1][:S_i].long())
                sec_facets[bi, :S_i].copy_(sr[2][:S_i].long())
                sec_provs[bi, :S_i].copy_(sr[3][:S_i].long())
                sec_valid[bi, :S_i] = True

        return {
            "x0": lats.to(device, non_blocking=True),
            "u_gt": u_l0.to(device, non_blocking=True),
            "u_in": u_in.to(device, non_blocking=True),
            "cm_l2": cm_l2.to(device, non_blocking=True),
            "loose": loose.to(device, non_blocking=True),
            "active": active.to(device, non_blocking=True),
            "cond": cond.to(device, non_blocking=True),
            "cmask": cmask.to(device, non_blocking=True),
            "sec_embs": sec_embs.to(device, non_blocking=True),
            "sec_roles": sec_roles.to(device, non_blocking=True),
            "sec_facets": sec_facets.to(device, non_blocking=True),
            "sec_provs": sec_provs.to(device, non_blocking=True),
            "sec_valid": sec_valid.to(device, non_blocking=True),
            "facet_only": facet_only.to(device, non_blocking=True),
            "reasoning_level": levels.to(device, non_blocking=True),
        }


# --------------------------------------------------------------------------- Revision-Pinned Local Init Staging

def _sha256_file_local(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_pinned_init_checkpoint(
    init_ckpt: str,
    cache_dir: Path,
    *,
    resolution: int,
    hf_token: str = "",
    rank: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    """Stage ONE revision-pinned local immutable init checkpoint shared by init_baseline, Arm R0, and Arm R1.

    If `init_ckpt` is a `repo_id::subpath` Hub reference, resolves the exact Hub commit SHA once on rank 0,
    downloads pinned to `revision=commit_sha`, copies atomically into `cache_dir`, and writes a `.provenance.json`
    sidecar recording Hub repo, commit SHA, filename, and local file SHA-256.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    prov_path = cache_dir / f"pinned_init_{int(resolution)}px.provenance.json"
    local_target = cache_dir / f"pinned_init_{int(resolution)}px.safetensors"

    if rank == 0:
        if "::" not in str(init_ckpt):
            src_p = Path(str(init_ckpt))
            if not src_p.is_file():
                raise FileNotFoundError(f"Local init checkpoint does not exist: {src_p}")
            file_sha = _sha256_file_local(src_p)
            prov = {
                "source": str(init_ckpt),
                "source_type": "local_file",
                "repo_id": None,
                "subpath": None,
                "hf_commit_sha": None,
                "local_path": str(src_p.resolve()),
                "file_sha256": file_sha,
                "staged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
        else:
            from huggingface_hub import HfApi, hf_hub_download

            repo_id, subpath = str(init_ckpt).split("::", 1)
            api = HfApi(token=hf_token or None)
            info = api.model_info(repo_id)
            commit_sha = str(getattr(info, "sha", "") or "")
            if not commit_sha:
                raise RuntimeError(f"Could not resolve Hub commit SHA for init repo {repo_id}")

            reused = False
            if local_target.is_file() and prov_path.is_file():
                try:
                    prev = json.loads(prov_path.read_text(encoding="utf-8"))
                    if (
                        prev.get("source") == str(init_ckpt)
                        and prev.get("hf_commit_sha") == commit_sha
                        and _sha256_file_local(local_target) == prev.get("file_sha256")
                    ):
                        reused = True
                except Exception:
                    reused = False

            if not reused:
                dl_p = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=subpath,
                        revision=commit_sha,
                        token=hf_token or None,
                    )
                )
                tmp_p = local_target.with_suffix(".safetensors.tmp")
                shutil.copyfile(dl_p, tmp_p)
                os.replace(tmp_p, local_target)
                file_sha = _sha256_file_local(local_target)
                prov = {
                    "source": str(init_ckpt),
                    "source_type": "huggingface_hub_pinned",
                    "repo_id": repo_id,
                    "subpath": subpath,
                    "hf_commit_sha": commit_sha,
                    "local_path": str(local_target.resolve()),
                    "file_sha256": file_sha,
                    "staged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
            else:
                prov = json.loads(prov_path.read_text(encoding="utf-8"))
            print(
                f"[INIT-PIN] Staged immutable init {prov['local_path']} | "
                f"repo={repo_id}@{commit_sha[:12]} | sha256={prov['file_sha256'][:16]}... | reused={reused}",
                flush=True,
            )

    if dist.is_initialized():
        dist.barrier()

    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    pinned_path = str(prov["local_path"])
    if not Path(pinned_path).is_file():
        raise FileNotFoundError(f"Pinned init checkpoint missing after staging: {pinned_path}")
    return pinned_path, prov


# --------------------------------------------------------------------------- Matched-Seed Arm Trainer (Arm R0 vs R1)

def train_3level_arm_ddp(
    *,
    arm_name: str,
    use_reasoning_toggle: bool,
    warmup_freeze_steps: int,
    init_ckpt: str,
    hf_token: str,
    store: TripleDepthCrucibleStore,
    out_dir: Path,
    resolution: int,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    lr: float,
    use_compile: bool,
    rank: int,
    world: int,
    device: torch.device,
    seed: int,
    arch: str = "706m",
    toggle_lr_mult: float = 1.0,
) -> Tuple[Path, Dict[str, Any]]:
    """Train one matched-seed 3-level reasoning arm (`Arm R0` content-only vs `Arm R1` zero-born toggle)."""
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if dist.is_initialized():
        dist.barrier()

    dit = td.build_chicken_run_dit(arch, flow_shift=1.5, fast_sdpa=True, device=device)
    if init_ckpt:
        td.load_resume_weights(dit, init_ckpt, hf_token=hf_token or None)

    # Common parameter fingerprint BEFORE any optional toggle attachment (proves R0 & R1 start from identical weights!)
    common_init_fp = compute_param_fingerprint(dit.parameters()) if rank == 0 else ""

    zero_birth_max_diff: Optional[float] = None
    warmup_freeze_verified: Optional[bool] = None
    toggle_moved_after_warmup: Optional[bool] = None
    warmup_trainable_params: List[nn.Parameter] = []
    frozen_trunk_params: List[nn.Parameter] = []

    if use_reasoning_toggle:
        # Verify bit-exact 0.0 birth delta BEFORE attaching zero-born toggle parameters!
        dit.eval()
        with torch.no_grad():
            g_z = torch.Generator(device=device).manual_seed(777)
            e_z = torch.randn((2, 4, 2048), generator=g_z, device=device, dtype=torch.float32)
            r_z = torch.zeros((2, 4), device=device, dtype=torch.long)
            f_z = torch.arange(4, device=device).unsqueeze(0).expand(2, -1)
            p_z = torch.zeros((2, 4), device=device, dtype=torch.long)
            v_z = torch.ones((2, 4), device=device, dtype=torch.bool)
            base_z = dit.scene_encoder(e_z, r_z, f_z, p_z, v_z)
            dit.scene_encoder.enable_reasoning_strength()
            dit.scene_encoder.to(device)
            after_z = dit.scene_encoder(e_z, r_z, f_z, p_z, v_z, reasoning_level=3)
            zero_birth_max_diff = float(
                max(
                    (after_z.scene_tokens - base_z.scene_tokens).abs().max().item(),
                    (after_z.scene_global - base_z.scene_global).abs().max().item(),
                )
            )
            if zero_birth_max_diff != 0.0:
                raise RuntimeError(f"Zero-birth invariant FAILED: max_abs_diff={zero_birth_max_diff}")

        # Warmup-trainable set: strictly the zero-born level toggle params (keeps trunk bit-exact!)
        warmup_ids = {
            id(dit.scene_encoder.level_emb.weight),
            id(dit.scene_encoder.level_facet_gate),
        }
        for p in dit.parameters():
            if id(p) in warmup_ids:
                warmup_trainable_params.append(p)
            else:
                frozen_trunk_params.append(p)
    else:
        frozen_trunk_params = list(dit.parameters())

    for p in dit.parameters():
        p.requires_grad_(True)
    if dist.is_initialized():
        for p in dit.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    groups, grp_info = build_core_imprint3d_param_groups(
        dit, trunk_lr=lr, imprint3d_lr=lr, scene_lr=lr, coop_lr=lr,
        train_find_gain=True, muon_lr_ratio=3.0, weight_decay=0.01,
    )
    for g in groups:
        if not (g.get("muon", False) and str(g.get("name", "")).startswith("trunk")):
            g["weight_decay"] = 0.0
    if use_reasoning_toggle:
        assert "scene_encoder.level_emb.weight" in grp_info["manifest"]["scene_adam"], "level_emb MUST be in scene_adam!"
        assert "scene_encoder.level_facet_gate" in grp_info["manifest"]["scene_adam"], "level_facet_gate MUST be in scene_adam!"
        if float(toggle_lr_mult) != 1.0:
            t_ids = {id(dit.scene_encoder.level_emb.weight), id(dit.scene_encoder.level_facet_gate)}
            t_params = []
            for g in groups:
                kept = []
                for p in g["params"]:
                    if id(p) in t_ids:
                        t_params.append(p)
                    else:
                        kept.append(p)
                g["params"] = kept
            groups = [g for g in groups if g["params"]]
            groups.append({
                "name": "scene_toggle_adam",
                "params": t_params,
                "lr": float(lr) * float(toggle_lr_mult),
                "weight_decay": 0.0,
                "muon": False,
            })

    all_params = list(dit.parameters())
    syncer = td.AsyncBucketedGradSync(all_params, dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
    opt = ab.DifferentialMuonAdamOptimizer(groups)
    phema = PostHocEMA(dit, gammas=(8.0, 16.0)) if rank == 0 else None

    dit.train()
    dit.set_gradient_checkpointing(resolution >= 512, every=2)
    if use_compile:
        td.compile_dit_modules(dit, dynamic=True, mode="default")

    # Equal trunk-exposure protocol (bmo gate): BOTH R0 and R1 hold trunk frozen for the exact same
    # `eff_warmup_freeze` initial steps (consuming identical RNG draws!). R1 updates ONLY the zero-born
    # toggle params during warmup; R0 makes zero parameter updates during warmup; then BOTH arms execute
    # the EXACT SAME `trunk_update_steps = steps - eff_warmup_freeze` trunk updates on identical batches,
    # timesteps, noise, and trunk cosine LR schedule!
    eff_warmup_freeze = int(warmup_freeze_steps) if (bool(init_ckpt) and warmup_freeze_steps > 0) else 0
    trunk_update_steps = max(1, int(steps) - eff_warmup_freeze)
    fp_trunk_start = compute_param_fingerprint(frozen_trunk_params) if (eff_warmup_freeze > 0 and rank == 0) else ""
    fp_toggle_start = compute_param_fingerprint(warmup_trainable_params) if (eff_warmup_freeze > 0 and use_reasoning_toggle and rank == 0) else ""

    rng_local = random.Random(seed + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(seed + rank * 31337 + 19)
    hist_vel, hist_l3d = [], []
    t0 = time.monotonic()
    eff_b = micro_batch * grad_accum * world
    if rank == 0:
        print(
            f"\n=== [3LEVEL {arm_name}] res={resolution} steps={steps} (warmup_freeze={eff_warmup_freeze}, "
            f"trunk_updates={trunk_update_steps}) B_eff={eff_b} lr={lr:.1e} toggle={use_reasoning_toggle} "
            f"common_init_fp={common_init_fp[:12]} zero_birth={zero_birth_max_diff} ===",
            flush=True,
        )

    for step in range(steps):
        if step < eff_warmup_freeze:
            # Warmup phase: linear ramp on toggle params (R1); R0 consumes exact same RNG draws with 0 updates
            lr_mult = float(step + 1) / float(max(1, eff_warmup_freeze))
        else:
            # Identical trunk cosine schedule for BOTH R0 and R1 across steps [eff_warmup_freeze, steps)!
            t_step = step - eff_warmup_freeze
            lr_mult = ab._cosine_lr_scale(
                t_step, trunk_update_steps, warmup_steps=min(100, max(1, trunk_update_steps // 10)), min_ratio=0.10
            )
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)
        acc_vel = torch.zeros((), device=device, dtype=torch.float32)
        acc_l3d = torch.zeros((), device=device, dtype=torch.float32)
        step_fin = torch.ones((), device=device, dtype=torch.float32)

        # Arm R0 during shared warmup window: advance IDENTICAL RNG draws with zero weight/optimizer updates!
        if step < eff_warmup_freeze and not use_reasoning_toggle:
            for _ga in range(grad_accum):
                batch = store.sample_batch(micro_batch, rng_local, device)
                _u_t = torch.sigmoid(torch.randn((micro_batch,), generator=g_t, device=device, dtype=torch.float32)).clamp(0.015, 0.985)
                _eps = torch.randn(batch["x0"].shape, generator=g_t, device=device, dtype=torch.float32)
            if (step + 1) == eff_warmup_freeze and rank == 0:
                warmup_freeze_verified = (compute_param_fingerprint(frozen_trunk_params) == fp_trunk_start)
                if not warmup_freeze_verified:
                    raise RuntimeError("R0 warmup RNG-alignment phase unexpectedly mutated parameters!")
                print(f"  [{arm_name}] Shared warmup RNG alignment done at step {step+1}: trunk_bit_exact=True", flush=True)
            continue

        for ga in range(grad_accum):
            batch = store.sample_batch(micro_batch, rng_local, device)
            x0 = batch["x0"]
            u_t = torch.sigmoid(torch.randn((micro_batch,), generator=g_t, device=device, dtype=torch.float32)).clamp(0.015, 0.985)
            t = (1.5 * u_t) / (1.0 + 0.5 * u_t)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, gh, gw = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc_kwargs: Dict[str, Any] = {"facet_only_mask": batch["facet_only"]}
                if use_reasoning_toggle:
                    sc_kwargs["reasoning_level"] = batch["reasoning_level"]
                sc_enc = dit.scene_encoder(
                    batch["sec_embs"], batch["sec_roles"], batch["sec_facets"],
                    batch["sec_provs"], batch["sec_valid"], **sc_kwargs,
                )
                v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                    x_tok, t, gh, gw,
                    cond=batch["cond"], cond_valid_mask=batch["cmask"],
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=1.0,
                    imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                    imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_l2"],
                    scene_blob_coop_scale=1.0, return_imprint3d_pred=True, return_imprint3d_writes=False,
                )
            l_flow, l_vel, _ = td.compute_weighted_highres_flow_loss(
                v_pred_tok, v_tgt_tok, t, gh, gw, x0_weight=0.15, grad_weight=0.05
            )
            l3_val = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
            loss_micro = (l_flow + 0.08 * l3_val) / float(grad_accum)
            step_fin = step_fin * torch.isfinite(loss_micro).float()
            if ga == grad_accum - 1:
                syncer.prepare_final_backward()
            loss_micro.backward()
            acc_vel = acc_vel + l_vel.detach() / float(grad_accum)
            acc_l3d = acc_l3d + l3_val.detach() / float(grad_accum)

        syncer.sync()
        if step < eff_warmup_freeze:
            # Strict bmo warmup-freeze invariant: clear frozen trunk grads to None BEFORE opt.step()!
            clear_frozen_grads_to_none(frozen_trunk_params)
        gn_t = torch.nn.utils.clip_grad_norm_(
            (warmup_trainable_params if step < eff_warmup_freeze else all_params), max_norm=1.0
        )
        sv, sl3, gn, fin_v = torch.stack([acc_vel, acc_l3d, gn_t.detach().float(), step_fin]).tolist()
        if fin_v < 0.5:
            raise RuntimeError(f"Non-finite loss in {arm_name} step={step}")
        opt.step()
        if phema is not None and step >= eff_warmup_freeze:
            phema.update(dit)
        hist_vel.append(float(sv))
        hist_l3d.append(float(sl3))

        # Verify bit-exact trunk freeze right at the end of warmup!
        if eff_warmup_freeze > 0 and (step + 1) == eff_warmup_freeze and rank == 0:
            fp_trunk_end = compute_param_fingerprint(frozen_trunk_params)
            fp_toggle_end = compute_param_fingerprint(warmup_trainable_params)
            warmup_freeze_verified = (fp_trunk_end == fp_trunk_start)
            toggle_moved_after_warmup = (fp_toggle_end != fp_toggle_start)
            print(
                f"  [{arm_name}] Warmup-freeze gate at step {step+1}: trunk_bit_exact={warmup_freeze_verified} "
                f"| toggle_updated={toggle_moved_after_warmup}",
                flush=True,
            )
            if not warmup_freeze_verified:
                raise RuntimeError("Warmup freeze violated: frozen trunk parameters changed during warmup!")

        if rank == 0 and ((step + 1) % 250 == 0 or step == eff_warmup_freeze or (step + 1) == steps):
            el = time.monotonic() - t0
            print(
                f"  [{arm_name:18s} step {step+1:4d}/{steps}] vel={np.mean(hist_vel[-40:]):.4f} "
                f"l3d={np.mean(hist_l3d[-40:]):.4f} gn={gn:.2f} | {el/max(1, len(hist_vel)):.3f}s/st",
                flush=True,
            )

    wall_s = time.monotonic() - t0
    ckpt_p = out_dir / f"crucible_3level_{resolution}px_{arm_name}_phema_g8.safetensors"
    if rank == 0:
        sd_save: Dict[str, torch.Tensor] = {}
        for raw_k, v in dit.state_dict().items():
            ck = raw_k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
            src_t = phema.shadows[8.0][ck] if (phema is not None and ck in phema.shadows[8.0]) else v
            sd_save["model." + ck] = src_t.detach().cpu().contiguous()
        st.save_file(
            sd_save, str(ckpt_p),
            metadata={"format": "pt", "arm": arm_name, "use_reasoning_toggle": str(use_reasoning_toggle), "steps": str(steps)},
        )
        print(f"  [SAVED] {ckpt_p.name} in {wall_s:.1f}s ({wall_s/max(1, len(hist_vel)):.3f}s/st)", flush=True)

    rec = {
        "arm": arm_name,
        "resolution": int(resolution),
        "common_init_param_fingerprint": common_init_fp,
        "use_reasoning_toggle": bool(use_reasoning_toggle),
        "toggle_lr_mult": float(toggle_lr_mult),
        "warmup_freeze_steps": eff_warmup_freeze,
        "trunk_update_steps": trunk_update_steps,
        "zero_birth_max_abs_diff": zero_birth_max_diff,
        "warmup_freeze_bit_exact": warmup_freeze_verified,
        "toggle_moved_after_warmup": toggle_moved_after_warmup,
        "steps": int(steps),
        "B_eff": int(eff_b),
        "wall_sec": round(wall_s, 1),
        "sec_per_step": round(wall_s / max(1, len(hist_vel)), 4),
        "vel_start": round(float(np.mean(hist_vel[:16])), 5) if hist_vel else None,
        "vel_end": round(float(np.mean(hist_vel[-40:])), 5) if hist_vel else None,
        "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
    }
    syncer.close()
    del dit, opt, syncer, phema
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    return ckpt_p, rec


# --------------------------------------------------------------------------- 4-Corner / 3-Level DPM-Solver++ 2M Sampler

@torch.no_grad()
def sample_reasoning_ode(
    dit: UnifiedFlowDiT,
    *,
    lat_h: int,
    lat_w: int,
    cond: torch.Tensor,
    cmask: torch.Tensor,
    uncond: torch.Tensor,
    umask: torch.Tensor,
    scene_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    low_scene_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    neg_cond: Optional[torch.Tensor] = None,
    neg_mask: Optional[torch.Tensor] = None,
    scene_scale: float = 1.0,
    text_scale: float = 4.5,
    reason_scale: float = 1.0,
    neg_scale: float = 0.0,
    depth_contrast_scale: float = 0.0,
    decomposition: str = "unified",   # "unified" | "3branch" | "4corner"
    guidance_mode: str = "apg",
    apg_eta: float = 0.35,
    apg_norm_cap: float = 2.5,
    cfg_zero_star: bool = False,
    cfg_interval: Optional[Tuple[float, float]] = None,
    steps: int = 20,
    shift: float = 1.5,
    seed: int = 1000,
    device: torch.device = torch.device("cuda"),
    patch_size: Optional[int] = None,
    p1_switch_t: Optional[float] = None,
) -> torch.Tensor:
    """Self-contained 20-step DPM-Solver++ 2M sampler wiring `apply_reasoning_strength_guidance` cleanly.

    Supports Dual-Patch `p=2` / Hybrid `p=2 -> p=1` (`p1_switch_t=0.35`) / Pure `p=1` (`patch_size=1` or
    `p1_switch_t=1.01`) from identical latent noise seeds with lossless 4D latent continuity across the switch.
    """
    B = int(cond.shape[0])
    uses_p1 = (p1_switch_t is not None) or (patch_size is not None and int(patch_size) == 1)
    if uses_p1 and not getattr(dit, "has_dual_patch_p1", False):
        raise ValueError("patch_size=1 or p1_switch_t requested on a UnifiedFlowDiT without Dual-Patch p=1 attached.")
    gh2, gw2 = lat_h // 2, lat_w // 2
    g = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn((B, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)

    # Shifted cosine-linear time grid t: 1.0 -> 0.0
    u_grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    t_grid = (shift * u_grid) / (1.0 + (shift - 1.0) * u_grid)

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    uc = uncond.expand(B, -1, -1).to(device=device, dtype=cond_dt)
    um = umask.expand(B, -1).to(device=device)
    pc = cond.to(device=device, dtype=cond_dt)
    pm = cmask.to(device=device)

    u_zero = torch.zeros((B, UNDERTONE_CHANNELS, lat_h, lat_w), device=device, dtype=torch.float32)
    cm_zero_p2 = torch.zeros((B, gh2, gw2), device=device, dtype=torch.long)
    cm_zero_p1 = torch.zeros((B, lat_h, lat_w), device=device, dtype=torch.long) if uses_p1 else None
    loose_zero = torch.zeros((B,), device=device, dtype=torch.float32)
    act_zero = torch.zeros((B,), device=device, dtype=torch.float32)

    def _v_eval(
        x_tok: torch.Tensor,
        t_vec: torch.Tensor,
        c_in: torch.Tensor,
        m_in: torch.Tensor,
        sc_t: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        sc_s: float,
        cur_p: int,
        gh_c: int,
        gw_c: int,
    ) -> torch.Tensor:
        cm_z = cm_zero_p1 if (cur_p == 1 and cm_zero_p1 is not None) else cm_zero_p2
        fwd_kw: Dict[str, Any] = {}
        if cur_p == 1 or patch_size is not None or p1_switch_t is not None:
            fwd_kw["patch_size"] = cur_p
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            vp, _, _ = dit.forward_with_imprint3d(
                x_tok, t_vec, gh_c, gw_c,
                cond=c_in, cond_valid_mask=m_in,
                scene_cond=(sc_t[0] if sc_t is not None else None),
                scene_valid_mask=(sc_t[1] if sc_t is not None else None),
                scene_global=(sc_t[2] if sc_t is not None else None),
                scene_scale=(float(sc_s) if sc_t is not None else 0.0),
                imprint3d_undertone=u_zero, imprint3d_looseness=loose_zero,
                imprint3d_active_mask=act_zero, imprint3d_token_cluster_map=cm_z,
                scene_blob_coop_scale=0.0, return_imprint3d_pred=False, return_imprint3d_writes=False,
                **fwd_kw,
            )
        return vp.float()

    prev_x0: Optional[torch.Tensor] = None
    prev_h: Optional[float] = None

    for i in range(steps):
        t_cur = float(t_grid[i].item())
        t_nxt = float(t_grid[i + 1].item())
        dt_step = t_cur - t_nxt
        t_vec = torch.full((B,), t_cur, device=device, dtype=torch.float32)
        if p1_switch_t is not None:
            cur_p = 1 if (t_cur <= float(p1_switch_t)) else 2
        else:
            cur_p = 1 if (patch_size is not None and int(patch_size) == 1) else 2
        gh_c, gw_c = lat_h // cur_p, lat_w // cur_p
        x_tok, _, _ = _patchify_4d(x, cur_p)

        in_cfg = True if cfg_interval is None else (cfg_interval[0] <= t_cur <= cfg_interval[1])
        v_pos = _v_eval(x_tok, t_vec, pc, pm, scene_tuple, scene_scale, cur_p, gh_c, gw_c)

        if not in_cfg:
            v_comb = v_pos
        else:
            v_u = _v_eval(x_tok, t_vec, uc, um, None, 0.0, cur_p, gh_c, gw_c)
            v_t = None
            v_d = None
            v_neg = None
            v_low = None
            if decomposition in ("3branch", "4corner") and scene_tuple is not None:
                v_t = _v_eval(x_tok, t_vec, pc, pm, None, 0.0, cur_p, gh_c, gw_c)
            if decomposition == "4corner" and scene_tuple is not None:
                v_d = _v_eval(x_tok, t_vec, uc, um, scene_tuple, scene_scale, cur_p, gh_c, gw_c)
            if neg_cond is not None and neg_mask is not None and float(neg_scale) != 0.0:
                v_neg = _v_eval(x_tok, t_vec, neg_cond.to(device=device, dtype=cond_dt), neg_mask.to(device=device), None, 0.0, cur_p, gh_c, gw_c)
            if low_scene_tuple is not None and float(depth_contrast_scale) != 0.0:
                v_low = _v_eval(x_tok, t_vec, pc, pm, low_scene_tuple, scene_scale, cur_p, gh_c, gw_c)

            v_comb = apply_reasoning_strength_guidance(
                v_pos,
                v_uncond=v_u,
                v_text_only=v_t,
                v_scene_only=v_d,
                v_neg=v_neg,
                v_low_depth=v_low,
                x_t=x_tok,
                t=t_cur,
                text_scale=text_scale,
                reason_scale=reason_scale,
                neg_scale=neg_scale,
                depth_contrast_scale=depth_contrast_scale,
                guidance_mode=guidance_mode,
                apg_eta=apg_eta,
                apg_norm_cap=apg_norm_cap,
                cfg_zero_star=cfg_zero_star,
            )

        v_4d = _unpatchify_4d(v_comb, gh_c, gw_c, 32, cur_p)
        x0_hat = x - t_cur * v_4d
        if prev_x0 is None or i == steps - 1 or prev_h is None or prev_h <= 1e-6:
            x = x - dt_step * v_4d
        else:
            # 2nd-order multistep DPM-Solver++ 2M in flow x0-space
            r = dt_step / prev_h
            d_x0 = x0_hat + (0.5 * r) * (x0_hat - prev_x0)
            v_eff = (x - d_x0) / max(t_cur, 1e-5)
            x = x - dt_step * v_eff
        prev_x0 = x0_hat
        prev_h = dt_step
    return x


# --------------------------------------------------------------------------- Quantitative & Visual Evaluation Battery

def _pack_val_scene(
    val_sd: Mapping[str, torch.Tensor],
    idxs: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(idxs)
    rows = []
    for li in idxs:
        s0, s1 = int(val_sd["sec_offsets"][li].item()), int(val_sd["sec_offsets"][li + 1].item())
        rows.append((val_sd["sec_embs"][s0:s1], val_sd["sec_roles"][s0:s1], val_sd["sec_facets"][s0:s1], val_sd["sec_provs"][s0:s1]))
    pad_s = min(MAX_SCENE_SECTIONS, max(1, max(int(r[0].shape[0]) for r in rows)))
    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    se = torch.zeros((B, pad_s, 2048), dtype=cond_dt, device=device)
    sr = torch.zeros((B, pad_s), dtype=torch.long, device=device)
    sf = torch.zeros((B, pad_s), dtype=torch.long, device=device)
    sp = torch.full((B, pad_s), PROVENANCE_TO_ID["unknown"], dtype=torch.long, device=device)
    sv = torch.zeros((B, pad_s), dtype=torch.bool, device=device)
    for bi, r in enumerate(rows):
        S_i = min(pad_s, int(r[0].shape[0]))
        if S_i > 0:
            se[bi, :S_i].copy_(r[0][:S_i].to(device=device, dtype=cond_dt))
            sr[bi, :S_i].copy_(r[1][:S_i].to(device=device, dtype=torch.long))
            sf[bi, :S_i].copy_(r[2][:S_i].to(device=device, dtype=torch.long))
            sp[bi, :S_i].copy_(r[3][:S_i].to(device=device, dtype=torch.long))
            sv[bi, :S_i] = True
    return se, sr, sf, sp, sv


def _pack_val_text(
    val_data: Mapping[str, Any],
    idxs: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(idxs)
    rows = []
    for li in idxs:
        a0, a1 = int(val_data["nat_offsets"][li].item()), int(val_data["nat_offsets"][li + 1].item())
        rows.append(val_data["nat_cond"][a0:a1])
    pad_l = min(MAX_SEQ_LEN, max(1, ((max(int(r.shape[0]) for r in rows) + 7) // 8) * 8))
    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    c = torch.zeros((B, pad_l, 2048), dtype=cond_dt, device=device)
    m = torch.zeros((B, pad_l), dtype=torch.bool, device=device)
    for bi, r in enumerate(rows):
        L_i = min(pad_l, int(r.shape[0]))
        if L_i > 0:
            c[bi, :L_i].copy_(r[:L_i].to(device=device, dtype=cond_dt))
            m[bi, :L_i] = True
    return c, m


@torch.no_grad()
def evaluate_paired_val_mse_for_model(
    dit: UnifiedFlowDiT,
    val_data: Mapping[str, Any],
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    has_reasoning_toggle: bool,
    device: torch.device,
    batch_size: int = 32,
    seed: int = 9001,
    out_per_image: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run strictly paired matched-noise & matched-geometry validation MSE + counterfactual probes CF1–CF5."""
    dit.eval()
    sample_ids = list(val_data["sample_ids"])
    N = len(sample_ids)
    lats_all = val_data["latents"].float()
    u_l0_all = val_data["u_l0"].float()
    cm_l2_all = val_data["cm_l2"].long()
    _, _, lat_h, lat_w = lats_all.shape
    gh, gw = lat_h // 2, lat_w // 2

    # Deterministic per-sample noise & timesteps shared across EVERY branch & EVERY arm!
    g_ev = torch.Generator(device="cpu").manual_seed(int(seed))
    u_t = torch.linspace(0.10, 0.90, N, dtype=torch.float32)[torch.randperm(N, generator=g_ev)]
    t_all = (1.5 * u_t) / (1.0 + 0.5 * u_t)
    eps_all = torch.randn(lats_all.shape, generator=g_ev, dtype=torch.float32)
    noise_digest = hashlib.sha256(eps_all.contiguous().numpy().tobytes()).hexdigest()

    repo_ids = [str(x) for x in val_data.get("repo_ids", ["unknown_repo"] * N)]
    split_names = [str(x) for x in val_data.get("split_names", ["unknown_split"] * N)]
    existing_depths = [str(x) for x in val_data.get("existing_depths", ["unknown"] * N)]

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    u_len = max(1, int(uncond_mask[0].sum().item()))
    u_tok = uncond_emb[0:1, :u_len].to(device=device, dtype=cond_dt)
    u_msk = uncond_mask[0:1, :u_len].to(device=device)
    optics_fid = FACET_TO_ID["optics"]
    muted_optics_scales = torch.ones((5,), device=device, dtype=torch.float32)
    muted_optics_scales[optics_fid] = 0.0

    def _eval_branch(
        *,
        use_text: bool,
        scene_key: Optional[str],
        use_3d: bool,
        reasoning_level: Optional[int],
        scene_scale: float = 1.0,
        facet_scales: Optional[torch.Tensor] = None,
    ) -> Tuple[List[float], List[str], List[float], str]:
        mses: List[float] = []
        exec_ids: List[str] = []
        exec_ts: List[float] = []
        h_noise_exec = hashlib.sha256()
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            idxs = list(range(s0, s1))
            B = len(idxs)
            x0 = lats_all[s0:s1].to(device)
            eps_cpu = eps_all[s0:s1].contiguous()
            h_noise_exec.update(eps_cpu.numpy().tobytes())
            eps = eps_cpu.to(device)
            t_cpu = t_all[s0:s1]
            t = t_cpu.to(device)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, _, _ = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

            if use_text:
                c, m = _pack_val_text(val_data, idxs, device)
            else:
                c, m = u_tok.expand(B, -1, -1), u_msk.expand(B, -1)

            if scene_key is not None:
                se, sr, sf, sp, sv = _pack_val_scene(val_data[scene_key], idxs, device)
                sc_kw: Dict[str, Any] = {}
                if has_reasoning_toggle and reasoning_level is not None:
                    sc_kw["reasoning_level"] = int(reasoning_level)
                if facet_scales is not None:
                    sc_kw["facet_scales"] = facet_scales
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    sc_enc = dit.scene_encoder(se, sr, sf, sp, sv, **sc_kw)
                sc_tok, sc_msk, sc_glb = sc_enc.scene_tokens, sc_enc.scene_mask, sc_enc.scene_global
            else:
                sc_tok, sc_msk, sc_glb = None, None, None

            u_in = u_l0_all[s0:s1].to(device) if use_3d else torch.zeros_like(u_l0_all[s0:s1], device=device)
            cm_in = cm_l2_all[s0:s1].to(device)
            loose = torch.zeros((B,), device=device, dtype=torch.float32)
            act = torch.full((B,), (1.0 if use_3d else 0.0), device=device, dtype=torch.float32)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                v_pred, _, _ = dit.forward_with_imprint3d(
                    x_tok, t, gh, gw,
                    cond=c, cond_valid_mask=m,
                    scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                    scene_scale=(float(scene_scale) if sc_tok is not None else 0.0),
                    imprint3d_undertone=u_in, imprint3d_looseness=loose,
                    imprint3d_active_mask=act, imprint3d_token_cluster_map=cm_in,
                    scene_blob_coop_scale=(1.0 if (use_3d and sc_tok is not None) else 0.0),
                    return_imprint3d_pred=False, return_imprint3d_writes=False,
                )
            per_sample = (v_pred.float() - v_tgt_tok.float()).pow(2).mean(dim=(1, 2))
            mses.extend(float(v) for v in per_sample.cpu().tolist())
            exec_ids.extend(sample_ids[i] for i in idxs)
            exec_ts.extend(float(v) for v in t_cpu.tolist())
        return mses, exec_ids, exec_ts, h_noise_exec.hexdigest()

    # Protocol A (matched-geometry 3D=OFF) & Protocol B (matched-geometry 3D=ON) — strictly separated!
    proto_results: Dict[str, Any] = {}
    raw_mse_by_proto: Dict[str, Dict[str, List[float]]] = {}
    pairing_digests_by_mode: Dict[str, Dict[str, str]] = {}
    for proto_name, g_on in (("matched_geometry_3d_off", False), ("matched_geometry_3d_on", True)):
        plans = build_matched_geometry_eval_plans(geometry_on=g_on)
        g_tag = "3d_on" if g_on else "3d_off"
        mse_map: Dict[str, List[float]] = {}
        ids_map: Dict[str, List[str]] = {}
        meta_map: Dict[str, Dict[str, Any]] = {}
        for k_name, plan in plans.items():
            s_key = f"sec_{plan.depth_name}" if plan.use_scene else None
            ms, ex_ids, ex_ts, ex_nh = _eval_branch(
                use_text=plan.use_text,
                scene_key=s_key,
                use_3d=plan.use_3d,
                reasoning_level=(plan.reasoning_level if plan.use_scene else None),
            )
            mse_map[k_name] = ms
            ids_map[k_name] = ex_ids
            meta_map[k_name] = build_pairing_metadata(
                sample_ids=ex_ids, timesteps=ex_ts, noise_digest=ex_nh, geometry_mode=g_tag
            )
        raw_mse_by_proto[proto_name] = mse_map
        pairing_digests_by_mode[g_tag] = {
            k: hashlib.sha256(json.dumps(meta_map[k], sort_keys=True).encode("utf-8")).hexdigest()
            for k in meta_map
        }
        proto_results[proto_name] = summarize_monotonic_depth_mse(
            mse_map,
            sample_ids_by_condition=ids_map,
            pairing_metadata_by_condition=meta_map,
            strict=True,
        )

    # Provenance-stratified readout by (repo_id, existing_depth) & split_name (3d_off, zero extra forwards!).
    # Keeps fresh-vs-fresh contrasts strictly separated by extraction history:
    #   - existing_depth == "medium" (v2 splits): quick (fresh) vs deep (fresh) [medium reused]
    #   - existing_depth == "deep" (v1 splits):   quick (fresh) vs medium (fresh) [deep reused]
    g0_raw = raw_mse_by_proto["matched_geometry_3d_off"]
    def _summarize_stratum(idxs: Sequence[int], *, fresh_pair: Optional[Tuple[str, str, str]] = None) -> Dict[str, Any]:
        out_s: Dict[str, Any] = {
            "n": len(idxs),
            "mean_mse_3d_off": {
                k: round(sum(g0_raw[k][i] for i in idxs) / max(1, len(idxs)), 6)
                for k in ("uncond", "text_only", "quick", "medium", "deep")
            },
            "paired_deltas_3d_off": {
                "deep_vs_quick": compute_paired_delta_stats([g0_raw["deep"][i] for i in idxs], [g0_raw["quick"][i] for i in idxs]),
                "medium_vs_quick": compute_paired_delta_stats([g0_raw["medium"][i] for i in idxs], [g0_raw["quick"][i] for i in idxs]),
                "deep_vs_medium": compute_paired_delta_stats([g0_raw["deep"][i] for i in idxs], [g0_raw["medium"][i] for i in idxs]),
                "deep_vs_text": compute_paired_delta_stats([g0_raw["deep"][i] for i in idxs], [g0_raw["text_only"][i] for i in idxs]),
            },
        }
        if fresh_pair is not None:
            fp_label, better_k, worse_k = fresh_pair
            out_s["fresh_vs_fresh_contrast"] = {
                "label": fp_label,
                "note": "Both contrasted depths freshly generated by FP8 (fresh generations may still carry helper text where applicable).",
                **compute_paired_delta_stats([g0_raw[better_k][i] for i in idxs], [g0_raw[worse_k][i] for i in idxs]),
            }
        return out_s

    by_repo_and_origin: Dict[str, Any] = {}
    grp_ro: Dict[Tuple[str, str], List[int]] = collections.defaultdict(list)
    grp_sp: Dict[str, List[int]] = collections.defaultdict(list)
    for i in range(N):
        grp_ro[(repo_ids[i], existing_depths[i])].append(i)
        grp_sp[split_names[i]].append(i)

    for (rp_id, ex_d), idxs in sorted(grp_ro.items()):
        fp = None
        if ex_d == "medium":
            fp = ("fresh_deep_vs_fresh_quick_on_orig_medium", "deep", "quick")
        elif ex_d == "deep":
            fp = ("fresh_medium_vs_fresh_quick_on_orig_deep", "medium", "quick")
        by_repo_and_origin[f"{rp_id}::orig_{ex_d}"] = _summarize_stratum(idxs, fresh_pair=fp)

    by_split_strat = {
        sp: _summarize_stratum(
            idxs,
            fresh_pair=(
                ("fresh_deep_vs_fresh_quick_on_orig_medium", "deep", "quick")
                if all(existing_depths[i] == "medium" for i in idxs)
                else (("fresh_medium_vs_fresh_quick_on_orig_deep", "medium", "quick") if all(existing_depths[i] == "deep" for i in idxs) else None)
            ),
        )
        for sp, idxs in sorted(grp_sp.items())
    }

    # Protocol C: Real inference full_uncond (3D=off) reference tracked cleanly & separately
    full_u_plan = build_full_uncond_eval_plan()
    full_u_mses, _, _, _ = _eval_branch(use_text=False, scene_key=None, use_3d=False, reasoning_level=None)
    proto_results["full_uncond_inference_reference"] = {
        "geometry_mode": full_u_plan.geometry_mode,
        "mean_mse": round(sum(full_u_mses) / max(1, len(full_u_mses)), 6),
        "note": "Tracked separately from matched-geometry 3d_on deltas so full-uncond never confounds geometry-on delta.",
    }

    # Counterfactual CF1: Shuffled depth label on FIXED `deep` doc (causal test of categorical level_emb!)
    cf1: Dict[str, Any] = {"applicable": bool(has_reasoning_toggle)}
    cf_vectors: Dict[str, List[float]] = {}
    if has_reasoning_toggle:
        m_d3, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep", use_3d=False, reasoning_level=3)
        m_d2, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep", use_3d=False, reasoning_level=2)
        m_d1, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep", use_3d=False, reasoning_level=1)
        m_d0, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep", use_3d=False, reasoning_level=0)
        cf_vectors.update({
            "cf1_deep_doc_lvl3": m_d3,
            "cf1_deep_doc_lvl2": m_d2,
            "cf1_deep_doc_lvl1": m_d1,
            "cf1_deep_doc_lvl0": m_d0,
        })
        cf1.update({
            "mean_mse_fixed_deep_doc_by_level": {
                "level_3_deep": round(sum(m_d3) / N, 6),
                "level_2_medium": round(sum(m_d2) / N, 6),
                "level_1_quick": round(sum(m_d1) / N, 6),
                "level_0_off": round(sum(m_d0) / N, 6),
            },
            "paired_deep_lbl_vs_quick_lbl": compute_paired_delta_stats(m_d3, m_d1),
            "paired_deep_lbl_vs_off_lbl": compute_paired_delta_stats(m_d3, m_d0),
        })

    # Counterfactual CF2: Length-matched truncated-`deep` vs native `quick` (3D=off)
    m_q = g0_raw["quick"]
    m_dt, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep_trunc", use_3d=False, reasoning_level=1)
    m_d = g0_raw["deep"]
    cf_vectors["cf2_truncated_deep"] = m_dt
    cf2 = {
        "mean_mse_native_quick": round(sum(m_q) / N, 6),
        "mean_mse_truncated_deep": round(sum(m_dt) / N, 6),
        "mean_mse_full_deep": round(sum(m_d) / N, 6),
        "paired_native_quick_vs_trunc_deep": compute_paired_delta_stats(m_q, m_dt),
        "paired_full_deep_vs_trunc_deep": compute_paired_delta_stats(m_d, m_dt),
    }

    # Counterfactual CF3: OPTICS observed vs absent/inferred vs muted (3D=off)
    m_opt_obs = m_d
    m_opt_abs, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep_no_optics", use_3d=False, reasoning_level=3)
    m_opt_mut, _, _, _ = _eval_branch(
        use_text=True, scene_key="sec_deep_no_optics", use_3d=False, reasoning_level=3, facet_scales=muted_optics_scales
    )
    cf_vectors["cf3_optics_absent_inferred"] = m_opt_abs
    cf_vectors["cf3_optics_muted"] = m_opt_mut
    cf3 = {
        "mean_mse_optics_observed": round(sum(m_opt_obs) / N, 6),
        "mean_mse_optics_absent_inferred": round(sum(m_opt_abs) / N, 6),
        "mean_mse_optics_muted_zero_vertex": round(sum(m_opt_mut) / N, 6),
        "paired_observed_vs_absent": compute_paired_delta_stats(m_opt_obs, m_opt_abs),
        "paired_absent_inferred_vs_muted": compute_paired_delta_stats(m_opt_abs, m_opt_mut),
    }

    # Counterfactual CF4: Continuous `scene_scale` dose sweep at FIXED `deep` doc (3D=off)
    cf4_sweep: Dict[str, float] = {}
    for sc_v in (0.0, 0.25, 0.50, 0.75, 1.00, 1.25):
        ms, _, _, _ = _eval_branch(use_text=True, scene_key="sec_deep", use_3d=False, reasoning_level=3, scene_scale=sc_v)
        cf4_sweep[f"scale_{sc_v:.2f}"] = round(sum(ms) / N, 6)

    # Counterfactual CF5: Blind 3D Spine zero-regression check (`r_detrend` at t=0.02, 3D=off)
    r_detrends: List[float] = []
    for s0 in range(0, min(N, 64), batch_size):
        s1 = min(min(N, 64), s0 + batch_size)
        idxs = list(range(s0, s1))
        B = len(idxs)
        x0 = lats_all[s0:s1].to(device)
        t_low = torch.full((B,), 0.02, device=device, dtype=torch.float32)
        eps = eps_all[s0:s1].to(device)
        xt = 0.98 * x0 + 0.02 * eps
        x_tok, _, _ = _patchify_4d(xt, 2)
        c, m = _pack_val_text(val_data, idxs, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, pred_3d, _ = dit.forward_with_imprint3d(
                x_tok, t_low, gh, gw, cond=c, cond_valid_mask=m,
                scene_cond=None, scene_valid_mask=None, scene_global=None, scene_scale=0.0,
                imprint3d_undertone=None, imprint3d_scale=0.0,
                scene_blob_coop_scale=0.0, return_imprint3d_pred=True, return_imprint3d_writes=False,
            )
        if pred_3d is not None and ("depth_inv" in pred_3d or "depth" in pred_3d):
            p_d = (pred_3d["depth_inv"] if "depth_inv" in pred_3d else pred_3d["depth"]).float().squeeze(1)
            g_d = u_l0_all[s0:s1, 0].to(device).float()
            for bi in range(B):
                r_detrends.append(float(compute_depth_gauges(p_d[bi], g_d[bi])["r_detrend"]))
    cf5 = {"blind_3d_spine_r_detrend_mean": round(sum(r_detrends) / max(1, len(r_detrends)), 4), "n_checked": len(r_detrends)}

    if out_per_image is not None:
        out_per_image.clear()
        out_per_image.update({
            "n_val": N,
            "has_reasoning_toggle": bool(has_reasoning_toggle),
            "noise_digest_full_sha256": noise_digest,
            "sample_ids": sample_ids,
            "repo_ids": repo_ids,
            "split_names": split_names,
            "existing_depths": existing_depths,
            "pairing_digests": pairing_digests_by_mode,
            "mse_by_mode": {
                "3d_off": raw_mse_by_proto["matched_geometry_3d_off"],
                "3d_on": raw_mse_by_proto["matched_geometry_3d_on"],
                "full_uncond": full_u_mses,
                "counterfactuals_3d_off": cf_vectors,
            },
        })

    return {
        "n_val": N,
        "noise_digest_full_sha256": noise_digest,
        **proto_results,
        "stratified_by_existing_depth_and_source": {
            "note": "Non-pooled paired contrasts separated by (repo_id, existing_depth) and split_name to distinguish extraction-history origin from reasoning depth.",
            "by_repo_and_existing_depth": by_repo_and_origin,
            "by_split": by_split_strat,
        },
        "cf1_shuffled_depth_label": cf1,
        "cf2_truncated_deep_vs_quick": cf2,
        "cf3_optics_observed_absent_muted": cf3,
        "cf4_continuous_scene_scale_sweep": cf4_sweep,
        "cf5_blind_3d_spine_zero_regression": cf5,
    }


def compute_cross_arm_paired_contrasts(
    per_image_by_arm: Mapping[str, Mapping[str, Any]],
    *,
    arm_a: str = "arm_r1_toggle",
    arm_b: str = "arm_r0_content",
) -> Dict[str, Any]:
    """Compute zero-extra-forward paired cross-arm contrasts (`arm_a - arm_b`) and difference-in-differences.

    Fails closed if `sample_ids`, `noise_digest_full_sha256`, or matched-geometry `pairing_digests` differ.
    Negative `mean_delta` means `arm_a` (`arm_r1_toggle`) achieved lower MSE (or stronger depth gain) than `arm_b`.
    """
    if arm_a not in per_image_by_arm or arm_b not in per_image_by_arm:
        return {
            "applicable": False,
            "reason": f"Missing arm(s): have={sorted(per_image_by_arm.keys())}, need=({arm_a}, {arm_b})",
        }

    rec_a = per_image_by_arm[arm_a]
    rec_b = per_image_by_arm[arm_b]
    if list(rec_a["sample_ids"]) != list(rec_b["sample_ids"]):
        raise ValueError(f"Cross-arm sample_ids mismatch between {arm_a} and {arm_b}")
    if rec_a["noise_digest_full_sha256"] != rec_b["noise_digest_full_sha256"]:
        raise ValueError(f"Cross-arm noise_digest mismatch between {arm_a} and {arm_b}")
    for g_mode in ("3d_off", "3d_on"):
        if rec_a["pairing_digests"].get(g_mode) != rec_b["pairing_digests"].get(g_mode):
            raise ValueError(f"Cross-arm pairing_digests[{g_mode}] mismatch between {arm_a} and {arm_b}")

    N = len(rec_a["sample_ids"])
    repo_ids = list(rec_a["repo_ids"])
    existing_depths = list(rec_a["existing_depths"])
    conds = ("uncond", "text_only", "quick", "medium", "deep")

    def _did_stats(
        a_hi: Sequence[float], a_lo: Sequence[float], b_hi: Sequence[float], b_lo: Sequence[float]
    ) -> Dict[str, Any]:
        # Per-image depth gain in arm_a vs arm_b: (a_hi - a_lo) - (b_hi - b_lo)
        # Negative = arm_a gets a LARGER MSE reduction from lo -> hi than arm_b!
        gain_a = [float(x) - float(y) for x, y in zip(a_hi, a_lo)]
        gain_b = [float(x) - float(y) for x, y in zip(b_hi, b_lo)]
        return compute_paired_delta_stats(gain_a, gain_b)

    by_geom: Dict[str, Any] = {}
    for g_mode in ("3d_off", "3d_on"):
        ma = rec_a["mse_by_mode"][g_mode]
        mb = rec_b["mse_by_mode"][g_mode]
        direct = {k: compute_paired_delta_stats(ma[k], mb[k]) for k in conds}
        did_all = {
            "deep_minus_quick_did": _did_stats(ma["deep"], ma["quick"], mb["deep"], mb["quick"]),
            "medium_minus_quick_did": _did_stats(ma["medium"], ma["quick"], mb["medium"], mb["quick"]),
            "deep_minus_medium_did": _did_stats(ma["deep"], ma["medium"], mb["deep"], mb["medium"]),
            "deep_minus_text_did": _did_stats(ma["deep"], ma["text_only"], mb["deep"], mb["text_only"]),
        }
        grp_ro: Dict[Tuple[str, str], List[int]] = collections.defaultdict(list)
        for i in range(N):
            grp_ro[(repo_ids[i], existing_depths[i])].append(i)
        strat_did: Dict[str, Any] = {}
        for (rp_id, ex_d), idxs in sorted(grp_ro.items()):
            entry: Dict[str, Any] = {
                "n": len(idxs),
                "direct_arm_a_minus_arm_b": {
                    k: compute_paired_delta_stats([ma[k][i] for i in idxs], [mb[k][i] for i in idxs])
                    for k in ("text_only", "quick", "medium", "deep")
                },
                "deep_minus_quick_did": _did_stats(
                    [ma["deep"][i] for i in idxs], [ma["quick"][i] for i in idxs],
                    [mb["deep"][i] for i in idxs], [mb["quick"][i] for i in idxs],
                ),
                "medium_minus_quick_did": _did_stats(
                    [ma["medium"][i] for i in idxs], [ma["quick"][i] for i in idxs],
                    [mb["medium"][i] for i in idxs], [mb["quick"][i] for i in idxs],
                ),
            }
            if ex_d == "medium":
                entry["fresh_vs_fresh_did"] = {
                    "contrast": "(deep - quick in R1) - (deep - quick in R0) on orig_medium [both fresh FP8]",
                    **entry["deep_minus_quick_did"],
                }
            elif ex_d == "deep":
                entry["fresh_vs_fresh_did"] = {
                    "contrast": "(medium - quick in R1) - (medium - quick in R0) on orig_deep [both fresh FP8]",
                    **entry["medium_minus_quick_did"],
                }
            strat_did[f"{rp_id}::orig_{ex_d}"] = entry
        by_geom[g_mode] = {
            "pairing_digests": rec_a["pairing_digests"][g_mode],
            "direct_arm_a_minus_arm_b": direct,
            "difference_in_differences_all": did_all,
            "stratified_by_repo_and_existing_depth": strat_did,
        }

    return {
        "applicable": True,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_val": N,
        "noise_digest_full_sha256": rec_a["noise_digest_full_sha256"],
        "conditional_on_single_training_seed": True,
        "interpretation_note": (
            f"Paired per-image contrasts ({arm_a} minus {arm_b}) on identical validation images, timesteps, and noise draws. "
            "Negative mean_delta favors arm_a (lower MSE or larger depth MSE reduction). "
            "95% paired CIs reflect holdout-image sampling variance conditional on this single matched training seed."
        ),
        "by_geometry_mode": by_geom,
    }


def _pil_from_norm_latent(vae: Any, z_norm: torch.Tensor, mean_32: torch.Tensor, std_32: torch.Tensor, device: torch.device) -> List[Image.Image]:
    m = mean_32.view(1, 32, 1, 1).to(device=device, dtype=torch.float32)
    s = std_32.view(1, 32, 1, 1).to(device=device, dtype=torch.float32)
    z_raw = z_norm.to(device=device, dtype=torch.float32) * s + m
    outs: List[Image.Image] = []
    with torch.no_grad():
        for i in range(z_raw.shape[0]):
            dec = vae.decode(z_raw[i : i + 1]).sample[0]
            arr = ((dec.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            outs.append(Image.fromarray(arr))
    return outs


def _make_grid(rows: Sequence[Tuple[str, Sequence[Image.Image]]], col_headers: Sequence[str], title: str) -> Image.Image:
    w, h = rows[0][1][0].size
    pad, hdr_h, lbl_w = 8, 56, 175
    n_r, n_c = len(rows), len(col_headers)
    W = lbl_w + n_c * (w + pad) + pad
    H = hdr_h + n_r * (h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, fill=(240, 244, 252))
    for ci, ch in enumerate(col_headers):
        draw.text((lbl_w + ci * (w + pad) + 4, 32), ch, fill=(195, 215, 245))
    for ri, (rlbl, imgs) in enumerate(rows):
        y = hdr_h + ri * (h + pad)
        draw.text((10, y + h // 2 - 12), rlbl, fill=(230, 232, 238))
        for ci, im in enumerate(imgs):
            canvas.paste(im, (lbl_w + ci * (w + pad), y))
    return canvas


@torch.no_grad()
def evaluate_3level_battery(
    *,
    arm_specs: Sequence[Tuple[str, str, bool]],  # (name, ckpt_path, has_reasoning_toggle)
    val_cache_path: Path,
    uncond_path: Path,
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
    resolution: int,
    hf_token: str,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Run quantitative paired MSE + counterfactual battery AND generate visual sheets R1–R5 (Rank 0)."""
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    val_data = torch.load(val_cache_path, map_location="cpu", weights_only=False)
    u_pt = torch.load(uncond_path, map_location="cpu", weights_only=True)
    unc_e, unc_m = u_pt["uncond_emb"], u_pt["uncond_mask"]
    lat_h, lat_w = int(resolution) // 8, int(resolution) // 8

    metrics: Dict[str, Any] = {"resolution": int(resolution), "arms": {}, "sheet_paths": {}}

    # Pre-encode negative prompts for Sheet R4 (uncond + decoupled negative prompt zero-regression)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    def _enc_text(strs: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tok(list(strs), padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        return h, am.bool()

    r4_prompts = [
        "A red fox standing in a sunlit pine forest",
        "A yellow vintage bus packed with fluffy dogs and cats on a sunny lane",
        "A sunlit wooden cafe table beside a bright window",
        "A warm sunlit living room with a linen sofa and oak coffee table",
    ]
    r4_negs = [
        "anime, cartoon, illustration, drawing, cel-shaded",
        "photorealistic, photograph, dslr camera, realistic",
        "coffee mug, cup, laptop, phone, teacup",
        "potted plant, television, floor lamp, rug",
    ]
    r4_pc, r4_pm = _enc_text(r4_prompts)
    r4_nc, r4_nm = _enc_text(r4_negs)
    del lm, bm, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)

    # Pick 4 visually diverse, rich holdout indices spanning key domains (photo, COCO, anime, street) for R1/R2/R3/R5
    seen_sp: set = set()
    vis_idxs: List[int] = []
    preferred_splits = (
        "megalith_cc0_v3",
        "scenedoc_translated_coco2017",
        "wave_c_z_anime_clear",
        "pxhere_cc0_v3",
    )
    for pref_sp in preferred_splits:
        for idx, sp in enumerate(val_data["split_names"]):
            if sp == pref_sp and sp not in seen_sp:
                seen_sp.add(sp)
                vis_idxs.append(idx)
                break
    for idx, sp in enumerate(val_data["split_names"]):
        if len(vis_idxs) >= 4:
            break
        if sp not in seen_sp:
            seen_sp.add(sp)
            vis_idxs.append(idx)
    while len(vis_idxs) < min(4, len(val_data["sample_ids"])):
        vis_idxs.append(len(vis_idxs))

    r1_rows, r2_rows, r3_rows, r4_rows, r5_rows = [], [], [], [], []
    per_image_by_arm: Dict[str, Dict[str, Any]] = {}
    optics_fid = FACET_TO_ID["optics"]
    muted_optics = torch.ones((5,), device=device, dtype=torch.float32)
    muted_optics[optics_fid] = 0.0

    for arm_name, ckpt_path, has_toggle in arm_specs:
        print(f"\n[EVAL {arm_name}] Loading {ckpt_path} (toggle={has_toggle})...", flush=True)
        dit = td.build_chicken_run_dit("706m", flow_shift=1.5, fast_sdpa=True, device=device)
        if has_toggle:
            dit.scene_encoder.enable_reasoning_strength()
            dit.scene_encoder.to(device)
        td.load_resume_weights(dit, ckpt_path, hf_token=hf_token or None)
        dit.eval()

        # 1. Quantitative paired MSE + CF1–CF5 (also captures per-image error vectors with ZERO extra forwards)
        arm_pi: Dict[str, Any] = {}
        q_metrics = evaluate_paired_val_mse_for_model(
            dit, val_data, unc_e, unc_m, has_reasoning_toggle=has_toggle, device=device,
            batch_size=(32 if resolution <= 256 else 12),
            out_per_image=arm_pi,
        )
        if has_toggle and getattr(dit.scene_encoder, "level_emb", None) is not None:
            le_w = dit.scene_encoder.level_emb.weight.detach().float().cpu()
            lfg = getattr(dit.scene_encoder, "level_facet_gate", None)
            lfg_t = (lfg.weight if hasattr(lfg, "weight") else lfg).detach().float().cpu() if lfg is not None else None
            q_metrics["toggle_param_stats"] = {
                "level_emb_l2_norm": round(float(le_w.norm().item()), 6),
                "level_emb_row_l2_norms": [round(float(le_w[i].norm().item()), 6) for i in range(int(le_w.shape[0]))],
                "level_facet_gate_l2_norm": round(float(lfg_t.norm().item()), 6) if lfg_t is not None else None,
                "level_facet_gate_abs_max": round(float(lfg_t.abs().max().item()), 6) if lfg_t is not None else None,
                "level_facet_gate_matrix": [[round(float(x), 5) for x in row] for row in lfg_t.tolist()] if lfg_t is not None else None,
            }
        per_image_by_arm[arm_name] = arm_pi
        metrics["arms"][arm_name] = q_metrics
        g0 = q_metrics["matched_geometry_3d_off"]
        print(
            f"  [QUANT {arm_name} 3d_off] valid={g0['valid']} mono={g0['descriptive_monotonic_mse_order']} | "
            f"U={g0['mean_mse'].get('uncond')} T={g0['mean_mse'].get('text_only')} "
            f"Q={g0['mean_mse'].get('quick')} M={g0['mean_mse'].get('medium')} D={g0['mean_mse'].get('deep')} | "
            f"blind3d_r={q_metrics['cf5_blind_3d_spine_zero_regression']['blind_3d_spine_r_detrend_mean']}",
            flush=True,
        )

        # Helper to encode val scene subsets through this arm's `scene_encoder`
        def _sc_enc(key: str, idxs: Sequence[int], lvl: Optional[int], f_scales: Optional[torch.Tensor] = None, strength: Optional[float] = None):
            se, sr, sf, sp, sv = _pack_val_scene(val_data[key], idxs, device)
            kw: Dict[str, Any] = {}
            if has_toggle:
                if strength is not None:
                    kw["reasoning_strength"] = float(strength)
                elif lvl is not None:
                    kw["reasoning_level"] = int(lvl)
            if f_scales is not None:
                kw["facet_scales"] = f_scales
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = dit.scene_encoder(se, sr, sf, sp, sv, **kw)
            return out.scene_tokens, out.scene_mask, out.scene_global

        vc, vm = _pack_val_text(val_data, vis_idxs, device)
        sc_q = _sc_enc("sec_quick", vis_idxs, 1)
        sc_m = _sc_enc("sec_medium", vis_idxs, 2)
        sc_d = _sc_enc("sec_deep", vis_idxs, 3)

        # Sheet R1: 4-Level Toggle (Text-Only, Quick, Medium, Deep, Deep+4Corner)
        im_t = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc, cmask=vm, uncond=unc_e, umask=unc_m, scene_tuple=None, seed=101, device=device), mean_32, std_32, device)
        im_q = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc, cmask=vm, uncond=unc_e, umask=unc_m, scene_tuple=sc_q, seed=101, device=device), mean_32, std_32, device)
        im_m = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc, cmask=vm, uncond=unc_e, umask=unc_m, scene_tuple=sc_m, seed=101, device=device), mean_32, std_32, device)
        im_d = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc, cmask=vm, uncond=unc_e, umask=unc_m, scene_tuple=sc_d, seed=101, device=device), mean_32, std_32, device)
        im_4c = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc, cmask=vm, uncond=unc_e, umask=unc_m, scene_tuple=sc_d, decomposition="4corner", text_scale=3.5, reason_scale=1.2, seed=101, device=device), mean_32, std_32, device)
        for bi in range(min(2, len(vis_idxs))):
            r1_rows.append((f"{arm_name}\n{val_data['split_names'][vis_idxs[bi]][:18]}", [im_t[bi], im_q[bi], im_m[bi], im_d[bi], im_4c[bi]]))

        # Sheet R2: Continuous Dose Sweep (scene_scale = 0.0, 0.25, 0.50, 0.75, 1.0, 1.25 on vis_idxs[0])
        vc0, vm0 = _pack_val_text(val_data, vis_idxs[:1], device)
        sc_d0 = _sc_enc("sec_deep", vis_idxs[:1], 3)
        dose_imgs = [
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_d0, scene_scale=sv_x, seed=202, device=device), mean_32, std_32, device)[0]
            for sv_x in (0.0, 0.25, 0.50, 0.75, 1.00, 1.25)
        ]
        r2_rows.append((f"{arm_name}\nscene_scale", dose_imgs))
        if has_toggle:
            str_imgs = [
                _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=_sc_enc("sec_deep", vis_idxs[:1], None, strength=st_v), scene_scale=1.0, seed=202, device=device), mean_32, std_32, device)[0]
                for st_v in (0.0, 0.20, 0.40, 0.60, 0.80, 1.00)
            ]
            r2_rows.append((f"{arm_name}\nstrength_dial", str_imgs))

        # Sheet R3: Counterfactuals + Guidance modes (deep/deep, deep/lvl=quick, deep_trunc, 3-branch, 4-corner, deep-quick contrast)
        sc_d_shuf = _sc_enc("sec_deep", vis_idxs[:1], 1)
        sc_dt0 = _sc_enc("sec_deep_trunc", vis_idxs[:1], 1)
        sc_q0 = _sc_enc("sec_quick", vis_idxs[:1], 1)
        r3_imgs = [
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_d0, seed=303, device=device), mean_32, std_32, device)[0],
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_d_shuf, seed=303, device=device), mean_32, std_32, device)[0],
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_dt0, seed=303, device=device), mean_32, std_32, device)[0],
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_d0, decomposition="3branch", text_scale=3.5, reason_scale=1.5, seed=303, device=device), mean_32, std_32, device)[0],
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_d0, decomposition="4corner", text_scale=3.5, reason_scale=1.2, seed=303, device=device), mean_32, std_32, device)[0],
            _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc0, cmask=vm0, uncond=unc_e, umask=unc_m, scene_tuple=sc_d0, low_scene_tuple=sc_q0, depth_contrast_scale=0.6, seed=303, device=device), mean_32, std_32, device)[0],
        ]
        r3_rows.append((f"{arm_name}", r3_imgs))

        # Sheet R4: Uncond + Decoupled Negative Prompting Zero-Regression (Bare, 3-Br Std Neg, x0-APG Neg)
        im_r4_bare = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=r4_pc, cmask=r4_pm, uncond=unc_e, umask=unc_m, seed=404, device=device), mean_32, std_32, device)
        im_r4_std = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=r4_pc, cmask=r4_pm, uncond=unc_e, umask=unc_m, neg_cond=r4_nc, neg_mask=r4_nm, neg_scale=2.5, guidance_mode="standard", seed=404, device=device), mean_32, std_32, device)
        im_r4_apg = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=r4_pc, cmask=r4_pm, uncond=unc_e, umask=unc_m, neg_cond=r4_nc, neg_mask=r4_nm, neg_scale=2.5, guidance_mode="apg", seed=404, device=device), mean_32, std_32, device)
        r4_rows.append((f"{arm_name}\nBare", im_r4_bare))
        r4_rows.append((f"{arm_name}\n3Br-Std Neg", im_r4_std))
        r4_rows.append((f"{arm_name}\nx0-APG Neg", im_r4_apg))

        # Sheet R5: OPTICS Absent/Inferred vs Muted vs Observed (vis_idxs[:2])
        sc_obs = _sc_enc("sec_deep", vis_idxs[:2], 3)
        sc_abs = _sc_enc("sec_deep_no_optics", vis_idxs[:2], 3)
        sc_mut = _sc_enc("sec_deep_no_optics", vis_idxs[:2], 3, f_scales=muted_optics)
        vc2, vm2 = _pack_val_text(val_data, vis_idxs[:2], device)
        im_obs = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc2, cmask=vm2, uncond=unc_e, umask=unc_m, scene_tuple=sc_obs, seed=505, device=device), mean_32, std_32, device)
        im_abs = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc2, cmask=vm2, uncond=unc_e, umask=unc_m, scene_tuple=sc_abs, seed=505, device=device), mean_32, std_32, device)
        im_mut = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc2, cmask=vm2, uncond=unc_e, umask=unc_m, scene_tuple=sc_mut, seed=505, device=device), mean_32, std_32, device)
        im_txt = _pil_from_norm_latent(vae, sample_reasoning_ode(dit, lat_h=lat_h, lat_w=lat_w, cond=vc2, cmask=vm2, uncond=unc_e, umask=unc_m, scene_tuple=None, seed=505, device=device), mean_32, std_32, device)
        r5_rows.append((f"{arm_name}\nSample 0", [im_txt[0], im_mut[0], im_abs[0], im_obs[0]]))
        if len(im_obs) > 1:
            r5_rows.append((f"{arm_name}\nSample 1", [im_txt[1], im_mut[1], im_abs[1], im_obs[1]]))

        del dit
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del vae
    gc.collect()

    # Save compact per-image paired outcomes table + compute zero-extra-forward cross-arm R1 vs R0 & DiD contrasts!
    paired_p = out_dir / f"crucible_3level_{resolution}px_paired_outcomes.json"
    paired_payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "resolution": int(resolution),
        "arms": per_image_by_arm,
    }
    paired_p.write_text(json.dumps(paired_payload), encoding="utf-8")
    metrics["paired_outcomes_path"] = str(paired_p)
    metrics["cross_arm_paired_contrasts"] = compute_cross_arm_paired_contrasts(
        per_image_by_arm, arm_a="arm_r1_toggle", arm_b="arm_r0_content"
    )
    print(f"  [PAIRED] Saved compact per-image paired outcomes -> {paired_p}", flush=True)

    sheets = {
        "sheet_R1_4level_toggle": _make_grid(r1_rows, ["Text-Only (off)", "Quick (low)", "Medium (mid)", "Deep (high)", "Deep 4-Corner"], f"R1: 4-Level Reasoning Strength Toggle ({resolution}px)"),
        "sheet_R2_dose_and_strength_sweep": _make_grid(r2_rows, ["0.00", "0.25 / 0.20", "0.50 / 0.40", "0.75 / 0.60", "1.00 / 0.80", "1.25 / 1.00"], f"R2: Continuous scene_scale & reasoning_strength Dial ({resolution}px)"),
        "sheet_R3_counterfactual_and_guidance": _make_grid(r3_rows, ["Deep (d=3)", "Shuffled (d=1)", "Trunc-Deep", "3-Branch", "4-Corner", "Deep-Quick +0.6"], f"R3: Counterfactuals & Decoupled Guidance ({resolution}px)"),
        "sheet_R4_uncond_and_neg_zero_regression": _make_grid(r4_rows, ["Fox (-anime)", "PetBus (-photo)", "Cafe (-mug/lap)", "LivingRm (-plant/rug)"], f"R4: Uncond & Decoupled Negative Prompting Zero-Regression ({resolution}px)"),
        "sheet_R5_optics_absent_muted_observed": _make_grid(r5_rows, ["Text Only", "OPTICS Muted", "OPTICS Absent/Inf", "OPTICS Observed"], f"R5: 5-Facet OPTICS Absent/Inferred vs Muted vs Observed ({resolution}px)"),
    }
    for sname, im in sheets.items():
        p = out_dir / f"{sname}_{resolution}px.png"
        im.save(p)
        metrics["sheet_paths"][sname] = str(p)
        print(f"  [SHEET] Saved {p}", flush=True)
    return metrics


def verify_arm_common_init_fingerprints(arm_train_recs: Mapping[str, Mapping[str, Any]]) -> str:
    """Fail-closed check that every trained arm shares identical `common_init_param_fingerprint`."""
    fps = {
        a: str(r.get("common_init_param_fingerprint", "") or "")
        for a, r in arm_train_recs.items()
    }
    if not fps or any(not fp for fp in fps.values()):
        raise RuntimeError(f"Missing common_init_param_fingerprint in arm receipts: {fps}")
    if len(set(fps.values())) != 1:
        raise RuntimeError(f"Fail-closed common init fingerprint mismatch across arms: {fps}")
    return next(iter(fps.values()))


# --------------------------------------------------------------------------- CLI Entrypoint

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="all", choices=["select-holdout", "all", "cache", "train", "eval"])
    ap.add_argument("--resolution", type=int, default=256, choices=[256, 512])
    ap.add_argument("--balancer-v1-dir", default="/workspace/datasets/core_v2_balancer")
    ap.add_argument("--balancer-v2-dir", default="/workspace/datasets/core_v2_balancer_v2_crucible")
    ap.add_argument("--triple-depth-parquet", default="/workspace/datasets/core_v2_triple_depth/all_417k_triple_depth.parquet")
    ap.add_argument("--roster-json", default="/workspace/datasets/core_v2_balancer_v2_crucible/crucible_shard_roster.json")
    ap.add_argument("--cache-dir", default="/workspace/caches/crucible_3level_256px")
    ap.add_argument("--out-dir", default="/workspace/runs/crucible_3level_256px")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--arms", default="arm_r0_content,arm_r1_toggle")
    ap.add_argument("--shards-per-split", type=int, default=2)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--max-train-rows", type=int, default=10000)
    ap.add_argument("--arm-steps", type=int, default=1500)
    ap.add_argument("--warmup-freeze-steps", type=int, default=150)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=8.0e-5)
    ap.add_argument("--toggle-lr-mult", type=float, default=1.0)
    ap.add_argument("--match-production-split-weights", action="store_true", default=False)
    ap.add_argument("--compile-arms", action="store_true", default=True)
    ap.add_argument("--no-compile-arms", dest="compile_arms", action="store_false")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--hf-upload-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--upload-stage-tag", default="")
    ap.add_argument("--upload-hf", action="store_true", default=True)
    ap.add_argument("--no-upload-hf", dest="upload_hf", action="store_false")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    if args.mode == "select-holdout":
        select_crucible_shards_and_holdout(
            corpus_parquet=Path(args.balancer_v1_dir) / "corpus_text_columns.parquet",
            triple_depth_parquet=Path(args.triple_depth_parquet),
            out_dir=Path(args.balancer_v2_dir),
            shards_per_split=int(args.shards_per_split),
            val_size=int(args.val_size),
            seed=int(args.seed),
        )
        return 0

    rank, world, _, device = td.init_dist_if_launched()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    init_ckpt_spec = args.init_ckpt or (DEFAULT_INIT_CKPT_256 if args.resolution == 256 else DEFAULT_INIT_CKPT_512)
    stage_tag = args.upload_stage_tag or f"crucible_3level_{args.resolution}px"

    shards_dir, val_cache_p, mean_32, std_32, sel_meta = build_or_load_3level_cache_ddp(
        balancer_v1_dir=Path(args.balancer_v1_dir),
        balancer_v2_dir=Path(args.balancer_v2_dir),
        triple_depth_parquet=Path(args.triple_depth_parquet),
        roster_json=Path(args.roster_json),
        cache_root=Path(args.cache_dir),
        latent_stats_json=Path(args.latent_stats_json),
        resolution=int(args.resolution),
        max_train_rows=int(args.max_train_rows),
        rank=rank,
        world=world,
        device=device,
        seed=int(args.seed),
        hf_token=hf_tok,
        match_production_split_weights=bool(args.match_production_split_weights),
    )
    if args.mode == "cache":
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    # Stage ONE revision-pinned immutable local init checkpoint ONCE for init_baseline, R0, and R1!
    pinned_init_ckpt, pinned_init_prov = stage_pinned_init_checkpoint(
        init_ckpt_spec,
        Path(args.cache_dir),
        resolution=int(args.resolution),
        hf_token=hf_tok,
        rank=rank,
    )

    requested_arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    arm_ckpts: Dict[str, Tuple[str, bool]] = {}
    arm_train_recs: Dict[str, Any] = {}
    common_init_fp_verified: Optional[bool] = None

    if args.mode in ("all", "train"):
        store = TripleDepthCrucibleStore(shards_dir)
        for arm_name in requested_arms:
            use_toggle = ("toggle" in arm_name) or ("r1" in arm_name)
            ckpt_p, rec = train_3level_arm_ddp(
                arm_name=arm_name,
                use_reasoning_toggle=use_toggle,
                warmup_freeze_steps=int(args.warmup_freeze_steps),
                init_ckpt=pinned_init_ckpt,
                hf_token=hf_tok,
                store=store,
                out_dir=out_dir,
                resolution=int(args.resolution),
                steps=int(args.arm_steps),
                micro_batch=int(args.micro_batch),
                grad_accum=int(args.grad_accum),
                lr=float(args.lr),
                toggle_lr_mult=float(args.toggle_lr_mult),
                use_compile=bool(args.compile_arms),
                rank=rank,
                world=world,
                device=device,
                seed=int(args.seed),
            )
            arm_ckpts[arm_name] = (str(ckpt_p), use_toggle)
            arm_train_recs[arm_name] = rec
            if rank == 0:
                (out_dir / f"train_receipt_{arm_name}.json").write_text(
                    json.dumps(rec, indent=2), encoding="utf-8"
                )
        if rank == 0:
            fp_verified = verify_arm_common_init_fingerprints(arm_train_recs)
            common_init_fp_verified = True
            print(
                f"[INIT-VERIFY] Exact common_init_param_fingerprint equality VERIFIED across "
                f"{list(arm_train_recs.keys())}: {fp_verified[:16]}...",
                flush=True,
            )
    else:
        for arm_name in requested_arms:
            use_toggle = ("toggle" in arm_name) or ("r1" in arm_name)
            ckpt_p = out_dir / f"crucible_3level_{args.resolution}px_{arm_name}_phema_g8.safetensors"
            arm_ckpts[arm_name] = (str(ckpt_p), use_toggle)
            rec_p = out_dir / f"train_receipt_{arm_name}.json"
            if rec_p.is_file():
                arm_train_recs[arm_name] = json.loads(rec_p.read_text(encoding="utf-8"))

    if args.mode in ("all", "eval") and rank == 0:
        eval_specs: List[Tuple[str, str, bool]] = [("init_baseline", pinned_init_ckpt, False)]
        for arm_name in requested_arms:
            p_str, use_t = arm_ckpts[arm_name]
            eval_specs.append((arm_name, p_str, use_t))

        eval_metrics = evaluate_3level_battery(
            arm_specs=eval_specs,
            val_cache_path=val_cache_p,
            uncond_path=shards_dir / "uncond.pt",
            mean_32=mean_32,
            std_32=std_32,
            resolution=int(args.resolution),
            hf_token=hf_tok,
            out_dir=out_dir,
            device=device,
        )
        full_out = {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "resolution": int(args.resolution),
            "init_ckpt": init_ckpt_spec,
            "pinned_init_provenance": pinned_init_prov,
            "common_init_fingerprint_verified": common_init_fp_verified,
            "cache_provenance": sel_meta,
            "arms_train": arm_train_recs,
            "eval_battery": eval_metrics,
        }
        m_path = out_dir / f"crucible_3level_{args.resolution}px_metrics.json"
        m_path.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
        print(f"\n[3LEVEL CRUCIBLE DONE] Saved {m_path}", flush=True)

        if args.upload_hf and hf_tok:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_tok)
            for lp in [m_path, Path(eval_metrics["paired_outcomes_path"])] + [Path(sp) for sp in eval_metrics["sheet_paths"].values()]:
                api.upload_file(
                    path_or_fileobj=str(lp),
                    path_in_repo=f"stages/{stage_tag}/{lp.name}",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
            print(f"[HF] Uploaded crucible sheets + metrics -> {args.hf_upload_repo}/stages/{stage_tag}/", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
