#!/usr/bin/env python3
"""Clean-Room Apache-2.0 UnifiedFlowDiT (`chicken-run-apache`) Multi-GPU Progressive Trainer & Raw Evaluator.

Trains a brand-new, zero-COCO, zero-CC-BY, zero-thatchwork `UnifiedFlowDiT` v2 foundation model
from random initialization across progressive native resolutions (`256 -> 512 -> 768 -> 1024`),
publishing checkpoints, raw uncensored evaluation sheets, and a clean `Apache-2.0` HF AutoModel
directly to `AbstractPhil/lucia-diffusion-chicken-run`.

Zero-Thatch Whole-Piece Architecture (100% live from Step 1):
  - Default `--arch 706m`: `24L x 1024d` (`16` heads, `head_dim=64`, alternating Chordal/Softmax,
    `Golden_HybridChordal` 2D Axial RoPE, `fast_sdpa=True` FlashAttention-2, `1.32 GB` bf16).
    Native `1024x1024` capacity (`4,096` FLUX.2 `16x` patch tokens) with `~21.8 GB` free activation
    headroom per 32 GB RTX 5090!
  - ALL 4 conditioning/geometry organs co-trained from Step 1 under Differential Muon + AdamW:
      1. `AnimaCondBridge` + `_ZeroBornSceneSolidifier` (`Qwen/Qwen3.5-2B` + `Lucia 2B` `2048d`)
      2. `LuciaSceneDocumentEncoder` + `ZeroBornSceneConditioningBlock` (live 24-role / 5-facet
         Pentachoron `ENTITY/LAYOUT/OPTICS/AFFECT/VERIFY`, `45%` full SceneDoc w/ `30%` facet-only
         dropout, `45%` plain English ONLY, `10%` pure CFG uncond)
      3. `CoreImprint3DEncoder` + looseness-tapered `Imprint3DInjector` + `SceneBlobBridge`
         (`40%` bare T2I, `30%` loose L2 primitive blobs, `20%` soft L1, `10%` exact L0)
      4. `CoreSubPredictor3DHead` (strict fp32 Blind RGB 3D Spine supervised on 100% of samples!)
  - Masked Edit-Pair Spatial Upweighting (`1.75x` inside verified `edit_bbox` of `nhr_edit*`,
    `omniedit*`, `apply_texture_qwen`, mean-normalized to `1.0`).
  - Exact fp32 flat-buffer `dist.all_reduce` + gradient accumulation + `PostHocEMA (g=8, g=16)`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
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
    CoreImprint3DConfig,
    PhaseKeyBank,
    PostHocEMA,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    configure_fp8_interior_blocks,
    export_hf_automodel,
    upload_hf_automodel,
)
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    LuciaSceneDocumentEncoderConfig,
    PROVENANCE_TO_ID,
    parse_lucia_document,
    render_with_section_spans,
)
from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    ALL_CHICKEN_BUCKETS,
    APACHE_BASE_DATASETS,
    APACHE_BASE_TIERS,
    ApacheMmapBucketStore,
    MAX_CLUSTERS,
    MAX_DOC_TOKENS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    QUARANTINED_NON_COMMERCIAL_DATASETS,
    STAGE_BUCKETS,
    _expand_32_to_128,
    _ParquetImageReader,
    cache_apache_corpus_ddp,
    stage_apache_base_manifest,
)
from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_laplacian_sharpness,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402

DEFAULT_HF_REPO = "AbstractPhil/lucia-diffusion-chicken-run"
DEFAULT_VOLUME_DIR = "/workspace/datasets/commercial_highres_v1"

# Verified clean-room sizing presets (head_dim=64 across all tiers for peak FlashAttention-2 / Blackwell speed)
ARCH_PRESETS: Dict[str, Dict[str, Any]] = {
    "290m": {"layers": 16, "dim": 768, "heads": 12, "imp_dim": 384},
    "468m": {"layers": 20, "dim": 896, "heads": 14, "imp_dim": 448},
    "706m": {"layers": 24, "dim": 1024, "heads": 16, "imp_dim": 512},
    "1b":   {"layers": 28, "dim": 1152, "heads": 18, "imp_dim": 512},
}

# Stage defaults tuned for 4x RTX 5090 (32 GB GDDR7, bf16)
STAGE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "256":  {"micro_batch": 32, "grad_accum": 1, "steps": 18000, "lr": 2.0e-4, "x0_w": 0.15, "grad_w": 0.05, "shift": 1.5, "save_every": 4500},
    "512":  {"micro_batch": 16, "grad_accum": 1, "steps": 16000, "lr": 1.2e-4, "x0_w": 0.20, "grad_w": 0.10, "shift": 2.5, "save_every": 4000},
    "768":  {"micro_batch": 8,  "grad_accum": 2, "steps": 14000, "lr": 8.0e-5, "x0_w": 0.25, "grad_w": 0.15, "shift": 3.1, "save_every": 3500},
    "1024": {"micro_batch": 4,  "grad_accum": 4, "steps": 12000, "lr": 5.0e-5, "x0_w": 0.25, "grad_w": 0.15, "shift": 3.5, "save_every": 3000},
}

# Supercharged 8x RTX 5090 (world >= 8) defaults: sqrt(2) LR scaling, higher views-per-hour, cleaner 128-256 batches
STAGE_DEFAULTS_8GPU: Dict[str, Dict[str, Any]] = {
    "256":  {"micro_batch": 32, "grad_accum": 1, "steps": 10000, "lr": 2.8e-4, "x0_w": 0.15, "grad_w": 0.05, "shift": 1.5, "save_every": 2500},
    "512":  {"micro_batch": 16, "grad_accum": 1, "steps": 11000, "lr": 1.7e-4, "x0_w": 0.20, "grad_w": 0.10, "shift": 2.5, "save_every": 2750},
    "768":  {"micro_batch": 8,  "grad_accum": 2, "steps": 9000,  "lr": 1.1e-4, "x0_w": 0.25, "grad_w": 0.15, "shift": 3.1, "save_every": 2250},
    "1024": {"micro_batch": 4,  "grad_accum": 4, "steps": 8000,  "lr": 7.0e-5, "x0_w": 0.25, "grad_w": 0.15, "shift": 3.5, "save_every": 2000},
}


def resolve_stage_defaults(stage: str, world: int) -> Dict[str, Any]:
    """Select 8-GPU supercharged defaults automatically when running on >=8 GPUs."""
    base = STAGE_DEFAULTS_8GPU if int(world) >= 8 else STAGE_DEFAULTS
    return dict(base[stage])


# Balanced pure Apache/CC0/BSD-3-Clause domain mix (auto-renormalized to whichever datasets are available;
# OmniEdit & Flickr2K permanently quarantined 2026-12-22; nhr_edit* omitted by default until edit training!)
TARGET_APACHE_WEIGHTS: Dict[str, float] = {
    "qwen_deepfashion_fused": 0.28,
    "qwen_synth_characters_fused": 0.16,
    "sdxl_qwen_phase0": 0.24,
    "pd12m_modern_w2": 0.22,
    "pd12m_highres": 0.08,
    "apply_texture_qwen": 0.02,
    # Parked for dedicated edit-mode training (excluded by default via --exclude-datasets)
    "nhr_edit": 0.10,
    "nhr_edit_w2": 0.10,
    # Optional Tier-2 CC-BY weights (only active if --allow-cc-by)
    "commoncatalog_sq": 0.15,
    "commoncatalog_ar": 0.15,
    "openimages_bbox": 0.15,
    "abo_objects": 0.10,
    "fashionpedia_highres": 0.08,
    # Track A v1.1 surgical pure-Apache boosters (auto-active if present on volume!)
    "apache_v11_stilllife": 0.06,
    "apache_v11_anime_storybook": 0.06,
    "apache_v11_hands_anatomy": 0.05,
    "apache_v11_diverse_portraits": 0.03,
    "relational_edit_v1_apache": 0.06,
}

# Track A v1.1 Surgical Pure-Apache Polish weights (quarantined NC datasets removed 2026-12-22)
TARGET_APACHE_V11_POLISH_WEIGHTS: Dict[str, float] = {
    "apache_v11_stilllife": 0.15,
    "apache_v11_anime_storybook": 0.15,
    "apache_v11_hands_anatomy": 0.13,
    "apache_v11_diverse_portraits": 0.09,
    "relational_edit_v1_apache": 0.14,
    # Rebalanced pure Apache/CC0 core replay
    "qwen_deepfashion_fused": 0.10,
    "qwen_synth_characters_fused": 0.06,
    "sdxl_qwen_phase0": 0.10,
    "pd12m_modern_w2": 0.05,
    "pd12m_highres": 0.02,
    "apply_texture_qwen": 0.01,
}

# Core v2 Balanced Clean-Room Commercial Pretrain Mix (100% pure Apache-2.0 / CC0-1.0 / BSD-3-Clause;
# ZERO OmniEdit, ZERO Flickr2K, ZERO CosXL-Edit NC! Auto-renormalized cleanly across cached pools.)
TARGET_CORE_V2_WEIGHTS: Dict[str, float] = {
    # Real photography & general natural scenes (55.0% — majority real CC0 whole photos!)
    "megalith_cc0_v3": 0.160,
    "pxhere_cc0_v2": 0.075,
    "pxhere_cc0_v3": 0.045,
    "pd12m_wikimedia_modern_cc0": 0.075,
    "pd12m_inaturalist_cc0": 0.050,
    "pd12m_modern_w2": 0.040,
    "pd12m_highres": 0.015,
    "megalith_cc0_v2": 0.010,
    "sdxl_qwen_phase0": 0.025,
    "sdxl_qwen_phase0_v2": 0.025,
    "flux2_klein_stock_cc0_v2": 0.020,
    "wave7_apache_unseen_bases_v2": 0.010,
    # Humans, portraits, hands/anatomy & tabletop structure (14.5%)
    "qwen_deepfashion_fused": 0.045,
    "qwen_synth_characters_fused": 0.030,
    "apache_v11_hands_anatomy": 0.025,
    "apache_v11_diverse_portraits": 0.020,
    "apache_v11_stilllife": 0.015,
    "relational_edit_v1_apache": 0.010,
    # Anime & 2D Western Cartoons (15.0%)
    "z_anime_distill8_v2": 0.050,
    "z_anime_clear_v2": 0.050,
    "z_cartoon_saturday_v2": 0.035,
    "apache_v11_anime_storybook": 0.015,
    # 3D PBR renders, procedural worlds, fine art & style diversity (9.5%)
    "arb_objaverse_cc0_v2": 0.030,
    "infinigen_3d_v2_clean": 0.025,
    "infinigen_3d_v2": 0.005,
    "wave7_style9_apache_v2": 0.018,
    "cc0_museum_art_color_v2": 0.008,
    "apply_texture_qwen": 0.005,
    "bw_lineart_apache_v2": 0.004,
    # Wave D pure-Apache / OFL rendered typography / in-image text (6.0%)
    "z_text_scenes_v2": 0.045,
    "synth_glyph_cards_v2": 0.015,
}

WEIGHT_PRESETS: Dict[str, Dict[str, float]] = {
    "base": TARGET_APACHE_WEIGHTS,
    "v11_polish": TARGET_APACHE_V11_POLISH_WEIGHTS,
    "core_v2": TARGET_CORE_V2_WEIGHTS,
}


# --------------------------------------------------------------------------- Distributed & Exact fp32 Grad Sync

def init_dist_if_launched() -> Tuple[int, int, int, torch.device]:
    import datetime as _dt
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend, timeout=_dt.timedelta(minutes=90))
        return rank, world, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


class FlatFp32GradSync:
    """Packs all trainable gradients into one contiguous buffer for 1-call `dist.all_reduce`.

    `sync_dtype="fp32"` (default) transfers exact fp32; `sync_dtype="bf16"` cuts wire traffic in
    half on 8-GPU PCIe hosts while preserving local fp32 gradient accumulation & fp32 master weights.
    Strictly preserves `p.grad = None` for parameters inactive on ALL ranks so Muon/Adam never
    step inactive organs along stale momentum or decoupled weight decay!
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        device: torch.device,
        *,
        sync_dtype: str = "fp32",
    ) -> None:
        self.params = list(params)
        self.device = device
        self.total = sum(int(p.numel()) for p in self.params)
        self.sync_dtype = str(sync_dtype).lower().strip()
        if self.sync_dtype not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported sync_dtype={sync_dtype!r}; choose 'fp32' or 'bf16'")
        buf_dt = torch.bfloat16 if (self.sync_dtype == "bf16" and device.type == "cuda") else torch.float32
        self.buf = torch.empty((self.total,), device=device, dtype=buf_dt)
        self._active_flags = torch.empty((len(self.params),), device=device, dtype=torch.int32)

    @torch.no_grad()
    def sync(self) -> None:
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        world = float(dist.get_world_size())
        flags_cpu = [0] * len(self.params)
        off = 0
        for idx, p in enumerate(self.params):
            n = int(p.numel())
            if p.grad is None:
                self.buf[off : off + n].zero_()
            else:
                flags_cpu[idx] = 1
                self.buf[off : off + n].copy_(p.grad.detach().reshape(-1).to(dtype=self.buf.dtype))
            off += n
        self._active_flags.copy_(torch.tensor(flags_cpu, dtype=torch.int32))
        work_buf = dist.all_reduce(self.buf, op=dist.ReduceOp.SUM, async_op=True)
        work_flg = dist.all_reduce(self._active_flags, op=dist.ReduceOp.MAX, async_op=True)
        work_flg.wait()
        active_any = self._active_flags.tolist()
        work_buf.wait()
        self.buf.div_(world)
        off = 0
        for idx, p in enumerate(self.params):
            n = int(p.numel())
            if active_any[idx] > 0:
                if p.grad is None:
                    p.grad = self.buf[off : off + n].view_as(p).to(dtype=p.dtype).clone()
                else:
                    p.grad.copy_(self.buf[off : off + n].view_as(p).to(dtype=p.grad.dtype))
            off += n

    def close(self) -> None:
        self.params.clear()
        self.buf = None
        self._active_flags = None


class AsyncBucketedGradSync:
    """Deadlock-proof overlapped bucketed NCCL gradient sync via `register_post_accumulate_grad_hook`.

    - Always-active trunk blocks (`dit.blocks.*`, ~82% of parameters) are grouped in reverse
      layer order into ~4-block buckets. Optional/conditional block params (such as
      `find_attn.find_gain`, which never participates when `query_phases=None`) are excluded
      from overlap buckets and routed to `tail_params` so 100% of trunk buckets reliably fire
      non-blocking `dist.all_reduce(..., async_op=True)` while earlier blocks are still running
      backward!
    - Conditional / organ parameters (`cond_bridge`, `scene_*`, `imprint3d_*`, `patch_*`, `edit_organ`,
      `find_gain`) are synced cleanly in one compact flat `all_reduce` inside `sync()` (zero deadlock
      risk even if a modality is dropped on one rank!).
    - Tracks per-parameter global activity (`ReduceOp.MAX`) so parameters with `p.grad is None`
      across ALL ranks stay strictly `p.grad = None` (never materialized as zero tensors!).
    """

    def __init__(
        self,
        all_params: Sequence[nn.Parameter],
        blocks_module: nn.ModuleList,
        device: torch.device,
        *,
        sync_dtype: str = "fp32",
        blocks_per_bucket: int = 4,
        exclude_name_substrings: Sequence[str] = ("find_gain",),
    ) -> None:
        self.all_params = list(all_params)
        self.device = device
        self.sync_dtype = str(sync_dtype).lower().strip()
        if self.sync_dtype not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported sync_dtype={sync_dtype!r}")
        self.buf_dt = torch.bfloat16 if (self.sync_dtype == "bf16" and device.type == "cuda") else torch.float32
        self._overlap_armed: bool = False
        self._hooks: List[Any] = []
        self.overlap_hits: int = 0
        self.fallback_hits: int = 0
        excl_sub = tuple(str(s) for s in exclude_name_substrings)

        # Partition always-active trunk block parameters into reverse-order buckets
        trunk_param_ids: set[int] = set()
        self.buckets: List[Dict[str, Any]] = []
        n_blocks = len(blocks_module)
        step_b = max(1, int(blocks_per_bucket))
        for start_hi in range(n_blocks, 0, -step_b):
            lo = max(0, start_hi - step_b)
            b_params: List[nn.Parameter] = []
            for bi in range(start_hi - 1, lo - 1, -1):
                for pname, p in blocks_module[bi].named_parameters():
                    if not p.requires_grad or id(p) in trunk_param_ids:
                        continue
                    if excl_sub and any(sub in pname for sub in excl_sub):
                        continue
                    trunk_param_ids.add(id(p))
                    b_params.append(p)
            if not b_params:
                continue
            b_total = sum(int(p.numel()) for p in b_params)
            offsets: Dict[int, Tuple[int, int]] = {}
            off = 0
            for p in b_params:
                n = int(p.numel())
                offsets[id(p)] = (off, n)
                off += n
            bkt = {
                "params": b_params,
                "offsets": offsets,
                "buf": torch.empty((b_total,), device=device, dtype=self.buf_dt),
                "ready": 0,
                "work": None,
                "launched": False,
                "overlapped": False,
            }
            self.buckets.append(bkt)

        # Remaining organ / readout / optional-block parameters synced via one small tail flat buffer
        self.tail_params = [p for p in self.all_params if id(p) not in trunk_param_ids]
        self.tail_total = sum(int(p.numel()) for p in self.tail_params)
        self.tail_buf = (
            torch.empty((self.tail_total,), device=device, dtype=self.buf_dt) if self.tail_total > 0 else None
        )
        self._flag_params: List[nn.Parameter] = [
            p for bkt in self.buckets for p in bkt["params"]
        ] + list(self.tail_params)
        self._active_flags = torch.empty((len(self._flag_params),), device=device, dtype=torch.int32)

        # Register post-accumulate hooks only when multi-GPU distributed is active
        if dist.is_initialized() and dist.get_world_size() > 1 and hasattr(nn.Parameter, "register_post_accumulate_grad_hook"):
            for bkt in self.buckets:
                for p in bkt["params"]:
                    def _make_hook(_bkt: Dict[str, Any]):
                        def _hook(param: torch.Tensor) -> None:
                            if not self._overlap_armed:
                                return
                            off, n = _bkt["offsets"][id(param)]
                            if param.grad is not None:
                                _bkt["buf"][off : off + n].copy_(param.grad.detach().reshape(-1).to(dtype=self.buf_dt))
                            else:
                                _bkt["buf"][off : off + n].zero_()
                            _bkt["ready"] += 1
                            if _bkt["ready"] == len(_bkt["params"]) and not _bkt["launched"]:
                                _bkt["launched"] = True
                                _bkt["overlapped"] = True
                                self.overlap_hits += 1
                                _bkt["work"] = dist.all_reduce(_bkt["buf"], op=dist.ReduceOp.SUM, async_op=True)
                        return _hook
                    self._hooks.append(p.register_post_accumulate_grad_hook(_make_hook(bkt)))

    def prepare_final_backward(self) -> None:
        """Arm overlapped async bucket all-reduces right before the final `loss_micro.backward()`."""
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        for bkt in self.buckets:
            bkt["ready"] = 0
            bkt["work"] = None
            bkt["launched"] = False
            bkt["overlapped"] = False
        self._overlap_armed = True

    @torch.no_grad()
    def sync(self) -> None:
        """Finish any in-flight trunk bucket all-reduces, sync tail organ params, and divide by world_size."""
        self._overlap_armed = False
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        world = float(dist.get_world_size())

        # Launch any trunk bucket that didn't auto-fire (safety guard -> deadlock impossible!)
        for bkt in self.buckets:
            if not bkt["launched"]:
                self.fallback_hits += 1
                for p in bkt["params"]:
                    off, n = bkt["offsets"][id(p)]
                    if p.grad is None:
                        bkt["buf"][off : off + n].zero_()
                    else:
                        bkt["buf"][off : off + n].copy_(p.grad.detach().reshape(-1).to(dtype=self.buf_dt))
                bkt["launched"] = True
                bkt["work"] = dist.all_reduce(bkt["buf"], op=dist.ReduceOp.SUM, async_op=True)

        # Launch tail organ/readout all-reduce + global activity mask concurrently while trunk buckets finish!
        tail_work = None
        if self.tail_buf is not None and self.tail_params:
            off = 0
            for p in self.tail_params:
                n = int(p.numel())
                if p.grad is None:
                    self.tail_buf[off : off + n].zero_()
                else:
                    self.tail_buf[off : off + n].copy_(p.grad.detach().reshape(-1).to(dtype=self.buf_dt))
                off += n
            tail_work = dist.all_reduce(self.tail_buf, op=dist.ReduceOp.SUM, async_op=True)

        flags_cpu = [1 if p.grad is not None else 0 for p in self._flag_params]
        self._active_flags.copy_(torch.tensor(flags_cpu, dtype=torch.int32))
        flags_work = dist.all_reduce(self._active_flags, op=dist.ReduceOp.MAX, async_op=True)
        flags_work.wait()
        active_any = self._active_flags.tolist()

        # Unpack trunk buckets as they complete (preserving p.grad = None if inactive across all ranks!)
        f_idx = 0
        for bkt in self.buckets:
            if bkt["work"] is not None:
                bkt["work"].wait()
                bkt["work"] = None
            bkt["buf"].div_(world)
            for p in bkt["params"]:
                if active_any[f_idx] > 0:
                    off, n = bkt["offsets"][id(p)]
                    if p.grad is None:
                        p.grad = bkt["buf"][off : off + n].view_as(p).to(dtype=p.dtype).clone()
                    else:
                        p.grad.copy_(bkt["buf"][off : off + n].view_as(p).to(dtype=p.grad.dtype))
                f_idx += 1

        # Unpack tail buffer (preserving p.grad = None for inactive organs like edit_organ on T2I / find_gain!)
        if tail_work is not None and self.tail_buf is not None:
            tail_work.wait()
            self.tail_buf.div_(world)
            off = 0
            for p in self.tail_params:
                n = int(p.numel())
                if active_any[f_idx] > 0:
                    if p.grad is None:
                        p.grad = self.tail_buf[off : off + n].view_as(p).to(dtype=p.dtype).clone()
                    else:
                        p.grad.copy_(self.tail_buf[off : off + n].view_as(p).to(dtype=p.grad.dtype))
                off += n
                f_idx += 1

    def close(self) -> None:
        """Remove C++ `post_accumulate_grad` hooks and release bucket buffers so Python GC can reclaim VRAM."""
        self._overlap_armed = False
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        for bkt in self.buckets:
            bkt["params"].clear()
            bkt["offsets"].clear()
            bkt["buf"] = None
            bkt["work"] = None
        self.buckets.clear()
        self.all_params.clear()
        self.tail_params.clear()
        self.tail_buf = None
        self._flag_params.clear()
        self._active_flags = None


def compile_dit_modules(dit: UnifiedFlowDiT, *, dynamic: bool = True, mode: str = "default") -> int:
    """In-place `module.compile(dynamic=True)` on DiT blocks, scene conditioners, and bridges.

    Preserves exact `state_dict()` keys (zero `_orig_mod.` prefix pollution!) and parameter identities.
    """
    compiled = 0
    for blk in dit.blocks:
        blk.compile(dynamic=dynamic, mode=mode)
        compiled += 1
    for sc in dit.scene_conditioners.values():
        sc.compile(dynamic=dynamic, mode=mode)
        compiled += 1
    if dit.cond_bridge is not None:
        dit.cond_bridge.compile(dynamic=dynamic, mode=mode)
        compiled += 1
    if dit.scene_encoder is not None:
        dit.scene_encoder.compile(dynamic=dynamic, mode=mode)
        compiled += 1
    return compiled


# --------------------------------------------------------------------------- Clean-Room Whole-Piece Model Builder

def build_chicken_run_dit(
    arch: str = "706m",
    *,
    flow_shift: float = 1.5,
    fast_sdpa: bool = True,
    device: torch.device = torch.device("cpu"),
) -> UnifiedFlowDiT:
    """Instantiate fresh clean-room `UnifiedFlowDiT` v2 with ALL organs wired from Step 1."""
    if arch not in ARCH_PRESETS:
        raise ValueError(f"Unknown arch={arch!r}; choose from {sorted(ARCH_PRESETS)}")
    p = ARCH_PRESETS[arch]
    L, D, H, imp_dim = int(p["layers"]), int(p["dim"]), int(p["heads"]), int(p["imp_dim"])

    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,   # FLUX.2 32-ch * 2x2 patch
        hidden_dim=D,
        cond_dim=2048,   # Qwen3.5-2B / Lucia 2B penultimate hidden dim
        num_layers=L,
        num_heads=H,
        mlp_ratio=4.0,
        rotary_kind="golden_irrational",
        rotary_theta=10000.0,
        layer_modes=None,  # alternating chordal / softmax
        find_layers=tuple(range(1, L, 2)),
        phase_pairs=16,
        init_find_gain=8.0,
        fast_sdpa=bool(fast_sdpa),
        flow_shift=float(flow_shift),
    )
    dit = UnifiedFlowDiT(cfg)

    # 1. Live Lucia 5-Facet Pentachoron SceneDoc Encoder + Even-Layer Scene Conditioning
    scene_cfg = LuciaSceneDocumentEncoderConfig(
        input_dim=2048,
        scene_dim=D,
        num_layers=2,
        num_heads=max(8, H // 2),
        mlp_ratio=2.0,
        use_facet_tokens=True,
    )
    dit.attach_scene_encoder(scene_cfg, layer_indices=tuple(range(0, L, 2)))

    # 2. Primary Conditioning Bridge + Scene Solidifier (2048 -> D -> 2048 residual)
    dit.attach_cond_bridge(
        bridge_dim=D,
        num_layers=2,
        num_heads=H,
        mlp_ratio=2.0,
        scene_fusion_dim=D,
    )

    # 3. Core 3D Imprint Organ (Muon-native 2D encoder + looseness-tapered injectors + fp32 spine head)
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            inner_dim=imp_dim,
            patch_size=2,
            encoder_layers=2,
            mlp_ratio=2.0,
            inject_early=True,
            mid_layer_idx=L // 2,
            late_layer_idx=(3 * L) // 4,
            with_subpredictor=True,
            use_looseness_taper=True,
            auto_attenuate_edges=True,
        ),
        dtype=torch.float32,
    )

    # 4. Scene <-> Blob Causal Bridge (matched exactly to imp_dim & scene_dim D!)
    dit.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(imprint3d_dim=imp_dim, scene_dim=D, num_heads=8),
        dtype=torch.float32,
    )

    dit.set_fast_sdpa(bool(fast_sdpa))
    return dit.to(device=device, dtype=torch.float32)


def load_resume_weights(dit: UnifiedFlowDiT, resume_ckpt: str, hf_token: Optional[str] = None) -> None:
    rs = str(resume_ckpt).strip()
    if "::" in rs and not Path(rs).is_file():
        from huggingface_hub import hf_hub_download
        repo_id, sub_path = rs.split("::", 1)
        rs = hf_hub_download(repo_id.strip(), sub_path.strip(), token=hf_token or None)
    raw_sd = st.load_file(rs, device="cpu")
    cleaned = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
    if "patch_in_p1.weight" in cleaned and not getattr(dit, "has_dual_patch_p1", False):
        lat_ch = int(cleaned["patch_in_p1.weight"].shape[1])
        dit.attach_dual_patch_p1(latent_channels=lat_ch, init_from_p2=False)
    missing, unexpected = dit.load_state_dict(cleaned, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Resume load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")


# --------------------------------------------------------------------------- Spatial Edit-Weighted Flow Loss

def build_edit_spatial_weight_map(
    edit_bbox: torch.Tensor,
    gh: int,
    gw: int,
    *,
    boost: float = 1.75,
) -> torch.Tensor:
    """Return mean-normalized `[B, gh*gw, 1]` spatial loss weights boosting localized edit foreground regions (zero CPU sync)."""
    B = int(edit_bbox.shape[0])
    dev = edit_bbox.device
    if float(boost) <= 1.0:
        return torch.ones((B, gh * gw, 1), device=dev, dtype=torch.float32)
    bb = edit_bbox.detach().to(device=dev, dtype=torch.float32)
    x0, y0, x1, y1 = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
    valid = (x1 > x0) & (y1 > y0)
    ix0 = torch.floor(x0 * float(gw)).long().clamp(0, gw - 1)
    ix1 = torch.maximum(ix0 + 1, torch.ceil(x1 * float(gw)).long().clamp(0, gw))
    iy0 = torch.floor(y0 * float(gh)).long().clamp(0, gh - 1)
    iy1 = torch.maximum(iy0 + 1, torch.ceil(y1 * float(gh)).long().clamp(0, gh))

    gx = torch.arange(gw, device=dev, dtype=torch.long).view(1, 1, gw)
    gy = torch.arange(gh, device=dev, dtype=torch.long).view(1, gh, 1)
    in_box = (
        valid[:, None, None]
        & (gx >= ix0[:, None, None])
        & (gx < ix1[:, None, None])
        & (gy >= iy0[:, None, None])
        & (gy < iy1[:, None, None])
    )
    ones = torch.ones((B, gh, gw), device=dev, dtype=torch.float32)
    w_map = torch.where(in_box, torch.full_like(ones, float(boost)), ones)
    mean_w = w_map.mean(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    w_map = torch.where(valid[:, None, None], w_map / mean_w, w_map)
    return w_map.reshape(B, gh * gw, 1)


def compute_weighted_highres_flow_loss(
    v_pred_tok: torch.Tensor,
    v_tgt_tok: torch.Tensor,
    t: torch.Tensor,
    gh: int,
    gw: int,
    *,
    spatial_weight: Optional[torch.Tensor] = None,
    channels: int = 32,
    patch_size: int = 2,
    x0_weight: float = 0.20,
    grad_weight: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict fp32 time- & edit-region-weighted velocity MSE + 2D spatial-gradient MSE."""
    vp = v_pred_tok.float()
    vt = v_tgt_tok.float()
    w_t = (1.0 + float(x0_weight) * (t.float() * t.float()))[:, None, None]
    if spatial_weight is not None:
        w_t = w_t * spatial_weight.float()
    l_vel = ((vp - vt).pow(2) * w_t).mean()

    if grad_weight > 0.0 and int(vp.shape[1]) == int(gh * gw):
        vp_4d = _unpatchify_4d(vp, gh, gw, channels=channels, patch_size=patch_size)
        vt_4d = _unpatchify_4d(vt, gh, gw, channels=channels, patch_size=patch_size)
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2).mean()
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2).mean()
        l_grad = 0.5 * (dx + dy)
        return l_vel + float(grad_weight) * l_grad, l_vel, l_grad
    return l_vel, l_vel, l_vel.new_zeros(())


# --------------------------------------------------------------------------- Step Schedule & Modality Dropout

FLAT_2D_NO_3D_SPINE_DATASETS: frozenset[str] = frozenset({"bw_lineart_apache_v2", "synth_glyph_cards_v2"})


def build_step_schedule_weights(
    store: ApacheMmapBucketStore,
    weights_preset: str = "base",
    *,
    strict_coverage: bool = True,
    allow_quarantined_nc: bool = False,
) -> Tuple[List[Tuple[str, str]], List[float]]:
    if str(weights_preset) not in WEIGHT_PRESETS:
        raise ValueError(f"Unknown weights_preset={weights_preset!r}; expected one of {sorted(WEIGHT_PRESETS.keys())}")
    w_table = WEIGHT_PRESETS[str(weights_preset)]
    cached_sources = sorted({sname for (_bname, sname), idx_list in store.index_by_bucket_source.items() if idx_list})
    quarantined_cached = [s for s in cached_sources if s in QUARANTINED_NON_COMMERCIAL_DATASETS]
    if quarantined_cached and not allow_quarantined_nc:
        raise RuntimeError(
            f"Quarantined non-commercial dataset(s) found in cached store: {quarantined_cached}! "
            f"Re-stage/re-cache without OmniEdit/Flickr2K (or explicitly pass allow_quarantined_nc=True for NC runs)."
        )
    unweighted = [s for s in cached_sources if float(w_table.get(s, 0.0)) <= 0.0]
    if strict_coverage and unweighted:
        raise RuntimeError(
            f"Weight preset {weights_preset!r} assigns 0% weight to cached dataset(s): {unweighted}! "
            f"Pass --weights-preset core_v2 (or add them to WEIGHT_PRESETS / --exclude-datasets)."
        )
    pairs: List[Tuple[str, str]] = []
    weights: List[float] = []
    for sname, sw in w_table.items():
        if not allow_quarantined_nc and sname in QUARANTINED_NON_COMMERCIAL_DATASETS:
            continue
        avail = store.available_source_buckets(sname)
        if not avail or sw <= 0.0:
            continue
        tot_s = float(sum(cnt for _, cnt in avail))
        for bname, cnt in avail:
            pairs.append((sname, bname))
            weights.append(sw * (float(cnt) / tot_s))
    if not pairs:
        raise RuntimeError("No cached buckets found in ApacheMmapBucketStore!")
    z = sum(weights)
    return pairs, [w / z for w in weights]


def prepare_chicken_microbatch_cpu(
    store: ApacheMmapBucketStore,
    source_name: str,
    bucket_name: str,
    batch_size: int,
    rng: random.Random,
    *,
    pin_memory: bool = False,
    modality_curriculum: str = "base",
) -> Dict[str, Any]:
    """Assemble homogeneous micro-batch on CPU with full modality dropout (Plain English / SceneDoc / 3D / CFG)."""
    raw = store.sample_batch(bucket_name, source_name, batch_size, rng)
    spec = raw["spec"]
    u_l0 = raw["u_l0"]
    u_l2 = raw["u_l2"]
    cm_l0 = raw.get("cm_l0", raw["cm_l2"])
    cm_l2 = raw["cm_l2"]
    edit_bb = raw["edit_bbox"].clone()
    cond = raw["cond"].clone()
    cmask = raw["cmask"].clone()
    sec_embs = raw["sec_embs"].clone()
    sec_roles = raw["sec_roles"].clone()
    sec_facets = raw["sec_facets"].clone()
    sec_provs = raw["sec_provs"].clone()
    sec_valid = raw["sec_valid"].clone()

    L_c = cond.shape[1]
    u_emb_trim = store.uncond_emb[0, :L_c]
    u_msk_trim = store.uncond_mask[0, :L_c]
    if u_emb_trim.shape[0] < L_c:
        pad = L_c - u_emb_trim.shape[0]
        u_emb_trim = F.pad(u_emb_trim, (0, 0, 0, pad))
        u_msk_trim = F.pad(u_msk_trim, (0, pad), value=False)

    # Modality Dropout Curricula:
    #   - base:       10% uncond, 35% Eng ONLY, 20% SceneDoc ONLY, 35% Dual
    #   - v11_polish: 10% uncond, 30% Eng ONLY, 30% SceneDoc ONLY (1.5x fine-attribute authority!), 30% Dual
    if str(modality_curriculum) == "v11_polish":
        t_eng_end, t_sdoc_end = 0.40, 0.70
    else:
        t_eng_end, t_sdoc_end = 0.45, 0.65

    is_flat_2d_src = str(source_name) in FLAT_2D_NO_3D_SPINE_DATASETS
    u_ins, cm_ins, looses, actives, facet_only, valid_spine = [], [], [], [], [], []
    for i in range(batch_size):
        depth_std = float(u_l0[i, 0].std().item())
        has_valid_3d = (not is_flat_2d_src) and (depth_std >= 0.06)
        r3d = rng.random()
        if not has_valid_3d:
            u_in, cm_in, loose, act = u_l0[i], cm_l0[i], 0.0, 0.0
        elif r3d < 0.10:
            u_in, cm_in, loose, act = u_l0[i], cm_l0[i], 0.0, 1.0
        elif r3d < 0.30:
            sig = rng.uniform(2.0, 4.5)
            u_in = coarsen_undertone_to_soft_blob(u_l0[i], sigma=sig)
            cm_in = cm_l0[i]
            loose = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
            act = 1.0
        elif r3d < 0.60:
            u_in, cm_in, loose, act = u_l2[i], cm_l2[i], rng.uniform(0.60, 0.85), 1.0
        else:
            u_in, cm_in, loose, act = u_l0[i], cm_l0[i], 0.0, 0.0

        rtxt = rng.random()
        if rtxt < 0.10:
            # Pure unconditional CFG step (zero text, zero SceneDoc, zero 3D, uniform spatial weight!)
            cond[i].copy_(u_emb_trim)
            cmask[i].copy_(u_msk_trim)
            sec_valid[i].zero_()
            edit_bb[i].zero_()
            act = 0.0
            f_only = False
        elif rtxt < t_eng_end:
            # Plain English ONLY (exact 0.0 SceneDoc skip so raw English works effortlessly!)
            sec_valid[i].zero_()
            f_only = False
        elif rtxt < t_sdoc_end and bool(sec_valid[i].any()):
            # SceneDoc ONLY (primary English dropped -> forces ZeroBorn scene blocks & solidifier wide open!)
            cond[i].copy_(u_emb_trim)
            cmask[i].copy_(u_msk_trim)
            f_only = rng.random() < 0.30
        else:
            # Dual Plain English + Lucia 5-Facet Pentachoron SceneDoc active (30% facet-only to sharpen 5 vertices!)
            f_only = rng.random() < 0.30

        u_ins.append(u_in)
        cm_ins.append(cm_in)
        looses.append(loose)
        actives.append(act)
        facet_only.append(f_only)
        valid_spine.append(has_valid_3d)

    out: Dict[str, Any] = {
        "spec": spec,
        "x0": raw["latents"],
        "cond": cond,
        "cmask": cmask,
        "sec_embs": sec_embs,
        "sec_roles": sec_roles,
        "sec_facets": sec_facets,
        "sec_provs": sec_provs,
        "sec_valid": sec_valid,
        "facet_only": torch.tensor(facet_only, dtype=torch.bool),
        "u_in": torch.stack(u_ins, dim=0),
        "u_gt": u_l0,
        "cm_in": torch.stack(cm_ins, dim=0),
        "cm_l2": cm_l2,
        "valid_3d_spine": torch.tensor(valid_spine, dtype=torch.bool),
        "edit_bbox": edit_bb,
        "loose": torch.tensor(looses, dtype=torch.float32),
        "active": torch.tensor(actives, dtype=torch.float32),
    }
    if pin_memory:
        for k, v in out.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.pin_memory()
    return out


def _move_microbatch_to_device(cpu_batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    return {
        "spec": cpu_batch["spec"],
        "x0": cpu_batch["x0"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cond": cpu_batch["cond"].to(device=device, dtype=cond_dt, non_blocking=True),
        "cmask": cpu_batch["cmask"].to(device=device, non_blocking=True),
        "sec_embs": cpu_batch["sec_embs"].to(device=device, dtype=cond_dt, non_blocking=True),
        "sec_roles": cpu_batch["sec_roles"].to(device=device, non_blocking=True),
        "sec_facets": cpu_batch["sec_facets"].to(device=device, non_blocking=True),
        "sec_provs": cpu_batch["sec_provs"].to(device=device, non_blocking=True),
        "sec_valid": cpu_batch["sec_valid"].to(device=device, non_blocking=True),
        "facet_only": cpu_batch["facet_only"].to(device=device, non_blocking=True),
        "u_in": cpu_batch["u_in"].to(device=device, dtype=torch.float32, non_blocking=True),
        "u_gt": cpu_batch["u_gt"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cm_in": cpu_batch["cm_in"].to(device=device, dtype=torch.long, non_blocking=True),
        "cm_l2": cpu_batch["cm_l2"].to(device=device, dtype=torch.long, non_blocking=True),
        "valid_3d_spine": cpu_batch["valid_3d_spine"].to(device=device, non_blocking=True),
        "edit_bbox": cpu_batch["edit_bbox"].to(device=device, dtype=torch.float32, non_blocking=True),
        "loose": cpu_batch["loose"].to(device=device, dtype=torch.float32, non_blocking=True),
        "active": cpu_batch["active"].to(device=device, dtype=torch.float32, non_blocking=True),
    }


def prepare_chicken_microbatch(
    store: ApacheMmapBucketStore,
    source_name: str,
    bucket_name: str,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
    *,
    modality_curriculum: str = "base",
) -> Dict[str, Any]:
    """Assemble homogeneous micro-batch with full modality dropout (Plain English / SceneDoc / 3D / CFG)."""
    cpu_b = prepare_chicken_microbatch_cpu(
        store,
        source_name,
        bucket_name,
        batch_size,
        rng,
        pin_memory=(device.type == "cuda"),
        modality_curriculum=modality_curriculum,
    )
    return _move_microbatch_to_device(cpu_b, device)


class _MicrobatchPrefetcher:
    """Deterministic 1-thread CPU prefetch queue keeping GPUs 100% fed across multi-aspect buckets."""

    def __init__(
        self,
        store: ApacheMmapBucketStore,
        plan: Sequence[Tuple[str, str]],
        batch_size: int,
        rng: random.Random,
        device: torch.device,
        *,
        enabled: bool = True,
        lookahead: int = 2,
        modality_curriculum: str = "base",
    ) -> None:
        self.store = store
        self.plan = list(plan)
        self.batch_size = int(batch_size)
        self.rng = rng
        self.device = device
        self.enabled = bool(enabled)
        self.modality_curriculum = str(modality_curriculum)
        self.pin = device.type == "cuda"
        self._idx = 0
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if self.enabled else None
        )
        self._q: collections.deque = collections.deque()
        if self._pool is not None:
            for _ in range(min(int(lookahead), len(self.plan))):
                self._submit_next()

    def _submit_next(self) -> None:
        if self._pool is None or self._idx >= len(self.plan):
            return
        src_name, bkt_name = self.plan[self._idx]
        self._idx += 1
        fut = self._pool.submit(
            prepare_chicken_microbatch_cpu,
            self.store,
            src_name,
            bkt_name,
            self.batch_size,
            self.rng,
            pin_memory=self.pin,
            modality_curriculum=self.modality_curriculum,
        )
        self._q.append((src_name, bkt_name, fut))

    def next_batch(self) -> Tuple[str, str, Dict[str, Any]]:
        if self._pool is None:
            src_name, bkt_name = self.plan[self._idx]
            self._idx += 1
            return src_name, bkt_name, prepare_chicken_microbatch(
                self.store,
                src_name,
                bkt_name,
                self.batch_size,
                self.rng,
                self.device,
                modality_curriculum=self.modality_curriculum,
            )
        src_name, bkt_name, fut = self._q.popleft()
        self._submit_next()
        return src_name, bkt_name, _move_microbatch_to_device(fut.result(), self.device)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


# --------------------------------------------------------------------------- Multi-Aspect Raw Uncensored ODE Eval

@torch.no_grad()
def sample_chicken_ode(
    dit: UnifiedFlowDiT,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: Optional[torch.Tensor],
    uncond_mask: Optional[torch.Tensor],
    *,
    scene_cond: Optional[torch.Tensor] = None,
    scene_mask: Optional[torch.Tensor] = None,
    scene_global: Optional[torch.Tensor] = None,
    lat_h: int = 32,
    lat_w: int = 32,
    undertone: Optional[torch.Tensor] = None,
    cluster_map: Optional[torch.Tensor] = None,
    looseness: float = 0.72,
    imprint3d_scale: float = 1.0,
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 1.5,
    seed: int = 7700,
    batch_size: int = 4,
    method: str = "midpoint",
    use_static_cache: bool = True,
    batch_cfg: bool = True,
    neg_cond: Optional[torch.Tensor] = None,
    neg_valid_mask: Optional[torch.Tensor] = None,
    neg_scene_cond: Optional[torch.Tensor] = None,
    neg_scene_valid_mask: Optional[torch.Tensor] = None,
    neg_scene_global: Optional[torch.Tensor] = None,
    neg_scale: Optional[float] = None,
    guidance_mode: str = "standard",
    apg_eta: float = 0.0,
    apg_neg_eta: Optional[float] = None,
    apg_norm_cap: float = 2.5,
    apg_momentum: float = 0.0,
    cfg_zero_star: bool = False,
    cfg_zero_init_t: float = 1.0,
    cfg_interval: Optional[Tuple[float, float]] = None,
    patch_size: Optional[int] = None,
    p1_switch_t: Optional[float] = None,
) -> torch.Tensor:
    device = cond.device
    N = cond.shape[0]
    outs: List[torch.Tensor] = []
    use_ac = device.type == "cuda"

    def _slice_or_expand(t: Optional[torch.Tensor], s: int, e: int, B: int) -> Optional[torch.Tensor]:
        if t is None:
            return None
        if t.shape[0] == 1:
            return t.expand((B,) + t.shape[1:])
        return t[s:e]

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb, cm = cond[start:end], cond_mask[start:end]
        sc_b = _slice_or_expand(scene_cond, start, end, B)
        sm_b = _slice_or_expand(scene_mask, start, end, B)
        sg_b = _slice_or_expand(scene_global, start, end, B)
        ub = _slice_or_expand(undertone, start, end, B) if (undertone is not None and float(imprint3d_scale) != 0.0) else None
        clb = _slice_or_expand(cluster_map, start, end, B) if (cluster_map is not None and ub is not None) else None
        uc = _slice_or_expand(uncond, start, end, B)
        um = _slice_or_expand(uncond_mask, start, end, B)
        nc = _slice_or_expand(neg_cond, start, end, B)
        nm = _slice_or_expand(neg_valid_mask, start, end, B)
        nsc = _slice_or_expand(neg_scene_cond, start, end, B)
        nsm = _slice_or_expand(neg_scene_valid_mask, start, end, B)
        nsg = _slice_or_expand(neg_scene_global, start, end, B)

        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32))
        x0_noise = torch.cat(x_list, dim=0)
        eff_p_in = 1 if (patch_size is not None and int(patch_size) == 1 and p1_switch_t is None) else 2
        x_tok, gh, gw = _patchify_4d(x0_noise, eff_p_in)

        cfg_kw: Dict[str, Any] = {}
        if patch_size is not None:
            cfg_kw["patch_size"] = int(patch_size)
        if p1_switch_t is not None:
            cfg_kw["p1_switch_t"] = float(p1_switch_t)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            z_tok = dit.cfg_sample(
                noise=x_tok,
                height=gh,
                width=gw,
                steps=int(steps),
                power=1.0,
                method=str(method),
                cfg_scale=float(cfg),
                flow_shift=float(shift),
                cond=cb,
                cond_valid_mask=cm,
                uncond=uc,
                uncond_valid_mask=um,
                scene_cond=sc_b,
                scene_valid_mask=sm_b,
                scene_global=sg_b,
                scene_scale=(1.0 if sc_b is not None else 0.0),
                imprint3d_undertone=ub,
                imprint3d_looseness=float(looseness),
                imprint3d_scale=(float(imprint3d_scale) if ub is not None else 0.0),
                imprint3d_token_cluster_map=clb,
                scene_blob_coop_scale=(1.0 if ub is not None else 0.0),
                neg_cond=nc,
                neg_valid_mask=nm,
                neg_scene_cond=nsc,
                neg_scene_valid_mask=nsm,
                neg_scene_global=nsg,
                neg_scale=neg_scale,
                guidance_mode=str(guidance_mode),
                apg_eta=float(apg_eta),
                apg_neg_eta=apg_neg_eta,
                apg_norm_cap=float(apg_norm_cap),
                apg_momentum=float(apg_momentum),
                cfg_zero_star=bool(cfg_zero_star),
                cfg_zero_init_t=float(cfg_zero_init_t),
                cfg_interval=cfg_interval,
                batch_cfg=bool(batch_cfg),
                use_static_cache=bool(use_static_cache),
                **cfg_kw,
            )
        x_out = _unpatchify_4d(z_tok.float(), gh, gw, channels=32, patch_size=eff_p_in)
        outs.append(x_out.cpu())
    return torch.cat(outs, dim=0)


def _make_contact_sheet(
    rows_imgs: Sequence[Sequence[Tuple[Image.Image, str]]],
    title: str,
    tile_size: int = 256,
) -> Image.Image:
    n_rows = len(rows_imgs)
    n_cols = max(len(r) for r in rows_imgs)
    pad = 8
    lbl_h = 22
    hdr_h = 34
    W = pad + n_cols * (tile_size + pad)
    H = hdr_h + pad + n_rows * (tile_size + lbl_h + pad)
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(235, 240, 248))
    for ri, row in enumerate(rows_imgs):
        y0 = hdr_h + pad + ri * (tile_size + lbl_h + pad)
        for ci, (im, lbl) in enumerate(row):
            x0 = pad + ci * (tile_size + pad)
            tile = ImageOps.contain(im.convert("RGB"), (tile_size, tile_size))
            ox = x0 + (tile_size - tile.width) // 2
            oy = y0 + (tile_size - tile.height) // 2
            canvas.paste(tile, (ox, oy))
            draw.text((x0 + 2, y0 + tile_size + 3), lbl[:38], fill=(200, 208, 220))
    return canvas


FLAGSHIP_SHOWCASE_PROMPTS: Tuple[Dict[str, str], ...] = (
    {
        "tag": "pet_bus",
        "label": "The Pet Bus (Storybook)",
        "prompt": (
            "A whimsical storybook illustration of a cheerful bright yellow and coral-red vintage city bus "
            "packed happily with adorable fluffy dogs, smiling cats, little teddy bears, and floppy-eared bunnies "
            "peeking and waving out every window, parked along a sunlit flower-lined lane under crisp blue skies."
        ),
        "doc_text": (
            "see: cheerful yellow and coral-red vintage city bus filled with dogs, cats, teddy bears, and bunnies peeking from windows\n"
            "form: glossy rounded bus bodywork with bright open windows, expressive fluffy animal faces and paws waving\n"
            "place: three-quarter front view centered on a flower-lined cobblestone lane with soft green trees behind\n"
            "light: bright cheerful morning sunlight casting crisp clean shadows across the pavement\n"
            "colour: vibrant golden yellow, warm coral red, lush emerald foliage, clear cerulean sky\n"
            "mood: joyful, charming, heartwarming storybook adventure\n"
            "check: distinct adorable dogs, cats, bears, and bunnies visible across multiple bus windows"
        ),
    },
    {
        "tag": "editorial_portrait",
        "label": "Editorial Adult Portrait",
        "prompt": (
            "An editorial studio portrait photograph of a confident adult woman in her thirties wearing a tailored "
            "emerald wool coat over a cream turtleneck, relaxed natural hands resting on a wooden chair back, "
            "warm sunlit loft studio with crisp skin texture and catchlights in her eyes."
        ),
        "doc_text": (
            "see: adult woman in her thirties wearing a tailored emerald wool coat over a cream knit turtleneck\n"
            "form: natural anatomical proportions, crisp facial features, relaxed five-fingered hands resting on a walnut chair back\n"
            "place: medium portrait slightly off-center in a sunlit loft studio with textured plaster wall behind\n"
            "light: soft golden key light from tall side window, gentle fill, shallow 85mm f/2.0 depth of field\n"
            "colour: deep emerald wool, warm ivory knit, natural skin tones, soft honey sunlight\n"
            "mood: poised, authentic, quiet editorial confidence\n"
            "check: two natural arms and clean five-fingered hands with sharp eye catchlights"
        ),
    },
    {
        "tag": "brutalist_courtyard",
        "label": "Brutalist Courtyard",
        "prompt": (
            "Architectural photography of a sunlit brutalist concrete museum courtyard with crisp geometric arches, "
            "a still dark reflecting pool mirroring the sky, and a single olive tree casting sharp diagonal shadows."
        ),
        "doc_text": (
            "see: raw board-formed concrete museum courtyard with bold geometric arches, dark reflecting pool, and single olive tree\n"
            "form: razor-straight architectural verticals, repeating semi-circular arches, glassy rectangular water basin\n"
            "place: symmetrical wide-angle architectural view framing the central pool leading toward the colonnade\n"
            "light: late afternoon raking sunlight creating sharp diagonal shadows and luminous warm highlights\n"
            "colour: warm pale limestone grey, slate water reflection, silver-green olive foliage, cobalt sky\n"
            "mood: serene, monumental, quiet architectural contemplation\n"
            "check: crisp straight perspectives, clean mirror reflection in the pool, single olive tree"
        ),
    },
    {
        "tag": "ceramic_still_life",
        "label": "Ceramic Teapot Still Life",
        "prompt": (
            "A fine-art tabletop still life photograph of a handmade speckled indigo ceramic teapot, two matching cups, "
            "and sliced blood oranges arranged on a weathered walnut table beside a sunlit linen curtain."
        ),
        "doc_text": (
            "see: handmade speckled indigo ceramic teapot, two matching cups, and sliced blood oranges on a dark walnut table\n"
            "form: rounded hand-thrown stoneware curves, glistening segmented citrus slices, soft woven linen curtain folds\n"
            "place: tabletop rule-of-thirds arrangement centered on weathered wood planks with airy window curtain on the left\n"
            "light: warm diffused window light grazing across the glaze with crisp specular highlights\n"
            "colour: deep speckled indigo blue, ruby blood-orange flesh, rich dark walnut brown, ivory linen\n"
            "mood: cozy, tactile, peaceful afternoon calm\n"
            "check: intact teapot spout and handle, two matching teacups, vibrant cut blood oranges"
        ),
    },
    {
        "tag": "anime_library",
        "label": "Anime Lantern Library",
        "prompt": (
            "A high-detail anime illustration of a young adult mage scholar with silver braided hair and amber glasses "
            "reading an open glowing brass-bound grimoire inside a towering wooden library lit by floating warm lanterns."
        ),
        "doc_text": (
            "see: silver-haired adult anime scholar wearing amber round glasses and navy cloak reading an open glowing grimoire\n"
            "form: crisp anime linework, long silver braid, ornate brass-bound pages, towering arched bookshelves\n"
            "place: medium three-quarter shot seated at a carved mahogany desk with spiraling library balconies behind\n"
            "light: warm golden lantern glow illuminating her face against cool twilight indigo shadows\n"
            "colour: luminous amber gold, silver hair, deep navy velvet, rich mahogany wood\n"
            "mood: wondrous, studious, enchanting fantasy warmth\n"
            "check: clean expressive anime eyes behind round glasses, floating warm lanterns, crisp open book"
        ),
    },
    {
        "tag": "coastal_lighthouse",
        "label": "Golden-Hour Lighthouse",
        "prompt": (
            "A dramatic landscape photograph of a whitewashed stone coastal lighthouse perched on rugged basalt cliffs "
            "above turquoise crashing ocean waves during golden sunset with glowing cumulus clouds."
        ),
        "doc_text": (
            "see: whitewashed stone lighthouse with crimson lantern dome standing on dark basalt sea cliffs above crashing waves\n"
            "form: cylindrical masonry tower, jagged dark volcanic cliffs, swirling white ocean foam below\n"
            "place: dramatic wide coastal panorama with the lighthouse anchored on the right headland overlooking the sea\n"
            "light: glowing amber sunset grazing the cliff edges and clouds with deep cool shadows in the wave troughs\n"
            "colour: warm sunset gold, whitewashed stone, crimson dome, turquoise and deep teal ocean surf\n"
            "mood: majestic, windswept, cinematic coastal awe\n"
            "check: upright crisp lighthouse tower on rugged cliff edge above natural breaking surf"
        ),
    },
    {
        "tag": "bakery_sign_text",
        "label": "Rendered Text Signboard",
        "prompt": (
            "A warm sunlit street photograph of a cozy artisan corner bakery storefront with a deep forest-green "
            "wooden signboard above the window displaying crisp hand-painted gold serif lettering that reads "
            "\"SUNRISE BAKERY\", flower boxes under the glass, and fresh loaves visible inside."
        ),
        "doc_text": (
            "see: cozy forest-green wooden bakery storefront with a clear gold-lettered sign reading \"SUNRISE BAKERY\" above glass display windows\n"
            "form: crisp hand-painted gold serif typography centered cleanly on a dark green signboard, timber window frames, hanging flower boxes\n"
            "place: eye-level street view centered on the storefront facade and signboard with cobblestone sidewalk below\n"
            "light: warm morning sunlight grazing the wooden fascia and brass lettering with soft awning shadow\n"
            "colour: deep forest green timber, burnished gold lettering, warm golden bread crusts, cream brick\n"
            "mood: inviting, artisanal, crisp neighborhood charm\n"
            "check: exact legible spelling \"SUNRISE BAKERY\" with clean straight letters and no garbled extra text"
        ),
    },
)


def select_stratified_eval_rows(eval_rows: Sequence[Dict[str, Any]], k: int = 6) -> List[Dict[str, Any]]:
    """Select up to `k` held-out val rows stratified across distinct datasets for broad domain visibility."""
    by_ds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in eval_rows:
        by_ds[str(r.get("dataset") or "unknown")].append(r)
    # Deterministic priority order showing anime, cartoon, 3D, text, real photos, and humans/fashion
    pref_order = [
        "z_anime_distill8_v2",
        "z_cartoon_saturday_v2",
        "arb_objaverse_cc0_v2",
        "z_text_scenes_v2",
        "pxhere_cc0_v2",
        "qwen_deepfashion_fused",
        "z_anime_clear_v2",
        "infinigen_3d_v2",
        "qwen_synth_characters_fused",
        "sdxl_qwen_phase0",
        "megalith_cc0_v2",
        "pd12m_modern_w2",
        "pd12m_highres",
        "apply_texture_qwen",
    ]
    ds_keys = [d for d in pref_order if d in by_ds] + sorted(d for d in by_ds if d not in pref_order)
    picked: List[Dict[str, Any]] = []
    idx_map = {d: 0 for d in ds_keys}
    while len(picked) < int(k) and ds_keys:
        progressed = False
        for d in ds_keys:
            if idx_map[d] < len(by_ds[d]):
                picked.append(by_ds[d][idx_map[d]])
                idx_map[d] += 1
                progressed = True
                if len(picked) >= int(k):
                    break
        if not progressed:
            break
    return picked


def _build_active_dataset_metadata(allow_cc_by: bool, excl_ds: Sequence[str]) -> Tuple[List[str], str]:
    excl_set = {str(s).strip() for s in excl_ds if str(s).strip()}
    active = [d for d in APACHE_BASE_DATASETS if d not in excl_set]
    if allow_cc_by:
        from lucia_flow_exp.chicken_run.corpus import CC_BY_EXTRA_DATASETS
        active += [d for d in CC_BY_EXTRA_DATASETS if d not in excl_set]
    excl_note = f" (excluded: {', '.join(sorted(excl_set))})" if excl_set else ""
    tier_desc = "Apache-2.0 / MIT / CC0-CDLA + CC-BY" if allow_cc_by else "zero-attribution Apache-2.0 / MIT / CC0-CDLA"
    note = (
        f"Clean-room Apache-2.0 foundation weights trained from random initialization exclusively on "
        f"{tier_desc} datasets ({', '.join(active)}){excl_note} with Apache-2.0 FLUX.2-klein-4B VAE, "
        f"Qwen3.5-2B + Lucia 2B, and Depth-Anything-V2-Small."
    )
    return active, note


@torch.no_grad()
def run_stage_visual_eval(
    dit: UnifiedFlowDiT,
    eval_rows: Sequence[Dict[str, Any]],
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
    *,
    stage: str,
    out_dir: Path,
    device: torch.device,
    cfg_single: float = 5.0,
    cfg_dual: float = 5.0,
    eval_method: str = "dpm2m",
    eval_steps: int = 20,
    eval_neg_check: bool = True,
) -> Dict[str, Any]:
    """Generate raw uncensored held-out val + zero-shot Pet Bus flagship showcase sheets (Rank 0 only)."""
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import (
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForDepthEstimation,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    dit.eval()
    eval_pick = select_stratified_eval_rows(eval_rows, k=6)
    if not eval_pick:
        return {"eval_count": 0}
    spec_sq = STAGE_BUCKETS[stage][0]  # square bucket for clean visual grid
    W, H = spec_sq.width, spec_sq.height
    lat_h, lat_w = spec_sq.lat_h, spec_sq.lat_w

    # Load GT RGBs from packed volume Parquets
    reader = _ParquetImageReader()
    gt_pils = [reader.read_rgb(r["pq"], r["row"], r["col"], W, H) for r in eval_pick]
    reader.close()

    # Depth-Anything-V2-Small for GT undertones & L2 blobs
    da_id = "depth-anything/Depth-Anything-V2-Small-hf"
    da_proc = AutoImageProcessor.from_pretrained(da_id)
    da_mod = AutoModelForDepthEstimation.from_pretrained(da_id).to(device).eval()
    inp = da_proc(images=gt_pils, return_tensors="pt").to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = da_mod(**inp).predicted_depth
    d_r = F.interpolate(pred.float().unsqueeze(1), size=(lat_h, lat_w), mode="bilinear", align_corners=False)[:, 0]
    flat = d_r.reshape(d_r.shape[0], -1)
    lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
    hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
    d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)
    u_l0_list, cm_l0_list, u_l2_list, cm_l2_list = [], [], [], []
    for bi in range(len(gt_pils)):
        bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=lat_h, out_w=lat_w, patch_size=2)
        bu2, _ = fit_primitive_blobs_from_masks_and_depth(
            d_norm[bi].cpu(), None, out_h=lat_h, out_w=lat_w, patch_size=2, max_instances=MAX_CLUSTERS, shape_policy="random", seed=900 + bi
        )
        u_l0_list.append(bu0.undertone.float())
        cm_l0_list.append(bu0.token_cluster_map.clamp(0, MAX_CLUSTERS).long())
        u_l2_list.append(bu2.undertone.float())
        cm_l2_list.append(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).long())
    u_l0 = torch.stack(u_l0_list, dim=0).to(device)
    cm_l0 = torch.stack(cm_l0_list, dim=0).to(device)
    u_l2 = torch.stack(u_l2_list, dim=0).to(device)
    cm_l2 = torch.stack(cm_l2_list, dim=0).to(device)
    del da_mod, da_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Encode Primary English & Lucia SceneDoc via Lucia 2B (shared for Val Eval + Flagship Pet Bus Showcase!)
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
    lm = getattr(inner, "language_model", inner).to(device).eval()

    def _encode_prompts_and_docs(
        prompts: Sequence[str],
        doc_texts: Sequence[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_x = tok(list(prompts), padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids_x, am_x = enc_x["input_ids"].to(device), enc_x["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            cond_x = lm(input_ids=ids_x, attention_mask=am_x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        cmask_x = am_x.bool()
        N_x = len(prompts)
        se = torch.zeros((N_x, MAX_SCENE_SECTIONS, 2048), dtype=torch.bfloat16, device=device)
        sr = torch.zeros((N_x, MAX_SCENE_SECTIONS), dtype=torch.long, device=device)
        sf = torch.zeros((N_x, MAX_SCENE_SECTIONS), dtype=torch.long, device=device)
        sp = torch.full((N_x, MAX_SCENE_SECTIONS), PROVENANCE_TO_ID["unknown"], dtype=torch.long, device=device)
        sv = torch.zeros((N_x, MAX_SCENE_SECTIONS), dtype=torch.bool, device=device)
        for bi, raw_d in enumerate(doc_texts):
            if not (raw_d and raw_d.strip()):
                continue
            doc = parse_lucia_document(raw_d, depth="deep")
            rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
            enc_d = tok([rtxt if rtxt.strip() else "see: scene"], truncation=True, max_length=MAX_DOC_TOKENS, return_offsets_mapping=True, return_tensors="pt")
            offs = enc_d.pop("offset_mapping")[0].tolist()
            id_d, am_d = enc_d["input_ids"].to(device), enc_d["attention_mask"].to(device)
            with torch.autocast("cuda", enabled=False):
                hd = lm(input_ids=id_d, attention_mask=am_d, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2][0].float()
            vlen = int(am_d[0].sum().item())
            for si, (sec, c0, c1) in enumerate(spans[:MAX_SCENE_SECTIONS]):
                if sec.provenance == "unknown":
                    continue
                t_idxs = [ti for ti in range(vlen) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0) and (offs[ti][0] < c1)]
                if not t_idxs:
                    continue
                sp_h = hd[t_idxs]
                se[bi, si] = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
                sr[bi, si] = int(sec.role_id)
                sf[bi, si] = int(sec.facet_id)
                sp[bi, si] = int(sec.provenance_id)
                sv[bi, si] = True
        return cond_x, cmask_x, se, sr, sf, sp, sv

    enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
    ids_u, am_u = enc_u["input_ids"].to(device), enc_u["attention_mask"].to(device)
    with torch.autocast("cuda", enabled=False):
        uncond_e = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
    uncond_m = am_u.bool()
    uncond_e = uncond_e * uncond_m.unsqueeze(-1).to(uncond_e.dtype)

    N_ev = len(eval_pick)
    cond_p, cmask_p, s_embs, s_roles, s_facets, s_provs, s_valid = _encode_prompts_and_docs(
        [r["prompt"] for r in eval_pick],
        [r.get("doc_text") or "" for r in eval_pick],
    )
    sh_cond, sh_cmask, sh_se, sh_sr, sh_sf, sh_sp, sh_sv = _encode_prompts_and_docs(
        [p["prompt"] for p in FLAGSHIP_SHOWCASE_PROMPTS],
        [p["doc_text"] for p in FLAGSHIP_SHOWCASE_PROMPTS],
    )
    neg_cond_1, neg_cmask_1 = None, None
    if eval_neg_check:
        enc_n = tok(
            ["photorealistic photograph, dark muted shadows, gloomy monochrome"],
            padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt",
        )
        ids_n, am_n = enc_n["input_ids"].to(device), enc_n["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            neg_cond_1 = lm(input_ids=ids_n, attention_mask=am_n, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        neg_cmask_1 = am_n.bool()

    del lm, bm, inner, tok
    gc.collect()
    torch.cuda.empty_cache()

    # Encode SceneDoc tokens via trained LuciaSceneDocumentEncoder
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        sc_enc = dit.scene_encoder(s_embs, s_roles, s_facets, s_provs, s_valid)
        sh_sc_enc = dit.scene_encoder(sh_se, sh_sr, sh_sf, sh_sp, sh_sv)

    sh = float(spec_sq.flow_shift)
    m_ev = str(eval_method)
    st_ev = int(eval_steps)
    lat_bare = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_single), shift=sh,
        method=m_ev, steps=st_ev, seed=7100,
    )
    lat_sdoc_only = sample_chicken_ode(
        dit,
        uncond_e.expand(N_ev, -1, -1), uncond_m.expand(N_ev, -1),
        uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_single), shift=sh,
        method=m_ev, steps=st_ev, seed=7100,
    )
    lat_sdoc = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_dual), shift=sh,
        method=m_ev, steps=st_ev, seed=7100,
    )
    lat_l2 = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, undertone=u_l2, cluster_map=cm_l2, looseness=0.72, imprint3d_scale=1.0,
        cfg=float(cfg_dual), shift=sh, method=m_ev, steps=st_ev, seed=7100,
    )
    lat_l0 = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, undertone=u_l0, cluster_map=cm_l0, looseness=0.0, imprint3d_scale=1.0,
        cfg=float(cfg_dual), shift=sh, method=m_ev, steps=st_ev, seed=7100,
    )

    # Zero-Shot Flagship Showcase (led by Phil's signature Pet Bus + Rendered Text Signboard!)
    sh_bare_a = sample_chicken_ode(
        dit, sh_cond, sh_cmask, uncond_e, uncond_m,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_single), shift=sh,
        method=m_ev, steps=st_ev, seed=9100,
    )
    sh_bare_b = sample_chicken_ode(
        dit, sh_cond, sh_cmask, uncond_e, uncond_m,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_single), shift=sh,
        method=m_ev, steps=st_ev, seed=9200,
    )
    sh_sdoc_a = sample_chicken_ode(
        dit, sh_cond, sh_cmask, uncond_e, uncond_m,
        scene_cond=sh_sc_enc.scene_tokens, scene_mask=sh_sc_enc.scene_mask, scene_global=sh_sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_dual), shift=sh,
        method=m_ev, steps=st_ev, seed=9100,
    )
    sh_sdoc_b = sample_chicken_ode(
        dit, sh_cond, sh_cmask, uncond_e, uncond_m,
        scene_cond=sh_sc_enc.scene_tokens, scene_mask=sh_sc_enc.scene_mask, scene_global=sh_sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_dual), shift=sh,
        method=m_ev, steps=st_ev, seed=9200,
    )

    neg_delta_l1: Optional[float] = None
    if eval_neg_check and neg_cond_1 is not None and neg_cmask_1 is not None:
        sh_neg_0 = sample_chicken_ode(
            dit, sh_cond[:1], sh_cmask[:1], uncond_e, uncond_m,
            lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, cfg=float(cfg_single), shift=sh,
            method=m_ev, steps=st_ev, seed=9100,
            neg_cond=neg_cond_1, neg_valid_mask=neg_cmask_1,
            neg_scale=2.0, guidance_mode="apg", apg_neg_eta=0.5,
        )
        neg_delta_l1 = float((sh_neg_0[0] - sh_bare_a[0]).abs().mean().item())

    # Decode via FLUX.2 VAE fp32 + measure Blind RGB 3D Spine on real GT latents!
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    m32 = mean_32.to(device).view(1, 32, 1, 1)
    s32 = std_32.to(device).view(1, 32, 1, 1)

    def _decode(z_norm: torch.Tensor) -> List[Image.Image]:
        z = z_norm.to(device=device, dtype=torch.float32) * s32 + m32
        imgs: List[Image.Image] = []
        for i in range(z.shape[0]):
            x = vae.decode(z[i : i + 1]).sample.float().clamp(-1.0, 1.0)
            u8 = ((x[0].permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255.0).round().clip(0, 255).astype(np.uint8)
            imgs.append(Image.fromarray(u8))
        return imgs

    # Blind RGB 3D Spine accuracy (zero 3D input!)
    gt_arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in gt_pils], axis=0)
    gt_x = torch.from_numpy(gt_arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    gt_z = (vae.encode(gt_x).latent_dist.mean - m32) / s32.clamp_min(1e-4)
    gt_tok, gh, gw = _patchify_4d(gt_z, 2)
    t_zero = torch.full((N_ev,), 0.02, device=device, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        _, pred_spine, _ = dit.forward_with_imprint3d(
            gt_tok, t_zero, gh, gw,
            cond=uncond_e.expand(N_ev, -1, -1), cond_valid_mask=uncond_m.expand(N_ev, -1),
            imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
            return_imprint3d_pred=True,
        )
    spine_metrics = []
    if pred_spine is not None and ("depth_inv" in pred_spine or "depth" in pred_spine):
        pd = (pred_spine.get("depth_inv") if "depth_inv" in pred_spine else pred_spine["depth"]).float().squeeze(1)
        gd = u_l0[:, 0].float()
        for bi in range(N_ev):
            spine_metrics.append(compute_depth_gauges(pd[bi], gd[bi]))

    im_bare = _decode(lat_bare)
    im_sdoc_only = _decode(lat_sdoc_only)
    im_sdoc = _decode(lat_sdoc)
    im_l2 = _decode(lat_l2)
    im_l0 = _decode(lat_l0)

    im_sh_ba = _decode(sh_bare_a)
    im_sh_bb = _decode(sh_bare_b)
    im_sh_sa = _decode(sh_sdoc_a)
    im_sh_sb = _decode(sh_sdoc_b)

    del vae
    gc.collect()
    torch.cuda.empty_cache()

    grid_rows = []
    for bi, r in enumerate(eval_pick):
        ds = r["dataset"]
        grid_rows.append([
            (gt_pils[bi], f"GT ({ds})"),
            (im_bare[bi], "Plain English Bare"),
            (im_sdoc_only[bi], "SceneDoc ONLY (No Eng)"),
            (im_sdoc[bi], "Eng + Lucia SceneDoc"),
            (im_l2[bi], "SceneDoc + L2 Blob (l=0.72)"),
            (im_l0[bi], "SceneDoc + L0 Exact (l=0.0)"),
        ])
    sheet = _make_contact_sheet(
        grid_rows,
        title=f"chicken-run-apache ({stage}px | {m_ev}@{st_ev} | Stratified Held-Out Val Raw)",
        tile_size=min(320, max(224, W)),
    )
    sheet_path = out_dir / f"sheet_eval_{stage}px_raw.png"
    sheet.save(sheet_path)

    sh_rows = []
    for si, sp_item in enumerate(FLAGSHIP_SHOWCASE_PROMPTS):
        lbl = sp_item["label"]
        sh_rows.append([
            (im_sh_ba[si], f"{lbl} | Eng A"),
            (im_sh_bb[si], f"{lbl} | Eng B"),
            (im_sh_sa[si], f"{lbl} | Eng+SceneDoc A"),
            (im_sh_sb[si], f"{lbl} | Eng+SceneDoc B"),
        ])
    showcase_sheet = _make_contact_sheet(
        sh_rows,
        title=f"chicken-run-apache ({stage}px | {m_ev}@{st_ev} | Zero-Shot Flagship Showcase)",
        tile_size=min(384, max(256, W)),
    )
    showcase_path = out_dir / f"sheet_showcase_{stage}px_zeroshot.png"
    showcase_sheet.save(showcase_path)

    sharp_sdoc = float(np.mean([compute_laplacian_sharpness(im) for im in im_sdoc]))
    sharp_gt = float(np.mean([compute_laplacian_sharpness(im) for im in gt_pils]))
    r_detrend = float(np.mean([m["r_detrend"] for m in spine_metrics])) if spine_metrics else 0.0
    r_raw = float(np.mean([m["r_raw"] for m in spine_metrics])) if spine_metrics else 0.0

    rec = {
        "stage": stage,
        "eval_count": N_ev,
        "eval_method": m_ev,
        "eval_steps": st_ev,
        "sheet_path": str(sheet_path),
        "showcase_sheet_path": str(showcase_path),
        "blind_3d_spine_r_raw": round(r_raw, 4),
        "blind_3d_spine_r_detrend": round(r_detrend, 4),
        "sharpness_sdoc": round(sharp_sdoc, 5),
        "sharpness_gt": round(sharp_gt, 5),
        "neg_prompt_latent_l1": (round(neg_delta_l1, 5) if neg_delta_l1 is not None else None),
        "eval_sample_ids": [r["sample_id"] for r in eval_pick],
        "eval_datasets": [r["dataset"] for r in eval_pick],
    }
    (out_dir / f"eval_metrics_{stage}px.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# --------------------------------------------------------------------------- Main Training Entrypoint

def should_apply_patch_mask(
    step: int,
    total_steps: int,
    patch_mask_ratio: float,
    patch_mask_end_frac: float = 0.70,
) -> bool:
    """Return True if spatial patch masking is active at `step` (strictly disabled in final polish window)."""
    if float(patch_mask_ratio) <= 0.0 or int(total_steps) <= 0:
        return False
    frac = max(0.0, min(1.0, float(patch_mask_end_frac)))
    cutoff = int(round(float(total_steps) * frac))
    return int(step) < cutoff


def run_training(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> int:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    stage = str(args.stage)
    sdef = resolve_stage_defaults(stage, world)
    micro_batch = int(args.micro_batch or sdef["micro_batch"])
    grad_accum = int(args.grad_accum or sdef["grad_accum"])
    steps = int(args.steps or sdef["steps"])
    lr = float(args.lr or sdef["lr"])
    x0_w = float(args.x0_weight if args.x0_weight is not None else sdef["x0_w"])
    grad_w = float(args.grad_weight if args.grad_weight is not None else sdef["grad_w"])
    save_every = int(args.save_every if args.save_every is not None else sdef["save_every"])
    eval_method = str(getattr(args, "eval_method", "dpm2m") or "dpm2m").lower().strip()
    eval_steps = int(getattr(args, "eval_steps", 0) or 0)
    if eval_steps <= 0:
        eval_steps = 20 if eval_method == "dpm2m" else 28

    cache_root = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # 1. Rank 0 joins pure-Apache volume Parquets <-> HF Lucia 9B captions
    excl_ds = [s.strip() for s in str(getattr(args, "exclude_datasets", "") or "").split(",") if s.strip()]
    active_datasets, license_note = _build_active_dataset_metadata(bool(args.allow_cc_by), excl_ds)
    man_dir = cache_root / "manifests"
    if rank == 0:
        msum = stage_apache_base_manifest(
            volume_dir=str(args.volume_dir),
            out_dir=man_dir,
            stage=stage,
            allow_cc_by=bool(args.allow_cc_by),
            exclude_datasets=excl_ds,
            dataset_repo=args.extraction_repo,
            prefix=str(args.extraction_prefixes),
            include_partial_chunks=bool(args.include_partial_chunks),
            hf_token=tok_hf or None,
            seed=args.seed,
        )
        print(f"[STAGE {stage} MANIFEST] {json.dumps(msum, indent=2)}", flush=True)
        if msum["train_joined"] < 100:
            raise RuntimeError(f"Insufficient joined Apache training rows ({msum['train_joined']})!")
    if dist.is_initialized():
        dist.barrier()

    train_manifest = json.loads((man_dir / f"train_manifest_{stage}.json").read_text(encoding="utf-8"))
    eval_manifest = json.loads((man_dir / f"eval_manifest_{stage}.json").read_text(encoding="utf-8"))
    upload_stage_dir = (str(getattr(args, "upload_stage_tag", "") or "").strip() or f"stage_{stage}px")

    if args.eval_only:
        if rank == 0:
            stats_file = Path(args.latent_stats_json) if args.latent_stats_json else (cache_root / "latent_stats_apache.json")
            st_j = json.loads(stats_file.read_text(encoding="utf-8"))
            mean_32 = torch.tensor(st_j["mean_32"], dtype=torch.float32)
            std_32 = torch.tensor(st_j["std_32"], dtype=torch.float32)
            dit = build_chicken_run_dit(args.arch, flow_shift=float(sdef["shift"]), fast_sdpa=True, device=device)
            if not args.resume_ckpt:
                raise RuntimeError("--eval-only requires --resume-ckpt!")
            print(f"[EVAL-ONLY] Loading weights strictly from {args.resume_ckpt}", flush=True)
            load_resume_weights(dit, args.resume_ckpt, hf_token=tok_hf or None)
            eval_rec = run_stage_visual_eval(
                dit,
                eval_manifest,
                mean_32,
                std_32,
                stage=stage,
                out_dir=out_dir,
                device=device,
                cfg_single=float(args.eval_cfg_single),
                cfg_dual=float(args.eval_cfg_dual),
                eval_method=eval_method,
                eval_steps=eval_steps,
            )
            print(f"[EVAL STAGE {stage} DONE] {json.dumps(eval_rec)}", flush=True)
            export_dir = out_dir / f"hf_export_{upload_stage_dir}"
            sq_spec = STAGE_BUCKETS[stage][0]
            img_fs = [
                p for p in (eval_rec.get("showcase_sheet_path"), eval_rec.get("sheet_path"))
                if p and Path(p).is_file()
            ] or None
            export_hf_automodel(
                dit,
                out_dir=export_dir,
                grid_size=sq_spec.gh,
                patch_side=2,
                repo_id=args.hf_upload_repo,
                vae_id="black-forest-labs/FLUX.2-klein-4B",
                text_encoder_id="Qwen/Qwen3.5-2B",
                lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
                latent_channels=32,
                latent_patch_size=2,
                latent_mean=_expand_32_to_128(mean_32).tolist(),
                latent_std=_expand_32_to_128(std_32).tolist(),
                track_name=f"chicken-run-apache-{args.arch}-{upload_stage_dir}",
                image_files=img_fs,
                license_id="apache-2.0",
                license_name=None,
                license_note=license_note,
                datasets=active_datasets,
                receipt={"codename": "chicken-run-apache", "arch": args.arch, "stage": stage, "upload_stage_dir": upload_stage_dir, "resume_ckpt": args.resume_ckpt, "excluded_datasets": excl_ds, **eval_rec},
            )
            if tok_hf and args.upload_hf:
                from huggingface_hub import HfApi
                api = HfApi(token=tok_hf)
                api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
                for key, fname in [
                    ("sheet_path", f"sheet_eval_{stage}px_raw.png"),
                    ("showcase_sheet_path", f"sheet_showcase_{stage}px_zeroshot.png"),
                ]:
                    if eval_rec.get(key) and Path(eval_rec[key]).is_file():
                        api.upload_file(
                            path_or_fileobj=eval_rec[key],
                            path_in_repo=f"stages/{upload_stage_dir}/{fname}",
                            repo_id=args.hf_upload_repo,
                            repo_type="model",
                        )
                api.upload_file(
                    path_or_fileobj=str(out_dir / f"eval_metrics_{stage}px.json"),
                    path_in_repo=f"stages/{upload_stage_dir}/eval_metrics_{stage}px.json",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
                if args.publish_root_automodel:
                    upload_hf_automodel(export_dir, repo_id=args.hf_upload_repo, token=tok_hf)
                    print(f"[HF] Published live Apache-2.0 AutoModel -> https://huggingface.co/{args.hf_upload_repo}", flush=True)
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        return 0

    # 2. Multi-GPU parallel pre-cache (FLUX.2 VAE + Depth-Anything-V2-Small + Lucia 2B Text + SceneDoc)
    shards_dir, mean_32, std_32 = cache_apache_corpus_ddp(
        train_manifest,
        cache_root=cache_root,
        stage=stage,
        rank=rank,
        world_size=world,
        device=device,
        latent_stats_path=Path(args.latent_stats_json) if args.latent_stats_json else None,
        seed=args.seed,
        max_rows_per_part=int(args.max_rows_per_part),
    )

    # 3. Build clean-room UnifiedFlowDiT v2 (100% live whole piece!)
    dit = build_chicken_run_dit(
        args.arch,
        flow_shift=float(sdef["shift"]),
        fast_sdpa=True,
        device=device,
    )
    if args.resume_ckpt:
        if rank == 0:
            print(f"[RESUME] Loading weights strictly from {args.resume_ckpt}", flush=True)
        load_resume_weights(dit, args.resume_ckpt, hf_token=tok_hf or None)

    fp8_count = 0
    if str(args.fp8_interior).lower().strip() != "none":
        fp8_rec = configure_fp8_interior_blocks(dit, recipe=str(args.fp8_interior).lower().strip())
        fp8_count = int(fp8_rec.get("converted", 0)) if isinstance(fp8_rec, dict) else int(fp8_rec)
        if rank == 0:
            print(f"[FP8] Converted {fp8_count} interior FlowDiTBlock Linear layers ({args.fp8_interior})", flush=True)

    # Ensure 100% of parameters are trainable (ZERO frozen/dormant organs!)
    for p in dit.parameters():
        p.requires_grad_(True)
    if dist.is_initialized():
        for p in dit.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    groups, p_stats = build_core_imprint3d_param_groups(
        dit,
        trunk_lr=lr,
        imprint3d_lr=lr,
        scene_lr=lr,
        coop_lr=lr,
        train_find_gain=True,
        muon_lr_ratio=float(args.muon_lr_ratio),
        weight_decay=float(args.weight_decay),
    )
    # Apply weight decay ONLY to trunk interior Muon matrices; all readouts/organs stay wd=0.0
    for g in groups:
        if not (g.get("muon", False) and str(g.get("name", "")).startswith("trunk")):
            g["weight_decay"] = 0.0

    routed_ids = {id(p) for g in groups for p in g["params"]}
    all_params = list(dit.parameters())
    missing_params = [n for n, p in dit.named_parameters() if id(p) not in routed_ids]
    assert not missing_params, f"Unrouted parameters in optimizer: {missing_params[:10]}"

    if str(args.grad_sync_mode).lower().strip() == "overlap":
        grad_sync: Any = AsyncBucketedGradSync(
            all_params, dit.blocks, device=device, sync_dtype=args.grad_sync_dtype, blocks_per_bucket=4
        )
    else:
        grad_sync = FlatFp32GradSync(all_params, device=device, sync_dtype=args.grad_sync_dtype)
    opt = ab.DifferentialMuonAdamOptimizer(groups)
    store = ApacheMmapBucketStore(shards_dir)
    sched_pairs, sched_weights = build_step_schedule_weights(store, weights_preset=args.weights_preset)

    eff_batch = micro_batch * grad_accum * world
    if rank == 0:
        print(
            f"\n=== CHICKEN-RUN-APACHE ({args.arch.upper()} | STAGE {stage}px [{upload_stage_dir}] | {world} GPUs) ===\n"
            f"  repo={args.hf_upload_repo} | license={'apache-2.0 (pure)' if not args.allow_cc_by else 'apache-2.0 + cc-by'}\n"
            f"  weights_preset={args.weights_preset} | modality_curriculum={args.modality_curriculum} | eval_cfg=({args.eval_cfg_single}/{args.eval_cfg_dual})\n"
            f"  excluded_datasets={excl_ds} | active_datasets={len(active_datasets)}\n"
            f"  params={sum(p.numel() for p in all_params):,} ({sum(p.numel() for p in all_params)*2/(1024**3):.2f} GB bf16)\n"
            f"  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world} -> B_eff={eff_batch}\n"
            f"  steps={steps} ({steps * eff_batch:,} views) | lr={lr:.1e} (muon {lr*args.muon_lr_ratio:.1e})\n"
            f"  grad_ckpt={bool(args.grad_checkpointing)} (every={int(args.grad_ckpt_every)}) | grad_sync={args.grad_sync_mode}/{args.grad_sync_dtype} | compile={bool(args.compile)} | fp8={args.fp8_interior} ({fp8_count})\n"
            f"  t_sampling={args.t_sampling} | patch_mask={float(args.patch_mask_ratio):.2f} (unmasked_p={float(args.patch_mask_unmasked_prob):.2f}, end_frac={float(args.patch_mask_end_frac):.2f}) | prefetch={not args.no_prefetch}\n"
            f"  x0_w={x0_w} | grad_w={grad_w} | edit_boost={args.edit_boost}\n"
            f"  param_groups={p_stats}\n"
            f"  buckets={store.bucket_totals}",
            flush=True,
        )

    # Step-1 balanced w_3d on rank 0 & broadcast (runs eager BEFORE optional torch.compile to avoid extra shape compile)
    w_3d_t = torch.tensor([0.08], device=device, dtype=torch.float32)
    if rank == 0:
        p_src, p_bkt = next(
            ((s, b) for s, b in sched_pairs if s not in FLAT_2D_NO_3D_SPINE_DATASETS),
            sched_pairs[0],
        )
        pb = prepare_chicken_microbatch(
            store, p_src, p_bkt, min(4, micro_batch), random.Random(77), device,
            modality_curriculum=args.modality_curriculum,
        )
        probe_d = {
            "x0": pb["x0"],
            "cond": pb["cond"],
            "cmask": pb["cmask"],
            "u_in": pb["u_in"],
            "u_gt": pb["u_gt"],
            "looseness": torch.zeros_like(pb["loose"]),
            "active_mask": torch.ones_like(pb["active"]),
        }
        w_bal = ab._compute_step1_balanced_w3d(dit, probe_d, target_share=0.10, fallback=0.06)
        w_3d_t.fill_(float(max(0.02, min(0.15, w_bal))))
        dit.zero_grad(set_to_none=True)
    if dist.is_initialized():
        dist.broadcast(w_3d_t, src=0)
    w_3d = float(w_3d_t.item())
    if rank == 0:
        print(f"  Step-1 balanced w_3d = {w_3d:.4f}", flush=True)

    phema = PostHocEMA(dit, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None
    dit.train()
    dit.set_gradient_checkpointing(bool(args.grad_checkpointing), every=max(1, int(args.grad_ckpt_every)))
    compiled_mods = 0
    if bool(args.compile):
        compiled_mods = compile_dit_modules(dit, dynamic=True, mode=str(args.compile_mode))
        if rank == 0:
            print(f"  [COMPILE] In-place compiled {compiled_mods} DiT submodules (dynamic=True, mode={args.compile_mode})", flush=True)

    rng_local = random.Random(args.seed + rank * 10007)
    rng_prefetch = random.Random(args.seed + rank * 10007 + 555)
    g_t = torch.Generator(device=device).manual_seed(args.seed + rank * 31337 + 19)
    use_ac = device.type == "cuda"
    t_sampling = str(args.t_sampling).lower().strip()
    patch_mask_ratio = max(0.0, min(0.75, float(args.patch_mask_ratio)))
    patch_unmasked_prob = max(0.0, min(1.0, float(args.patch_mask_unmasked_prob)))
    patch_mask_end_frac = max(0.0, min(1.0, float(args.patch_mask_end_frac)))

    # Pre-build deterministic (src, bucket) schedule across all ranks so all GPUs run identical shapes
    micro_plan: List[Tuple[str, str]] = []
    for st_i in range(steps):
        for ga_i in range(grad_accum):
            rng_step = random.Random(args.seed * 131 + st_i * 17 + ga_i)
            micro_plan.append(rng_step.choices(sched_pairs, weights=sched_weights, k=1)[0])

    prefetcher = _MicrobatchPrefetcher(
        store,
        micro_plan,
        micro_batch,
        rng_prefetch,
        device,
        enabled=(not args.no_prefetch),
        lookahead=2,
        modality_curriculum=args.modality_curriculum,
    )

    hist_vel, hist_grad, hist_l3d = [], [], []
    t0 = time.monotonic()

    try:
        for step in range(steps):
            lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=int(args.warmup_steps), min_ratio=0.10)
            opt.set_lr_scale(lr_mult)
            opt.zero_grad(set_to_none=True)

            acc_vel = torch.zeros((), device=device, dtype=torch.float32)
            acc_grad = torch.zeros((), device=device, dtype=torch.float32)
            acc_l3d = torch.zeros((), device=device, dtype=torch.float32)
            step_finite = torch.ones((), device=device, dtype=torch.float32)
            last_bkt, last_src = "", ""

            for ga in range(grad_accum):
                src_name, bkt_name, batch = prefetcher.next_batch()
                last_bkt, last_src = bkt_name, src_name
                spec = batch["spec"]

                x0 = batch["x0"]
                if t_sampling == "logit_normal":
                    z_t = torch.randn((micro_batch,), generator=g_t, device=device, dtype=torch.float32)
                    u_t = torch.sigmoid(z_t).clamp(0.015, 0.985)
                else:
                    u_t = torch.rand((micro_batch,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
                sh = float(spec.flow_shift)
                t = (sh * u_t) / (1.0 + (sh - 1.0) * u_t)
                eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
                xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
                v_tgt = eps - x0
                x_tok, gh, gw = _patchify_4d(xt, 2)
                v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
                sp_w = build_edit_spatial_weight_map(batch["edit_bbox"], gh, gw, boost=float(args.edit_boost))

                # Rank-synchronized optional spatial patch masking (MicroDiT / MaskDiT ramp for 768/1024px)
                # Strictly disabled for the final (1 - patch_mask_end_frac) unmasked full-grid polish window!
                token_indices: Optional[torch.Tensor] = None
                if should_apply_patch_mask(step, steps, patch_mask_ratio, patch_mask_end_frac):
                    rng_m = random.Random(args.seed * 997 + step * 31 + ga)
                    if rng_m.random() >= patch_unmasked_prob:
                        full_n = int(gh * gw)
                        n_keep = max(16, (int(round(full_n * (1.0 - patch_mask_ratio))) // 16) * 16)
                        if n_keep < full_n:
                            token_indices = torch.randperm(full_n, generator=g_t, device=device)[:n_keep].sort().values
                            x_tok = x_tok[:, token_indices]
                            v_tgt_tok = v_tgt_tok[:, token_indices]
                            sp_w = sp_w[:, token_indices]

                # Gentle scene_scale calibration jitter in v11_polish prevents Dual Eng+SceneDoc contrast over-shooting
                sc_scale = (
                    float(rng_local.uniform(0.68, 1.0))
                    if (args.modality_curriculum == "v11_polish" and rng_local.random() < 0.50)
                    else 1.0
                )

                v_mask = batch["valid_3d_spine"]
                has_any_valid_3d = bool(v_mask.any().item())
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                    sc_enc = dit.scene_encoder(
                        batch["sec_embs"],
                        batch["sec_roles"],
                        batch["sec_facets"],
                        batch["sec_provs"],
                        batch["sec_valid"],
                        facet_only_mask=batch["facet_only"],
                    )
                    v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                        x_tok, t, gh, gw,
                        cond=batch["cond"],
                        cond_valid_mask=batch["cmask"],
                        scene_cond=sc_enc.scene_tokens,
                        scene_valid_mask=sc_enc.scene_mask,
                        scene_global=sc_enc.scene_global,
                        scene_scale=sc_scale,
                        imprint3d_undertone=batch["u_in"],
                        imprint3d_looseness=batch["loose"],
                        imprint3d_active_mask=batch["active"],
                        imprint3d_token_cluster_map=batch["cm_in"],
                        scene_blob_coop_scale=1.0,
                        return_imprint3d_pred=((token_indices is None) and has_any_valid_3d),
                        return_imprint3d_writes=False,
                        token_indices=token_indices,
                    )

                l_flow, l_vel, l_grad = compute_weighted_highres_flow_loss(
                    v_pred_tok, v_tgt_tok, t, gh, gw,
                    spatial_weight=sp_w, channels=32, patch_size=2,
                    x0_weight=x0_w, grad_weight=grad_w,
                )
                if pred_3d is not None and has_any_valid_3d:
                    if bool(v_mask.all().item()):
                        l3_dict = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])
                    else:
                        pred_3d_valid = {k: v[v_mask] for k, v in pred_3d.items()}
                        l3_dict = compute_subpredictor_3d_loss(pred_3d_valid, batch["u_gt"][v_mask])
                    l3_val = l3_dict["loss_3d"]
                    loss_micro = (l_flow + w_3d * l3_val) / float(grad_accum)
                else:
                    l3_val = l_vel.new_zeros(())
                    loss_micro = l_flow / float(grad_accum)

                step_finite = step_finite * torch.isfinite(loss_micro).float()
                if ga == grad_accum - 1 and isinstance(grad_sync, AsyncBucketedGradSync):
                    grad_sync.prepare_final_backward()
                loss_micro.backward()

                acc_vel = acc_vel + l_vel.detach() / float(grad_accum)
                acc_grad = acc_grad + l_grad.detach() / float(grad_accum)
                acc_l3d = acc_l3d + l3_val.detach() / float(grad_accum)

            grad_sync.sync()
            gnorm_t = torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            s_vel, s_grad, s_l3d, gnorm, fin_v = torch.stack(
                [acc_vel, acc_grad, acc_l3d, gnorm_t.detach().float(), step_finite]
            ).tolist()
            if fin_v < 0.5 or (not math.isfinite(gnorm)):
                raise RuntimeError(
                    f"Non-finite loss/grad BEFORE opt.step() rank={rank} step={step} "
                    f"({last_bkt}/{last_src}): fin={fin_v} gnorm={gnorm}"
                )
            opt.step()
            if phema is not None:
                phema.update(dit)

            hist_vel.append(float(s_vel))
            hist_grad.append(float(s_grad))
            hist_l3d.append(float(s_l3d))

            if rank == 0 and ((step + 1) % int(args.log_every) == 0 or (step + 1) == steps or step == 0):
                elapsed = time.monotonic() - t0
                sps = (step + 1) / max(elapsed, 1e-3)
                vm = float(np.mean(hist_vel[-40:]))
                gm = float(np.mean(hist_grad[-40:]))
                l3m = float(np.mean(hist_l3d[-40:]))
                vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                eta_min = ((steps - (step + 1)) / max(sps, 1e-6)) / 60.0
                print(
                    f"  [stage={stage} | step {step+1:5d}/{steps} | {last_bkt:7s}/{last_src:15s}] "
                    f"vel={vm:.4f} grad={gm:.4f} l3d={l3m:.4f} | gn={gnorm:.2f} lr={lr_mult:.3f} | "
                    f"{1.0/max(sps,1e-6):.2f}s/st VRAM={vram_gb:.1f}GB ETA={eta_min:.1f}m",
                    flush=True,
                )

            # Periodic pHEMA g=8 checkpoints -> HF safety net
            if save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < steps:
                if rank == 0:
                    ckpt_p = out_dir / f"{upload_stage_dir}_step{step+1:06d}_phema_g8.safetensors"
                    sd_save = {
                        ("model." + k): (phema.shadows[8.0][k].detach().cpu().contiguous() if (phema is not None and k in phema.shadows[8.0]) else v.detach().cpu().contiguous())
                        for k, v in dit.state_dict().items()
                    }
                    st.save_file(sd_save, str(ckpt_p), metadata={"format": "pt", "stage": stage, "upload_stage_dir": upload_stage_dir, "step": str(step + 1), "arch": args.arch})
                    print(f"  [CKPT] Saved {ckpt_p.name} ({ckpt_p.stat().st_size / 1e9:.2f} GB)", flush=True)
                    if tok_hf and args.upload_hf:
                        try:
                            from huggingface_hub import HfApi
                            api = HfApi(token=tok_hf)
                            api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
                            api.upload_file(
                                path_or_fileobj=str(ckpt_p),
                                path_in_repo=f"stages/{upload_stage_dir}/{ckpt_p.name}",
                                repo_id=args.hf_upload_repo,
                                repo_type="model",
                            )
                        except Exception as e:
                            print(f"  [CKPT WARN] HF upload failed (non-fatal): {e}", flush=True)
                if dist.is_initialized():
                    dist.barrier()
    finally:
        prefetcher.close()

    overlap_hits = int(getattr(grad_sync, "overlap_hits", 0))
    fallback_hits = int(getattr(grad_sync, "fallback_hits", 0))
    # Free C++ grad-hook memory on ALL ranks before final eval & barrier!
    if hasattr(grad_sync, "close"):
        grad_sync.close()

    dit.set_gradient_checkpointing(False, every=1)
    wall_s = time.monotonic() - t0
    train_rec = {
        "codename": "chicken-run-apache",
        "arch": args.arch,
        "stage": stage,
        "upload_stage_dir": upload_stage_dir,
        "weights_preset": args.weights_preset,
        "modality_curriculum": args.modality_curriculum,
        "x0_weight": x0_w,
        "grad_weight": grad_w,
        "eval_cfg_single": float(args.eval_cfg_single),
        "eval_cfg_dual": float(args.eval_cfg_dual),
        "allow_cc_by": bool(args.allow_cc_by),
        "excluded_datasets": excl_ds,
        "active_datasets": active_datasets,
        "license": "apache-2.0" if not args.allow_cc_by else "apache-2.0 (with CC-BY data notice)",
        "steps": steps,
        "world_size": world,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "effective_batch": eff_batch,
        "total_views": steps * eff_batch,
        "grad_checkpointing": bool(args.grad_checkpointing),
        "grad_ckpt_every": int(args.grad_ckpt_every),
        "grad_sync_mode": str(args.grad_sync_mode),
        "grad_sync_dtype": args.grad_sync_dtype,
        "grad_sync_overlap_hits": overlap_hits,
        "grad_sync_fallback_hits": fallback_hits,
        "compile": bool(args.compile),
        "compile_mode": str(args.compile_mode),
        "fp8_interior": str(args.fp8_interior),
        "fp8_converted": fp8_count,
        "t_sampling": t_sampling,
        "patch_mask_ratio": patch_mask_ratio,
        "patch_mask_unmasked_prob": patch_unmasked_prob,
        "patch_mask_end_frac": patch_mask_end_frac,
        "extraction_prefixes": str(args.extraction_prefixes),
        "max_rows_per_part": int(args.max_rows_per_part),
        "eval_method": eval_method,
        "eval_steps": eval_steps,
        "wall_sec": round(wall_s, 1),
        "sec_per_step": round(wall_s / max(1, steps), 3),
        "w_3d": round(w_3d, 4),
        "vel_start": round(float(np.mean(hist_vel[:16])), 5),
        "vel_end": round(float(np.mean(hist_vel[-40:])), 5),
        "grad_end": round(float(np.mean(hist_grad[-40:])), 5),
        "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5),
        "max_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
    }

    if rank == 0:
        if phema is not None:
            with torch.no_grad():
                cur_sd = dit.state_dict()
                for k, sh_w in phema.shadows[8.0].items():
                    if k in cur_sd:
                        cur_sd[k].copy_(sh_w.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
        final_suffix = f"stage{stage}" if upload_stage_dir == f"stage_{stage}px" else upload_stage_dir
        final_st = out_dir / f"chicken_run_apache_{args.arch}_{final_suffix}_phema_g8.safetensors"
        st.save_file(
            {("model." + k): v.detach().cpu().contiguous() for k, v in dit.state_dict().items()},
            str(final_st),
            metadata={"format": "pt", "stage": stage, "upload_stage_dir": upload_stage_dir, "step": str(steps), "arch": args.arch, "license": "apache-2.0"},
        )
        (out_dir / f"train_receipt_{final_suffix}.json").write_text(json.dumps(train_rec, indent=2), encoding="utf-8")
        print(f"[TRAIN STAGE {stage} ({upload_stage_dir}) DONE] {json.dumps(train_rec)}", flush=True)

        # SAFETY FIRST: Upload final pHEMA checkpoint + receipt + latent stats to HF Hub BEFORE running eval!
        if tok_hf and args.upload_hf:
            from huggingface_hub import HfApi
            api = HfApi(token=tok_hf)
            api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(final_st),
                path_in_repo=f"stages/{upload_stage_dir}/{final_st.name}",
                repo_id=args.hf_upload_repo,
                repo_type="model",
            )
            if (cache_root / "latent_stats_apache.json").is_file():
                api.upload_file(
                    path_or_fileobj=str(cache_root / "latent_stats_apache.json"),
                    path_in_repo="latent_stats_apache.json",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
            api.upload_file(
                path_or_fileobj=str(out_dir / f"train_receipt_{final_suffix}.json"),
                path_in_repo=f"stages/{upload_stage_dir}/train_receipt_{final_suffix}.json",
                repo_id=args.hf_upload_repo,
                repo_type="model",
            )
            print(f"[HF] Banked final {final_st.name} + receipt -> {args.hf_upload_repo}", flush=True)

        # Free optimizer memory before raw visual eval + HF AutoModel export
        del opt, grad_sync, phema
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        eval_rec: Dict[str, Any] = {}
        if not args.skip_eval:
            eval_rec = run_stage_visual_eval(
                dit,
                eval_manifest,
                mean_32,
                std_32,
                stage=stage,
                out_dir=out_dir,
                device=device,
                cfg_single=float(args.eval_cfg_single),
                cfg_dual=float(args.eval_cfg_dual),
                eval_method=eval_method,
                eval_steps=eval_steps,
            )
            print(f"[EVAL STAGE {stage} ({upload_stage_dir}) DONE] {json.dumps(eval_rec)}", flush=True)

        # Export clean Apache-2.0 HF AutoModel + upload to AbstractPhil/lucia-diffusion-chicken-run!
        export_dir = out_dir / f"hf_export_{upload_stage_dir}"
        sq_spec = STAGE_BUCKETS[stage][0]
        img_fs = [
            p for p in (eval_rec.get("showcase_sheet_path"), eval_rec.get("sheet_path"))
            if p and Path(p).is_file()
        ] or None
        export_hf_automodel(
            dit,
            out_dir=export_dir,
            grid_size=sq_spec.gh,
            patch_side=2,
            repo_id=args.hf_upload_repo,
            vae_id="black-forest-labs/FLUX.2-klein-4B",
            text_encoder_id="Qwen/Qwen3.5-2B",
            lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
            latent_channels=32,
            latent_patch_size=2,
            latent_mean=_expand_32_to_128(mean_32).tolist(),
            latent_std=_expand_32_to_128(std_32).tolist(),
            track_name=f"chicken-run-apache-{args.arch}-{upload_stage_dir}",
            image_files=img_fs,
            license_id="apache-2.0",
            license_name=None,
            license_note=license_note,
            datasets=active_datasets,
            receipt={**train_rec, **eval_rec},
        )
        if tok_hf and args.upload_hf:
            from huggingface_hub import HfApi
            api = HfApi(token=tok_hf)
            api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
            for key, fname in [
                ("sheet_path", f"sheet_eval_{stage}px_raw.png"),
                ("showcase_sheet_path", f"sheet_showcase_{stage}px_zeroshot.png"),
            ]:
                if eval_rec.get(key) and Path(eval_rec[key]).is_file():
                    api.upload_file(
                        path_or_fileobj=eval_rec[key],
                        path_in_repo=f"stages/{upload_stage_dir}/{fname}",
                        repo_id=args.hf_upload_repo,
                        repo_type="model",
                    )
            if (out_dir / f"eval_metrics_{stage}px.json").is_file():
                api.upload_file(
                    path_or_fileobj=str(out_dir / f"eval_metrics_{stage}px.json"),
                    path_in_repo=f"stages/{upload_stage_dir}/eval_metrics_{stage}px.json",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
            if args.publish_root_automodel:
                upload_hf_automodel(export_dir, repo_id=args.hf_upload_repo, token=tok_hf)
                print(f"[HF] Published live Apache-2.0 AutoModel -> https://huggingface.co/{args.hf_upload_repo}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="706m", choices=sorted(ARCH_PRESETS.keys()))
    ap.add_argument("--stage", default="256", choices=sorted(STAGE_DEFAULTS.keys()))
    ap.add_argument("--volume-dir", default=DEFAULT_VOLUME_DIR, help="Comma-separated volume dirs (e.g. v1,v2)")
    ap.add_argument("--extraction-repo", default="AbstractPhil/qwen-thinking-images")
    ap.add_argument(
        "--extraction-prefixes",
        default="extractions/commercial_highres_v1/,extractions/commercial_highres_v2/",
        help="Comma-separated HF extraction prefixes joined against volume Parquets",
    )
    ap.add_argument("--cache-dir", default="/content/chicken_run_cache")
    ap.add_argument("--max-rows-per-part", type=int, default=4096, help="Max cached rows per rank chunk file (bounds host RAM & disk peak at 1024px)")
    ap.add_argument("--out-dir", default="/content/chicken_run_out")
    ap.add_argument("--latent-stats-json", default="")
    ap.add_argument("--resume-ckpt", default="", help="Local path or hf_repo::subpath safetensors to continue from")
    ap.add_argument("--hf-upload-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--upload-stage-tag", default="", help="Optional HF stages/<tag>/ folder (e.g. stage_768px_v11) so v1.0 stays archived")
    ap.add_argument("--weights-preset", default="base", choices=sorted(WEIGHT_PRESETS.keys()), help="Domain sampling weight preset ('base', 'v11_polish', or 'core_v2')")
    ap.add_argument("--modality-curriculum", default="base", choices=["base", "v11_polish"], help="Text/SceneDoc dropout schedule ('v11_polish' boosts SceneDoc ONLY 20->30%% + scene_scale jitter)")
    ap.add_argument("--eval-cfg-single", type=float, default=5.0, help="CFG for single-modality eval (Plain English Bare & SceneDoc ONLY)")
    ap.add_argument("--eval-cfg-dual", type=float, default=5.0, help="CFG for Dual Eng+SceneDoc eval (use ~3.8 in v11_polish to avoid double-CFG contrast frying)")
    ap.add_argument("--eval-method", default="dpm2m", choices=["dpm2m", "midpoint", "euler", "heun"], help="ODE sampler for end-of-stage visual eval ('dpm2m' is ~5.6x faster than midpoint at 1024px)")
    ap.add_argument("--eval-steps", type=int, default=0, help="ODE steps for end-of-stage eval (0=auto: 20 for dpm2m, 28 otherwise)")
    ap.add_argument("--allow-cc-by", action="store_true", help="Include CC-BY slices (ONLY for Tier-2 finetune, OFF for pure Apache base!)")
    ap.add_argument(
        "--exclude-datasets",
        default="nhr_edit,nhr_edit_w2",
        help="Comma-separated dataset names to omit from T2I base (default omits NHR-Edit until edit training; pass '' to include all)",
    )
    ap.add_argument("--include-partial-chunks", action="store_true", default=True)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--muon-lr-ratio", type=float, default=3.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--x0-weight", type=float, default=None)
    ap.add_argument("--grad-weight", type=float, default=None)
    ap.add_argument("--edit-boost", type=float, default=1.75)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--grad-ckpt-every", type=int, default=1, help="Selective activation checkpointing stride (1=every block, 2=every 2nd block)")
    ap.add_argument("--grad-sync-mode", default="overlap", choices=["flat", "overlap"], help="DDP grad sync mode ('overlap' uses AsyncBucketedGradSync on trunk blocks)")
    ap.add_argument("--grad-sync-dtype", default="fp32", choices=["fp32", "bf16"], help="Wire dtype for gradient all-reduce (local accum stays fp32)")
    ap.add_argument("--compile", action="store_true", help="In-place torch.compile(dynamic=True) on DiT blocks & conditioning modules")
    ap.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    ap.add_argument("--fp8-interior", default="none", choices=["none", "tensorwise", "rowwise"], help="Optional torchao FP8 dynamic training on interior FlowDiTBlock Linears")
    ap.add_argument("--t-sampling", default="uniform", choices=["uniform", "logit_normal"], help="Timestep u sampling distribution before resolution shift")
    ap.add_argument("--patch-mask-ratio", type=float, default=0.0, help="Optional MicroDiT/MaskDiT spatial patch drop ratio (e.g. 0.30 for 1024px ramp)")
    ap.add_argument("--patch-mask-unmasked-prob", type=float, default=0.30, help="Fraction of microbatches kept unmasked for 2D grad + blind 3D spine supervision")
    ap.add_argument("--patch-mask-end-frac", type=float, default=0.70, help="Fraction of total steps where patch masking stops so final (1-frac) runs 0%% unmasked full-grid polish")
    ap.add_argument("--no-prefetch", action="store_true", help="Disable background CPU microbatch prefetcher")
    ap.add_argument("--no-phema", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Skip caching & training; run raw visual eval + HF export on --resume-ckpt")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--upload-hf", action="store_true", default=True)
    ap.add_argument("--no-upload-hf", dest="upload_hf", action="store_false")
    ap.add_argument("--publish-root-automodel", action="store_true", default=True)
    return ap.parse_args()


if __name__ == "__main__":
    r, w, _, dev = init_dist_if_launched()
    raise SystemExit(run_training(parse_args(), r, w, dev))
