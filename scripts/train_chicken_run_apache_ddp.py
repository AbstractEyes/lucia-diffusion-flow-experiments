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

# Balanced pure Apache/MIT/CC0 domain mix (auto-renormalized to whichever datasets are available!
# Note: `nhr_edit` / `nhr_edit_w2` are omitted by default via --exclude-datasets until edit training!)
TARGET_APACHE_WEIGHTS: Dict[str, float] = {
    "qwen_deepfashion_fused": 0.22,
    "qwen_synth_characters_fused": 0.12,
    "sdxl_qwen_phase0": 0.16,
    "omniedit_humans_w3": 0.14,
    "omniedit_3d": 0.09,
    "omniedit_w2": 0.09,
    "pd12m_modern_w2": 0.10,
    "pd12m_highres": 0.03,
    "flickr2k_apache": 0.04,
    "apply_texture_qwen": 0.01,
    # Parked for dedicated edit-mode training (excluded by default via --exclude-datasets)
    "nhr_edit": 0.10,
    "nhr_edit_w2": 0.10,
    # Optional Tier-2 CC-BY weights (only active if --allow-cc-by)
    "commoncatalog_sq": 0.15,
    "commoncatalog_ar": 0.15,
    "openimages_bbox": 0.15,
    "abo_objects": 0.10,
    "fashionpedia_highres": 0.08,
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
    """Packs all trainable gradients into one contiguous fp32 buffer for 1-call `dist.all_reduce`."""

    def __init__(self, params: Sequence[nn.Parameter], device: torch.device) -> None:
        self.params = list(params)
        self.total = sum(int(p.numel()) for p in self.params)
        self.buf = torch.empty((self.total,), device=device, dtype=torch.float32)

    @torch.no_grad()
    def sync(self) -> None:
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        world = float(dist.get_world_size())
        off = 0
        for p in self.params:
            n = int(p.numel())
            if p.grad is None:
                self.buf[off : off + n].zero_()
            else:
                self.buf[off : off + n].copy_(p.grad.detach().float().reshape(-1))
            off += n
        dist.all_reduce(self.buf, op=dist.ReduceOp.SUM)
        self.buf.div_(world)
        off = 0
        for p in self.params:
            n = int(p.numel())
            if p.grad is None:
                p.grad = self.buf[off : off + n].view_as(p).to(dtype=p.dtype).clone()
            else:
                p.grad.copy_(self.buf[off : off + n].view_as(p).to(dtype=p.grad.dtype))
            off += n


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

    return dit.to(device=device, dtype=torch.float32)


def load_resume_weights(dit: UnifiedFlowDiT, resume_ckpt: str, hf_token: Optional[str] = None) -> None:
    rs = str(resume_ckpt).strip()
    if "::" in rs and not Path(rs).is_file():
        from huggingface_hub import hf_hub_download
        repo_id, sub_path = rs.split("::", 1)
        rs = hf_hub_download(repo_id.strip(), sub_path.strip(), token=hf_token or None)
    raw_sd = st.load_file(rs, device="cpu")
    cleaned = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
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
    """Return mean-normalized `[B, gh*gw, 1]` spatial loss weights boosting localized edit foreground regions."""
    B = edit_bbox.shape[0]
    dev = edit_bbox.device
    w_map = torch.ones((B, gh, gw), device=dev, dtype=torch.float32)
    if boost <= 1.0:
        return w_map.reshape(B, gh * gw, 1)
    bb_cpu = edit_bbox.detach().cpu().tolist()
    for bi, (x0, y0, x1, y1) in enumerate(bb_cpu):
        if x1 > x0 and y1 > y0:
            ix0 = max(0, min(gw - 1, int(math.floor(x0 * gw))))
            ix1 = max(ix0 + 1, min(gw, int(math.ceil(x1 * gw))))
            iy0 = max(0, min(gh - 1, int(math.floor(y0 * gh))))
            iy1 = max(iy0 + 1, min(gh, int(math.ceil(y1 * gh))))
            w_map[bi, iy0:iy1, ix0:ix1] = float(boost)
            w_map[bi] = w_map[bi] / w_map[bi].mean().clamp_min(1e-4)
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

    if grad_weight > 0.0:
        vp_4d = _unpatchify_4d(vp, gh, gw, channels=channels, patch_size=patch_size)
        vt_4d = _unpatchify_4d(vt, gh, gw, channels=channels, patch_size=patch_size)
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2).mean()
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2).mean()
        l_grad = 0.5 * (dx + dy)
        return l_vel + float(grad_weight) * l_grad, l_vel, l_grad
    return l_vel, l_vel, l_vel.new_zeros(())


# --------------------------------------------------------------------------- Step Schedule & Modality Dropout

def build_step_schedule_weights(store: ApacheMmapBucketStore) -> Tuple[List[Tuple[str, str]], List[float]]:
    pairs: List[Tuple[str, str]] = []
    weights: List[float] = []
    for sname, sw in TARGET_APACHE_WEIGHTS.items():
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


def prepare_chicken_microbatch(
    store: ApacheMmapBucketStore,
    source_name: str,
    bucket_name: str,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
) -> Dict[str, Any]:
    """Assemble homogeneous micro-batch with full modality dropout (Plain English / SceneDoc / 3D / CFG)."""
    raw = store.sample_batch(bucket_name, source_name, batch_size, rng)
    spec = raw["spec"]
    u_l0 = raw["u_l0"]
    u_l2 = raw["u_l2"]
    cm_l2 = raw["cm_l2"]
    edit_bb = raw["edit_bbox"]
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

    # Whole-Piece Step-1 Curriculum:
    #   - 3D Imprint: 40% bare T2I, 30% loose L2 blobs [0.60..0.85], 20% soft L1 [0.25..0.55], 10% exact L0
    #   - SceneDoc:   10% pure CFG uncond, 35% plain English ONLY, 20% SceneDoc ONLY (forces standalone
    #                 5-facet Pentachoron causal authority!), 35% Dual English + SceneDoc (30% facet-only)
    u_ins, looses, actives, facet_only = [], [], [], []
    for i in range(batch_size):
        r3d = rng.random()
        if r3d < 0.10:
            u_in, loose, act = u_l0[i], 0.0, 1.0
        elif r3d < 0.30:
            sig = rng.uniform(2.0, 4.5)
            u_in = coarsen_undertone_to_soft_blob(u_l0[i], sigma=sig)
            loose = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
            act = 1.0
        elif r3d < 0.60:
            u_in, loose, act = u_l2[i], rng.uniform(0.60, 0.85), 1.0
        else:
            u_in, loose, act = u_l0[i], 0.0, 0.0

        rtxt = rng.random()
        if rtxt < 0.10:
            # Pure unconditional CFG step (zero text, zero SceneDoc, zero 3D!)
            cond[i].copy_(u_emb_trim)
            cmask[i].copy_(u_msk_trim)
            sec_valid[i].zero_()
            act = 0.0
            f_only = False
        elif rtxt < 0.45:
            # Plain English ONLY (exact 0.0 SceneDoc skip so raw English works effortlessly!)
            sec_valid[i].zero_()
            f_only = False
        elif rtxt < 0.65:
            # SceneDoc ONLY (primary English dropped -> forces ZeroBorn scene blocks & solidifier wide open!)
            cond[i].copy_(u_emb_trim)
            cmask[i].copy_(u_msk_trim)
            f_only = rng.random() < 0.30
        else:
            # Dual Plain English + Lucia 5-Facet Pentachoron SceneDoc active (30% facet-only to sharpen 5 vertices!)
            f_only = rng.random() < 0.30

        u_ins.append(u_in)
        looses.append(loose)
        actives.append(act)
        facet_only.append(f_only)

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    return {
        "spec": spec,
        "x0": raw["latents"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cond": cond.to(device=device, dtype=cond_dt, non_blocking=True),
        "cmask": cmask.to(device=device, non_blocking=True),
        "sec_embs": sec_embs.to(device=device, dtype=cond_dt, non_blocking=True),
        "sec_roles": sec_roles.to(device=device, non_blocking=True),
        "sec_facets": sec_facets.to(device=device, non_blocking=True),
        "sec_provs": sec_provs.to(device=device, non_blocking=True),
        "sec_valid": sec_valid.to(device=device, non_blocking=True),
        "facet_only": torch.tensor(facet_only, device=device, dtype=torch.bool),
        "u_in": torch.stack(u_ins, dim=0).to(device=device, dtype=torch.float32, non_blocking=True),
        "u_gt": u_l0.to(device=device, dtype=torch.float32, non_blocking=True),
        "cm_l2": cm_l2.to(device=device, dtype=torch.long, non_blocking=True),
        "edit_bbox": edit_bb.to(device=device, dtype=torch.float32, non_blocking=True),
        "loose": torch.tensor(looses, device=device, dtype=torch.float32),
        "active": torch.tensor(actives, device=device, dtype=torch.float32),
    }


# --------------------------------------------------------------------------- Multi-Aspect Raw Uncensored ODE Eval

@torch.no_grad()
def sample_chicken_ode(
    dit: UnifiedFlowDiT,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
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
) -> torch.Tensor:
    device = cond.device
    N, L_c = cond.shape[0], cond.shape[1]
    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - u_lin
    ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    uc_trim = uncond[:, :L_c]
    um_trim = uncond_mask[:, :L_c]
    if uc_trim.shape[1] < L_c:
        pad = L_c - uc_trim.shape[1]
        uc_trim = F.pad(uc_trim, (0, 0, 0, pad))
        um_trim = F.pad(um_trim, (0, pad), value=False)

    outs: List[torch.Tensor] = []
    use_ac = device.type == "cuda"
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb, cm = cond[start:end], cond_mask[start:end]
        sc_b = scene_cond[start:end] if scene_cond is not None else None
        sm_b = scene_mask[start:end] if scene_mask is not None else None
        sg_b = scene_global[start:end] if scene_global is not None else None
        ub = undertone[start:end] if (undertone is not None and float(imprint3d_scale) != 0.0) else None
        clb = cluster_map[start:end] if (cluster_map is not None and ub is not None) else None
        uc, um = uc_trim.expand(B, -1, -1), um_trim.expand(B, -1)

        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32))
        x = torch.cat(x_list, dim=0)

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            x_tok, gh, gw = _patchify_4d(x_in, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                vc_tok, _, _ = dit.forward_with_imprint3d(
                    x_tok, tb, gh, gw,
                    cond=cb, cond_valid_mask=cm,
                    scene_cond=sc_b, scene_valid_mask=sm_b, scene_global=sg_b,
                    scene_scale=(1.0 if sc_b is not None else 0.0),
                    imprint3d_undertone=ub,
                    imprint3d_looseness=float(looseness),
                    imprint3d_scale=float(imprint3d_scale),
                    imprint3d_token_cluster_map=clb,
                    scene_blob_coop_scale=(1.0 if ub is not None else 0.0),
                    return_imprint3d_pred=False,
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                vu_tok, _, _ = dit.forward_with_imprint3d(
                    x_tok, tb, gh, gw,
                    cond=uc, cond_valid_mask=um,
                    scene_cond=None, scene_scale=0.0,
                    imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
                    return_imprint3d_pred=False,
                )
                vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=32, patch_size=2)
            return vu + float(cfg) * (vc - vu)

        for k in range(int(steps)):
            t0, t1 = float(ts[k]), float(ts[k + 1])
            dt = t1 - t0
            v0 = _vel(x, t0)
            v_mid = _vel(x + (0.5 * dt) * v0, t0 + 0.5 * dt)
            x = x + dt * v_mid
        outs.append(x.cpu())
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
) -> Dict[str, Any]:
    """Generate raw uncensored evaluation sheets on held-out pure-Apache val rows (Rank 0 only)."""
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
    eval_pick = list(eval_rows[:6])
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
    u_l0_list, u_l2_list, cm_l2_list = [], [], []
    for bi in range(len(gt_pils)):
        bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=lat_h, out_w=lat_w, patch_size=2)
        bu2, _ = fit_primitive_blobs_from_masks_and_depth(
            d_norm[bi].cpu(), None, out_h=lat_h, out_w=lat_w, patch_size=2, max_instances=MAX_CLUSTERS, shape_policy="random", seed=900 + bi
        )
        u_l0_list.append(bu0.undertone.float())
        u_l2_list.append(bu2.undertone.float())
        cm_l2_list.append(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).long())
    u_l0 = torch.stack(u_l0_list, dim=0).to(device)
    u_l2 = torch.stack(u_l2_list, dim=0).to(device)
    cm_l2 = torch.stack(cm_l2_list, dim=0).to(device)
    del da_mod, da_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Encode Primary English & Lucia SceneDoc via Lucia 2B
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

    enc_p = tok([r["prompt"] for r in eval_pick], padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
    ids_p, am_p = enc_p["input_ids"].to(device), enc_p["attention_mask"].to(device)
    with torch.autocast("cuda", enabled=False):
        cond_p = lm(input_ids=ids_p, attention_mask=am_p, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
    cmask_p = am_p.bool()

    enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
    ids_u, am_u = enc_u["input_ids"].to(device), enc_u["attention_mask"].to(device)
    with torch.autocast("cuda", enabled=False):
        uncond_e = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
    uncond_m = am_u.bool()
    uncond_e = uncond_e * uncond_m.unsqueeze(-1).to(uncond_e.dtype)

    # Encode Lucia SceneDocs for held-out eval rows
    N_ev = len(eval_pick)
    s_embs = torch.zeros((N_ev, MAX_SCENE_SECTIONS, 2048), dtype=torch.bfloat16, device=device)
    s_roles = torch.zeros((N_ev, MAX_SCENE_SECTIONS), dtype=torch.long, device=device)
    s_facets = torch.zeros((N_ev, MAX_SCENE_SECTIONS), dtype=torch.long, device=device)
    s_provs = torch.full((N_ev, MAX_SCENE_SECTIONS), PROVENANCE_TO_ID["unknown"], dtype=torch.long, device=device)
    s_valid = torch.zeros((N_ev, MAX_SCENE_SECTIONS), dtype=torch.bool, device=device)
    for bi, r in enumerate(eval_pick):
        raw_d = r.get("doc_text") or ""
        if not raw_d.strip():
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
            s_embs[bi, si] = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
            s_roles[bi, si] = int(sec.role_id)
            s_facets[bi, si] = int(sec.facet_id)
            s_provs[bi, si] = int(sec.provenance_id)
            s_valid[bi, si] = True

    del lm, bm, inner, tok
    gc.collect()
    torch.cuda.empty_cache()

    # Encode SceneDoc tokens via trained LuciaSceneDocumentEncoder
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        sc_enc = dit.scene_encoder(s_embs, s_roles, s_facets, s_provs, s_valid)

    sh = float(spec_sq.flow_shift)
    lat_bare = sample_chicken_ode(dit, cond_p, cmask_p, uncond_e, uncond_m, lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, shift=sh, seed=7100)
    lat_sdoc_only = sample_chicken_ode(
        dit,
        uncond_e.expand(N_ev, -1, -1), uncond_m.expand(N_ev, -1),
        uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, shift=sh, seed=7100,
    )
    lat_sdoc = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, imprint3d_scale=0.0, shift=sh, seed=7100,
    )
    lat_l2 = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, undertone=u_l2, cluster_map=cm_l2, looseness=0.72, imprint3d_scale=1.0, shift=sh, seed=7100,
    )
    lat_l0 = sample_chicken_ode(
        dit, cond_p, cmask_p, uncond_e, uncond_m,
        scene_cond=sc_enc.scene_tokens, scene_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        lat_h=lat_h, lat_w=lat_w, undertone=u_l0, cluster_map=cm_l2, looseness=0.0, imprint3d_scale=1.0, shift=sh, seed=7100,
    )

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
        title=f"chicken-run-apache ({stage}px | Pure Apache-2.0/MIT/CC0 | Held-Out Val Raw Uncensored)",
        tile_size=min(320, max(224, W)),
    )
    sheet_path = out_dir / f"sheet_eval_{stage}px_raw.png"
    sheet.save(sheet_path)

    sharp_sdoc = float(np.mean([compute_laplacian_sharpness(im) for im in im_sdoc]))
    sharp_gt = float(np.mean([compute_laplacian_sharpness(im) for im in gt_pils]))
    r_detrend = float(np.mean([m["r_detrend"] for m in spine_metrics])) if spine_metrics else 0.0
    r_raw = float(np.mean([m["r_raw"] for m in spine_metrics])) if spine_metrics else 0.0

    rec = {
        "stage": stage,
        "eval_count": N_ev,
        "sheet_path": str(sheet_path),
        "blind_3d_spine_r_raw": round(r_raw, 4),
        "blind_3d_spine_r_detrend": round(r_detrend, 4),
        "sharpness_sdoc": round(sharp_sdoc, 5),
        "sharpness_gt": round(sharp_gt, 5),
        "eval_sample_ids": [r["sample_id"] for r in eval_pick],
    }
    (out_dir / f"eval_metrics_{stage}px.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# --------------------------------------------------------------------------- Main Training Entrypoint

def run_training(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> int:
    stage = str(args.stage)
    sdef = STAGE_DEFAULTS[stage]
    micro_batch = int(args.micro_batch or sdef["micro_batch"])
    grad_accum = int(args.grad_accum or sdef["grad_accum"])
    steps = int(args.steps or sdef["steps"])
    lr = float(args.lr or sdef["lr"])
    x0_w = float(args.x0_weight if args.x0_weight is not None else sdef["x0_w"])
    grad_w = float(args.grad_weight if args.grad_weight is not None else sdef["grad_w"])
    save_every = int(args.save_every if args.save_every is not None else sdef["save_every"])

    cache_root = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # 1. Rank 0 joins pure-Apache volume Parquets <-> HF Lucia 9B captions
    excl_ds = [s.strip() for s in str(getattr(args, "exclude_datasets", "") or "").split(",") if s.strip()]
    man_dir = cache_root / "manifests"
    if rank == 0:
        msum = stage_apache_base_manifest(
            volume_dir=Path(args.volume_dir),
            out_dir=man_dir,
            stage=stage,
            allow_cc_by=bool(args.allow_cc_by),
            exclude_datasets=excl_ds,
            dataset_repo=args.extraction_repo,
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
                dit, eval_manifest, mean_32, std_32, stage=stage, out_dir=out_dir, device=device
            )
            print(f"[EVAL STAGE {stage} DONE] {json.dumps(eval_rec)}", flush=True)
            export_dir = out_dir / f"hf_export_stage{stage}"
            sq_spec = STAGE_BUCKETS[stage][0]
            img_fs = [eval_rec["sheet_path"]] if (eval_rec.get("sheet_path") and Path(eval_rec["sheet_path"]).is_file()) else None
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
                track_name=f"chicken-run-apache-{args.arch}-stage{stage}px",
                image_files=img_fs,
                license_id="apache-2.0",
                license_name=None,
                license_note=(
                    "Clean-room Apache-2.0 foundation weights trained from random initialization exclusively on "
                    "zero-attribution Apache-2.0 / MIT / CC0-CDLA datasets (NHR-Edit, OmniEdit, PD12M, Flickr2K, "
                    "Apply-Texture) with Apache-2.0 FLUX.2-klein-4B VAE, Qwen3.5-2B + Lucia 2B, and Depth-Anything-V2-Small."
                ),
                datasets=list(APACHE_BASE_DATASETS),
                receipt={"codename": "chicken-run-apache", "arch": args.arch, "stage": stage, "resume_ckpt": args.resume_ckpt, **eval_rec},
            )
            if tok_hf and args.upload_hf:
                from huggingface_hub import HfApi
                api = HfApi(token=tok_hf)
                api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
                if eval_rec.get("sheet_path") and Path(eval_rec["sheet_path"]).is_file():
                    api.upload_file(
                        path_or_fileobj=eval_rec["sheet_path"],
                        path_in_repo=f"stages/stage_{stage}px/sheet_eval_{stage}px_raw.png",
                        repo_id=args.hf_upload_repo,
                        repo_type="model",
                    )
                api.upload_file(
                    path_or_fileobj=str(out_dir / f"eval_metrics_{stage}px.json"),
                    path_in_repo=f"stages/stage_{stage}px/eval_metrics_{stage}px.json",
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

    grad_sync = FlatFp32GradSync(all_params, device=device)
    opt = ab.DifferentialMuonAdamOptimizer(groups)
    store = ApacheMmapBucketStore(shards_dir)
    sched_pairs, sched_weights = build_step_schedule_weights(store)

    eff_batch = micro_batch * grad_accum * world
    if rank == 0:
        print(
            f"\n=== CHICKEN-RUN-APACHE ({args.arch.upper()} | STAGE {stage}px | {world} GPUs) ===\n"
            f"  repo={args.hf_upload_repo} | license={'apache-2.0 (pure)' if not args.allow_cc_by else 'apache-2.0 + cc-by'}\n"
            f"  params={sum(p.numel() for p in all_params):,} ({sum(p.numel() for p in all_params)*2/(1024**3):.2f} GB bf16)\n"
            f"  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world} -> B_eff={eff_batch}\n"
            f"  steps={steps} ({steps * eff_batch:,} views) | lr={lr:.1e} (muon {lr*args.muon_lr_ratio:.1e})\n"
            f"  x0_w={x0_w} | grad_w={grad_w} | edit_boost={args.edit_boost}\n"
            f"  param_groups={p_stats}\n"
            f"  buckets={store.bucket_totals}",
            flush=True,
        )

    # Step-1 balanced w_3d on rank 0 & broadcast
    w_3d_t = torch.tensor([0.08], device=device, dtype=torch.float32)
    if rank == 0:
        p_src, p_bkt = sched_pairs[0]
        pb = prepare_chicken_microbatch(store, p_src, p_bkt, min(4, micro_batch), random.Random(77), device)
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
    dit.gradient_checkpointing = bool(args.grad_checkpointing)
    rng_local = random.Random(args.seed + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(args.seed + rank * 31337 + 19)
    use_ac = device.type == "cuda"

    hist_vel, hist_grad, hist_l3d = [], [], []
    t0 = time.monotonic()

    for step in range(steps):
        lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=int(args.warmup_steps), min_ratio=0.10)
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)

        step_vel = 0.0
        step_grad = 0.0
        step_l3d = 0.0
        last_bkt, last_src = "", ""

        for ga in range(grad_accum):
            rng_step = random.Random(args.seed * 131 + step * 17 + ga)
            src_name, bkt_name = rng_step.choices(sched_pairs, weights=sched_weights, k=1)[0]
            last_bkt, last_src = bkt_name, src_name
            batch = prepare_chicken_microbatch(store, src_name, bkt_name, micro_batch, rng_local, device)
            spec = batch["spec"]

            x0 = batch["x0"]
            u_t = torch.rand((micro_batch,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
            sh = float(spec.flow_shift)
            t = (sh * u_t) / (1.0 + (sh - 1.0) * u_t)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, gh, gw = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
            sp_w = build_edit_spatial_weight_map(batch["edit_bbox"], gh, gw, boost=float(args.edit_boost))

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
                    scene_scale=1.0,
                    imprint3d_undertone=batch["u_in"],
                    imprint3d_looseness=batch["loose"],
                    imprint3d_active_mask=batch["active"],
                    imprint3d_token_cluster_map=batch["cm_l2"],
                    scene_blob_coop_scale=1.0,
                    return_imprint3d_pred=True,
                    return_imprint3d_writes=False,
                )

            l_flow, l_vel, l_grad = compute_weighted_highres_flow_loss(
                v_pred_tok, v_tgt_tok, t, gh, gw,
                spatial_weight=sp_w, channels=32, patch_size=2,
                x0_weight=x0_w, grad_weight=grad_w,
            )
            l3_dict = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])
            loss_micro = (l_flow + w_3d * l3_dict["loss_3d"]) / float(grad_accum)
            if not torch.isfinite(loss_micro):
                raise RuntimeError(f"Non-finite loss rank={rank} step={step} ({bkt_name}/{src_name}): {loss_micro.item()}")
            loss_micro.backward()

            step_vel += float(l_vel.item()) / float(grad_accum)
            step_grad += float(l_grad.item()) / float(grad_accum)
            step_l3d += float(l3_dict["loss_3d"].item()) / float(grad_accum)

        grad_sync.sync()
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0).item())
        opt.step()
        if phema is not None:
            phema.update(dit)

        hist_vel.append(step_vel)
        hist_grad.append(step_grad)
        hist_l3d.append(step_l3d)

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
                ckpt_p = out_dir / f"stage{stage}_step{step+1:06d}_phema_g8.safetensors"
                sd_save = {
                    ("model." + k): (phema.shadows[8.0][k].detach().cpu().contiguous() if (phema is not None and k in phema.shadows[8.0]) else v.detach().cpu().contiguous())
                    for k, v in dit.state_dict().items()
                }
                st.save_file(sd_save, str(ckpt_p), metadata={"format": "pt", "stage": stage, "step": str(step + 1), "arch": args.arch})
                print(f"  [CKPT] Saved {ckpt_p.name} ({ckpt_p.stat().st_size / 1e9:.2f} GB)", flush=True)
                if tok_hf and args.upload_hf:
                    try:
                        from huggingface_hub import HfApi
                        api = HfApi(token=tok_hf)
                        api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
                        api.upload_file(
                            path_or_fileobj=str(ckpt_p),
                            path_in_repo=f"stages/stage_{stage}px/{ckpt_p.name}",
                            repo_id=args.hf_upload_repo,
                            repo_type="model",
                        )
                    except Exception as e:
                        print(f"  [CKPT WARN] HF upload failed (non-fatal): {e}", flush=True)
            if dist.is_initialized():
                dist.barrier()

    dit.gradient_checkpointing = False
    wall_s = time.monotonic() - t0
    train_rec = {
        "codename": "chicken-run-apache",
        "arch": args.arch,
        "stage": stage,
        "allow_cc_by": bool(args.allow_cc_by),
        "license": "apache-2.0" if not args.allow_cc_by else "apache-2.0 (with CC-BY data notice)",
        "steps": steps,
        "world_size": world,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "effective_batch": eff_batch,
        "total_views": steps * eff_batch,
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
        final_st = out_dir / f"chicken_run_apache_{args.arch}_stage{stage}_phema_g8.safetensors"
        st.save_file(
            {("model." + k): v.detach().cpu().contiguous() for k, v in dit.state_dict().items()},
            str(final_st),
            metadata={"format": "pt", "stage": stage, "step": str(steps), "arch": args.arch, "license": "apache-2.0"},
        )
        (out_dir / f"train_receipt_stage{stage}.json").write_text(json.dumps(train_rec, indent=2), encoding="utf-8")
        print(f"[TRAIN STAGE {stage} DONE] {json.dumps(train_rec)}", flush=True)

        # SAFETY FIRST: Upload final pHEMA checkpoint + receipt + latent stats to HF Hub BEFORE running eval!
        if tok_hf and args.upload_hf:
            from huggingface_hub import HfApi
            api = HfApi(token=tok_hf)
            api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(final_st),
                path_in_repo=f"stages/stage_{stage}px/{final_st.name}",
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
                path_or_fileobj=str(out_dir / f"train_receipt_stage{stage}.json"),
                path_in_repo=f"stages/stage_{stage}px/train_receipt_stage{stage}.json",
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
                dit, eval_manifest, mean_32, std_32, stage=stage, out_dir=out_dir, device=device
            )
            print(f"[EVAL STAGE {stage} DONE] {json.dumps(eval_rec)}", flush=True)

        # Export clean Apache-2.0 HF AutoModel + upload to AbstractPhil/lucia-diffusion-chicken-run!
        export_dir = out_dir / f"hf_export_stage{stage}"
        sq_spec = STAGE_BUCKETS[stage][0]
        img_fs = [eval_rec["sheet_path"]] if (eval_rec.get("sheet_path") and Path(eval_rec["sheet_path"]).is_file()) else None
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
            track_name=f"chicken-run-apache-{args.arch}-stage{stage}px",
            image_files=img_fs,
            license_id="apache-2.0",
            license_name=None,
            license_note=(
                "Clean-room Apache-2.0 foundation weights trained from random initialization exclusively on "
                "zero-attribution Apache-2.0 / MIT / CC0-CDLA datasets (NHR-Edit, OmniEdit, PD12M, Flickr2K, "
                "Apply-Texture) with Apache-2.0 FLUX.2-klein-4B VAE, Qwen3.5-2B + Lucia 2B, and Depth-Anything-V2-Small."
            ),
            datasets=list(APACHE_BASE_DATASETS),
            receipt={**train_rec, **eval_rec},
        )
        if tok_hf and args.upload_hf:
            from huggingface_hub import HfApi
            api = HfApi(token=tok_hf)
            api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
            if eval_rec.get("sheet_path") and Path(eval_rec["sheet_path"]).is_file():
                api.upload_file(
                    path_or_fileobj=eval_rec["sheet_path"],
                    path_in_repo=f"stages/stage_{stage}px/sheet_eval_{stage}px_raw.png",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
            if (out_dir / f"eval_metrics_{stage}px.json").is_file():
                api.upload_file(
                    path_or_fileobj=str(out_dir / f"eval_metrics_{stage}px.json"),
                    path_in_repo=f"stages/stage_{stage}px/eval_metrics_{stage}px.json",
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
    ap.add_argument("--volume-dir", default=DEFAULT_VOLUME_DIR)
    ap.add_argument("--extraction-repo", default="AbstractPhil/qwen-thinking-images")
    ap.add_argument("--cache-dir", default="/content/chicken_run_cache")
    ap.add_argument("--out-dir", default="/content/chicken_run_out")
    ap.add_argument("--latent-stats-json", default="")
    ap.add_argument("--resume-ckpt", default="", help="Local path or hf_repo::subpath safetensors to continue from")
    ap.add_argument("--hf-upload-repo", default=DEFAULT_HF_REPO)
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
