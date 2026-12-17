#!/usr/bin/env python3
"""8-GPU Mixed-Resolution 512 -> 768 Multi-Aspect Upscale Trainer & Raw Evaluator for UnifiedFlowDiT (289M).

Warm-starts directly from `AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2` (289.1M permanent
`16L x 768d` trunk + `CoreImprint3D` + `ZeroBornSceneBlobBridge` + Simplex Rotary `FIND`, ZERO LoRAs!)
and upscales cleanly to native `768px` multi-aspect (`768x768`, `896x640`, `640x896`, `960x576`, `576x960`)
while co-training on `512px` multi-aspect MS-COCO 2017 Zero-Hallucination Dual-Pass (full 3D primitive blobs
+ natural Lucia `prompt:` & anti-cheat structured `FIND` spans!) and Age-23+ verified FFHQ portraits!

Key Engineering & Physics Guarantees:
  1. Native-Resolution Law: 100% of `768px` buckets receive strictly native `>= 640px & >= 0.50 MP` imagery
     (`DOCCI` + `Mega-Liminal` + `Big-Liminal` + `AIC`); `512px` COCO & FFHQ NEVER enter `768px` buckets!
  2. Exact fp32 Flat-Buffer `dist.all_reduce`: Avoids DDP + gradient_checkpointing dynamic-unused-param hangs
     and guarantees bit-exact fp32 gradient aggregation for Differential Muon + Adam Readout across 8x A40!
  3. Resolution-Aware Rectified Flow Shift & High-Frequency Sharpness:
     `flow_shift = 3.1` at `768px` / `2.5` at `512px`, `x0_weight = 0.25`, `grad_weight = 0.15` (2D latent
     spatial-gradient MSE preserving FLUX.2 32-ch high-frequency channels!), plus Step-1 balanced `L_3d`!
  4. Zero Showcase Censoring (`GENERATION_SAFETY_DOCKET.md` Rule #4): All SFW evaluation sheets are raw,
     unredacted, and audited visually via `view_file` after Hub upload.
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
from PIL import Image, ImageOps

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
)
from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_laplacian_sharpness,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (  # noqa: E402
    FittedPrimitive3D,
    build_custom_primitives_undertone,
    fit_primitive_blobs_from_masks_and_depth,
    rasterize_coco_segmentation_aspect,
)
from lucia_flow_exp.imprint_3d.scene3d import ID_FIRST_BLOB  # noqa: E402
from lucia_flow_exp.upscale_768.corpus import (  # noqa: E402
    ALL_BUCKETS,
    MAX_CLUSTERS,
    MAX_SEQ_LEN,
    MmapBucketStore,
    _describe_photo_optics,
    _expand_32_to_128,
    build_structured_blob_prompt,
    cache_corpus_ddp,
    stage_eval_manifest_only,
    stage_multi_res_corpus,
)
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import run_gate_and_apache_feeler as gf  # noqa: E402
import run_scene_blob_coop_crucible as sb1  # noqa: E402
import run_scene_blob_coop_v2 as sb2  # noqa: E402


DEFAULT_BASE_V2_REPO = "AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2"
DEFAULT_OUT_MODEL_REPO = "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"
DEFAULT_UPLOAD_REPO = DEFAULT_OUT_MODEL_REPO
DEFAULT_UPLOAD_PREFIX = ""


def _join_repo_path(prefix: str, rel_path: str) -> str:
    p = (prefix or "").strip().strip("/")
    r = (rel_path or "").strip().lstrip("/")
    return f"{p}/{r}" if p else r

# Target mixed-resolution source weights (60% native 768px / 40% native 512px)
TARGET_SOURCE_WEIGHTS: Dict[str, float] = {
    "docci": 0.465,
    "mega_liminal": 0.050,
    "big_liminal": 0.040,
    "aic": 0.045,
    "coco": 0.280,
    "ffhq": 0.120,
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
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, rank=rank, world_size=world, timeout=_dt.timedelta(minutes=45))
        return rank, world, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


class FlatFp32GradSync:
    """Exact fp32 flat-buffer `dist.all_reduce` across all trainable params (zero DDP dynamic-graph hangs!)."""

    def __init__(self, params: Sequence[nn.Parameter], device: torch.device) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.total_numel = sum(p.numel() for p in self.params)
        self.buf = torch.empty((self.total_numel,), device=device, dtype=torch.float32)

    @torch.no_grad()
    def sync(self) -> None:
        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return
        world = float(dist.get_world_size())
        off = 0
        for p in self.params:
            n = p.numel()
            if p.grad is None:
                self.buf[off : off + n].zero_()
            else:
                self.buf[off : off + n].copy_(p.grad.detach().float().reshape(-1))
            off += n
        dist.all_reduce(self.buf, op=dist.ReduceOp.SUM)
        self.buf.mul_(1.0 / world)
        off = 0
        for p in self.params:
            n = p.numel()
            if p.grad is None:
                p.grad = self.buf[off : off + n].view_as(p).to(dtype=p.dtype).clone()
            else:
                p.grad.copy_(self.buf[off : off + n].view_as(p).to(dtype=p.dtype))
            off += n


# --------------------------------------------------------------------------- V2 Strict fp32 Model Loader

def load_v2_dit_fp32(
    repo_or_dir: str,
    device: torch.device,
    *,
    resume_safetensors: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load `UnifiedFlowDiT` V2 bundle (trunk + cond_bridge + scene + CoreImprint3D + SceneBlobBridge) in strict fp32."""
    from huggingface_hub import hf_hub_download

    p_local = Path(repo_or_dir)
    if p_local.is_dir():
        cfg_path = p_local / "config.json"
        w_path = p_local / "model.safetensors"
    else:
        cfg_path = Path(hf_hub_download(repo_or_dir, "config.json", token=hf_token))
        w_path = Path(hf_hub_download(repo_or_dir, "model.safetensors", token=hf_token))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=int(cfg["patch_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        cond_dim=int(cfg["cond_dim"]),
        num_layers=int(cfg["num_layers"]),
        num_heads=int(cfg["num_heads"]),
        mlp_ratio=float(cfg["mlp_ratio"]),
        rotary_kind=str(cfg["rotary_kind"]),
        rotary_theta=float(cfg["rotary_theta"]),
        layer_modes=tuple(cfg["layer_modes"]) if cfg.get("layer_modes") is not None else None,
        find_layers=tuple(cfg["find_layers"]),
        phase_pairs=int(cfg["phase_pairs"]),
        init_find_gain=float(cfg.get("init_find_gain", 4.0)),
        time_dim=int(cfg["time_dim"]) if cfg.get("time_dim") is not None else None,
        fast_sdpa=True,
        flow_shift=3.1,
    )
    dit = UnifiedFlowDiT(dit_cfg)

    if cfg.get("attached_scene_encoder"):
        se = cfg["attached_scene_encoder"]
        se_fields = set(LuciaSceneDocumentEncoderConfig.__dataclass_fields__.keys())
        dit.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**{k: v for k, v in se.items() if k in se_fields}),
            layer_indices=(cfg.get("attached_scene_conditioner") or {}).get("layer_indices"),
        )
    if cfg.get("attached_cond_bridge"):
        cb = cfg["attached_cond_bridge"]
        dit.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    if cfg.get("attached_imprint3d"):
        i3d = cfg["attached_imprint3d"]
        i3d_fields = set(CoreImprint3DConfig.__dataclass_fields__.keys())
        dit.attach_imprint3d(CoreImprint3DConfig(**{k: v for k, v in i3d.items() if k in i3d_fields}), dtype=torch.float32)
    if cfg.get("attached_scene_blob_bridge"):
        sbb = cfg["attached_scene_blob_bridge"]
        sbb_fields = set(SceneBlobBridgeConfig.__dataclass_fields__.keys())
        dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(**{k: v for k, v in sbb.items() if k in sbb_fields}), dtype=torch.float32)

    ckpt_load_path = w_path
    if resume_safetensors:
        rs = str(resume_safetensors)
        if "::" in rs and not Path(rs).is_file():
            r_repo, r_sub = rs.split("::", 1)
            ckpt_load_path = hf_hub_download(r_repo.strip(), r_sub.strip(), token=hf_token)
        else:
            ckpt_load_path = rs
    raw_sd = st.load_file(str(ckpt_load_path), device="cpu")
    cleaned = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
    missing, unexpected = dit.load_state_dict(cleaned, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Strict load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")

    l_mean = _expand_32_to_128(torch.tensor(cfg["latent_mean"], dtype=torch.float32))
    l_std = _expand_32_to_128(torch.tensor(cfg["latent_std"], dtype=torch.float32))
    meta = {
        "vae_id": cfg.get("vae_id", "black-forest-labs/FLUX.2-klein-4B"),
        "text_encoder_id": cfg.get("text_encoder_id", "Qwen/Qwen3.5-2B"),
        "lora_adapter_id": cfg.get("lora_adapter_id", "AbstractPhil/qwen3.5-2b-think-symbolic-image"),
    }
    return dit.to(device=device, dtype=torch.float32), l_mean, l_std, meta


# --------------------------------------------------------------------------- High-Res Flow + Spatial-Grad Loss

def compute_highres_flow_loss(
    v_pred_tok: torch.Tensor,
    v_tgt_tok: torch.Tensor,
    t: torch.Tensor,
    gh: int,
    gw: int,
    *,
    channels: int = 32,
    patch_size: int = 2,
    x0_weight: float = 0.25,
    grad_weight: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict fp32 velocity MSE (time-weighted for algebraic x0 equivalence) + 2D spatial-gradient MSE."""
    vp = v_pred_tok.float()
    vt = v_tgt_tok.float()
    w_t = (1.0 + float(x0_weight) * (t.float() * t.float()))[:, None, None]
    l_vel = ((vp - vt).pow(2) * w_t).mean()

    if grad_weight > 0.0:
        vp_4d = _unpatchify_4d(vp, gh, gw, channels=channels, patch_size=patch_size)
        vt_4d = _unpatchify_4d(vt, gh, gw, channels=channels, patch_size=patch_size)
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2).mean()
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2).mean()
        l_grad = 0.5 * (dx + dy)
        return l_vel + float(grad_weight) * l_grad, l_vel, l_grad
    zero = l_vel.new_zeros(())
    return l_vel, l_vel, zero


# --------------------------------------------------------------------------- Multi-Aspect ODE Sampler (512 & 768!)

@torch.no_grad()
def sample_dit_multiaspect(
    dit: UnifiedFlowDiT,
    phase_bank: PhaseKeyBank,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    tok_owner: Optional[torch.Tensor],
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    lat_h: int = 96,
    lat_w: int = 96,
    undertone: Optional[torch.Tensor] = None,
    cluster_map: Optional[torch.Tensor] = None,
    looseness: float = 0.72,
    imprint3d_scale: float = 1.0,
    coop_scale: float = 1.0,
    find_enabled: bool = True,
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 3.1,
    seed: int = 7700,
    batch_size: int = 4,
) -> torch.Tensor:
    """Resolution-agnostic Midpoint ODE sampler supporting arbitrary `(lat_h, lat_w)` (e.g. 96x96, 80x112, 64x64)."""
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
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb, cm = cond[start:end], cond_mask[start:end]
        ow = tok_owner[start:end] if tok_owner is not None else torch.zeros_like(cm, dtype=torch.long)
        ub = undertone[start:end] if (undertone is not None and float(imprint3d_scale) != 0.0) else None
        clb = cluster_map[start:end] if (cluster_map is not None and ub is not None) else None
        uc, um = uc_trim.expand(B, -1, -1), um_trim.expand(B, -1)

        assign_b = q_ph = k_ph = q_bm = k_bm = None
        if clb is not None:
            assign_b, q_ph, k_ph, q_bm, k_bm = sb2._build_assign_and_find_phases(clb, ow, cm, phase_bank)

        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32))
        x = torch.cat(x_list, dim=0)
        use_ac = device.type == "cuda"

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            x_tok, gh, gw = _patchify_4d(x_in, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                vc_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=cb, cond_valid_mask=cm,
                    query_phases=(q_ph if find_enabled else None),
                    key_phases=(k_ph if find_enabled else None),
                    query_bound_mask=(q_bm if find_enabled else None),
                    key_bound_mask=(k_bm if find_enabled else None),
                    find_enabled=bool(find_enabled and (clb is not None)),
                    imprint3d_undertone=ub,
                    imprint3d_looseness=float(looseness),
                    imprint3d_scale=float(imprint3d_scale),
                    imprint3d_token_cluster_map=clb,
                    scene_blob_assign_mask=(assign_b if float(coop_scale) != 0.0 else None),
                    scene_blob_coop_scale=float(coop_scale),
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                vu_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=uc, cond_valid_mask=um, find_enabled=False,
                    imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
                )
                vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=32, patch_size=2)
            return vu + float(cfg) * (vc - vu)

        for k in range(int(steps)):
            t0, t1 = float(ts[k]), float(ts[k + 1])
            dt = t1 - t0
            v0 = _vel(x, t0)
            x_mid = x + (0.5 * dt) * v0
            v_mid = _vel(x_mid, t0 + 0.5 * dt)
            x = x + dt * v_mid
        outs.append(x.cpu())
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------- Synchronized Mixed-Res Step Sampler

def build_step_schedule_weights(store: MmapBucketStore) -> Tuple[List[Tuple[str, str]], List[float]]:
    """Build normalized sampling probabilities over `(source_name, bucket_name)` pairs."""
    pairs: List[Tuple[str, str]] = []
    weights: List[float] = []
    for sname, s_weight in TARGET_SOURCE_WEIGHTS.items():
        avail = store.available_source_buckets(sname)
        if not avail or s_weight <= 0.0:
            continue
        tot_s = float(sum(cnt for _, cnt in avail))
        for bname, cnt in avail:
            pairs.append((sname, bname))
            weights.append(s_weight * (float(cnt) / tot_s))
    if not pairs:
        raise RuntimeError("No cached training buckets found in MmapBucketStore!")
    z = sum(weights)
    return pairs, [w / z for w in weights]


def prepare_training_microbatch(
    store: MmapBucketStore,
    source_name: str,
    bucket_name: str,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
) -> Dict[str, Any]:
    """Assemble one homogeneous `(bucket, source)` training micro-batch with 4-level 3D curriculum + CFG dropout."""
    use_struct_prob = 0.50 if source_name == "coco" else 0.0
    raw = store.sample_batch(bucket_name, source_name, batch_size, rng, use_struct_prob=use_struct_prob)
    spec = raw["spec"]
    u_l0 = raw["u_l0"]
    u_l2 = raw["u_l2"]
    cm_l2 = raw["cm_l2"]
    cond = raw["cond"].clone()
    cmask = raw["cmask"].clone()
    owner = raw["owner"].clone()

    # 4-Level 3D + Bare T2I Curriculum:
    # - COCO 512px: strong causal blob-to-shape (20% bare T2I, 18% L0, 17% L1, 45% L2 COCO primitives)
    # - 768px & FFHQ 512px: heavy bare T2I (45% bare T2I, 25% L0 exact 3D, 15% L1 soft blob, 15% L2 depth primitives)
    if source_name == "coco":
        p0, p1, p2 = 0.18, 0.17, 0.45  # remaining 0.20 = L3 bare T2I
    else:
        p0, p1, p2 = 0.25, 0.15, 0.15  # remaining 0.45 = L3 bare T2I

    L_c = cond.shape[1]
    u_emb_trim = store.uncond_emb[0, :L_c]
    u_msk_trim = store.uncond_mask[0, :L_c]
    if u_emb_trim.shape[0] < L_c:
        pad = L_c - u_emb_trim.shape[0]
        u_emb_trim = F.pad(u_emb_trim, (0, 0, 0, pad))
        u_msk_trim = F.pad(u_msk_trim, (0, pad), value=False)

    u_ins, looses, actives = [], [], []
    for i in range(batch_size):
        r = rng.random()
        if r < p0:
            u_in, loose, act = u_l0[i], 0.0, 1.0
        elif r < p0 + p1:
            sig = rng.uniform(2.0, 4.5)
            u_in = coarsen_undertone_to_soft_blob(u_l0[i], sigma=sig)
            loose = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
            act = 1.0
        elif r < p0 + p1 + p2:
            u_in, loose, act = u_l2[i], rng.uniform(0.60, 0.85), 1.0
        else:
            u_in, loose, act = u_l0[i], 0.0, 0.0

        # 8% CFG unconditional dropout on bare T2I (4% when 3D active) keeps CFG calibrated natively at 768px!
        cfg_drop_p = 0.08 if act < 0.5 else 0.04
        if rng.random() < cfg_drop_p:
            cond[i].copy_(u_emb_trim)
            cmask[i].copy_(u_msk_trim)
            owner[i].zero_()
            if act < 0.5:
                pass
            else:
                act = 0.0  # pure unconditional step for clean CFG!

        u_ins.append(u_in)
        looses.append(loose)
        actives.append(act)

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    return {
        "spec": spec,
        "x0": raw["latents"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cond": cond.to(device=device, dtype=cond_dt, non_blocking=True),
        "cmask": cmask.to(device=device, non_blocking=True),
        "owner": owner.to(device=device, non_blocking=True),
        "u_in": torch.stack(u_ins, dim=0).to(device=device, dtype=torch.float32, non_blocking=True),
        "u_gt": u_l0.to(device=device, dtype=torch.float32, non_blocking=True),
        "cm_l2": cm_l2.to(device=device, dtype=torch.long, non_blocking=True),
        "loose": torch.tensor(looses, device=device, dtype=torch.float32),
        "active": torch.tensor(actives, device=device, dtype=torch.float32),
    }


def compute_latent_hf_stats(latents: torch.Tensor) -> Dict[str, float]:
    """Measure FLUX.2 32-channel latent variance & 2D spatial high-frequency gradient energy."""
    z = latents.float()
    var = float(z.var(dim=(0, 2, 3)).mean().item())
    dx = (z[:, :, :, 1:] - z[:, :, :, :-1]).pow(2).mean()
    dy = (z[:, :, 1:, :] - z[:, :, :-1, :]).pow(2).mean()
    hf = float((0.5 * (dx + dy)).sqrt().item())
    return {"mean_ch_var": round(var, 5), "spatial_hf": round(hf, 5)}


# --------------------------------------------------------------------------- Training Loop (8x A40 DDP!)

def run_training(
    args: argparse.Namespace,
    rank: int,
    world: int,
    device: torch.device,
) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    cache_root = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # Pre-fetch V2 weights on rank 0 ONCE so ranks 1..7 read cleanly from local HF cache
    if rank == 0:
        from huggingface_hub import hf_hub_download
        if not Path(args.base_repo).is_dir():
            for fn in ("config.json", "model.safetensors"):
                hf_hub_download(args.base_repo, fn, token=tok_hf or None)
    if dist.is_initialized():
        dist.barrier()

    dit, mean_128, std_128, meta = load_v2_dit_fp32(
        args.base_repo, device=device, resume_safetensors=args.resume_ckpt or None, hf_token=tok_hf or None
    )

    # Freeze dormant SceneDoc encoder/conditioner paths; keep entire trunk + CoreImprint3D + SceneBlobBridge + FIND active!
    for name, p in dit.named_parameters():
        low = name.lower()
        p.requires_grad_(not any(tok in low for tok in ("scene_encoder.", "scene_conditioners.", ".scene_fusers.")))

    # Broadcast master fp32 weights from rank 0 so all 8 GPUs start bit-identical
    if dist.is_initialized():
        for p in dit.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    groups, p_stats = build_core_imprint3d_param_groups(
        dit,
        trunk_lr=args.trunk_lr,
        imprint3d_lr=args.imprint3d_lr,
        coop_lr=args.coop_lr,
        train_find_gain=True,
        muon_lr_ratio=args.muon_lr_ratio,
        weight_decay=args.trunk_wd,
    )
    # Apply weight decay ONLY to trunk interior Muon matrices (readouts & organs stay wd=0.0!)
    for g in groups:
        if not (g.get("muon", False) and str(g.get("name", "")).startswith("trunk")):
            g["weight_decay"] = 0.0

    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    grad_sync = FlatFp32GradSync(trainable_params, device=device)
    opt = ab.DifferentialMuonAdamOptimizer(groups)
    phase_bank = PhaseKeyBank(num_keys=MAX_CLUSTERS + 2, pairs=int(dit.config.phase_pairs), mode="simplex").to(device)
    store = MmapBucketStore(cache_root / "shards")
    sched_pairs, sched_weights = build_step_schedule_weights(store)

    if rank == 0:
        print(
            f"\n=== 8-GPU 512/768 MIXED-RES UPSCALE INIT ===\n"
            f"  world_size={world} | micro_batch={args.micro_batch} -> eff_batch={args.micro_batch * world}\n"
            f"  steps={args.steps} ({args.steps * args.micro_batch * world:,} total views) | grad_weight={args.grad_weight}\n"
            f"  LRs: trunk={args.trunk_lr} (muon {args.trunk_lr * args.muon_lr_ratio:.1e}), "
            f"i3d={args.imprint3d_lr}, coop={args.coop_lr}\n"
            f"  trainable_params={sum(p.numel() for p in trainable_params):,} / {sum(p.numel() for p in dit.parameters()):,}\n"
            f"  buckets={store.bucket_totals}\n"
            f"  schedule_pairs={[(s, b, round(w, 3)) for (s, b), w in zip(sched_pairs, sched_weights)]}",
            flush=True,
        )

    # Step-1 balanced w_3d computed cleanly on rank 0 on a 768px batch & broadcast!
    w_3d_t = torch.tensor([0.05], device=device, dtype=torch.float32)
    if rank == 0:
        probe_src, probe_bkt = sched_pairs[0]
        pb = prepare_training_microbatch(store, probe_src, probe_bkt, min(4, args.micro_batch), random.Random(77), device)
        probe_d = {
            "x0": pb["x0"],
            "cond": pb["cond"],
            "cmask": pb["cmask"],
            "u_in": pb["u_in"],
            "u_gt": pb["u_gt"],
            "looseness": torch.zeros_like(pb["loose"]),
            "active_mask": torch.ones_like(pb["active"]),
        }
        w_bal = ab._compute_step1_balanced_w3d(dit, probe_d, target_share=0.10, fallback=0.05)
        w_3d_t.fill_(float(max(0.01, min(0.15, w_bal))))
        dit.zero_grad(set_to_none=True)
    if dist.is_initialized():
        dist.broadcast(w_3d_t, src=0)
    w_3d = float(w_3d_t.item())
    if rank == 0:
        print(f"  Step-1 balanced w_3d = {w_3d:.4f}", flush=True)

    # Track PostHocEMA (g=8, g=16) ONLY on rank 0 (keeps VRAM clean on ranks 1..7!)
    phema = PostHocEMA(dit, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None

    dit.train()
    dit.gradient_checkpointing = bool(args.grad_checkpointing)
    rng_local = random.Random(args.seed + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(args.seed + rank * 31337 + 19)
    use_ac = device.type == "cuda"
    latent_ch = int(dit.config.patch_dim) // 4

    hist_768_vel, hist_768_grad, hist_512_vel, hist_l3d = [], [], [], []
    step_counts_tier = collections.Counter()
    t0 = time.monotonic()

    for step in range(int(args.steps)):
        lr_mult = ab._cosine_lr_scale(step, args.steps, warmup_steps=args.warmup_steps, min_ratio=0.10)
        opt.set_lr_scale(lr_mult)

        # Synchronized bucket-per-step across ALL 8 ranks (same seed -> exact same shape in lockstep!)
        rng_step = random.Random(args.seed * 31 + step)
        src_name, bkt_name = rng_step.choices(sched_pairs, weights=sched_weights, k=1)[0]
        batch = prepare_training_microbatch(store, src_name, bkt_name, args.micro_batch, rng_local, device)
        spec = batch["spec"]
        step_counts_tier[spec.tier] += 1

        x0 = batch["x0"]
        cb = batch["cond"]
        cmb = batch["cmask"]
        ownb = batch["owner"]
        u_in_b = batch["u_in"]
        u_gt_b = batch["u_gt"]
        clm_b = batch["cm_l2"]
        loose_b = batch["loose"]
        act_b = batch["active"]

        assign_b, q_ph, k_ph, q_bm, k_bm = sb2._build_assign_and_find_phases(
            clm_b, ownb, cmb, phase_bank, active_mask=act_b
        )
        has_find_tokens = bool(q_bm.any().item() and k_bm.any().item())

        u_t = torch.rand((args.micro_batch,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
        sh = float(spec.flow_shift)
        t = (sh * u_t) / (1.0 + (sh - 1.0) * u_t)
        eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
        xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        v_tgt = eps - x0
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                x_tok, t, gh, gw,
                cond=cb, cond_valid_mask=cmb,
                query_phases=(q_ph if has_find_tokens else None),
                key_phases=(k_ph if has_find_tokens else None),
                query_bound_mask=(q_bm if has_find_tokens else None),
                key_bound_mask=(k_bm if has_find_tokens else None),
                find_enabled=has_find_tokens,
                imprint3d_undertone=u_in_b,
                imprint3d_looseness=loose_b,
                imprint3d_active_mask=act_b,
                imprint3d_token_cluster_map=clm_b,
                scene_blob_assign_mask=assign_b,
                scene_blob_coop_scale=1.0,
                return_imprint3d_pred=True,
                return_imprint3d_writes=False,
            )
        l_flow, l_vel, l_grad = compute_highres_flow_loss(
            v_pred_tok, v_tgt_tok, t, gh, gw,
            channels=latent_ch, patch_size=2, x0_weight=0.25, grad_weight=args.grad_weight,
        )
        l3_dict = compute_subpredictor_3d_loss(pred_3d, u_gt_b)
        total_loss = l_flow + w_3d * l3_dict["loss_3d"]
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss on rank {rank} step {step} ({bkt_name}/{src_name}): {total_loss.item()}")
        total_loss.backward()

        # Exact fp32 flat-buffer all-reduce across all 8 GPUs (safe even when find_gain/bridge unused on a step!)
        grad_sync.sync()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        opt.step()
        if phema is not None:
            phema.update(dit)

        if spec.tier == "768":
            hist_768_vel.append(float(l_vel.item()))
            hist_768_grad.append(float(l_grad.item()))
        else:
            hist_512_vel.append(float(l_vel.item()))
        hist_l3d.append(float(l3_dict["loss_3d"].item()))

        if rank == 0 and ((step + 1) % args.log_every == 0 or (step + 1) == args.steps or step == 0):
            elapsed = time.monotonic() - t0
            sps = (step + 1) / max(elapsed, 1e-3)
            v768 = float(np.mean(hist_768_vel[-40:])) if hist_768_vel else 0.0
            g768 = float(np.mean(hist_768_grad[-40:])) if hist_768_grad else 0.0
            v512 = float(np.mean(hist_512_vel[-40:])) if hist_512_vel else 0.0
            l3m = float(np.mean(hist_l3d[-40:])) if hist_l3d else 0.0
            fg_m = float(np.mean([b.find_attn.find_gain.detach().float().mean().item() for b in dit.blocks if b.find_attn is not None]))
            vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            eta_min = ((args.steps - (step + 1)) / max(sps, 1e-6)) / 60.0
            print(
                f"  [step {step+1:5d}/{args.steps} | {bkt_name:7s}/{src_name:12s}] "
                f"v768={v768:.4f} g768={g768:.4f} v512={v512:.4f} l3d={l3m:.4f} | "
                f"gn={gnorm:.2f} fg={fg_m:.2f} lr={lr_mult:.3f} | "
                f"{1.0/max(sps,1e-6):.2f}s/st VRAM={vram_gb:.1f}GB ETA={eta_min:.1f}m",
                flush=True,
            )

        # Periodic pHEMA g=8 checkpointing + HF upload safety net on Rank 0!
        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
            if rank == 0:
                ckpt_p = out_dir / f"ckpt_step{step+1:06d}_phema_g8.safetensors"
                sd_save = {
                    ("model." + k): (phema.shadows[8.0][k].detach().cpu().contiguous() if (phema is not None and k in phema.shadows[8.0]) else v.detach().cpu().contiguous())
                    for k, v in dit.state_dict().items()
                }
                st.save_file(sd_save, str(ckpt_p), metadata={"format": "pt", "step": str(step + 1)})
                print(f"  [CKPT] Saved {ckpt_p.name} ({ckpt_p.stat().st_size / 1e9:.2f} GB)", flush=True)
                if tok_hf and args.upload_ckpts:
                    try:
                        from huggingface_hub import HfApi
                        api = HfApi(token=tok_hf)
                        api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
                        api.upload_file(
                            path_or_fileobj=str(ckpt_p),
                            path_in_repo=_join_repo_path(args.hf_upload_prefix, f"checkpoints/{ckpt_p.name}"),
                            repo_id=args.hf_upload_repo,
                            repo_type="model",
                        )
                        print(f"  [CKPT] Uploaded {ckpt_p.name} to {args.hf_upload_repo}", flush=True)
                    except Exception as e:
                        print(f"  [CKPT WARN] HF upload failed (non-fatal): {e}", flush=True)
            if dist.is_initialized():
                dist.barrier()

    dit.gradient_checkpointing = False
    wall_s = time.monotonic() - t0
    train_rec = {
        "steps": int(args.steps),
        "world_size": int(world),
        "micro_batch": int(args.micro_batch),
        "effective_batch": int(args.micro_batch * world),
        "total_views": int(args.steps * args.micro_batch * world),
        "wall_sec": round(wall_s, 1),
        "sec_per_step": round(wall_s / max(1, args.steps), 3),
        "tier_steps": dict(step_counts_tier),
        "w_3d_balanced": round(w_3d, 4),
        "grad_weight": float(args.grad_weight),
        "v768_start": round(float(np.mean(hist_768_vel[:16])), 5) if hist_768_vel else None,
        "v768_end": round(float(np.mean(hist_768_vel[-40:])), 5) if hist_768_vel else None,
        "g768_end": round(float(np.mean(hist_768_grad[-40:])), 5) if hist_768_grad else None,
        "v512_end": round(float(np.mean(hist_512_vel[-40:])), 5) if hist_512_vel else None,
        "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
        "mean_find_gain": round(float(np.mean([b.find_attn.find_gain.detach().float().mean().item() for b in dit.blocks if b.find_attn is not None])), 3),
        "max_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
    }

    # Copy pHEMA g=8 into dit on rank 0 & save final raw checkpoint before eval
    if rank == 0:
        if phema is not None:
            with torch.no_grad():
                cur_sd = dit.state_dict()
                for k, sh in phema.shadows[8.0].items():
                    if k in cur_sd:
                        cur_sd[k].copy_(sh.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
        final_st = out_dir / "final_phema_g8.safetensors"
        st.save_file(
            {("model." + k): v.detach().cpu().contiguous() for k, v in dit.state_dict().items()},
            str(final_st),
            metadata={"format": "pt", "step": str(args.steps)},
        )
        rec_p = out_dir / "train_receipt.json"
        rec_p.write_text(json.dumps(train_rec, indent=2), encoding="utf-8")
        print(f"[TRAIN DONE] Saved {final_st} | {json.dumps(train_rec)}", flush=True)
        if tok_hf and args.upload_ckpts:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=tok_hf)
                api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
                ckpt_name = f"ckpt_step{int(args.steps):06d}_phema_g8.safetensors"
                api.upload_file(
                    path_or_fileobj=str(final_st),
                    path_in_repo=_join_repo_path(args.hf_upload_prefix, f"checkpoints/{ckpt_name}"),
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
                api.upload_file(
                    path_or_fileobj=str(rec_p),
                    path_in_repo=_join_repo_path(args.hf_upload_prefix, f"checkpoints/train_receipt_step{int(args.steps):06d}.json"),
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
                print(f"  [CKPT] Uploaded final {ckpt_name} + receipt to {args.hf_upload_repo}", flush=True)
            except Exception as e:
                print(f"  [CKPT WARN] Final HF upload failed (non-fatal): {e}", flush=True)

    del opt, grad_sync, phema
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    return dit, mean_128, std_128, meta, train_rec


# --------------------------------------------------------------------------- Comprehensive Raw Uncensored 768px Evaluation

@torch.no_grad()
def run_full_768_evaluation(
    args: argparse.Namespace,
    dit_768: UnifiedFlowDiT,
    mean_128: torch.Tensor,
    std_128: torch.Tensor,
    train_rec: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Raw uncensored 768px + 512px evaluation suite (Sheets U1, U2, U3, U4) + license-accurate HF AutoModel export."""
    from huggingface_hub import HfApi

    t_ev0 = time.monotonic()
    out_dir = Path(args.out_dir)
    cache_root = Path(args.cache_dir)
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    dit_768.eval()
    phase_bank = PhaseKeyBank(num_keys=MAX_CLUSTERS + 2, pairs=int(dit_768.config.phase_pairs), mode="simplex").to(device)
    eval_data = json.loads((cache_root / "eval_manifest.json").read_text(encoding="utf-8"))
    docci_val = eval_data["docci_val"]
    coco_val = eval_data["coco_val"]

    # 1. Build 768x768 2-Blob Object-Swap & Optics-Swap counterfactuals (exact V2 zero-cheat protocol at 768px!)
    swap_pairs: List[Tuple[str, str]] = [
        ("glossy red apple", "ornate vintage brass teapot"),
        ("fluffy orange tabby cat", "emerald ceramic flower vase"),
        ("brown plush teddy bear", "tall cobalt blue glass bottle"),
        ("rustic wooden dining chair", "lush green potted fern plant"),
        ("classic leather backpack", "white porcelain coffee mug"),
        ("golden retriever dog", "bright red metal fire hydrant"),
    ]
    opt_std = "warm natural daylight, crisp photographic detail, wooden table surface"
    optics_regimes = [
        ("warm_sunlit", "bright golden afternoon window sunlight, warm amber glow, vivid rich colors"),
        ("cool_moody", "dim moody cool blue moonlight, dark dramatic shadows, low-key twilight tone"),
        ("studio_crisp", "balanced neutral natural daylight, clean realistic photographic tone"),
    ]
    swap_u768, swap_cm768, swap_clay768 = [], [], []
    ps_swap_ab: List[Tuple[str, List[Tuple[int, int, int]]]] = []
    for idx, (oa, ob) in enumerate(swap_pairs):
        shp_l = ("ellipsoid", "ellipsoid", "capsule", "box", "box", "capsule")[idx]
        shp_r = ("box", "capsule", "capsule", "ellipsoid", "ellipsoid", "capsule")[idx]
        pr_l = FittedPrimitive3D(shape=shp_l, rank_id=1, center_xy=(-0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.68, depth_thickness=0.14, area_frac=0.16)
        pr_r = FittedPrimitive3D(shape=shp_r, rank_id=2, center_xy=(0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.66, depth_thickness=0.14, area_frac=0.16)
        bu = build_custom_primitives_undertone([pr_l, pr_r], out_h=96, out_w=96, patch_size=2)
        swap_u768.append(bu.undertone.cpu())
        swap_cm768.append(bu.token_cluster_map.cpu().long())
        swap_clay768.append(bu.undertone[15].cpu())
        p_ab, sp_ab = build_structured_blob_prompt([(1, oa), (2, ob)], optics_text=opt_std, caption_text=None, shuffle_order=False)
        ps_swap_ab.append((p_ab, sp_ab))

    u_sw768 = torch.stack(swap_u768, 0)
    cm_sw768 = torch.stack(swap_cm768, 0)
    gt_d_sw768 = [((u_sw768[k, 0] + 1.0) * 0.5).clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]
    gt_fg_sw768 = [u_sw768[k, 6].clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]

    ps_opt_map: Dict[str, List[Tuple[str, List[Tuple[int, int, int]]]]] = {
        rn: [build_structured_blob_prompt([(1, oa), (2, ob)], optics_text=ot, caption_text=None, shuffle_order=False) for oa, ob in swap_pairs]
        for rn, ot in optics_regimes
    }

    # Curated Multi-Aspect 768px Showcase prompts (all 5 buckets, 100% SFW adult/object/nature/architecture!)
    showcase_specs: List[Tuple[str, str, str]] = [
        ("768x768", "Adult Portrait (1:1)", "close-up natural portrait of a smiling woman in her thirties with wavy chestnut hair and freckles, wearing a knitted olive sweater, soft window daylight, shallow depth of field, warm wooden studio background"),
        ("768x768", "Still Life (1:1)", "crisp studio photograph of a glossy red apple beside an ornate brass teapot and a white ceramic cup on a weathered oak table, warm golden afternoon side light, natural shadows"),
        ("768x768", "Botanical (1:1)", "macro photograph of fresh orange monarch butterfly resting on bright purple lavender blossoms, soft sunlit green garden bokeh, sharp wing vein textures"),
        ("896x640", "Coastal Landscape (7:5)", "wide landscape photograph of rugged basalt sea cliffs overlooking turquoise ocean waves crashing on white sand at golden hour, warm glowing clouds across a pastel sky"),
        ("896x640", "Architecture (7:5)", "architectural photograph of a minimalist sunlit courtyard with warm travertine stone walls, arched concrete colonnade, still reflecting pool, crisp geometric afternoon shadows"),
        ("896x640", "Liminal Corridor (7:5)", "wide atmospheric photograph of an empty vintage shopping mall atrium at dusk, checkered terrazzo floor reflecting soft teal fluorescent skylights, potted palms in geometric planters"),
        ("640x896", "Urban Street (5:7)", "vertical street photograph of a rain-slicked Tokyo alleyway at night, glowing warm amber paper lanterns and blue neon signs reflecting in puddles on dark cobblestone"),
        ("640x896", "Adult Portrait (5:7)", "vertical editorial portrait of a bearded man in his forties wearing round tortoiseshell glasses and a navy wool coat, standing on an overcast city bridge, crisp photographic detail"),
        ("640x896", "Botanical Interior (5:7)", "vertical interior photograph of a bright sunlit greenhouse conservatory filled with tall monstera and fern plants in terracotta pots, white iron glass roof, morning light rays"),
        ("960x576", "Cinematic Road (5:3)", "cinematic wide photograph of a winding desert highway stretching toward red sandstone mesas under a dramatic twilight purple and orange sky, clean asphalt with yellow center lines"),
        ("960x576", "Cozy Cafe (5:3)", "wide interior photograph of a warm neighborhood coffee shop with dark walnut tables, brass espresso machine, chalkboard menu, sunlit window looking onto green street trees"),
        ("576x960", "Lighthouse (3:5)", "tall vertical photograph of a white striped coastal lighthouse perched on rocky granite cliffs above crashing foam waves, dramatic slate blue storm clouds breaking into sunlight"),
    ]

    # Load held-out DOCCI val images (8 for U1 baseline compare, 6 for U3 3D lock) & COCO val2017 (8 for U3 4-way)
    n_dv = min(8, len(docci_val))
    dv_items = docci_val[:n_dv]
    dv_pils_768: List[Image.Image] = []
    dv_pils_512: List[Image.Image] = []
    for it in dv_items:
        sp = ALL_BUCKETS[it["bucket"]]
        with Image.open(it["img_path"]) as im:
            rgb = im.convert("RGB")
            dv_pils_768.append(ImageOps.fit(rgb, (sp.width, sp.height), method=Image.LANCZOS))
            dv_pils_512.append(ImageOps.fit(rgb, (512, 512), method=Image.LANCZOS))

    n_cv = min(8, len(coco_val))
    cv_items = coco_val[:n_cv]
    cv_pils_512: List[Image.Image] = []
    for it in cv_items:
        with Image.open(it["img_path"]) as im:
            cv_pils_512.append(ImageOps.fit(im.convert("RGB"), (512, 512), method=Image.LANCZOS))

    # Depth-Anything-V2 pass for DOCCI val 768px & COCO val 512px
    print("\n=== [EVAL 1/5] EXTRACTING HELD-OUT DOCCI-VAL 768px & COCO-VAL 512px 3D UNDERTONES ===", flush=True)
    da_est = ab.DepthAnythingEstimator(device=device)
    dv_u0, dv_u2, dv_cm2, dv_depths, dv_fgs = [], [], [], [], []
    for i, it in enumerate(dv_items):
        sp = ALL_BUCKETS[it["bucket"]]
        d_i = da_est.predict_batch([dv_pils_768[i]], out_h=sp.lat_h, out_w=sp.lat_w, batch_size=1)[0]
        bu0 = extract_undertone_from_real_image(d_i.to(device), out_h=sp.lat_h, out_w=sp.lat_w, patch_size=2)
        bu2, _ = fit_primitive_blobs_from_masks_and_depth(d_i, None, out_h=sp.lat_h, out_w=sp.lat_w, patch_size=2, max_instances=MAX_CLUSTERS, shape_policy="aspect_heuristic", seed=4400 + i)
        dv_u0.append(bu0.undertone.cpu())
        dv_u2.append(bu2.undertone.cpu())
        dv_cm2.append(bu2.token_cluster_map.cpu().long())
        dv_depths.append(d_i.numpy())
        dv_fgs.append(bu0.undertone[6].clamp(0.0, 1.0).cpu().numpy())

    cv_depths = da_est.predict_batch(cv_pils_512, out_h=64, out_w=64, batch_size=8)
    cv_u0_l, cv_u2_l, cv_cm2_l, cv_fgs = [], [], [], []
    ps_cv_full: List[Tuple[str, List[Tuple[int, int, int]]]] = []
    for i, it in enumerate(cv_items):
        bu0 = extract_undertone_from_real_image(cv_depths[i].to(device), out_h=64, out_w=64, patch_size=2)
        cv_u0_l.append(bu0.undertone.cpu())
        cv_fgs.append(bu0.undertone[6].clamp(0.0, 1.0).cpu().numpy())
        masks_i, cats_i = [], []
        for a in it.get("anns", []):
            m = rasterize_coco_segmentation_aspect(a["seg"], it["orig_h"], it["orig_w"], 512, 512, 64, 64)
            if m is not None and float(m.mean()) >= 0.012:
                masks_i.append(m)
                cats_i.append(a["cat"])
        bu2, fitted = fit_primitive_blobs_from_masks_and_depth(
            cv_depths[i], masks_i if masks_i else None, out_h=64, out_w=64, patch_size=2,
            max_instances=MAX_CLUSTERS, shape_policy="aspect_heuristic", seed=8800 + i,
        )
        cv_u2_l.append(bu2.undertone.cpu())
        cv_cm2_l.append(bu2.token_cluster_map.cpu().long())
        blob_labels = []
        if masks_i:
            oid_to_pr = {ID_FIRST_BLOB + (pr.rank_id - 1): pr for pr in fitted}
            for cl in bu2.surviving_clusters:
                pr = oid_to_pr.get(int(cl.source_object_id))
                if pr is not None and 0 <= pr.source_idx < len(cats_i):
                    blob_labels.append((int(cl.rank_id), cats_i[pr.source_idx]))
        opt_t = _describe_photo_optics(cv_pils_512[i])
        ps_cv_full.append(build_structured_blob_prompt(blob_labels, optics_text=opt_t, caption_text=it["prompt"], shuffle_order=False))
    cv_u0 = torch.stack(cv_u0_l, 0)
    cv_u2 = torch.stack(cv_u2_l, 0)
    cv_cm2 = torch.stack(cv_cm2_l, 0)
    da_est.model.to("cpu")
    torch.cuda.empty_cache()

    # 2. Single batched Lucia 2B v1.2 pass for ALL eval prompts!
    print("=== [EVAL 2/5] ENCODING ALL EVAL PROMPTS WITH LUCIA 2B v1.2 ===", flush=True)
    ps_dv = [(it["prompt"], []) for it in dv_items]
    ps_show = [(p, []) for _, _, p in showcase_specs]
    flat_ps = ps_dv + ps_cv_full + ps_swap_ab + ps_show
    for rn, _ in optics_regimes:
        flat_ps = flat_ps + ps_opt_map[rn]
    all_c, all_m, all_o, uncond_e, uncond_m = sb2._encode_full_sequence_with_blob_owners(
        flat_ps, device=device, max_length=MAX_SEQ_LEN, batch_size=32
    )
    cur = 0
    c_dv, m_dv, o_dv = all_c[cur : cur + n_dv], all_m[cur : cur + n_dv], all_o[cur : cur + n_dv]; cur += n_dv
    c_cv, m_cv, o_cv = all_c[cur : cur + n_cv], all_m[cur : cur + n_cv], all_o[cur : cur + n_cv]; cur += n_cv
    n_sw = len(swap_pairs)
    c_sw_ab, m_sw_ab, o_sw_ab = all_c[cur : cur + n_sw], all_m[cur : cur + n_sw], all_o[cur : cur + n_sw]; cur += n_sw
    c_sw_ba, m_sw_ba = c_sw_ab.clone(), m_sw_ab.clone()
    o_sw_ba = torch.where(o_sw_ab == 1, torch.full_like(o_sw_ab, 2), torch.where(o_sw_ab == 2, torch.full_like(o_sw_ab, 1), o_sw_ab))
    assert float((c_sw_ab.float() - c_sw_ba.float()).abs().max().item()) == 0.0
    n_sh = len(showcase_specs)
    c_sh, m_sh = all_c[cur : cur + n_sh], all_m[cur : cur + n_sh]; cur += n_sh
    opt_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for rn, _ in optics_regimes:
        opt_embs[rn] = (all_c[cur : cur + n_sw], all_m[cur : cur + n_sw], all_o[cur : cur + n_sw]); cur += n_sw
    uncond_dev, uncond_m_dev = uncond_e.to(device), uncond_m.to(device)

    vae = ab._load_flux2_vae(device=device)
    clip_scorer = gf.ClipScorer(device=device)

    # Encode real DOCCI val 768px & COCO val 512px latents for latent HF parity + Blind RGB 3D Spine!
    dv_real_lats = [ab._norm_lat(ab._vae_encode_pils(vae, [dv_pils_768[i]], device=device, batch_size=1), mean_128, std_128) for i in range(n_dv)]
    cv_real_lats = ab._norm_lat(ab._vae_encode_pils(vae, cv_pils_512, device=device, batch_size=8), mean_128, std_128)
    real_hf_768 = [compute_latent_hf_stats(z) for z in dv_real_lats]

    # 3. Sample Upscaled 768px Model across ALL 4 Proof Suites!
    print("=== [EVAL 3/5] SAMPLING UPSCALED 768px MODEL (U1 DOCCI, U2 768 SWAP+OPTICS, U3 3D+COCO, U4 SHOWCASE) ===", flush=True)
    # U1 & U3A: Unseen DOCCI val multi-aspect (Bare T2I + 3D Locked l=0.0 + Blob Morph l=0.72 + Blind RGB 3D Spine!)
    dv_gen_768_bare, dv_gen_768_l0, dv_gen_768_l2, dv_gen_lats = [], [], [], []
    dv_blind_depths = []
    for i, it in enumerate(dv_items):
        sp = ALL_BUCKETS[it["bucket"]]
        ci, mi, oi = c_dv[i : i + 1].to(device), m_dv[i : i + 1].to(device), o_dv[i : i + 1].to(device)
        z_bare = sample_dit_multiaspect(dit_768, phase_bank, ci, mi, oi, uncond_dev, uncond_m_dev, lat_h=sp.lat_h, lat_w=sp.lat_w, undertone=None, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False, shift=3.1, seed=5500 + i, batch_size=1)
        dv_gen_lats.append(z_bare)
        dv_gen_768_bare.append(ab._vae_decode_latents(vae, z_bare, mean_128, std_128, device=device, batch_size=1)[0])

        if i < 6:
            z_l0 = sample_dit_multiaspect(dit_768, phase_bank, ci, mi, oi, uncond_dev, uncond_m_dev, lat_h=sp.lat_h, lat_w=sp.lat_w, undertone=dv_u0[i].unsqueeze(0).to(device), cluster_map=dv_cm2[i].unsqueeze(0).to(device), looseness=0.0, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=False, shift=3.1, seed=5500 + i, batch_size=1)
            z_l2 = sample_dit_multiaspect(dit_768, phase_bank, ci, mi, oi, uncond_dev, uncond_m_dev, lat_h=sp.lat_h, lat_w=sp.lat_w, undertone=dv_u2[i].unsqueeze(0).to(device), cluster_map=dv_cm2[i].unsqueeze(0).to(device), looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=False, shift=3.1, seed=5500 + i, batch_size=1)
            dv_gen_768_l0.append(ab._vae_decode_latents(vae, z_l0, mean_128, std_128, device=device, batch_size=1)[0])
            dv_gen_768_l2.append(ab._vae_decode_latents(vae, z_l2, mean_128, std_128, device=device, batch_size=1)[0])

            # 768px Blind RGB 3D Spine!
            x_tok, gh, gw = _patchify_4d(dv_real_lats[i].to(device), 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, p3d, _ = dit_768.forward_with_imprint3d(
                    x_tok, torch.tensor([0.10], device=device), gh, gw,
                    cond=uncond_dev, cond_valid_mask=uncond_m_dev, find_enabled=False,
                    imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0, return_imprint3d_pred=True,
                )
            dv_blind_depths.append(p3d["depth_inv"][0, 0].float().cpu())

    up_hf_768 = [compute_latent_hf_stats(z) for z in dv_gen_lats]

    # U2: 768x768 Causal 2-Blob Object-Swap (BIT-IDENTICAL TEXT!) & Optics-Swap!
    u_sw_d, cm_sw_d = u_sw768.to(device), cm_sw768.to(device)
    z_ab_768 = sample_dit_multiaspect(dit_768, phase_bank, c_sw_ab.to(device), m_sw_ab.to(device), o_sw_ab.to(device), uncond_dev, uncond_m_dev, lat_h=96, lat_w=96, undertone=u_sw_d, cluster_map=cm_sw_d, looseness=0.72, coop_scale=1.0, find_enabled=True, shift=3.1, seed=7700, batch_size=3)
    z_ba_768 = sample_dit_multiaspect(dit_768, phase_bank, c_sw_ba.to(device), m_sw_ba.to(device), o_sw_ba.to(device), uncond_dev, uncond_m_dev, lat_h=96, lat_w=96, undertone=u_sw_d, cluster_map=cm_sw_d, looseness=0.72, coop_scale=1.0, find_enabled=True, shift=3.1, seed=7700, batch_size=3)
    z_ab_unc = sample_dit_multiaspect(dit_768, phase_bank, c_sw_ab.to(device), m_sw_ab.to(device), o_sw_ab.to(device), uncond_dev, uncond_m_dev, lat_h=96, lat_w=96, undertone=u_sw_d, cluster_map=cm_sw_d, looseness=0.72, coop_scale=0.0, find_enabled=False, shift=3.1, seed=7700, batch_size=3)
    z_ba_unc = sample_dit_multiaspect(dit_768, phase_bank, c_sw_ba.to(device), m_sw_ba.to(device), o_sw_ba.to(device), uncond_dev, uncond_m_dev, lat_h=96, lat_w=96, undertone=u_sw_d, cluster_map=cm_sw_d, looseness=0.72, coop_scale=0.0, find_enabled=False, shift=3.1, seed=7700, batch_size=3)
    pils_ab_768 = ab._vae_decode_latents(vae, z_ab_768, mean_128, std_128, device=device, batch_size=3)
    pils_ba_768 = ab._vae_decode_latents(vae, z_ba_768, mean_128, std_128, device=device, batch_size=3)
    pils_ab_unc = ab._vae_decode_latents(vae, z_ab_unc, mean_128, std_128, device=device, batch_size=3)
    pils_ba_unc = ab._vae_decode_latents(vae, z_ba_unc, mean_128, std_128, device=device, batch_size=3)

    opt_pils_768: Dict[str, List[Image.Image]] = {}
    for rn, _ in optics_regimes:
        co, mo, oo = opt_embs[rn]
        zo = sample_dit_multiaspect(dit_768, phase_bank, co.to(device), mo.to(device), oo.to(device), uncond_dev, uncond_m_dev, lat_h=96, lat_w=96, undertone=u_sw_d, cluster_map=cm_sw_d, looseness=0.72, coop_scale=1.0, find_enabled=True, shift=3.1, seed=7700, batch_size=3)
        opt_pils_768[rn] = ab._vae_decode_latents(vae, zo, mean_128, std_128, device=device, batch_size=3)

    # U3B: Unseen COCO val2017 512px 4-Way Isolation + Blind RGB 3D Spine (zero-regression proof!)
    ce, me, oe = c_cv.to(device), m_cv.to(device), o_cv.to(device)
    u2_cv, cm2_cv = cv_u2.to(device), cv_cm2.to(device)
    zc_bare = sample_dit_multiaspect(dit_768, phase_bank, ce, me, oe, uncond_dev, uncond_m_dev, lat_h=64, lat_w=64, undertone=None, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False, shift=2.5, seed=6600, batch_size=8)
    zc_unc = sample_dit_multiaspect(dit_768, phase_bank, ce, me, oe, uncond_dev, uncond_m_dev, lat_h=64, lat_w=64, undertone=u2_cv, cluster_map=cm2_cv, looseness=0.72, imprint3d_scale=1.0, coop_scale=0.0, find_enabled=False, shift=2.5, seed=6600, batch_size=8)
    zc_full = sample_dit_multiaspect(dit_768, phase_bank, ce, me, oe, uncond_dev, uncond_m_dev, lat_h=64, lat_w=64, undertone=u2_cv, cluster_map=cm2_cv, looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=True, shift=2.5, seed=6600, batch_size=8)
    pils_c_bare = ab._vae_decode_latents(vae, zc_bare, mean_128, std_128, device=device, batch_size=8)
    pils_c_unc = ab._vae_decode_latents(vae, zc_unc, mean_128, std_128, device=device, batch_size=8)
    pils_c_full = ab._vae_decode_latents(vae, zc_full, mean_128, std_128, device=device, batch_size=8)

    x_cv_tok, gh_cv, gw_cv = _patchify_4d(cv_real_lats.to(device), 2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, p3d_cv_blind, _ = dit_768.forward_with_imprint3d(
            x_cv_tok, torch.full((n_cv,), 0.10, device=device), gh_cv, gw_cv,
            cond=uncond_dev.expand(n_cv, -1, -1), cond_valid_mask=uncond_m_dev.expand(n_cv, -1),
            find_enabled=False, imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0, return_imprint3d_pred=True,
        )

    # U4: 12 Curated Multi-Aspect 768px Showcase Generations (all 5 native aspect buckets!)
    showcase_pils: List[Image.Image] = []
    for i, (bname, _, _) in enumerate(showcase_specs):
        sp = ALL_BUCKETS[bname]
        zs = sample_dit_multiaspect(
            dit_768, phase_bank, c_sh[i : i + 1].to(device), m_sh[i : i + 1].to(device), None,
            uncond_dev, uncond_m_dev, lat_h=sp.lat_h, lat_w=sp.lat_w,
            undertone=None, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False,
            shift=3.1, seed=9100 + i, batch_size=1,
        )
        showcase_pils.append(ab._vae_decode_latents(vae, zs, mean_128, std_128, device=device, batch_size=1)[0])

    # Move upscaled model to CPU & load V2 512px baseline briefly for exact head-to-head U1 comparison!
    dit_768_cpu = dit_768.to("cpu")
    torch.cuda.empty_cache()

    print("=== [EVAL 4/5] HEAD-TO-HEAD BASELINE COMPARISON (V2 512px & V2 ZERO-SHOT 768px) ===", flush=True)
    dit_v2, _, _, _ = load_v2_dit_fp32(args.base_repo, device=device, hf_token=tok_hf or None)
    dit_v2.eval()
    v2_512_pils, v2_768_pils, v2_768_lats = [], [], []
    for i, it in enumerate(dv_items):
        sp = ALL_BUCKETS[it["bucket"]]
        ci, mi, oi = c_dv[i : i + 1].to(device), m_dv[i : i + 1].to(device), o_dv[i : i + 1].to(device)
        z5 = sample_dit_multiaspect(dit_v2, phase_bank, ci, mi, oi, uncond_dev, uncond_m_dev, lat_h=64, lat_w=64, undertone=None, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False, shift=2.5, seed=5500 + i, batch_size=1)
        z7 = sample_dit_multiaspect(dit_v2, phase_bank, ci, mi, oi, uncond_dev, uncond_m_dev, lat_h=sp.lat_h, lat_w=sp.lat_w, undertone=None, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False, shift=3.1, seed=5500 + i, batch_size=1)
        v2_512_pils.append(ab._vae_decode_latents(vae, z5, mean_128, std_128, device=device, batch_size=1)[0])
        v2_768_pils.append(ab._vae_decode_latents(vae, z7, mean_128, std_128, device=device, batch_size=1)[0])
        v2_768_lats.append(z7)
    v2_hf_768 = [compute_latent_hf_stats(z) for z in v2_768_lats]
    del dit_v2
    gc.collect()
    torch.cuda.empty_cache()

    # Quantitative metrics (CLIP, Sharpness, FLUX.2 32ch var_ratio & spatial_hf_ratio, 3D depth lock, Swap margin!)
    da_est.model.to(device)
    dv_prompts = [it["prompt"] for it in dv_items]
    u1_metrics = {
        "real_docci_768": {
            "clip": round(float(np.mean(clip_scorer.score_pairs(dv_pils_768, dv_prompts))), 2),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in dv_pils_768])), 6),
            "mean_ch_var": round(float(np.mean([x["mean_ch_var"] for x in real_hf_768])), 4),
            "spatial_hf": round(float(np.mean([x["spatial_hf"] for x in real_hf_768])), 4),
        },
        "v2_baseline_512": {
            "clip": round(float(np.mean(clip_scorer.score_pairs(v2_512_pils, dv_prompts))), 2),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in v2_512_pils])), 6),
        },
        "v2_zeroshot_768": {
            "clip": round(float(np.mean(clip_scorer.score_pairs(v2_768_pils, dv_prompts))), 2),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in v2_768_pils])), 6),
            "var_ratio": round(float(np.mean([x["mean_ch_var"] for x in v2_hf_768]) / max(1e-6, np.mean([x["mean_ch_var"] for x in real_hf_768]))), 4),
            "spatial_hf_ratio": round(float(np.mean([x["spatial_hf"] for x in v2_hf_768]) / max(1e-6, np.mean([x["spatial_hf"] for x in real_hf_768]))), 4),
        },
        "upscaled_768_phema_g8": {
            "clip": round(float(np.mean(clip_scorer.score_pairs(dv_gen_768_bare, dv_prompts))), 2),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in dv_gen_768_bare])), 6),
            "var_ratio": round(float(np.mean([x["mean_ch_var"] for x in up_hf_768]) / max(1e-6, np.mean([x["mean_ch_var"] for x in real_hf_768]))), 4),
            "spatial_hf_ratio": round(float(np.mean([x["spatial_hf"] for x in up_hf_768]) / max(1e-6, np.mean([x["spatial_hf"] for x in real_hf_768]))), 4),
        },
    }
    print(f"  [U1 DOCCI-VAL 768px] {json.dumps(u1_metrics)}", flush=True)

    # U2 Metrics: 768px 2-blob swap + optics swap
    sw_768_full = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_768, pils_ba_768, swap_pairs)
    sw_768_unc = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_unc, pils_ba_unc, swap_pairs)
    da_sw = da_est.predict_batch(pils_ab_768, out_h=96, out_w=96, batch_size=3)
    sw_768_dt = round(float(np.mean([compute_depth_gauges(da_sw[k], gt_d_sw768[k], gt_fg_sw768[k])["r_detrend"] for k in range(n_sw)])), 4)
    opt_metrics_768: Dict[str, Dict[str, float]] = {}
    for rn, _ in optics_regimes:
        po = opt_pils_768[rn]
        dao = da_est.predict_batch(po, out_h=96, out_w=96, batch_size=3)
        dts = [compute_depth_gauges(dao[k], gt_d_sw768[k], gt_fg_sw768[k])["r_detrend"] for k in range(n_sw)]
        lws = [sb1._photo_luma_and_warmth(p) for p in po]
        opt_metrics_768[rn] = {
            "r_detrend": round(float(np.mean(dts)), 4),
            "mean_luma": round(float(np.mean([x[0] for x in lws])), 4),
            "mean_warmth_rb": round(float(np.mean([x[1] for x in lws])), 4),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in po])), 6),
        }
    print(f"  [U2 SWAP 768px] coop+FIND margin={sw_768_full['mean_swap_margin']:+.2f} flip={sw_768_full['exact_4way_flip_count']}/{n_sw} dt={sw_768_dt} | unc margin={sw_768_unc['mean_swap_margin']:+.2f}", flush=True)
    print(f"  [U2 OPTICS 768px] {json.dumps(opt_metrics_768)}", flush=True)

    # U3A Metrics: 768px DOCCI 3D Lock & Blind RGB 3D Spine
    dv_l0_dts, dv_l2_dts, dv_bl_rs, dv_bl_dts = [], [], [], []
    for i in range(min(6, n_dv)):
        sp = ALL_BUCKETS[dv_items[i]["bucket"]]
        d_l0 = da_est.predict_batch([dv_gen_768_l0[i]], out_h=sp.lat_h, out_w=sp.lat_w, batch_size=1)[0]
        d_l2 = da_est.predict_batch([dv_gen_768_l2[i]], out_h=sp.lat_h, out_w=sp.lat_w, batch_size=1)[0]
        dv_l0_dts.append(compute_depth_gauges(d_l0, dv_depths[i], dv_fgs[i])["r_detrend"])
        dv_l2_dts.append(compute_depth_gauges(d_l2, dv_depths[i], dv_fgs[i])["r_detrend"])
        g_bl = compute_depth_gauges(dv_blind_depths[i], dv_depths[i], dv_fgs[i])
        dv_bl_rs.append(g_bl["r_raw"])
        dv_bl_dts.append(g_bl["r_detrend"])
    u3_docci_3d = {
        "l0_exact_r_detrend": round(float(np.mean(dv_l0_dts)), 4),
        "l2_morph_r_detrend": round(float(np.mean(dv_l2_dts)), 4),
        "blind_spine_768_r_raw": round(float(np.mean(dv_bl_rs)), 4),
        "blind_spine_768_r_detrend": round(float(np.mean(dv_bl_dts)), 4),
    }

    # U3B Metrics: COCO val2017 512px 4-way & Blind Spine
    cv_caps = [it["caption"] for it in cv_items]
    coco_3way: Dict[str, Dict[str, float]] = {}
    for ctag, cpils in (("bare", pils_c_bare), ("3d_only", pils_c_unc), ("coop_find", pils_c_full)):
        cda = da_est.predict_batch(cpils, out_h=64, out_w=64, batch_size=8)
        cgs = [compute_depth_gauges(cda[i], cv_depths[i], cv_fgs[i]) for i in range(n_cv)]
        coco_3way[ctag] = {
            "r_raw": round(float(np.mean([g["r_raw"] for g in cgs])), 4),
            "r_detrend": round(float(np.mean([g["r_detrend"] for g in cgs])), 4),
            "clip": round(float(np.mean(clip_scorer.score_pairs(cpils, cv_caps))), 2),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in cpils])), 6),
        }
    cb_gs = [compute_depth_gauges(p3d_cv_blind["depth_inv"][i, 0], cv_depths[i], cv_fgs[i]) for i in range(n_cv)]
    coco_blind_512 = {
        "r_raw": round(float(np.mean([g["r_raw"] for g in cb_gs])), 4),
        "r_detrend": round(float(np.mean([g["r_detrend"] for g in cb_gs])), 4),
    }
    show_clip = round(float(np.mean(clip_scorer.score_pairs(showcase_pils, [p for _, _, p in showcase_specs]))), 2)
    show_sharp = round(float(np.mean([compute_laplacian_sharpness(p) for p in showcase_pils])), 6)
    print(f"  [U3 DOCCI-768 3D] {json.dumps(u3_docci_3d)} | [COCO-512] {json.dumps(coco_3way)} | [BLIND-512] {coco_blind_512}", flush=True)

    # 4. Build 4 RAW UNCENSORED Contact Sheets (pad aspect-preserving onto clean dark tile frame!)
    print("=== [EVAL 5/5] BUILDING 4 RAW UNCENSORED SHEETS & LICENSE-SAFE HF AUTOMODEL BUNDLE ===", flush=True)

    def _fit_tile(im: Image.Image, size: int = 240) -> Image.Image:
        out = Image.new("RGB", (size, size), (18, 18, 22))
        cpy = im.convert("RGB").copy()
        cpy.thumbnail((size, size), Image.LANCZOS)
        ox = (size - cpy.width) // 2
        oy = (size - cpy.height) // 2
        out.paste(cpy, (ox, oy))
        return out

    u1_rows = [[_fit_tile(dv_pils_768[i], 240), _fit_tile(v2_512_pils[i], 240), _fit_tile(v2_768_pils[i], 240), _fit_tile(dv_gen_768_bare[i], 240)] for i in range(n_dv)]
    sheet_u1 = ab._make_contact_sheet(
        u1_rows,
        [
            f"Real DOCCI Val ({u1_metrics['real_docci_768']['clip']})",
            f"V2 Base 512px (C={u1_metrics['v2_baseline_512']['clip']})",
            f"V2 Zero-Shot 768 (HF={u1_metrics['v2_zeroshot_768']['spatial_hf_ratio']:.2f})",
            f"Upscaled 768px g=8 (C={u1_metrics['upscaled_768_phema_g8']['clip']}, HF={u1_metrics['upscaled_768_phema_g8']['spatial_hf_ratio']:.2f})",
        ],
        row_labels=[f"{dv_items[i]['bucket']}\n{dv_items[i]['id'][-10:]}" for i in range(n_dv)],
        title="Sheet U1: Unseen Google DOCCI Val Multi-Aspect — V2 512px vs V2 Zero-Shot 768px vs Upscaled 768px (Raw Uncensored)",
        tile_size=240,
    )
    sheet_u1.save(out_dir / "sheet_u1_768_docci_val_and_baseline_compare.png")

    u2_rows = [
        [
            ab._clay_to_pil(swap_clay768[k]),
            pils_ab_768[k], pils_ba_768[k],
            pils_ab_unc[k], pils_ba_unc[k],
            opt_pils_768["warm_sunlit"][k], opt_pils_768["cool_moody"][k],
        ]
        for k in range(n_sw)
    ]
    sheet_u2 = ab._make_contact_sheet(
        u2_rows,
        [
            "768 2-Blob Clay",
            f"768 Coop+FIND A|B (M={sw_768_full['mean_swap_margin']:+.1f})",
            f"768 Coop+FIND B|A ({sw_768_full['exact_4way_flip_count']}/{n_sw} flip)",
            f"768 Uncoupled A|B (M={sw_768_unc['mean_swap_margin']:+.1f})",
            "768 Uncoupled B|A",
            f"768 Warm Sun (L={opt_metrics_768['warm_sunlit']['mean_luma']:.2f})",
            f"768 Cool Moon (L={opt_metrics_768['cool_moody']['mean_luma']:.2f})",
        ],
        row_labels=[f"A: {a[:15]}\nB: {b[:15]}" for a, b in swap_pairs],
        title="Sheet U2: Native 768x768 Causal 2-Blob Swap (BIT-IDENTICAL Text!) & Optics Swap — Upscaled 768px",
        tile_size=216,
    )
    sheet_u2.save(out_dir / "sheet_u2_768_causal_2blob_swap_and_optics.png")

    u3_rows = [
        [
            _fit_tile(dv_pils_768[i], 224),
            _fit_tile(ab._clay_to_pil(dv_u2[i][15]), 224),
            _fit_tile(dv_gen_768_bare[i], 224),
            _fit_tile(dv_gen_768_l0[i], 224),
            _fit_tile(dv_gen_768_l2[i], 224),
            _fit_tile(ab._depth_to_pil(dv_blind_depths[i]), 224),
        ]
        for i in range(min(6, n_dv))
    ]
    sheet_u3a = ab._make_contact_sheet(
        u3_rows,
        [
            "Real DOCCI 768",
            "Depth Blob",
            "768 Bare T2I",
            f"768 3D Lock l=0 (dt={u3_docci_3d['l0_exact_r_detrend']:.2f})",
            f"768 Morph l=0.72 (dt={u3_docci_3d['l2_morph_r_detrend']:.2f})",
            f"768 Blind 3D (r={u3_docci_3d['blind_spine_768_r_raw']:.2f})",
        ],
        row_labels=[f"DOCCI {i}\n{dv_items[i]['bucket']}" for i in range(min(6, n_dv))],
        title="Sheet U3A: Native 768px Multi-Aspect Real-Photo 3D Imprint Lock, Blob Morphing & Blind RGB 3D Spine",
        tile_size=224,
    )
    sheet_u3a.save(out_dir / "sheet_u3a_768_docci_3d_and_blind_spine.png")

    u3b_rows = [
        [cv_pils_512[i], ab._clay_to_pil(cv_u2[i, 15]), pils_c_bare[i], pils_c_unc[i], pils_c_full[i], ab._depth_to_pil(p3d_cv_blind["depth_inv"][i, 0])]
        for i in range(n_cv)
    ]
    sheet_u3b = ab._make_contact_sheet(
        u3b_rows,
        [
            "Real COCO Val",
            "Fitted Blobs",
            f"512 Bare (C={coco_3way['bare']['clip']:.1f})",
            f"512 3D Only (dt={coco_3way['3d_only']['r_detrend']:.2f})",
            f"512 Coop+FIND (dt={coco_3way['coop_find']['r_detrend']:.2f})",
            f"512 Blind 3D (r={coco_blind_512['r_raw']:.2f})",
        ],
        row_labels=[f"val #{i}\nid={cv_items[i]['coco_image_id']}" for i in range(n_cv)],
        title="Sheet U3B: Unseen MS-COCO val2017 512px Zero-Regression Proof (Bare vs 3D Only vs Coop+FIND + Blind 3D)",
        tile_size=216,
    )
    sheet_u3b.save(out_dir / "sheet_u3b_512_coco_val_4way_zero_regression.png")

    # U4: 3x4 Multi-Aspect 768px Showcase Grid
    u4_rows = [[_fit_tile(showcase_pils[r * 4 + c], 288) for c in range(4)] for r in range(3)]
    sheet_u4 = ab._make_contact_sheet(
        u4_rows,
        ["Col 1", "Col 2", "Col 3", "Col 4"],
        row_labels=[
            "768x768 (1:1)\n& 896x640 (7:5)",
            "896x640 (7:5)\n& 640x896 (5:7)",
            "640x896, 960x576\n& 576x960",
        ],
        title=f"Sheet U4: Native 768px Multi-Aspect Showcase (CLIP={show_clip}, Sharp={show_sharp:.5f} | All 5 Native Aspect Buckets)",
        tile_size=288,
    )
    sheet_u4.save(out_dir / "sheet_u4_768_multiaspect_showcase.png")

    summary = {
        "experiment": "unified_flow_dit_768_upscale_8xa40_v1",
        "eval_wall_sec": round(time.monotonic() - t_ev0, 1),
        "base_repo": args.base_repo,
        "output_model_repo": args.hf_model_repo,
        "dataset_counts": eval_data.get("train_source_counts", {}),
        "bucket_counts": eval_data.get("train_bucket_counts", {}),
        "total_train_images": eval_data.get("total_train", 0),
        "training": train_rec,
        "u1_docci_val_768_compare": u1_metrics,
        "u2_swap_768_zero_text_diff": {
            "coop_plus_find": sw_768_full,
            "uncoupled_control": sw_768_unc,
            "r_detrend_ab_coop_find": sw_768_dt,
            "optics_768": opt_metrics_768,
        },
        "u3a_docci_val_768_3d": u3_docci_3d,
        "u3b_coco_val_512_zero_regression": {
            "three_way": coco_3way,
            "blind_spine_512": coco_blind_512,
        },
        "u4_multiaspect_768_showcase": {
            "n_images": len(showcase_pils),
            "mean_clip": show_clip,
            "mean_sharpness": show_sharp,
            "prompts": [{"bucket": b, "label": lb, "prompt": pr} for b, lb, pr in showcase_specs],
        },
        "showcase_censoring": "disabled (SFW UnifiedFlowDiT showcase evaluation; safety auditing applies strictly to bulk extraction from unabridged models)",
        "n_total_params": int(sum(p.numel() for p in dit_768_cpu.parameters())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export license-accurate HF AutoModel bundle
    sheet_files = [
        out_dir / "sheet_u1_768_docci_val_and_baseline_compare.png",
        out_dir / "sheet_u2_768_causal_2blob_swap_and_optics.png",
        out_dir / "sheet_u3a_768_docci_3d_and_blind_spine.png",
        out_dir / "sheet_u3b_512_coco_val_4way_zero_regression.png",
        out_dir / "sheet_u4_768_multiaspect_showcase.png",
    ]
    bundle_dir = out_dir / "hf_bundle"
    src_cnts = eval_data.get("train_source_counts", {})
    export_hf_automodel(
        dit_768_cpu,
        bundle_dir,
        grid_size=48,
        patch_side=2,
        receipt=summary,
        repo_id=args.hf_model_repo,
        image_files=sheet_files,
        vae_id="black-forest-labs/FLUX.2-klein-4B",
        text_encoder_id="Qwen/Qwen3.5-2B",
        lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=mean_128.tolist(),
        latent_std=std_128.tolist(),
        track_name="unified_flow_dit_768_scene_blob_v1",
        license_id="cc-by-nc-sa-4.0",
        license_note=(
            "Model weights are licensed under **CC BY-NC-SA 4.0** (non-commercial research; warm-started from "
            "`AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2` and upscaled on native high-res Google DOCCI "
            "CC BY 4.0 + Mega-Liminal + Big-Liminal + AIC + MS-COCO 2017 + Age-23+ verified FFHQ; **0 Qwen synthetic renders**); "
            "custom `AutoModel` code files remain licensed under **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."
        ),
        dataset_notice=(
            f"- **Mixed-Resolution Native Training Data Notice**: Upscaled across 8× NVIDIA A40 (`{train_rec['steps']:,}` steps, "
            f"`{train_rec['total_views']:,}` views) using strictly native `≥ 640px & ≥ 0.50 MP` images in `768px` multi-aspect "
            f"buckets (`DOCCI train`: `{src_cnts.get('docci', 0):,}`, `Mega-Liminal train`: `{src_cnts.get('mega_liminal', 0):,}`, "
            f"`Big-Liminal`: `{src_cnts.get('big_liminal', 0):,}`, `AIC`: `{src_cnts.get('aic', 0):,}`) and `512px` multi-aspect "
            f"buckets (`MS-COCO 2017 train` zero-hallucination Dual-Pass: `{src_cnts.get('coco', 0):,}`, "
            f"`FFHQ Age-23+ verified train`: `{src_cnts.get('ffhq', 0):,}`). Official `MD12_docci_val`, `Mega-Liminal val`, "
            f"and `COCO val2017` were strictly held out. ZERO Qwen synthetic teacher renders."
        ),
        datasets=["AbstractPhil/qwen-thinking-images", "detection-datasets/coco", "google/docci", "AbstractPhil/mega-liminal"],
    )

    if tok_hf and not args.skip_upload:
        api = HfApi(token=tok_hf)
        api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
        eval_prefix = args.hf_upload_prefix or f"eval_step{int(train_rec['steps']):06d}"
        for fp in [out_dir / "summary.json", *sheet_files]:
            if fp.is_file():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=_join_repo_path(eval_prefix, fp.name),
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
        if not getattr(args, "skip_automodel_upload", False):
            upload_hf_automodel(
                bundle_dir,
                args.hf_model_repo,
                token=tok_hf,
                commit_message=f"Upload UnifiedFlowDiT 289M 768px Multi-Aspect Scene-Blob V1 ({train_rec['steps']} steps, 8xA40)",
            )
            print(f"Uploaded raw sheets to {args.hf_upload_repo}/{eval_prefix} and model to {args.hf_model_repo}", flush=True)
        else:
            print(f"Uploaded raw sheets + summary to {args.hf_upload_repo}/{eval_prefix} (AutoModel upload skipped)", flush=True)

    return summary


# --------------------------------------------------------------------------- CLI Entrypoint

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("stage", "cache", "train", "eval", "all"), default="all")
    ap.add_argument("--raw-dir", default="/content/raw_768")
    ap.add_argument("--cache-dir", default="/content/cache_768")
    ap.add_argument("--out-dir", default="/content/upscale_768_out")
    ap.add_argument("--workspace-datasets", default="/workspace/datasets")
    ap.add_argument("--base-repo", default=DEFAULT_BASE_V2_REPO)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--hf-model-repo", default=DEFAULT_OUT_MODEL_REPO)
    ap.add_argument("--hf-upload-repo", default=DEFAULT_UPLOAD_REPO)
    ap.add_argument("--hf-upload-prefix", default=DEFAULT_UPLOAD_PREFIX)
    ap.add_argument("--max-coco-train", type=int, default=30000)
    ap.add_argument("--max-ffhq-train", type=int, default=14000)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--total-views", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--trunk-lr", type=float, default=4.0e-5)
    ap.add_argument("--imprint3d-lr", type=float, default=1.5e-4)
    ap.add_argument("--coop-lr", type=float, default=2.0e-4)
    ap.add_argument("--muon-lr-ratio", type=float, default=3.0)
    ap.add_argument("--trunk-wd", type=float, default=0.01)
    ap.add_argument("--grad-weight", type=float, default=0.15)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--no-phema", action="store_true")
    ap.add_argument("--upload-ckpts", action="store_true")
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--skip-automodel-upload", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    rank, world, _, device = init_dist_if_launched()
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip() or None

    try:
        if args.mode in ("stage", "all"):
            if rank == 0:
                stage_multi_res_corpus(
                    Path(args.raw_dir),
                    Path(args.cache_dir),
                    workspace_datasets=Path(args.workspace_datasets),
                    max_coco_train=args.max_coco_train,
                    max_ffhq_train=args.max_ffhq_train,
                    hf_token=tok_hf,
                )
            if dist.is_initialized():
                dist.barrier()

        if args.mode in ("cache", "all"):
            # Read exact latent_mean/latent_std from base V2 config.json on rank 0 first
            from huggingface_hub import hf_hub_download
            if rank == 0:
                cfg_p = Path(args.base_repo) / "config.json" if Path(args.base_repo).is_dir() else Path(hf_hub_download(args.base_repo, "config.json", token=tok_hf))
                cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
                (Path(args.cache_dir) / "latent_stats.json").write_text(
                    json.dumps({"latent_mean": cfg_d["latent_mean"], "latent_std": cfg_d["latent_std"]}), encoding="utf-8"
                )
            if dist.is_initialized():
                dist.barrier()
            st_d = json.loads((Path(args.cache_dir) / "latent_stats.json").read_text(encoding="utf-8"))
            mean_128 = _expand_32_to_128(torch.tensor(st_d["latent_mean"], dtype=torch.float32))
            std_128 = _expand_32_to_128(torch.tensor(st_d["latent_std"], dtype=torch.float32))
            cache_corpus_ddp(
                Path(args.cache_dir), mean_128, std_128,
                rank=rank, world_size=world, device=device, seed=args.seed,
            )

        if args.mode in ("train", "all"):
            dit, mean_128, std_128, _, train_rec = run_training(args, rank, world, device)
            if rank == 0 and not args.skip_eval:
                run_full_768_evaluation(args, dit, mean_128, std_128, train_rec, device)
            if dist.is_initialized():
                dist.barrier()
        elif args.mode == "eval":
            if rank == 0:
                out_dir = Path(args.out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                cache_dir = Path(args.cache_dir)
                if not (cache_dir / "eval_manifest.json").is_file():
                    stage_eval_manifest_only(
                        Path(args.raw_dir),
                        cache_dir,
                        workspace_datasets=Path(args.workspace_datasets),
                        seed=args.seed,
                        hf_token=tok_hf,
                    )
                ckpt = args.resume_ckpt or str(out_dir / "final_phema_g8.safetensors")
                rec_p = out_dir / "train_receipt.json"
                if rec_p.is_file():
                    tr_rec = json.loads(rec_p.read_text(encoding="utf-8"))
                else:
                    tv = int(args.total_views) if int(args.total_views) > 0 else int(args.steps * args.micro_batch * max(1, world))
                    tr_rec = {"steps": int(args.steps), "total_views": tv, "eval_checkpoint": str(ckpt)}
                dit, mean_128, std_128, _ = load_v2_dit_fp32(args.base_repo, device=device, resume_safetensors=ckpt, hf_token=tok_hf)
                run_full_768_evaluation(args, dit, mean_128, std_128, tr_rec, device)
            if dist.is_initialized():
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
