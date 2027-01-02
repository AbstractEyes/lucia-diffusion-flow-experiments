#!/usr/bin/env python3
"""Chicken-Run v2.2 Joint Dual-Patch (`p=2` Full Corpus + `p=1` Weak-Class Specialist) DDP Trainer.

Upgrades `R5 Ep5 (pHEMA g=16)` into a single Dual-Patch `UnifiedFlowDiT-706M` checkpoint that supports
all three inference modes natively from one set of weights:
  1. Pure `p=2` (`1.71 s/img`): full 489k corpus continuation (`75%` of Stage B microbatches).
  2. Hybrid `p=2 -> p=1` (`~3.0 s/img`, `p1_switch_t=0.35`): coarse `p=2` layout -> fine `8x8 px` `p=1` polish.
  3. Pure `p=1` (`~5.6 s/img`, `patch_size=1` / `p1_switch_t=1.01`): full `16,384`-token native `8x8 px` pass.

Three-stage unified DDP pipeline:
  - Stage A (Stem Warmup, default 200 steps): freezes entire `R5` trunk & `p=2` stems; trains ONLY the
    newly attached FlexiViT `p=1` boundary stems (`patch_in_p1`, `patch_out_p1`, `imprint3d_encoder_p1`)
    with AdamW on ROI-masked `4,096`-token `p=1` weak-class batches (`0` trunk drift).
  - Stage B (Joint Dual-Patch Consolidation, default 2 full epochs = 3,820 steps @ B_eff=256 on 8x GPU):
    trains the shared 28-layer trunk + BOTH `p=2` and `p=1` boundary stems simultaneously (`imprint3d_subpredictor_p1`
    stays frozen during masked `p=1` where `is_full_grid=False`) using Triton NorMuon NS-8 FP16 +
    Norm-Matched SAMuon-16 + Polar-SNR cosine beta + SceneDoc NorMuon routing:
      * `75%` microbatches (`ga in 0..2`): unmasked `p=2` (`4,096` tok) across full Core v2 (70%) + Traits (30%),
        with 2D gradient loss, blind 3D spine loss, and `ga==0` SceneDoc counterfactual margin loss.
      * `25%` microbatches (`ga == 3`): ROI-prioritized `p=1` (`4,096` tok, keeping 100% of weakness ROIs up to
        `2,048` tokens at `4x` pixel density + `>=2,048` uniform global context tokens) routed to weak classes
        (`85%` Traits: Hands Photo/3D/Anime/CC0, Hard Poses/Limbs, Multi-Entity, Niche Traits & OCR +
        `15%` Core v2 anchors/typography) with `55%` low-`t` `[0.005, 0.45]` focus.
    Saves `ep1` and `ep2_pre_polish` `pHEMA g=8` checkpoints (`NVMe-first` atomic save + `/workspace` mirror).
  - Stage C (Unmasked `16,384`-Token `p=1` + `p=2` Joint Polish Tail, default 250 steps):
    loads denoised Stage B `ep2` `pHEMA g=8` weights across all ranks, unfreezes `imprint3d_subpredictor_p1`,
    and alternates `50%` unmasked `p=2` (`ga in 0, 2`) + `50%` unmasked `16,384`-token `p=1` (`ga in 1, 3`)
    with full 2D spatial-gradient sharpness (`grad_weight=0.25`) and 3D spine supervision (`w_3d=0.05`) on
    fresh diverse weak-class & anchor scenes. Saves final `R6` Dual-Patch `pHEMA g=8` and `g=16` checkpoints.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    PostHocEMA,
    UnifiedFlowDiT,
    compute_subpredictor_3d_loss,
)
from lucia_flow_exp.chicken_run.core_v2_store import (  # noqa: E402
    CORE_V2_PRODUCTION_MIX,
    CoreV2WindowedStore,
    move_v2_microbatch_to_device,
)
from lucia_flow_exp.chicken_run.svd_oplora import (  # noqa: E402
    VALID_MUON_BACKENDS,
    DifferentialSVDMuonAdamOptimizer,
    measure_dit_weight_diagnostics,
)
from lucia_flow_exp.chicken_run.v21_trait_store import V21TraitWindowedStore  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import train_chicken_run_apache_ddp as td  # noqa: E402
import train_chicken_run_v2_ddp as v2t  # noqa: E402
import train_chicken_run_v21_masked_ddp as v21  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- ROI-Prioritized p=1 Token Selection & Losses

def build_roi_prioritized_token_indices(
    wu_flat: torch.Tensor,
    n_keep: int,
    *,
    max_roi_tokens: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Select `n_keep` `p=1` token indices keeping 100% of weakness ROI tokens (up to `max_roi_tokens`) + global context."""
    B, N_full = wu_flat.shape
    dev = wu_flat.device
    k_keep = min(int(n_keep), N_full)
    if k_keep >= N_full:
        return torch.arange(N_full, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)

    roi_cap = int(max_roi_tokens) if max_roi_tokens is not None else max(1, k_keep // 2)
    rand_u = torch.rand((B, N_full), generator=generator, device=dev, dtype=torch.float32)
    roi_mask = wu_flat.bool()
    roi_cnt = roi_mask.sum(dim=1)
    if bool((roi_cnt > roi_cap).any().item()):
        roi_keep_prob = (float(roi_cap) / roi_cnt.clamp_min(1).float()).clamp(max=1.0).unsqueeze(1)
        roi_pick = roi_mask & (torch.rand((B, N_full), generator=generator, device=dev, dtype=torch.float32) < roi_keep_prob)
    else:
        roi_pick = roi_mask

    scores = rand_u + roi_pick.float() * 2.0
    _, topk_idx = torch.topk(scores, k=k_keep, dim=1, largest=True, sorted=False)
    topk_idx, _ = torch.sort(topk_idx, dim=1)
    return topk_idx


def compute_dual_patch_flow_loss(
    v_pred_tok: torch.Tensor,
    v_tgt_tok: torch.Tensor,
    t: torch.Tensor,
    gh: int,
    gw: int,
    *,
    spatial_weight: torch.Tensor,
    channels: int = 32,
    patch_size: int = 2,
    x0_weight: float = 0.35,
    grad_weight: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict fp32 velocity MSE + optional `(1 + x0_w * t^2)` weighting + `(1-t)^2` 2D spatial-gradient sharpness."""
    vp = v_pred_tok.float()
    vt = v_tgt_tok.float()
    sw = spatial_weight.float()
    sw = sw / sw.mean(dim=1, keepdim=True).clamp(min=1e-4)

    if float(x0_weight) > 0.0:
        w_t = (1.0 + float(x0_weight) * (t.float() * t.float()))[:, None, None]
        l_vel = ((vp - vt).pow(2) * (sw * w_t)).mean()
    else:
        l_vel = ((vp - vt).pow(2) * sw).mean()

    if float(grad_weight) > 0.0 and int(vp.shape[1]) == int(gh * gw):
        vp_4d = _unpatchify_4d(vp, gh, gw, channels=channels, patch_size=patch_size)
        vt_4d = _unpatchify_4d(vt, gh, gw, channels=channels, patch_size=patch_size)
        sw_lat = (
            sw.transpose(1, 2)
            .reshape(vp.shape[0], 1, gh, gw)
            .repeat_interleave(patch_size, dim=2)
            .repeat_interleave(patch_size, dim=3)
        )
        low_t_w = (1.0 - t.float().clamp(0.0, 1.0)).pow(2)[:, None, None, None]
        w_grad = sw_lat * low_t_w
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2)
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2)
        l_grad = 0.5 * ((dx * w_grad[:, :, :, 1:]).mean() + (dy * w_grad[:, :, 1:, :]).mean())
    else:
        l_grad = l_vel.new_zeros(())

    return l_vel + float(grad_weight) * l_grad, l_vel, l_grad


def _move_dual_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = move_v2_microbatch_to_device(batch, device)
    x0 = out["x0"]
    B, _, lat_h, lat_w = x0.shape
    gh2, gw2 = lat_h // 2, lat_w // 2
    if "spatial_weight" in batch and batch["spatial_weight"] is not None:
        out["spatial_weight"] = batch["spatial_weight"].to(device, non_blocking=True)
    else:
        out["spatial_weight"] = torch.ones((B, gh2 * gw2, 1), device=device, dtype=torch.float32)
    if "weakness_union" in batch and batch["weakness_union"] is not None:
        out["weakness_union"] = batch["weakness_union"].to(device, non_blocking=True)
    else:
        out["weakness_union"] = torch.zeros((B, gh2, gw2), device=device, dtype=torch.bool)
    return out


def _prepare_p1_spatial_fields(
    batch: Dict[str, Any],
    *,
    p1_roi_power: float = 1.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upsample `p=2` `[B, gh2, gw2]` spatial_weight / weakness_union / cm_in to exact `p=1` `[B, lat_h, lat_w]`."""
    x0 = batch["x0"]
    B, _, lat_h, lat_w = x0.shape
    gh2, gw2 = lat_h // 2, lat_w // 2

    sw2 = batch["spatial_weight"].float().reshape(B, gh2, gw2)
    if abs(float(p1_roi_power) - 1.0) > 1e-3:
        sw2 = sw2.clamp(min=0.05).pow(float(p1_roi_power))
        sw2 = sw2 / sw2.mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    sw_p1 = sw2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(B, lat_h * lat_w, 1)

    wu2 = batch["weakness_union"].bool().reshape(B, gh2, gw2)
    wu_p1 = wu2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(B, lat_h * lat_w)

    cm_p1 = batch["cm_in"].long().repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    return sw_p1, wu_p1, cm_p1


def build_dual_patch_param_groups(
    dit: UnifiedFlowDiT,
    *,
    lr: float,
    muon_lr_ratio: float = 3.0,
    toggle_lr_mult: float = 1.5,
    p1_stem_lr_mult: float = 1.5,
    weight_decay: float = 0.01,
    scenedoc_normuon_routing: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build differential NorMuon + Adam param groups isolating `p=1` stems cleanly (with `wd=0.0`)."""
    groups, _ = v2t.build_v2_param_groups(
        dit,
        lr=float(lr),
        muon_lr_ratio=float(muon_lr_ratio),
        toggle_lr_mult=float(toggle_lr_mult),
        weight_decay=float(weight_decay),
    )
    promoted_sc = 0
    if scenedoc_normuon_routing:
        groups, promoted_sc = v21._promote_scenedoc_readouts_to_muon(
            dit, groups, lr=float(lr), muon_lr_ratio=float(muon_lr_ratio),
        )

    # Isolate trainable p=1 boundary stem params onto their own Adam group (wd=0.0, lr * p1_stem_lr_mult)
    if dit.has_dual_patch_p1 and abs(float(p1_stem_lr_mult) - 1.0) > 1e-4:
        p1_ids = {id(p) for m in dit.dual_patch_p1_modules() for p in m.parameters() if p.requires_grad}
        p1_params: List[torch.nn.Parameter] = []
        new_groups: List[Dict[str, Any]] = []
        for g in groups:
            kept = []
            for p in g["params"]:
                if id(p) in p1_ids:
                    p1_params.append(p)
                else:
                    kept.append(p)
            if kept:
                ng = dict(g)
                ng["params"] = kept
                new_groups.append(ng)
        if p1_params:
            new_groups.append({
                "name": "dual_patch_p1_adam",
                "params": p1_params,
                "lr": float(lr) * float(p1_stem_lr_mult),
                "weight_decay": 0.0,
                "muon": False,
            })
        groups = new_groups

    routed = {id(p) for g in groups for p in g["params"]}
    missing = [n for n, p in dit.named_parameters() if p.requires_grad and id(p) not in routed]
    if missing:
        raise RuntimeError(f"Unrouted trainable params in Dual-Patch R6 optimizer: {missing[:10]}")
    return groups, promoted_sc


def _broadcast_model_state(dit: UnifiedFlowDiT, src: int = 0) -> None:
    if not dist.is_initialized():
        return
    for p in dit.parameters():
        dist.broadcast(p.data, src=src)
    for b in dit.buffers():
        if b.is_floating_point() or b.dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
            dist.broadcast(b.data, src=src)
    dist.barrier()


def _save_dual_patch_checkpoint_nvme_first(
    dit: UnifiedFlowDiT,
    phema: Optional[PostHocEMA],
    dst_path: Path,
    *,
    gamma: float = 8.0,
    metadata: Optional[Dict[str, str]] = None,
    nvme_dir: Optional[Path] = None,
    keep_local_nvme: bool = True,
) -> Tuple[Path, str, Dict[str, torch.Tensor]]:
    """Atomically write clean Dual-Patch safetensors to NVMe first, verify keys & finiteness, and mirror to /workspace."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    local_dir = Path(nvme_dir) if nvme_dir is not None else dst_path.parent
    local_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt = local_dir / dst_path.name

    sd_cpu = v2t.extract_clean_phema_state_dict(dit, phema, gamma=float(gamma), prefix="model.")
    meta_out = {str(k): str(v) for k, v in (metadata or {}).items()}
    meta_out["dual_patch_p1"] = "true" if dit.has_dual_patch_p1 else "false"
    tmp_local = local_ckpt.with_suffix(local_ckpt.suffix + f".tmp.{os.getpid()}")
    save_file(sd_cpu, str(tmp_local), metadata=meta_out)
    os.replace(tmp_local, local_ckpt)

    # Strict verification: key count, Dual-Patch boundary keys present, finiteness check
    with safe_open(str(local_ckpt), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        assert len(keys) > 100, f"Too few keys ({len(keys)}) in {local_ckpt}"
        if dit.has_dual_patch_p1:
            for req_k in ("model.patch_in_p1.weight", "model.patch_out_p1.weight", "model.axial_rope_p1.freqs"):
                assert req_k in keys, f"Missing required Dual-Patch key {req_k} in {local_ckpt}"
                t_chk = f.get_tensor(req_k)
                assert torch.isfinite(t_chk).all(), f"Non-finite Dual-Patch tensor {req_k}"
        k_list = sorted(keys)
        for k in (k_list[0], k_list[len(k_list) // 2], k_list[-1]):
            assert torch.isfinite(f.get_tensor(k)).all(), f"Non-finite tensor {k} in {local_ckpt}"

    sha = _sha256_file(local_ckpt)
    print(
        f"  [NVME-CKPT] Verified {local_ckpt.name} ({len(keys)} keys, {local_ckpt.stat().st_size / 1e9:.2f} GB, sha256={sha[:16]})",
        flush=True,
    )

    final_ret = local_ckpt
    if local_ckpt.resolve() != dst_path.resolve():
        try:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_path.with_suffix(dst_path.suffix + f".cp.{os.getpid()}")
            shutil.copyfile(local_ckpt, tmp_dst)
            os.replace(tmp_dst, dst_path)
            print(f"  [WS-CKPT] Mirrored {local_ckpt.name} -> {dst_path}", flush=True)
            if not keep_local_nvme:
                final_ret = dst_path
                local_ckpt.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  [WS-CKPT WARN] Mirror to {dst_path} failed (safe on NVMe): {exc}", flush=True)
            final_ret = local_ckpt
    return final_ret, sha, sd_cpu


# --------------------------------------------------------------------------- Forward Microbatch Helper (p=2 or p=1)

def _forward_one_microbatch(
    dit: UnifiedFlowDiT,
    batch: Dict[str, Any],
    *,
    patch_size: int,
    masked_p1: bool,
    flow_shift: float,
    low_t_frac: float,
    low_t_max: float,
    x0_weight: float,
    grad_weight: float,
    w_3d: float,
    p1_roi_power: float,
    continuous_scene_scale_prob: float,
    do_cf_scene: bool,
    w_cf_scene: float,
    cf_scene_margin: float,
    cf_t_lo: float,
    cf_t_hi: float,
    rng_local: random.Random,
    g_t: torch.Generator,
    device: torch.device,
    use_ac: bool,
) -> Dict[str, Any]:
    """Run one `p=2` or `p=1` (masked or unmasked) forward pass and return total loss + telemetry scalars."""
    x0 = batch["x0"]
    B, _, lat_h, lat_w = x0.shape
    gh2, gw2 = lat_h // 2, lat_w // 2
    t = v21.sample_dual_regime_timesteps(
        B,
        flow_shift=flow_shift,
        low_t_frac=low_t_frac,
        low_t_min=0.005,
        low_t_max=low_t_max,
        generator=g_t,
        device=device,
    )
    eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
    xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
    v_tgt = eps - x0

    sc_scale = float(rng_local.uniform(0.25, 0.85)) if (rng_local.random() < float(continuous_scene_scale_prob)) else 1.0
    v_mask = batch["valid_3d_spine"]
    has_any_valid_3d = bool(v_mask.any().item())

    if int(patch_size) == 2:
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
        sw_use = batch["spatial_weight"]
        cm_use = batch["cm_in"]
        tok_idx = None
        want_3d_pred = has_any_valid_3d and float(w_3d) > 0.0
        eff_grad_w = float(grad_weight)
    else:
        x_tok_full, gh, gw = _patchify_4d(xt, 1)
        v_tgt_full, _, _ = _patchify_4d(v_tgt, 1)
        sw_p1, wu_p1, cm_use = _prepare_p1_spatial_fields(batch, p1_roi_power=p1_roi_power)
        if masked_p1:
            n_keep = gh2 * gw2  # Exact same token count as p=2 of this aspect bucket (4,096 for 1024x1024!)
            tok_idx = build_roi_prioritized_token_indices(
                wu_p1, n_keep=n_keep, max_roi_tokens=n_keep // 2, generator=g_t,
            )
            idx_exp = tok_idx.unsqueeze(-1)
            x_tok = torch.gather(x_tok_full, dim=1, index=idx_exp.expand(-1, -1, x_tok_full.shape[-1]))
            v_tgt_tok = torch.gather(v_tgt_full, dim=1, index=idx_exp.expand(-1, -1, v_tgt_full.shape[-1]))
            sw_use = torch.gather(sw_p1, dim=1, index=idx_exp)
            want_3d_pred = False
            eff_grad_w = 0.0
        else:
            tok_idx = None
            x_tok = x_tok_full
            v_tgt_tok = v_tgt_full
            sw_use = sw_p1
            want_3d_pred = (
                has_any_valid_3d
                and float(w_3d) > 0.0
                and dit.imprint3d_subpredictor_p1 is not None
                and any(p.requires_grad for p in dit.imprint3d_subpredictor_p1.parameters())
            )
            eff_grad_w = float(grad_weight)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
        sc_enc = dit.scene_encoder(
            batch["sec_embs"], batch["sec_roles"], batch["sec_facets"], batch["sec_provs"], batch["sec_valid"],
            reasoning_level=batch["reasoning_level"], facet_only_mask=batch["facet_only"],
        )
        v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
            x_tok, t, gh, gw,
            cond=batch["cond"], cond_valid_mask=batch["cmask"],
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
            scene_global=sc_enc.scene_global, scene_scale=sc_scale,
            imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
            imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=cm_use,
            scene_blob_coop_scale=1.0, return_imprint3d_pred=want_3d_pred,
            return_imprint3d_writes=False, token_indices=tok_idx,
            patch_size=int(patch_size),
        )

    l_flow, l_vel, l_grad = compute_dual_patch_flow_loss(
        v_pred_tok, v_tgt_tok, t, gh, gw,
        spatial_weight=sw_use,
        channels=32,
        patch_size=int(patch_size),
        x0_weight=float(x0_weight),
        grad_weight=eff_grad_w,
    )

    l_cf_val = l_vel.new_zeros(())
    cf_win_elig: Optional[float] = None
    if do_cf_scene and int(patch_size) == 2 and float(w_cf_scene) > 0.0 and sc_scale == 1.0 and B >= 2:
        has_sc = batch["sec_valid"].any(dim=1)
        if int(has_sc.sum().item()) >= 2:
            sc_idx = torch.nonzero(has_sc, as_tuple=False).squeeze(-1)
            roll_idx = torch.arange(B, device=device)
            roll_idx[sc_idx] = torch.roll(sc_idx, shifts=1, dims=0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                v_shuf_tok, _, _ = dit.forward_with_imprint3d(
                    x_tok, t, gh, gw,
                    cond=batch["cond"], cond_valid_mask=batch["cmask"],
                    scene_cond=sc_enc.scene_tokens[roll_idx],
                    scene_valid_mask=sc_enc.scene_mask[roll_idx],
                    scene_global=sc_enc.scene_global[roll_idx],
                    scene_scale=1.0,
                    imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                    imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=cm_use,
                    scene_blob_coop_scale=1.0, return_imprint3d_pred=False,
                    return_imprint3d_writes=False, token_indices=None,
                    patch_size=2,
                )
            ps_true = (v_pred_tok.float() - v_tgt_tok.float()).pow(2).mean(dim=(1, 2))
            ps_shuf = (v_shuf_tok.float() - v_tgt_tok.float()).pow(2).mean(dim=(1, 2))
            w_hi = ((t.float() - float(cf_t_lo)) / max(1e-3, float(cf_t_hi) - float(cf_t_lo))).clamp(0.0, 1.0)
            w_eff = w_hi * has_sc.float()
            l_cf_val = (torch.relu(ps_true - ps_shuf + float(cf_scene_margin)) * w_eff).sum() / w_eff.sum().clamp_min(1.0)
            elig_mask = has_sc & (w_hi > 0.0)
            n_el = int(elig_mask.sum().item())
            if n_el > 0:
                cf_win_elig = float((((ps_true < ps_shuf).float()) * elig_mask.float()).sum().item()) / float(n_el)

    if pred_3d is not None and want_3d_pred:
        if bool(v_mask.all().item()):
            l3_val = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
        else:
            l3_val = compute_subpredictor_3d_loss({k: v[v_mask] for k, v in pred_3d.items()}, batch["u_gt"][v_mask])["loss_3d"]
        total = l_flow + float(w_3d) * l3_val + float(w_cf_scene) * l_cf_val
    else:
        l3_val = l_vel.new_zeros(())
        total = l_flow + float(w_cf_scene) * l_cf_val

    return {
        "total": total,
        "vel": l_vel.detach(),
        "grad": l_grad.detach(),
        "l3d": l3_val.detach(),
        "cf": l_cf_val.detach(),
        "cf_win_elig": cf_win_elig,
    }


def _check_all_ranks_finite(local_ok: bool, device: torch.device) -> bool:
    if not dist.is_initialized():
        return bool(local_ok)
    ft = torch.tensor([1 if local_ok else 0], device=device, dtype=torch.int32)
    dist.all_reduce(ft, op=dist.ReduceOp.MIN)
    return int(ft.item()) == 1


# --------------------------------------------------------------------------- Main Dual-Patch DDP Pipeline

def run_v22_dual_patch_train(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> int:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nvme_d = Path(args.nvme_ckpt_dir) if str(args.nvme_ckpt_dir or "").strip() else None
    if nvme_d is not None:
        nvme_d.mkdir(parents=True, exist_ok=True)
    hf_tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    run_tag = str(args.run_tag).strip()
    use_ac = device.type == "cuda"

    # 1) Verify parent checkpoint SHA-256 identity
    resume_sha = ""
    resume_p = Path(args.resume_ckpt)
    if resume_p.is_file():
        resume_sha = _sha256_file(resume_p)
        if str(args.expected_resume_sha256 or "").strip():
            exp_sha = str(args.expected_resume_sha256).strip().lower()
            if resume_sha.lower() != exp_sha:
                raise RuntimeError(f"Parent checkpoint SHA-256 mismatch: got {resume_sha}, expected {exp_sha}")

    # 2) Build & load parent UnifiedFlowDiT-706M
    dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
    dit.scene_encoder.enable_reasoning_strength()
    dit.scene_encoder.to(device)
    if rank == 0:
        print(f"[V2.2 DUAL-PATCH INIT] Parent: {args.resume_ckpt} (sha256={resume_sha[:16] or 'remote'})", flush=True)
    td.load_resume_weights(dit, args.resume_ckpt, hf_token=hf_tok or None)

    # Snapshot base trunk matrices on rank 0 for end-of-run spectral diagnostics
    base_ref_sd: Optional[Dict[str, torch.Tensor]] = None
    if rank == 0:
        base_ref_sd = {
            f"model.{k}": v.detach().cpu().clone()
            for k, v in dit.state_dict().items()
            if v.ndim == 2 and ("blocks." in k or "scene_conditioners." in k)
        }

    # 3) Dual Windowed Stores (sealed quarantine_rows.json verified across all ranks!)
    split_mults = v2t.parse_split_weight_mults(args.split_weight_mults)
    replay_split_mults = v2t.parse_split_weight_mults(args.replay_split_weight_mults)
    leaf_mults: Dict[str, float] = {}
    if args.leaf_weight_json and Path(args.leaf_weight_json).is_file():
        leaf_mults = {str(k): float(v) for k, v in json.loads(Path(args.leaf_weight_json).read_text(encoding="utf-8")).items()}

    use_sync_rot = bool(args.sync_rotate)
    trait_store = V21TraitWindowedStore(
        Path(args.trait_cache_dir),
        uncond_pt=Path(args.uncond_pt),
        rank=rank,
        world_size=world,
        seed=int(args.seed),
        window_shards=int(args.trait_window_shards),
        rotate_count=int(args.trait_rotate_count),
        active_3d_prob=float(args.active_3d_prob),
        async_rotate=(not use_sync_rot),
        split_weight_mults=split_mults,
        leaf_weight_mults=leaf_mults,
        bg_teacher_weight=0.0,
        roi_power=float(args.roi_power),
    )
    if dist.is_initialized():
        q_digests: List[str] = ["" for _ in range(world)]
        dist.all_gather_object(q_digests, str(trait_store.quarantine_manifest_sha256))
        if len(set(q_digests)) != 1:
            raise RuntimeError(f"DDP quarantine_rows.json digest mismatch across ranks: {q_digests}")

    replay_store = CoreV2WindowedStore(
        Path(args.replay_cache_dir),
        stage="1024",
        rank=rank,
        world_size=world,
        seed=int(args.seed) + 777,
        window_shards=int(args.replay_window_shards),
        rotate_count=int(args.replay_rotate_count),
        modality_mix=CORE_V2_PRODUCTION_MIX,
        active_3d_prob=float(args.active_3d_prob),
        async_rotate=(not use_sync_rot),
        split_weight_mults=replay_split_mults or None,
    )

    # 4) Attach FlexiViT Dual-Patch p=1 stems with empirical calib_x0 RMS match on rank 0 -> broadcast!
    p1_attach_diag: Dict[str, Any] = {}
    if not dit.has_dual_patch_p1:
        calib_x0 = None
        if rank == 0:
            rng_cal = random.Random(int(args.seed) + 42)
            cal_bn = "1024x1024" if "1024x1024" in trait_store.bucket_names else trait_store.bucket_names[0]
            cal_b = trait_store.sample_microbatch_cpu(cal_bn, 8, rng_cal, pin_memory=False)
            calib_x0 = cal_b["x0"].to(device=device, dtype=torch.float32)
        p1_attach_diag = dit.attach_dual_patch_p1(
            latent_channels=32,
            init_from_p2=True,
            calib_x0=calib_x0,
        )
        del calib_x0
        if rank == 0:
            print(f"[V2.2 DUAL-PATCH ATTACH] {p1_attach_diag}", flush=True)
    else:
        if rank == 0:
            print("[V2.2 DUAL-PATCH ATTACH] Loaded pre-existing Dual-Patch p=1 weights from checkpoint.", flush=True)

    _broadcast_model_state(dit, src=0)

    rng_local = random.Random(int(args.seed) + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(int(args.seed) + rank * 31337 + 19)
    t_all_start = time.monotonic()
    stage_receipts: Dict[str, Any] = {}
    saved_ckpts: Dict[str, Dict[str, str]] = {}
    final_sd_for_diag: Optional[Dict[str, torch.Tensor]] = None

    try:
        # =====================================================================
        # STAGE A: Dual-Patch p=1 Boundary Stem Warmup (trunk frozen, 0 p=2 drift)
        # =====================================================================
        stage_a_steps = int(args.stage_a_steps)
        if stage_a_steps > 0:
            t_a0 = time.monotonic()
            dit.train()
            if int(args.grad_ckpt_every) <= 0:
                dit.set_gradient_checkpointing(False)
            else:
                dit.set_gradient_checkpointing(True, every=int(args.grad_ckpt_every))
            n_p1_train = dit.freeze_all_except_dual_patch_p1(include_subpredictor=False)
            p1_params = [p for p in dit.parameters() if p.requires_grad]
            opt_a = torch.optim.AdamW(p1_params, lr=float(args.stage_a_lr), weight_decay=0.0, betas=(0.9, 0.98))
            grad_sync_a = td.FlatFp32GradSync(p1_params, device=device, sync_dtype="fp32")

            mb_a = int(args.micro_batch)
            ga_a = int(args.stage_a_grad_accum)
            if rank == 0:
                print(
                    f"\n=== [STAGE A] Dual-Patch p=1 Stem Warmup ({stage_a_steps} st | B_eff={mb_a*ga_a*world} | "
                    f"trainable={n_p1_train:,} p1 stem params | lr={args.stage_a_lr:.1e}) ===",
                    flush=True,
                )

            hist_a: List[float] = []
            skips_a = 0
            for step in range(stage_a_steps):
                lr_m = ab._cosine_lr_scale(step, stage_a_steps, warmup_steps=min(25, max(1, stage_a_steps // 8)), min_ratio=0.10)
                for pg in opt_a.param_groups:
                    pg["lr"] = float(args.stage_a_lr) * lr_m
                opt_a.zero_grad(set_to_none=True)

                acc_v = torch.zeros((), device=device)
                step_fin = torch.ones((), device=device)
                for ga in range(ga_a):
                    rng_p = random.Random(int(args.seed) * 97 + step * 31 + ga)
                    use_rep = rng_p.random() < float(args.p1_anchor_frac)
                    if use_rep:
                        bn = rng_p.choices(replay_store.bucket_names, weights=replay_store.bucket_probs, k=1)[0]
                        raw_b = replay_store.sample_microbatch_cpu(bn, mb_a, rng_local, pin_memory=False)
                    else:
                        bn = rng_p.choices(trait_store.bucket_names, weights=trait_store.bucket_probs, k=1)[0]
                        raw_b = trait_store.sample_microbatch_cpu(bn, mb_a, rng_local, pin_memory=False)
                    batch = _move_dual_batch_to_device(raw_b, device)
                    res_m = _forward_one_microbatch(
                        dit, batch,
                        patch_size=1, masked_p1=True,
                        flow_shift=float(args.flow_shift),
                        low_t_frac=float(args.p1_low_t_frac),
                        low_t_max=float(args.low_t_max),
                        x0_weight=float(args.x0_weight),
                        grad_weight=0.0,
                        w_3d=0.0,
                        p1_roi_power=float(args.p1_roi_power),
                        continuous_scene_scale_prob=float(args.continuous_scene_scale_prob),
                        do_cf_scene=False, w_cf_scene=0.0, cf_scene_margin=0.0, cf_t_lo=0.25, cf_t_hi=0.35,
                        rng_local=rng_local, g_t=g_t, device=device, use_ac=use_ac,
                    )
                    loss_m = res_m["total"] / float(ga_a)
                    step_fin = step_fin * torch.isfinite(loss_m).float()
                    loss_m.backward()
                    acc_v = acc_v + res_m["vel"] / float(ga_a)

                grad_sync_a.sync()
                gn = torch.nn.utils.clip_grad_norm_(p1_params, max_norm=1.0)
                if not _check_all_ranks_finite((step_fin.item() > 0.5) and math.isfinite(float(gn.item())), device):
                    skips_a += 1
                    opt_a.zero_grad(set_to_none=True)
                    if skips_a > 10:
                        raise RuntimeError(f"Stage A exceeded 10 non-finite skips at step={step}")
                    continue
                opt_a.step()
                hist_a.append(float(acc_v.item()))
                if rank == 0 and ((step + 1) % max(1, int(args.log_every)) == 0 or (step + 1) == stage_a_steps or step == 0):
                    el = max(time.monotonic() - t_a0, 1e-3)
                    sps = (step + 1) / el
                    vram = (torch.cuda.max_memory_allocated(device) / 1e9) if use_ac else 0.0
                    print(
                        f"  [STAGE A | st {step+1:3d}/{stage_a_steps}] p1_vel={np.mean(hist_a[-20:]):.4f} "
                        f"gn={float(gn.item()):.2f} lr={lr_m:.3f} | {1.0/max(sps,1e-6):.2f}s/st VRAM={vram:.1f}GB",
                        flush=True,
                    )

            wall_a = time.monotonic() - t_a0
            stage_receipts["stage_a"] = {
                "steps": stage_a_steps,
                "eff_batch": mb_a * ga_a * world,
                "trainable_params": n_p1_train,
                "p1_vel_start": round(hist_a[0], 5) if hist_a else None,
                "p1_vel_end": round(float(np.mean(hist_a[-20:])), 5) if hist_a else None,
                "non_finite_skips": skips_a,
                "wall_sec": round(wall_a, 1),
            }
            del opt_a, grad_sync_a, p1_params
            gc.collect()
            if use_ac:
                torch.cuda.empty_cache()
            if dist.is_initialized():
                dist.barrier()

        # =====================================================================
        # STAGE B: Joint Dual-Patch (75% p=2 Full Dataset + 25% p=1 Weak Classes)
        # =====================================================================
        stage_b_steps = int(args.stage_b_steps)
        stage_b_ep2_ckpt_path: Optional[Path] = None
        if stage_b_steps > 0:
            t_b0 = time.monotonic()
            for p in dit.parameters():
                p.requires_grad_(True)
            # Masked p=1 has is_full_grid=False -> freeze imprint3d_subpredictor_p1 cleanly during Stage B!
            if dit.imprint3d_subpredictor_p1 is not None:
                for p in dit.imprint3d_subpredictor_p1.parameters():
                    p.requires_grad_(False)

            groups_b, promoted_sc = build_dual_patch_param_groups(
                dit,
                lr=float(args.lr),
                muon_lr_ratio=float(args.muon_lr_ratio),
                toggle_lr_mult=float(args.toggle_lr_mult),
                p1_stem_lr_mult=float(args.p1_stem_lr_mult),
                weight_decay=float(args.weight_decay),
                scenedoc_normuon_routing=bool(args.scenedoc_normuon_routing),
            )
            all_params_b = [p for p in dit.parameters() if p.requires_grad]
            grad_sync_b: Any = (
                td.AsyncBucketedGradSync(all_params_b, dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
                if (str(args.grad_sync_mode) == "overlap" and dist.is_initialized())
                else td.FlatFp32GradSync(all_params_b, device=device, sync_dtype="fp32")
            )
            b_ann_s = getattr(args, "muon_beta_anneal_start", None)
            b_ann_e = getattr(args, "muon_beta_anneal_end", None)
            opt_b = DifferentialSVDMuonAdamOptimizer(
                groups_b,
                muon_backend=str(args.muon_backend),
                normuon_beta2=float(args.normuon_beta2),
                beta_anneal_start=b_ann_s,
                beta_anneal_end=b_ann_e,
                beta_anneal_start_frac=float(args.muon_beta_anneal_start_frac),
                beta_anneal_end_frac=float(args.muon_beta_anneal_end_frac),
                total_steps=stage_b_steps,
                samuon=bool(args.muon_samuon),
                samuon_gamma=float(args.muon_samuon_gamma),
                samuon_rank=int(args.muon_samuon_rank),
                samuon_warmup_steps=int(args.muon_samuon_warmup_steps),
                samuon_preserve_norm=True,
            )
            phema_b = PostHocEMA(dit, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None

            dit.train()
            if int(args.grad_ckpt_every) <= 0:
                dit.set_gradient_checkpointing(False)
            else:
                dit.set_gradient_checkpointing(True, every=int(args.grad_ckpt_every))

            if bool(args.compile):
                try:
                    import torch._dynamo as _dynamo
                    _dynamo.config.cache_size_limit = max(64, int(getattr(_dynamo.config, "cache_size_limit", 8)))
                except Exception:
                    pass
                n_cmp = td.compile_dit_modules(dit, dynamic=True, mode="default")
                if rank == 0:
                    print(f"  [COMPILE-B] Compiled {n_cmp} DiT submodules (dynamic=True, cache_size_limit>=64)", flush=True)

            mb_b = int(args.micro_batch)
            ga_b = int(args.grad_accum)
            eff_b = mb_b * ga_b * world
            p1_ga_cnt = max(1, min(ga_b - 1, int(round(ga_b * float(args.p1_frac))))) if ga_b >= 2 else 0
            p2_ga_cnt = ga_b - p1_ga_cnt

            if rank == 0:
                print(
                    f"\n=== [STAGE B] Joint Dual-Patch Consolidation ({run_tag} | {world} GPUs) ===\n"
                    f"  micro_batch={mb_b} x grad_accum={ga_b} ({p2_ga_cnt}x p=2 + {p1_ga_cnt}x masked-p=1) x world={world} -> B_eff={eff_b}\n"
                    f"  steps={stage_b_steps:,} ({stage_b_steps*eff_b:,} views | save_every={args.save_every}) | "
                    f"p2_replay={args.p2_replay_frac:.2f} | p1_anchor={args.p1_anchor_frac:.2f} | p1_low_t={args.p1_low_t_frac:.2f}\n"
                    f"  optimizer: {args.muon_backend} (beta2={args.normuon_beta2}, anneal={b_ann_s}->{b_ann_e}, samuon={bool(args.muon_samuon)}) | "
                    f"lr={args.lr:.1e} (muon {args.lr*args.muon_lr_ratio:.1e}, p1_stem {args.lr*args.p1_stem_lr_mult:.1e}) | scenedoc_muon={promoted_sc}\n"
                    f"  trait_shards={trait_store.window_shards}/{len(trait_store.all_shard_ids)} (q={trait_store.quarantine_manifest_sha256[:12] or 'none'}) | "
                    f"replay_shards={replay_store.window_shards}/{len(replay_store.all_shard_ids)}",
                    flush=True,
                )

            # Rank-synchronized deterministic (patch_size, is_replay, bucket_name) schedule!
            plan_b: List[Tuple[int, bool, str]] = []
            for st_i in range(stage_b_steps):
                for ga_i in range(ga_b):
                    rng_p = random.Random(int(args.seed) * 199 + st_i * 37 + ga_i)
                    cur_p = 1 if ga_i >= p2_ga_cnt else 2
                    is_rep = (rng_p.random() < float(args.p1_anchor_frac)) if cur_p == 1 else (rng_p.random() < float(args.p2_replay_frac))
                    if is_rep:
                        bn = rng_p.choices(replay_store.bucket_names, weights=replay_store.bucket_probs, k=1)[0]
                    else:
                        bn = rng_p.choices(trait_store.bucket_names, weights=trait_store.bucket_probs, k=1)[0]
                    plan_b.append((cur_p, is_rep, bn))

            rotate_every = int(args.rotate_every)
            rank_stagger = rank * max(1, rotate_every // max(1, world)) if rotate_every > 0 else 0
            half_rot = max(1, rotate_every // 2) if rotate_every > 0 else 0
            cursor_b = 0
            hist_p2_vel, hist_p1_vel, hist_grad, hist_l3d, hist_cf_win = [], [], [], [], []
            skips_b = 0

            for step in range(stage_b_steps):
                if rotate_every > 0 and step > 0:
                    if use_sync_rot:
                        if (step % rotate_every) == 0:
                            trait_store.rotate_sync()
                        if ((step + half_rot) % rotate_every) == 0:
                            replay_store.rotate_sync()
                    else:
                        if ((step + rank_stagger) % rotate_every) == 0:
                            trait_store.start_async_rotation()
                        if ((step + rank_stagger + half_rot) % rotate_every) == 0:
                            replay_store.start_async_rotation()
                if not use_sync_rot:
                    trait_store.finish_rotation_if_ready(wait=False)
                    replay_store.finish_rotation_if_ready(wait=False)

                lr_m = ab._cosine_lr_scale(step, stage_b_steps, warmup_steps=int(args.warmup_steps), min_ratio=float(args.min_lr_ratio))
                opt_b.set_lr_scale(lr_m)
                opt_b.zero_grad(set_to_none=True)

                acc_p2, cnt_p2 = 0.0, 0
                acc_p1, cnt_p1 = 0.0, 0
                acc_gr, acc_3d = 0.0, 0.0
                step_fin = torch.ones((), device=device)

                for ga in range(ga_b):
                    cur_p, is_rep, bn = plan_b[cursor_b]
                    cursor_b += 1
                    raw_b = (
                        replay_store.sample_microbatch_cpu(bn, mb_b, rng_local, pin_memory=False)
                        if is_rep
                        else trait_store.sample_microbatch_cpu(bn, mb_b, rng_local, pin_memory=False)
                    )
                    batch = _move_dual_batch_to_device(raw_b, device)
                    res_m = _forward_one_microbatch(
                        dit, batch,
                        patch_size=cur_p,
                        masked_p1=(cur_p == 1),
                        flow_shift=float(args.flow_shift),
                        low_t_frac=(float(args.p1_low_t_frac) if cur_p == 1 else float(args.low_t_frac)),
                        low_t_max=float(args.low_t_max),
                        x0_weight=float(args.x0_weight),
                        grad_weight=float(args.grad_weight),
                        w_3d=float(args.w_3d),
                        p1_roi_power=float(args.p1_roi_power),
                        continuous_scene_scale_prob=float(args.continuous_scene_scale_prob),
                        do_cf_scene=(ga == 0 and cur_p == 2),
                        w_cf_scene=float(args.w_cf_scene),
                        cf_scene_margin=float(args.cf_scene_margin),
                        cf_t_lo=float(args.cf_scene_t_lo),
                        cf_t_hi=float(args.cf_scene_t_hi),
                        rng_local=rng_local, g_t=g_t, device=device, use_ac=use_ac,
                    )
                    loss_m = res_m["total"] / float(ga_b)
                    step_fin = step_fin * torch.isfinite(loss_m).float()
                    if ga == ga_b - 1 and isinstance(grad_sync_b, td.AsyncBucketedGradSync):
                        grad_sync_b.prepare_final_backward()
                    loss_m.backward()

                    if cur_p == 2:
                        acc_p2 += float(res_m["vel"].item())
                        cnt_p2 += 1
                    else:
                        acc_p1 += float(res_m["vel"].item())
                        cnt_p1 += 1
                    acc_gr += float(res_m["grad"].item()) / float(ga_b)
                    acc_3d += float(res_m["l3d"].item()) / float(ga_b)
                    if res_m["cf_win_elig"] is not None:
                        hist_cf_win.append(float(res_m["cf_win_elig"]))

                grad_sync_b.sync()
                gn = torch.nn.utils.clip_grad_norm_(all_params_b, max_norm=1.0)
                if not _check_all_ranks_finite((step_fin.item() > 0.5) and math.isfinite(float(gn.item())), device):
                    skips_b += 1
                    opt_b.zero_grad(set_to_none=True)
                    if rank == 0:
                        print(f"  [WARN-B] Non-finite step={step} skipped safely (skips={skips_b})", flush=True)
                    if skips_b > 20:
                        raise RuntimeError(f"Stage B exceeded 20 non-finite skips at step={step}")
                    continue

                opt_b.step()
                if phema_b is not None:
                    phema_b.update(dit)

                if cnt_p2 > 0:
                    hist_p2_vel.append(acc_p2 / cnt_p2)
                if cnt_p1 > 0:
                    hist_p1_vel.append(acc_p1 / cnt_p1)
                hist_grad.append(acc_gr)
                hist_l3d.append(acc_3d)

                if rank == 0 and ((step + 1) % int(args.log_every) == 0 or (step + 1) == stage_b_steps or step == 0):
                    el = max(time.monotonic() - t_b0, 1e-3)
                    sps = (step + 1) / el
                    eta_m = ((stage_b_steps - (step + 1)) / max(sps, 1e-6)) / 60.0
                    vram = (torch.cuda.max_memory_allocated(device) / 1e9) if use_ac else 0.0
                    cf_tag = f" cf={np.mean(hist_cf_win[-40:]):.0%}" if hist_cf_win else ""
                    mem_tag = ""
                    if step == 0 or ((step + 1) % 200 == 0) or (step + 1) == stage_b_steps:
                        try:
                            cg_p = Path("/sys/fs/cgroup/memory.current")
                            cg_gib = (int(cg_p.read_text().strip()) / (1024 ** 3)) if cg_p.is_file() else -1.0
                            mem_tag = f" | cg={cg_gib:.0f}G"
                        except Exception:
                            mem_tag = ""
                    print(
                        f"  [STAGE B {run_tag} | st {step+1:4d}/{stage_b_steps}] "
                        f"p2={np.mean(hist_p2_vel[-40:]):.4f} p1={np.mean(hist_p1_vel[-40:]):.4f} "
                        f"grad={np.mean(hist_grad[-40:]):.4f} l3d={np.mean(hist_l3d[-40:]):.4f}{cf_tag} | "
                        f"gn={float(gn.item()):.2f} lr={lr_m:.3f} b={opt_b.last_muon_beta:.3f} | "
                        f"{1.0/max(sps,1e-6):.2f}s/st VRAM={vram:.1f}GB ETA={eta_m:.1f}m{mem_tag}",
                        flush=True,
                    )

                if int(args.save_every) > 0 and (step + 1) % int(args.save_every) == 0 and (step + 1) < stage_b_steps:
                    if rank == 0:
                        ck_mid = out_dir / f"{run_tag}_stageB_step{step+1:06d}_phema_g8.safetensors"
                        p_mid, sha_mid, _ = _save_dual_patch_checkpoint_nvme_first(
                            dit, phema_b, ck_mid, gamma=8.0,
                            metadata={"codename": "chicken-run-v2.2", "run_tag": run_tag, "stage": "stage_b_mid", "step": str(step + 1)},
                            nvme_dir=nvme_d, keep_local_nvme=False,
                        )
                        saved_ckpts[f"stage_b_step{step+1}"] = {"path": str(p_mid), "sha256": sha_mid}
                    if dist.is_initialized():
                        dist.barrier()

            # Save end-of-Stage-B (Ep2 pre-polish) pHEMA g=8 (and g=16 if Stage C disabled)
            if rank == 0:
                is_final_here = int(args.stage_c_steps) <= 0
                name_b8 = (
                    f"chicken_run_v22_{args.arch}_{run_tag}_phema_g8.safetensors"
                    if is_final_here
                    else f"{run_tag}_stageB_ep2_prepolish_phema_g8.safetensors"
                )
                p_b8, sha_b8, sd_b8 = _save_dual_patch_checkpoint_nvme_first(
                    dit, phema_b, out_dir / name_b8, gamma=8.0,
                    metadata={"codename": "chicken-run-v2.2", "run_tag": run_tag, "stage": "stage_b_end", "step": str(stage_b_steps), "gamma": "8.0"},
                    nvme_dir=nvme_d, keep_local_nvme=True,
                )
                stage_b_ep2_ckpt_path = p_b8
                saved_ckpts["stage_b_ep2_g8"] = {"path": str(p_b8), "ws_path": str(out_dir / name_b8), "sha256": sha_b8}
                if is_final_here:
                    saved_ckpts["final_g8"] = saved_ckpts["stage_b_ep2_g8"]
                    final_sd_for_diag = sd_b8
                    if not bool(args.skip_g16):
                        name_b16 = f"chicken_run_v22_{args.arch}_{run_tag}_phema_g16.safetensors"
                        p_b16, sha_b16, _ = _save_dual_patch_checkpoint_nvme_first(
                            dit, phema_b, out_dir / name_b16, gamma=16.0,
                            metadata={"codename": "chicken-run-v2.2", "run_tag": run_tag, "stage": "stage_b_end", "step": str(stage_b_steps), "gamma": "16.0"},
                            nvme_dir=nvme_d, keep_local_nvme=True,
                        )
                        saved_ckpts["final_g16"] = {"path": str(p_b16), "ws_path": str(out_dir / name_b16), "sha256": sha_b16}
                else:
                    del sd_b8

            wall_b = time.monotonic() - t_b0
            stage_receipts["stage_b"] = {
                "steps": stage_b_steps,
                "eff_batch": eff_b,
                "total_views": stage_b_steps * eff_b,
                "p2_ga_count": p2_ga_cnt,
                "p1_ga_count": p1_ga_cnt,
                "p2_vel_end": round(float(np.mean(hist_p2_vel[-40:])), 5) if hist_p2_vel else None,
                "p1_vel_end": round(float(np.mean(hist_p1_vel[-40:])), 5) if hist_p1_vel else None,
                "grad_end": round(float(np.mean(hist_grad[-40:])), 5) if hist_grad else None,
                "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
                "cf_win_elig_end": round(float(np.mean(hist_cf_win[-40:])), 4) if hist_cf_win else None,
                "non_finite_skips": skips_b,
                "wall_sec": round(wall_b, 1),
                "sec_per_step": round(wall_b / max(1, stage_b_steps), 4),
            }
            if hasattr(grad_sync_b, "close"):
                grad_sync_b.close()
            del opt_b, grad_sync_b, phema_b, all_params_b
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
            gc.collect()
            if use_ac:
                torch.cuda.empty_cache()
            if dist.is_initialized():
                dist.barrier()

        # =====================================================================
        # STAGE C: Unmasked 16,384-Token p=1 + p=2 Joint Polish Tail
        # =====================================================================
        stage_c_steps = int(args.stage_c_steps)
        if stage_c_steps > 0:
            t_c0 = time.monotonic()
            # Start Stage C cleanly from denoised Stage B pHEMA g=8 weights (broadcast across all ranks!)
            if stage_b_ep2_ckpt_path is not None and rank == 0:
                print(f"\n[STAGE C INIT] Loading denoised Stage B pHEMA g=8 weights from {stage_b_ep2_ckpt_path.name}...", flush=True)
                td.load_resume_weights(dit, str(stage_b_ep2_ckpt_path))
            _broadcast_model_state(dit, src=0)

            # Unfreeze EVERYTHING including imprint3d_subpredictor_p1 (now is_full_grid=True on p=1!)
            for p in dit.parameters():
                p.requires_grad_(True)

            groups_c, _ = build_dual_patch_param_groups(
                dit,
                lr=float(args.stage_c_lr),
                muon_lr_ratio=float(args.muon_lr_ratio),
                toggle_lr_mult=1.0,
                p1_stem_lr_mult=float(args.p1_stem_lr_mult),
                weight_decay=float(args.weight_decay),
                scenedoc_normuon_routing=bool(args.scenedoc_normuon_routing),
            )
            all_params_c = [p for p in dit.parameters() if p.requires_grad]
            grad_sync_c: Any = (
                td.AsyncBucketedGradSync(all_params_c, dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
                if (str(args.grad_sync_mode) == "overlap" and dist.is_initialized())
                else td.FlatFp32GradSync(all_params_c, device=device, sync_dtype="fp32")
            )
            opt_c = DifferentialSVDMuonAdamOptimizer(
                groups_c,
                muon_backend=str(args.muon_backend),
                normuon_beta2=0.95,
                total_steps=stage_c_steps,
                samuon=False,
            )
            phema_c = PostHocEMA(dit, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None

            dit.train()
            dit.set_gradient_checkpointing(True, every=1)
            if bool(args.compile) and bool(args.compile_stage_c):
                n_cmp_c = td.compile_dit_modules(dit, dynamic=True, mode="default")
                if rank == 0:
                    print(f"  [COMPILE-C] Compiled {n_cmp_c} DiT submodules for Stage C unmasked polish", flush=True)

            mb_c = int(args.stage_c_micro_batch)
            ga_c = int(args.stage_c_grad_accum)
            eff_c = mb_c * ga_c * world
            if rank == 0:
                print(
                    f"\n=== [STAGE C] Unmasked 16,384-tok p=1 + p=2 Joint Polish ({stage_c_steps} st | "
                    f"MB={mb_c} x GA={ga_c} x world={world} -> B_eff={eff_c} | 50% p=2 / 50% unmasked p=1 | lr={args.stage_c_lr:.1e}) ===",
                    flush=True,
                )

            plan_c: List[Tuple[int, bool, str]] = []
            for st_i in range(stage_c_steps):
                for ga_i in range(ga_c):
                    rng_p = random.Random(int(args.seed) * 313 + st_i * 41 + ga_i)
                    cur_p = 1 if (ga_i % 2 == 1) else 2  # Exact 50% p=2 (ga=0,2) + 50% unmasked p=1 (ga=1,3)!
                    is_rep = (rng_p.random() < float(args.stage_c_p1_anchor_frac)) if cur_p == 1 else (rng_p.random() < float(args.p2_replay_frac))
                    if is_rep:
                        bn = rng_p.choices(replay_store.bucket_names, weights=replay_store.bucket_probs, k=1)[0]
                    else:
                        bn = rng_p.choices(trait_store.bucket_names, weights=trait_store.bucket_probs, k=1)[0]
                    plan_c.append((cur_p, is_rep, bn))

            cursor_c = 0
            hist_c_p2, hist_c_p1, hist_c_grad, hist_c_3d = [], [], [], []
            skips_c = 0
            for step in range(stage_c_steps):
                lr_m = ab._cosine_lr_scale(step, stage_c_steps, warmup_steps=min(25, max(1, stage_c_steps // 10)), min_ratio=0.20)
                opt_c.set_lr_scale(lr_m)
                opt_c.zero_grad(set_to_none=True)

                acc_p2, cnt_p2 = 0.0, 0
                acc_p1, cnt_p1 = 0.0, 0
                acc_gr, acc_3d = 0.0, 0.0
                step_fin = torch.ones((), device=device)

                for ga in range(ga_c):
                    cur_p, is_rep, bn = plan_c[cursor_c]
                    cursor_c += 1
                    raw_b = (
                        replay_store.sample_microbatch_cpu(bn, mb_c, rng_local, pin_memory=False)
                        if is_rep
                        else trait_store.sample_microbatch_cpu(bn, mb_c, rng_local, pin_memory=False)
                    )
                    batch = _move_dual_batch_to_device(raw_b, device)
                    res_m = _forward_one_microbatch(
                        dit, batch,
                        patch_size=cur_p,
                        masked_p1=False,  # 100% UNMASKED 16,384-token full global context on p=1!
                        flow_shift=float(args.flow_shift),
                        low_t_frac=(float(args.p1_low_t_frac) if cur_p == 1 else float(args.low_t_frac)),
                        low_t_max=float(args.low_t_max),
                        x0_weight=float(args.x0_weight),
                        grad_weight=float(args.grad_weight),
                        w_3d=float(args.w_3d),
                        p1_roi_power=float(args.p1_roi_power),
                        continuous_scene_scale_prob=float(args.continuous_scene_scale_prob),
                        do_cf_scene=False, w_cf_scene=0.0, cf_scene_margin=0.0, cf_t_lo=0.25, cf_t_hi=0.35,
                        rng_local=rng_local, g_t=g_t, device=device, use_ac=use_ac,
                    )
                    loss_m = res_m["total"] / float(ga_c)
                    step_fin = step_fin * torch.isfinite(loss_m).float()
                    if ga == ga_c - 1 and isinstance(grad_sync_c, td.AsyncBucketedGradSync):
                        grad_sync_c.prepare_final_backward()
                    loss_m.backward()

                    if cur_p == 2:
                        acc_p2 += float(res_m["vel"].item())
                        cnt_p2 += 1
                    else:
                        acc_p1 += float(res_m["vel"].item())
                        cnt_p1 += 1
                    acc_gr += float(res_m["grad"].item()) / float(ga_c)
                    acc_3d += float(res_m["l3d"].item()) / float(ga_c)

                grad_sync_c.sync()
                gn = torch.nn.utils.clip_grad_norm_(all_params_c, max_norm=1.0)
                if not _check_all_ranks_finite((step_fin.item() > 0.5) and math.isfinite(float(gn.item())), device):
                    skips_c += 1
                    opt_c.zero_grad(set_to_none=True)
                    if rank == 0:
                        print(f"  [WARN-C] Non-finite step={step} skipped safely (skips={skips_c})", flush=True)
                    if skips_c > 10:
                        raise RuntimeError(f"Stage C exceeded 10 non-finite skips at step={step}")
                    continue

                opt_c.step()
                if phema_c is not None:
                    phema_c.update(dit)

                if cnt_p2 > 0:
                    hist_c_p2.append(acc_p2 / cnt_p2)
                if cnt_p1 > 0:
                    hist_c_p1.append(acc_p1 / cnt_p1)
                hist_c_grad.append(acc_gr)
                hist_c_3d.append(acc_3d)

                if rank == 0 and ((step + 1) % max(1, int(args.log_every)) == 0 or (step + 1) == stage_c_steps or step == 0):
                    el = max(time.monotonic() - t_c0, 1e-3)
                    sps = (step + 1) / el
                    eta_m = ((stage_c_steps - (step + 1)) / max(sps, 1e-6)) / 60.0
                    vram = (torch.cuda.max_memory_allocated(device) / 1e9) if use_ac else 0.0
                    print(
                        f"  [STAGE C {run_tag} | st {step+1:3d}/{stage_c_steps}] "
                        f"p2={np.mean(hist_c_p2[-20:]):.4f} p1_16k={np.mean(hist_c_p1[-20:]):.4f} "
                        f"grad={np.mean(hist_c_grad[-20:]):.4f} l3d={np.mean(hist_c_3d[-20:]):.4f} | "
                        f"gn={float(gn.item()):.2f} lr={lr_m:.3f} | {1.0/max(sps,1e-6):.2f}s/st VRAM={vram:.1f}GB ETA={eta_m:.1f}m",
                        flush=True,
                    )

            if rank == 0:
                f8_name = f"chicken_run_v22_{args.arch}_{run_tag}_phema_g8.safetensors"
                p_f8, sha_f8, sd_f8 = _save_dual_patch_checkpoint_nvme_first(
                    dit, phema_c, out_dir / f8_name, gamma=8.0,
                    metadata={"codename": "chicken-run-v2.2", "run_tag": run_tag, "stage": "stage_c_final", "step": str(stage_b_steps + stage_c_steps), "gamma": "8.0"},
                    nvme_dir=nvme_d, keep_local_nvme=True,
                )
                saved_ckpts["final_g8"] = {"path": str(p_f8), "ws_path": str(out_dir / f8_name), "sha256": sha_f8}
                final_sd_for_diag = sd_f8

                if not bool(args.skip_g16):
                    f16_name = f"chicken_run_v22_{args.arch}_{run_tag}_phema_g16.safetensors"
                    p_f16, sha_f16, _ = _save_dual_patch_checkpoint_nvme_first(
                        dit, phema_c, out_dir / f16_name, gamma=16.0,
                        metadata={"codename": "chicken-run-v2.2", "run_tag": run_tag, "stage": "stage_c_final", "step": str(stage_b_steps + stage_c_steps), "gamma": "16.0"},
                        nvme_dir=nvme_d, keep_local_nvme=True,
                    )
                    saved_ckpts["final_g16"] = {"path": str(p_f16), "ws_path": str(out_dir / f16_name), "sha256": sha_f16}

            wall_c = time.monotonic() - t_c0
            stage_receipts["stage_c"] = {
                "steps": stage_c_steps,
                "eff_batch": eff_c,
                "total_views": stage_c_steps * eff_c,
                "p2_vel_end": round(float(np.mean(hist_c_p2[-20:])), 5) if hist_c_p2 else None,
                "p1_vel_end": round(float(np.mean(hist_c_p1[-20:])), 5) if hist_c_p1 else None,
                "grad_end": round(float(np.mean(hist_c_grad[-20:])), 5) if hist_c_grad else None,
                "l3d_end": round(float(np.mean(hist_c_3d[-20:])), 5) if hist_c_3d else None,
                "non_finite_skips": skips_c,
                "wall_sec": round(wall_c, 1),
                "sec_per_step": round(wall_c / max(1, stage_c_steps), 4),
            }
            if hasattr(grad_sync_c, "close"):
                grad_sync_c.close()
            del opt_c, grad_sync_c, phema_c, all_params_c

        if rank == 0:
            weight_diag: Dict[str, Any] = {}
            if final_sd_for_diag is not None and base_ref_sd is not None:
                weight_diag = measure_dit_weight_diagnostics(final_sd_for_diag, base_sd=base_ref_sd, device=device, prefix="model.")
            del final_sd_for_diag
            receipt = {
                "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "codename": "chicken-run-v2.2-dual-patch",
                "run_tag": run_tag,
                "arch": args.arch,
                "world_size": world,
                "resume_ckpt": args.resume_ckpt,
                "parent_ckpt_sha256": resume_sha,
                "quarantine_manifest_sha256": str(trait_store.quarantine_manifest_sha256),
                "dual_patch_attach_diag": p1_attach_diag,
                "stages": stage_receipts,
                "saved_checkpoints": saved_ckpts,
                "weight_diagnostics": weight_diag,
                "total_wall_sec": round(time.monotonic() - t_all_start, 1),
                "realized_trait_telemetry": trait_store.realized_telemetry(),
                "realized_replay_telemetry": replay_store.realized_telemetry(),
            }
            rec_name = f"train_receipt_{run_tag}.json"
            (out_dir / rec_name).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            if nvme_d is not None:
                (nvme_d / rec_name).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print(
                f"\n[V2.2 DUAL-PATCH TRAIN COMPLETE] {run_tag} in {(time.monotonic()-t_all_start)/60.0:.1f}m | "
                f"ckpts={list(saved_ckpts.keys())} | erank={weight_diag.get('mean_block_erank')} rel_dw={weight_diag.get('mean_rel_dw_norm_vs_base')}",
                flush=True,
            )
    finally:
        trait_store.close()
        replay_store.close()
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        gc.collect()
        if use_ac:
            torch.cuda.empty_cache()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-tag", default="stage_1024px_v22_r6_dual_patch")
    ap.add_argument("--arch", default="706m")
    ap.add_argument("--resume-ckpt", required=True)
    ap.add_argument("--expected-resume-sha256", default="")
    ap.add_argument("--trait-cache-dir", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--replay-cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--uncond-pt", default="/workspace/caches/core_v2_unified/text_3depth/uncond.pt")
    ap.add_argument("--out-dir", default="/workspace/runs/chicken_run_v22_r6_dual_patch")
    ap.add_argument("--nvme-ckpt-dir", default="/content/v22_ckpts")

    # Stage A (p=1 stem warmup)
    ap.add_argument("--stage-a-steps", type=int, default=200)
    ap.add_argument("--stage-a-grad-accum", type=int, default=2)
    ap.add_argument("--stage-a-lr", type=float, default=3.0e-4)

    # Stage B (Joint 75% p=2 + 25% ROI-masked p=1)
    ap.add_argument("--stage-b-steps", type=int, default=3820)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--p1-frac", type=float, default=0.25)
    ap.add_argument("--p2-replay-frac", type=float, default=0.70)
    ap.add_argument("--p1-anchor-frac", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--muon-lr-ratio", type=float, default=3.0)
    ap.add_argument("--toggle-lr-mult", type=float, default=1.5)
    ap.add_argument("--p1-stem-lr-mult", type=float, default=1.5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=150)

    # Stage C (Unmasked 16,384-tok p=1 + p=2 joint polish tail)
    ap.add_argument("--stage-c-steps", type=int, default=250)
    ap.add_argument("--stage-c-micro-batch", type=int, default=2)
    ap.add_argument("--stage-c-grad-accum", type=int, default=4)
    ap.add_argument("--stage-c-lr", type=float, default=8.0e-6)
    ap.add_argument("--stage-c-p1-anchor-frac", type=float, default=0.25)
    ap.add_argument("--compile-stage-c", action="store_true", default=True)
    ap.add_argument("--no-compile-stage-c", dest="compile_stage_c", action="store_false")

    # Optimizer & Regularization
    ap.add_argument("--muon-backend", choices=VALID_MUON_BACKENDS, default="triton_normuon_ns8_fp16")
    ap.add_argument("--normuon-beta2", type=float, default=0.95)
    ap.add_argument("--muon-beta-anneal-start", type=float, default=0.88)
    ap.add_argument("--muon-beta-anneal-end", type=float, default=0.975)
    ap.add_argument("--muon-beta-anneal-start-frac", type=float, default=0.20)
    ap.add_argument("--muon-beta-anneal-end-frac", type=float, default=0.95)
    ap.add_argument("--muon-samuon", action="store_true", default=True)
    ap.add_argument("--no-muon-samuon", dest="muon_samuon", action="store_false")
    ap.add_argument("--muon-samuon-gamma", type=float, default=2.0)
    ap.add_argument("--muon-samuon-rank", type=int, default=16)
    ap.add_argument("--muon-samuon-warmup-steps", type=int, default=350)
    ap.add_argument("--scenedoc-normuon-routing", action="store_true", default=True)
    ap.add_argument("--no-scenedoc-normuon-routing", dest="scenedoc_normuon_routing", action="store_false")

    # Flow, 3D, SceneDoc, Masking
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--low-t-frac", type=float, default=0.35)
    ap.add_argument("--p1-low-t-frac", type=float, default=0.55)
    ap.add_argument("--low-t-max", type=float, default=0.45)
    ap.add_argument("--x0-weight", type=float, default=0.35)
    ap.add_argument("--grad-weight", type=float, default=0.25)
    ap.add_argument("--w-3d", type=float, default=0.05)
    ap.add_argument("--w-cf-scene", type=float, default=0.05)
    ap.add_argument("--cf-scene-margin", type=float, default=0.003)
    ap.add_argument("--cf-scene-t-lo", type=float, default=0.25)
    ap.add_argument("--cf-scene-t-hi", type=float, default=0.35)
    ap.add_argument("--roi-power", type=float, default=1.0)
    ap.add_argument("--p1-roi-power", type=float, default=1.25)
    ap.add_argument("--active-3d-prob", type=float, default=0.35)
    ap.add_argument("--continuous-scene-scale-prob", type=float, default=0.10)

    # Systems & Stores
    ap.add_argument("--grad-ckpt-every", type=int, default=2)
    ap.add_argument("--grad-sync-mode", choices=("overlap", "flat"), default="overlap")
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--no-phema", action="store_true", default=False)
    ap.add_argument("--skip-g16", action="store_true", default=False)
    ap.add_argument("--sync-rotate", action="store_true", default=False)
    ap.add_argument("--trait-window-shards", type=int, default=6)
    ap.add_argument("--trait-rotate-count", type=int, default=2)
    ap.add_argument("--replay-window-shards", type=int, default=6)
    ap.add_argument("--replay-rotate-count", type=int, default=2)
    ap.add_argument("--rotate-every", type=int, default=30)
    ap.add_argument("--save-every", type=int, default=1910)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--split-weight-mults", default="")
    ap.add_argument("--replay-split-weight-mults", default="")
    ap.add_argument("--leaf-weight-json", default="")
    ap.add_argument("--seed", type=int, default=2260)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=dt.timedelta(minutes=45),
        )
    else:
        rank, world = 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return run_v22_dual_patch_train(args, rank, world, device)


if __name__ == "__main__":
    raise SystemExit(main())
