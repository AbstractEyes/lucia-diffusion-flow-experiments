#!/usr/bin/env python3
"""Train & Causally Verify `CRME-v1` (Causal Relational Multirotary SVD Expansion) on Frozen `chicken-run-v2.1-r3`.

Zero bulk retraining:
  - Freezes 100% of `UnifiedFlowDiT-706M` (`v2.1-r3`, verified `parent_ckpt_sha256`).
  - Snaps a compact zero-born `CRME-v1` (`45.20M` params / `90.4 MB` bf16 standalone `.safetensors`)
    onto late trunk blocks `L12, L14, L16, L18, L20, L23` with alternating `(spectral_chordal, polar_chordal)`
    (Law 3 Polar-last), 4-band `DecoupledMultiRotary` (`axial2d | content | address | key`), direct
    `scene_kv` + `cond_kv` causal cross-attention (bypassing collapsed `global_ada`), and `fp64`
    `AlephCausalGateHead` at `L11` (`gate_layer_idx=11` -> frozen `L00..L11` have zero autograd cost!).
  - Trains with:
      1. `V21TraitWindowedStore` (respecting `quarantine_rows.json` + leaf weights) + `20%` `CoreV2WindowedStore`
         pure-negative off-domain abstention rows (`gt_mask == 0.0`).
      2. Dual-aligned ROI velocity + `(1 - t)^2` 2D spatial-gradient sharpness (`_patchify_4d` / `_unpatchify_4d`
         imported canonically from `lucia_flow_exp.imprint_3d.hip_adapter`).
      3. Lever-4 outside-mask & pure-negative abstention against bare frozen `v2.1-r3` (`scale=0.0`, `no_grad`,
         zero second trunk copy in VRAM!).
      4. `Oracle3DRelationalProcrustesLoss` (`v0.2.2` singularity-free block-Polar, `Task 19` Boundaries A & B)
         + ROI velocity distillation from frozen `v2.1-r3` Oracle `3D_ON` into blind `3D_OFF` `CRME-v1`.
      5. Mask curriculum (`gt_mix = 1.0 -> 0.5 -> 0.0` pure self-addressed mask-free Aleph inference).
      6. `NorMuonNS8` + norm-matched `Triton-SAMuon-16` (`beta2=0.95`, `ns_steps=8`, `wd=0.02`) + fp32 EMA shadow.
  - Runs ALL 6 pre-registered causal falsification & `bmo` grounding checks at end of training (`--no-upload-hf`
    by default until local visual + numeric evidence readback passes).
"""
from __future__ import annotations

import argparse
import collections
import copy
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    str(_ROOT / "src"),
    str(_ROOT / "scripts"),
    "/content/gf/src",
    "/content/geolip_svd_triton",
    "/home/antigravity/AbstractEyes/geofractal/src",
    "/home/antigravity/AbstractEyes/geolip-svd-triton",
):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CausalRelationalExpansionConfig,
    CausalRelationalMultirotaryExpansion,
    Oracle3DRelationalProcrustesLoss,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_crme_normuon_optimizer,
    compute_crme_trunk_fingerprint,
    load_causal_expansion_bundle,
    save_causal_expansion_bundle,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402


# --------------------------------------------------------------------------- Domain Leaf Taxonomy

HANDS_LEAVES = frozenset({
    "precision_grip",
    "power_grasp",
    "gesture_peace_point_thumb",
    "two_hand_action",
    "open_palm",
    "foreshortened_reach",
    "hanging_sides",
    "hand_on_face",
})
POSE_LEAVES = frozenset({
    "midair_jump",
    "overhead_reach",
    "anime_dynamic_action",
    "arms_crossed",
    "birds_eye_topdown",
    "contrapposto",
    "crouching",
    "kneeling_tying",
    "seated_crosslegged",
    "running_stride",
    "reclining",
    "back_view_ots",
    "low_angle_fullbody",
    # 18-bucket skeleton-verified pose & camera-angle taxonomy (`v21_megalith_cc0_skeleton_poses` + `v21_3d_controlled_qwen_gaps`)
    "arm_one_raised",
    "arm_both_raised",
    "arm_wide_horizontal",
    "arm_forward_or_reaching",
    "arm_behind_head_or_akimbo",
    "arm_crossed_or_asymmetric",
    "leg_crouch_squat",
    "leg_kneeling_lunge",
    "leg_seated_floor_or_cross",
    "leg_seated_chair_action",
    "leg_stride_run_wide",
    "leg_reclining_lying",
    "leg_bending_twisting",
    "view_back_or_ots",
    "view_profile_90",
    "view_three_quarter_dynamic",
    "view_high_angle_or_topdown",
    "view_low_angle_fullbody",
})
MULTI_LEAVES = frozenset({
    "cross_pose_interaction",
    "human_pet_prop_coexistence",
    "three_entity_rgb_order",
    "color_garment_prop_swap",
    "race_contrast_pair",
})
NICHE_LEAVES = frozenset({
    "manual_wheelchair",
    "bionic_prosthetic",
    "bare_ocr_sign",
    "facial_scar",
    "vitiligo",
    "heterochromia",
    "sleeve_tattoo",
})
MACRO_HAND_CROP_SPLITS = frozenset({
    "v21_real_hand_crops_from_vol_cc0",
    "v21_megalith_cc0_hand_crops",
    "v21_pd12m_cc0_hand_crops",
})
HAND_SPLITS = frozenset({
    "v21_real_hand_crops_from_vol_cc0",
    "v21_megalith_cc0_hand_crops",
    "v21_pd12m_cc0_hand_crops",
    "v21_synth_hands_apache",
})
POSE_SPLITS = frozenset({
    "v21_megalith_cc0_skeleton_poses",
    "v21_3d_controlled_qwen_gaps",
    "v21_synth_fullbody_poses_apache",
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _cosine_lr_scale(step: int, total_steps: int, *, warmup_steps: int, min_ratio: float = 0.15) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return float(min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _mask_curriculum_gt_prob(step: int, total_steps: int, *, p1_end: float = 0.40, p2_end: float = 0.70) -> float:
    frac = float(step) / float(max(1, total_steps))
    if frac < p1_end:
        return 1.0
    if frac < p2_end:
        return 0.5
    return 0.0


def _sample_dual_regime_t(
    batch_size: int,
    *,
    flow_shift: float = 3.0,
    low_t_frac: float = 0.50,
    low_t_max: float = 0.55,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    u_sel = torch.rand((batch_size,), generator=generator, device=device, dtype=torch.float32)
    t_low = 0.005 + (float(low_t_max) - 0.005) * torch.rand((batch_size,), generator=generator, device=device, dtype=torch.float32)
    u_sig = torch.sigmoid(torch.randn((batch_size,), generator=generator, device=device, dtype=torch.float32))
    s = float(flow_shift)
    t_sh = (s * u_sig) / (1.0 + (s - 1.0) * u_sig)
    return torch.where(u_sel < float(low_t_frac), t_low, t_sh).clamp(0.005, 0.995)


def build_crme_domain_targets(
    batch: Mapping[str, Any],
    *,
    domains: Sequence[str],
    gh: int,
    gw: int,
    device: torch.device,
    num_entity_slots: int = 8,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct exact per-domain binary masks, union ROI mask, and entity cluster targets.

    Returns:
      - `gt_domain_masks`: `dict[domain -> Tensor[B, gh, gw]]` float32 in `{0.0, 1.0}`
      - `union_mask`:      `Tensor[B, gh * gw]` float32 in `{0.0, 1.0}` (any active target domain)
      - `gt_entity_map`:   `Tensor[B, gh, gw]` long in `[0, num_entity_slots - 1]`
      - `has_entity_sup`:  `Tensor[B]` bool (True for rows with >=2 entities or pure negative bg)
    """
    B = int(batch["x0"].shape[0])
    is_replay = bool(batch.get("is_replay", False))
    is_uncond = batch.get("is_uncond")
    if is_uncond is None:
        is_uncond_list = [False] * B
    else:
        is_uncond_list = [bool(x) for x in is_uncond.detach().cpu().tolist()]

    gt_masks: Dict[str, torch.Tensor] = {
        str(d): torch.zeros((B, gh, gw), device=device, dtype=torch.float32) for d in domains
    }
    gt_ent = torch.zeros((B, gh, gw), device=device, dtype=torch.long)
    has_ent_sup = torch.zeros((B,), device=device, dtype=torch.bool)

    if is_replay:
        # Pure-negative off-domain abstention rows: exact 0.0 mask for every domain and entity slot 0!
        has_ent_sup.fill_(True)
        union_flat = torch.zeros((B, gh * gw), device=device, dtype=torch.float32)
        return gt_masks, union_flat, gt_ent, has_ent_sup

    wu_b = batch.get("weakness_union")
    ec_b = batch.get("entity_cluster")
    sw_b = batch.get("spatial_weight")
    leaves = list(batch.get("trie_leaves") or [""] * B)
    splits = list(batch.get("split_names") or [""] * B)

    if wu_b is not None:
        wu_f = wu_b.to(device=device, dtype=torch.float32)
        if wu_f.shape[-2:] != (gh, gw):
            wu_f = F.interpolate(wu_f.unsqueeze(1), size=(gh, gw), mode="nearest").squeeze(1)
    else:
        wu_f = torch.zeros((B, gh, gw), device=device, dtype=torch.float32)

    if ec_b is not None:
        ec_l = ec_b.to(device=device, dtype=torch.long)
        if ec_l.shape[-2:] != (gh, gw):
            ec_l = F.interpolate(ec_l.unsqueeze(1).float(), size=(gh, gw), mode="nearest").squeeze(1).long()
        ec_l = ec_l.clamp(0, num_entity_slots - 1)
    else:
        ec_l = torch.zeros((B, gh, gw), device=device, dtype=torch.long)

    sw_2d = None
    if sw_b is not None:
        sw_t = sw_b.to(device=device, dtype=torch.float32)
        if sw_t.ndim == 3 and sw_t.shape[1] == gh * gw:
            sw_2d = sw_t.reshape(B, gh, gw)

    dom_set = set(domains)
    for i in range(B):
        if is_uncond_list[i]:
            has_ent_sup[i] = True
            continue
        leaf = str(leaves[i]).strip()
        sp = str(splits[i]).strip()
        m_i = (wu_f[i] > 0.5).float()
        e_i = ec_l[i]

        # Macro hand crops where GroundingDINO didn't fire still depict close-up hands: use spatial_weight or central box
        if sp in MACRO_HAND_CROP_SPLITS and float(m_i.sum().item()) < 4.0:
            if sw_2d is not None and float((sw_2d[i] > 1.05).sum().item()) >= 4.0:
                m_i = (sw_2d[i] > 1.05).float()
            else:
                m_i = torch.zeros((gh, gw), device=device, dtype=torch.float32)
                y0, y1 = max(0, gh // 8), min(gh, gh - gh // 8)
                x0, x1 = max(0, gw // 8), min(gw, gw - gw // 8)
                m_i[y0:y1, x0:x1] = 1.0

        has_multi_ent = int(e_i.max().item()) >= 2
        if has_multi_ent:
            gt_ent[i] = e_i
            has_ent_sup[i] = True
        elif int(e_i.max().item()) == 0:
            has_ent_sup[i] = True

        if "hands" in dom_set and (leaf in HANDS_LEAVES or sp in HAND_SPLITS):
            gt_masks["hands"][i] = m_i
        if "pose_limbs" in dom_set and (leaf in POSE_LEAVES or sp in POSE_SPLITS):
            gt_masks["pose_limbs"][i] = m_i
        if "multi_entity" in dom_set and (leaf in MULTI_LEAVES or has_multi_ent):
            m_me = m_i if float(m_i.sum().item()) >= 4.0 else (e_i > 0).float()
            gt_masks["multi_entity"][i] = m_me
        if "niche_contact" in dom_set and (leaf in NICHE_LEAVES):
            gt_masks["niche_contact"][i] = m_i

    union_2d = torch.zeros((B, gh, gw), device=device, dtype=torch.float32)
    for m_d in gt_masks.values():
        union_2d = torch.maximum(union_2d, m_d)
    union_flat = (union_2d > 0.5).float().reshape(B, gh * gw)
    return gt_masks, union_flat, gt_ent, has_ent_sup


def _dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    tgt = targets.float()
    # Compute per-(sample, domain) soft Dice when positive pixels exist; pure negatives rely on BCE
    inter = (probs * tgt).sum(dim=1)  # [B, K]
    denom = probs.sum(dim=1) + tgt.sum(dim=1)  # [B, K]
    has_pos = (tgt.sum(dim=1) > 0.5)
    if not bool(has_pos.any()):
        return logits.float().new_zeros(())
    dice = 1.0 - ((2.0 * inter + eps) / (denom + eps))
    return dice[has_pos].mean()


def _compute_crme_flow_and_abstain_loss(
    v_pred_tok: torch.Tensor,
    v_tgt_tok: torch.Tensor,
    v_ref_blind_tok: Optional[torch.Tensor],
    t: torch.Tensor,
    gh: int,
    gw: int,
    *,
    spatial_weight: torch.Tensor,
    union_mask: torch.Tensor,
    is_replay: bool,
    channels: int = 32,
    patch_size: int = 2,
    grad_weight: float = 0.30,
    abstain_weight: float = 0.80,
    roi_focus_boost: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ROI-focused flow velocity + `(1-t)^2` 2D spatial grad + Lever-4 outside-mask/replay abstention."""
    vp = v_pred_tok.float()
    vt = v_tgt_tok.float()
    um = union_mask.float().unsqueeze(-1)  # [B, N, 1]
    outside = 1.0 - um

    if is_replay or not bool((um > 0.5).any()):
        l_vel = vp.new_zeros(())
        l_grad = vp.new_zeros(())
        if v_ref_blind_tok is None:
            return l_vel, l_grad, vp.new_zeros(())
        # On pure-negative / off-domain rows, demand exact abstention (0.0 drift from bare frozen v2.1-r3)
        l_abs = (vp - v_ref_blind_tok.float()).pow(2).mean()
        return l_vel, l_grad, float(abstain_weight) * l_abs

    sw = spatial_weight.float()
    if sw.ndim == 2:
        sw = sw.unsqueeze(-1)
    # Focus flow velocity squarely on the active domain ROI (outside tokens governed by exact abstention!)
    roi_w = (sw * (1.0 + float(roi_focus_boost) * um)) * um
    denom_roi = roi_w.sum().clamp(min=1.0)
    l_vel = ((vp - vt).pow(2) * roi_w).sum() / (denom_roi * float(vp.shape[-1]))

    # (1 - t)^2 2D spatial gradient sharpness inside ROI using canonical _unpatchify_4d
    if float(grad_weight) > 0.0 and int(vp.shape[1]) == int(gh * gw):
        vp_4d = _unpatchify_4d(vp, gh, gw, channels=channels, patch_size=patch_size)
        vt_4d = _unpatchify_4d(vt, gh, gw, channels=channels, patch_size=patch_size)
        um_lat = (
            um.transpose(1, 2)
            .reshape(vp.shape[0], 1, gh, gw)
            .repeat_interleave(patch_size, dim=2)
            .repeat_interleave(patch_size, dim=3)
        )
        low_t_w = (1.0 - t.float().clamp(0.0, 1.0)).pow(2)[:, None, None, None]
        w_g = um_lat * low_t_w
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2)
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2)
        w_dx = w_g[:, :, :, 1:]
        w_dy = w_g[:, :, 1:, :]
        l_dx = (dx * w_dx).sum() / (w_dx.sum().clamp(min=1.0) * float(channels))
        l_dy = (dy * w_dy).sum() / (w_dy.sum().clamp(min=1.0) * float(channels))
        l_grad = 0.5 * (l_dx + l_dy)
    else:
        l_grad = vp.new_zeros(())

    # Lever-4 outside-mask abstention against bare frozen v2.1-r3
    if v_ref_blind_tok is not None and bool((outside > 0.5).any()):
        l_abs = ((vp - v_ref_blind_tok.float()).pow(2) * outside).sum() / (outside.sum().clamp(min=1.0) * float(vp.shape[-1]))
    else:
        l_abs = vp.new_zeros(())

    return l_vel, float(grad_weight) * l_grad, float(abstain_weight) * l_abs


class CRMEEmaShadow:
    """Lightweight fp32 EMA shadow strictly over `CRME-v1` parameters (`45.2M` params = ~180 MB)."""

    def __init__(self, exp: CausalRelationalMultirotaryExpansion, decay: float = 0.992) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone()
            for k, v in exp.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, exp: CausalRelationalMultirotaryExpansion) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in exp.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.detach().float(), 1.0 - d)

    @torch.no_grad()
    def copy_to(self, exp: CausalRelationalMultirotaryExpansion) -> Dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in exp.state_dict().items()}
        new_sd = dict(exp.state_dict())
        for k, sv in self.shadow.items():
            if k in new_sd:
                new_sd[k] = sv.to(device=new_sd[k].device, dtype=new_sd[k].dtype)
        exp.load_state_dict(new_sd, strict=True)
        return backup


# --------------------------------------------------------------------------- Pre-Registered Causal Falsification Suite

@torch.no_grad()
def run_causal_falsification_suite(
    dit: UnifiedFlowDiT,
    exp: CausalRelationalMultirotaryExpansion,
    *,
    trait_probes: List[Dict[str, Any]],
    neg_probes: List[Dict[str, Any]],
    device: torch.device,
    use_ac: bool,
) -> Dict[str, Any]:
    """Run ALL 6 pre-registered causal falsification & `bmo` grounding gates (`3D_OFF`, paired noise/t)."""
    dit.eval()
    exp_name = str(exp.config.name)
    domains = list(exp.config.domains)
    n_slots = int(exp.config.num_entity_slots)
    gen = torch.Generator(device=device).manual_seed(20261229)

    # 1. Pre-encode fixed (t, eps) per probe so EVERY arm sees bit-identical inputs!
    prepared_trait: List[Dict[str, Any]] = []
    for pb in trait_probes:
        x0 = pb["x0"].to(device=device, dtype=torch.float32)
        B = int(x0.shape[0])
        t = _sample_dual_regime_t(B, flow_shift=3.0, low_t_frac=0.60, low_t_max=0.60, generator=gen, device=device)
        eps = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
        xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        v_tgt = eps - x0
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
        gt_masks, union_flat, gt_ent, has_ent = build_crme_domain_targets(
            pb, domains=domains, gh=gh, gw=gw, device=device, num_entity_slots=n_slots
        )
        cond = pb["cond"].to(device=device, dtype=torch.bfloat16 if use_ac else torch.float32)
        cmask = pb["cmask"].to(device=device)
        sec_embs = pb["sec_embs"].to(device=device, dtype=cond.dtype)
        sec_roles = pb["sec_roles"].to(device=device)
        sec_facets = pb["sec_facets"].to(device=device)
        sec_provs = pb["sec_provs"].to(device=device)
        sec_valid = pb["sec_valid"].to(device=device)
        r_lvl = pb["reasoning_level"].to(device=device)
        f_only = pb["facet_only"].to(device=device)
        prepared_trait.append({
            "x_tok": x_tok,
            "v_tgt_tok": v_tgt_tok,
            "t": t,
            "gh": gh,
            "gw": gw,
            "cond": cond,
            "cmask": cmask,
            "sec_embs": sec_embs,
            "sec_roles": sec_roles,
            "sec_facets": sec_facets,
            "sec_provs": sec_provs,
            "sec_valid": sec_valid,
            "r_lvl": r_lvl,
            "f_only": f_only,
            "gt_masks": gt_masks,
            "union_flat": union_flat,
            "gt_ent": gt_ent,
            "has_ent": has_ent,
        })

    def _run_one(
        p: Dict[str, Any],
        *,
        scale: float,
        gate_mode: str = "aleph_only",
        use_scene: bool = True,
        wrong_donor_scene: bool = False,
        disable_band: Optional[str] = None,
        swap_keys: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        dit.set_causal_expansion_scale(exp_name, float(scale))
        if disable_band:
            exp.disable_band(disable_band)
        if swap_keys:
            exp.set_swap_entity_keys(True)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                sc_tok = sc_msk = sc_glb = None
                sc_scale = 0.0
                if use_scene and bool(p["sec_valid"].any()):
                    se, sr, sf, spv, sv, rl, fo = (
                        p["sec_embs"], p["sec_roles"], p["sec_facets"],
                        p["sec_provs"], p["sec_valid"], p["r_lvl"], p["f_only"],
                    )
                    if wrong_donor_scene:
                        v_idx = torch.nonzero(sv.any(dim=1), as_tuple=False).squeeze(-1)
                        if v_idx.numel() >= 2:
                            d_idx = torch.roll(v_idx, shifts=1, dims=0)
                            se, sr, sf, spv, sv, rl, fo = (
                                se.clone(), sr.clone(), sf.clone(), spv.clone(), sv.clone(), rl.clone(), fo.clone()
                            )
                            se[v_idx] = p["sec_embs"][d_idx]
                            sr[v_idx] = p["sec_roles"][d_idx]
                            sf[v_idx] = p["sec_facets"][d_idx]
                            spv[v_idx] = p["sec_provs"][d_idx]
                            sv[v_idx] = p["sec_valid"][d_idx]
                            rl[v_idx] = p["r_lvl"][d_idx]
                            fo[v_idx] = p["f_only"][d_idx]
                        elif se.shape[0] > 1:
                            se = torch.roll(se, shifts=1, dims=0)
                            sr = torch.roll(sr, shifts=1, dims=0)
                            sf = torch.roll(sf, shifts=1, dims=0)
                            spv = torch.roll(spv, shifts=1, dims=0)
                            sv = torch.roll(sv, shifts=1, dims=0)
                            rl = torch.roll(rl, shifts=1, dims=0)
                            fo = torch.roll(fo, shifts=1, dims=0)
                    sc_enc = dit.scene_encoder(se, sr, sf, spv, sv, reasoning_level=rl, facet_only_mask=fo)
                    sc_tok, sc_msk, sc_glb = sc_enc.scene_tokens, sc_enc.scene_mask, sc_enc.scene_global
                    sc_scale = 1.0
                with exp.step_context(
                    gt_domain_masks=(p["gt_masks"] if gate_mode in ("gt", "wrong_mask") else None),
                    gt_entity_cluster_map=(p["gt_ent"] if gate_mode == "gt" else None),
                    gt_mix_prob=(1.0 if gate_mode in ("gt", "wrong_mask") else 0.0),
                    gate_override_mode=gate_mode,
                ):
                    out = dit(
                        p["x_tok"], p["t"], p["gh"], p["gw"],
                        cond=p["cond"], cond_valid_mask=p["cmask"],
                        scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                        scene_scale=sc_scale,
                    )
                    v_out = out[0] if isinstance(out, tuple) else out
            return v_out.float(), exp.last_routing
        finally:
            if disable_band:
                exp.enable_band(disable_band)
            if swap_keys:
                exp.set_swap_entity_keys(False)
            dit.set_causal_expansion_scale(exp_name, 1.0)

    # Gate 1: Bit-exact scale=0.0 parity vs detached bare trunk
    max_scale0_diff = 0.0
    if prepared_trait:
        p0 = prepared_trait[0]
        v_s0, _ = _run_one(p0, scale=0.0, gate_mode="aleph_only", use_scene=True)
        # Temporarily disable expansion completely to verify exact equality
        exp.enabled = False
        v_dis, _ = _run_one(p0, scale=0.0, gate_mode="aleph_only", use_scene=True)
        exp.enabled = True
        max_scale0_diff = float((v_s0 - v_dis).abs().max().item())

    # Gate 2: Per-arm paired ROI MSE + Outside-Mask Drift + Aleph Gate IoU/F1
    arm_specs = [
        ("bare_v21_r3", dict(scale=0.0, gate_mode="aleph_only", use_scene=True)),
        ("oracle_mask_crme", dict(scale=1.0, gate_mode="gt", use_scene=True)),
        ("mask_free_aleph_crme", dict(scale=1.0, gate_mode="aleph_only", use_scene=True)),
        ("wrong_mask_crme", dict(scale=1.0, gate_mode="wrong_mask", use_scene=True)),
        ("no_address_band_crme", dict(scale=1.0, gate_mode="aleph_only", use_scene=True, disable_band="address")),
        ("no_key_band_crme", dict(scale=1.0, gate_mode="aleph_only", use_scene=True, disable_band="key")),
        ("swap_entity_keys_crme", dict(scale=1.0, gate_mode="aleph_only", use_scene=True, swap_keys=True)),
    ]
    arm_stats: Dict[str, Dict[str, List[float]]] = {
        k: {"roi_mse": [], "out_mse": [], "full_mse": [], "out_drift_vs_bare": [], "gate_mean_roi": [], "gate_mean_out": []}
        for k, _ in arm_specs
    }
    aleph_tp = aleph_fp = aleph_fn = 0.0
    ent_correct = ent_total = 0.0

    for p in prepared_trait:
        um = p["union_flat"].unsqueeze(-1)  # [B, N, 1]
        out_m = 1.0 - um
        has_roi = bool((um > 0.5).any())
        has_out = bool((out_m > 0.5).any())
        v_bare, _ = _run_one(p, **arm_specs[0][1])

        for aname, akw in arm_specs:
            if aname == "bare_v21_r3":
                v_a, rt = v_bare, None
            else:
                v_a, rt = _run_one(p, **akw)
            sq = (v_a - p["v_tgt_tok"].float()).pow(2)
            arm_stats[aname]["full_mse"].append(float(sq.mean().item()))
            if has_roi:
                roi_v = float((sq * um).sum().item() / max(1.0, float(um.sum().item()) * float(sq.shape[-1])))
                arm_stats[aname]["roi_mse"].append(roi_v)
            if has_out:
                out_v = float((sq * out_m).sum().item() / max(1.0, float(out_m.sum().item()) * float(sq.shape[-1])))
                drift_v = float(((v_a - v_bare).pow(2) * out_m).sum().item() / max(1.0, float(out_m.sum().item()) * float(sq.shape[-1])))
                arm_stats[aname]["out_mse"].append(out_v)
                arm_stats[aname]["out_drift_vs_bare"].append(drift_v)
            if rt is not None:
                wg = rt.write_gate.float()
                if has_roi:
                    arm_stats[aname]["gate_mean_roi"].append(float(wg[p["union_flat"] > 0.5].mean().item()))
                if has_out:
                    arm_stats[aname]["gate_mean_out"].append(float(wg[p["union_flat"] <= 0.5].mean().item()))
                if aname == "mask_free_aleph_crme":
                    pred_pos = (rt.aleph_weights.float().sum(dim=-1) > 0.0)
                    gt_pos = (p["union_flat"] > 0.5)
                    aleph_tp += float((pred_pos & gt_pos).sum().item())
                    aleph_fp += float((pred_pos & (~gt_pos)).sum().item())
                    aleph_fn += float(((~pred_pos) & gt_pos).sum().item())
                    if bool(p["has_ent"].any()):
                        em = p["has_ent"]
                        pe = rt.entity_logits[em].argmax(dim=-1)
                        ge = p["gt_ent"][em].reshape(pe.shape)
                        ent_correct += float((pe == ge).sum().item())
                        ent_total += float(ge.numel())

    arms_summary: Dict[str, Any] = {}
    for aname, st in arm_stats.items():
        arms_summary[aname] = {
            k: (round(float(np.mean(v)), 6) if v else None) for k, v in st.items()
        }

    # Gate 3: bmo Grounding Separation (text_only vs correct_scenedoc vs wrong_donor_scenedoc, 3D_OFF)
    # Strictly evaluate rows that actually carry a valid SceneDoc so wrong_donor always swaps valid SceneDocs!
    bmo_rows: Dict[str, List[float]] = {
        "bare_text_only": [],
        "bare_correct_scenedoc": [],
        "bare_wrong_donor_scenedoc": [],
        "crme_text_only": [],
        "crme_correct_scenedoc": [],
        "crme_wrong_donor_scenedoc": [],
    }
    for p in prepared_trait:
        v_rows = p["sec_valid"].any(dim=1)
        if int(v_rows.sum().item()) < 2:
            continue
        v_row_m = v_rows.float()[:, None, None]
        um = p["union_flat"].unsqueeze(-1) * v_row_m
        has_roi = bool((um > 0.5).any())
        for prefix, sc in (("bare", 0.0), ("crme", 1.0)):
            for tag, use_sc, wrong_sc in (
                ("text_only", False, False),
                ("correct_scenedoc", True, False),
                ("wrong_donor_scenedoc", True, True),
            ):
                v_g, _ = _run_one(p, scale=sc, gate_mode="aleph_only", use_scene=use_sc, wrong_donor_scene=wrong_sc)
                sq = (v_g - p["v_tgt_tok"].float()).pow(2)
                if has_roi:
                    val = float((sq * um).sum().item() / max(1.0, float(um.sum().item()) * float(sq.shape[-1])))
                else:
                    val = float((sq * v_row_m).sum().item() / max(1.0, float(v_row_m.sum().item()) * float(sq.shape[1] * sq.shape[2])))
                bmo_rows[f"{prefix}_{tag}"].append(val)

    bmo_summary = {k: (round(float(np.mean(v)), 6) if v else None) for k, v in bmo_rows.items()}
    if bmo_summary["bare_correct_scenedoc"] is not None and bmo_summary["bare_wrong_donor_scenedoc"] is not None:
        bmo_summary["bare_wrong_minus_correct"] = round(
            bmo_summary["bare_wrong_donor_scenedoc"] - bmo_summary["bare_correct_scenedoc"], 6
        )
    if bmo_summary["crme_correct_scenedoc"] is not None and bmo_summary["crme_wrong_donor_scenedoc"] is not None:
        bmo_summary["crme_wrong_minus_correct"] = round(
            bmo_summary["crme_wrong_donor_scenedoc"] - bmo_summary["crme_correct_scenedoc"], 6
        )
    if bmo_summary["crme_correct_scenedoc"] is not None and bmo_summary["crme_text_only"] is not None:
        bmo_summary["crme_correct_minus_text_only"] = round(
            bmo_summary["crme_correct_scenedoc"] - bmo_summary["crme_text_only"], 6
        )

    # Gate 4: Pure-negative off-domain Core v2 abstention check
    neg_gate_means, neg_max_diffs, neg_mse_deltas = [], [], []
    for npb in neg_probes:
        x0 = npb["x0"].to(device=device, dtype=torch.float32)
        B = int(x0.shape[0])
        t = _sample_dual_regime_t(B, flow_shift=3.0, low_t_frac=0.50, low_t_max=0.60, generator=gen, device=device)
        eps = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
        xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        v_tgt = eps - x0
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
        cond = npb["cond"].to(device=device, dtype=torch.bfloat16 if use_ac else torch.float32)
        cmask = npb["cmask"].to(device=device)
        p_neg = {
            "x_tok": x_tok, "v_tgt_tok": v_tgt_tok, "t": t, "gh": gh, "gw": gw,
            "cond": cond, "cmask": cmask,
            "sec_embs": npb["sec_embs"].to(device=device, dtype=cond.dtype),
            "sec_roles": npb["sec_roles"].to(device=device),
            "sec_facets": npb["sec_facets"].to(device=device),
            "sec_provs": npb["sec_provs"].to(device=device),
            "sec_valid": npb["sec_valid"].to(device=device),
            "r_lvl": npb["reasoning_level"].to(device=device),
            "f_only": npb["facet_only"].to(device=device),
            "gt_masks": None, "gt_ent": None,
        }
        v_b, _ = _run_one(p_neg, scale=0.0, gate_mode="aleph_only", use_scene=True)
        v_c, rt_c = _run_one(p_neg, scale=1.0, gate_mode="aleph_only", use_scene=True)
        neg_max_diffs.append(float((v_c - v_b).abs().max().item()))
        mse_b = float((v_b - v_tgt_tok.float()).pow(2).mean().item())
        mse_c = float((v_c - v_tgt_tok.float()).pow(2).mean().item())
        neg_mse_deltas.append(mse_c - mse_b)
        if rt_c is not None:
            neg_gate_means.append(float(rt_c.write_gate.float().mean().item()))

    prec = aleph_tp / max(1.0, aleph_tp + aleph_fp)
    rec = aleph_tp / max(1.0, aleph_tp + aleph_fn)
    f1 = (2.0 * prec * rec) / max(1e-8, prec + rec)
    iou = aleph_tp / max(1.0, aleph_tp + aleph_fp + aleph_fn)

    # Pre-registered gate verdict checks
    r_bare = arms_summary["bare_v21_r3"]["roi_mse"]
    r_aleph = arms_summary["mask_free_aleph_crme"]["roi_mse"]
    r_oracle = arms_summary["oracle_mask_crme"]["roi_mse"]
    r_wrong = arms_summary["wrong_mask_crme"]["roi_mse"]
    verdicts = {
        "gate1_scale0_bit_exact": bool(max_scale0_diff == 0.0),
        "gate2_oracle_beats_bare_roi": bool(r_oracle is not None and r_bare is not None and r_oracle < r_bare),
        "gate3_aleph_beats_bare_roi": bool(r_aleph is not None and r_bare is not None and r_aleph < r_bare),
        "gate4_wrong_mask_worse_than_oracle": bool(r_wrong is not None and r_oracle is not None and r_wrong > r_oracle),
        "gate5_neg_off_domain_no_regression": bool((not neg_mse_deltas) or float(np.mean(neg_mse_deltas)) <= 1e-4),
        "gate6_bmo_wrong_worse_than_correct": bool(
            bmo_summary.get("crme_wrong_minus_correct") is not None
            and float(bmo_summary["crme_wrong_minus_correct"]) > 0.0
        ),
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "domains": domains,
        "n_trait_probe_batches": len(prepared_trait),
        "n_neg_probe_batches": len(neg_probes),
        "scale0_max_abs_diff": max_scale0_diff,
        "arms": arms_summary,
        "bmo_scenedoc_grounding": bmo_summary,
        "aleph_gate_metrics": {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
            "entity_acc": round(ent_correct / max(1.0, ent_total), 4) if ent_total > 0 else None,
        },
        "off_domain_neg_abstention": {
            "mean_write_gate": round(float(np.mean(neg_gate_means)), 6) if neg_gate_means else None,
            "mean_max_abs_diff_vs_bare": round(float(np.mean(neg_max_diffs)), 6) if neg_max_diffs else None,
            "mean_mse_delta_vs_bare": round(float(np.mean(neg_mse_deltas)), 6) if neg_mse_deltas else None,
        },
        "verdicts": verdicts,
    }


# --------------------------------------------------------------------------- Synthetic CPU Smoke Mode

def _run_synthetic_cpu_smoke(args: argparse.Namespace) -> int:
    """Zero-cost local CPU smoke test verifying trainer loop, EMA, save/load, and all 6 causal gates."""
    print("[CRME SMOKE] Running synthetic CPU end-to-end trainer + causal falsification smoke test...", flush=True)
    torch.manual_seed(123)
    device = torch.device("cpu")
    cfg_dit = UnifiedFlowDiTConfig(
        patch_dim=16, hidden_dim=128, cond_dim=64, num_layers=6, num_heads=4,
        find_layers=(1, 3, 5), phase_pairs=8, fast_sdpa=False,
    )
    dit = UnifiedFlowDiT(cfg_dit)
    with torch.no_grad():
        nn.init.normal_(dit.patch_out.weight, std=0.1)
    dit.attach_scene_encoder(layer_indices=(0, 2, 4))
    dit.scene_encoder.enable_reasoning_strength()
    for p in dit.parameters():
        p.requires_grad_(False)

    domains = ("hands",) if args.wave == "hands" else ("hands", "pose_limbs", "multi_entity", "niche_contact")
    crme_cfg = CausalRelationalExpansionConfig(
        name="crme_smoke",
        domains=domains,
        layer_indices=(2, 3, 4, 5),
        layer_modes=("spectral_chordal", "polar_chordal", "spectral_chordal", "polar_chordal"),
        gate_layer_idx=1,
        dim=128, attn_dim=64, num_heads=2, cond_dim=64, scene_dim=128, time_dim=128,
        ffn_mult=2.0, gate_hidden_dim=32, svd_rank=16, polar_block_size=16,
        num_entity_slots=4, use_triton=False, fast_sdpa=False,
    )
    exp = dit.attach_causal_relational_expansion(crme_cfg, scale=1.0)
    opt, manifest = build_crme_normuon_optimizer(
        exp, lr_muon=8e-4, lr_adam=3e-4, samuon=True, samuon_warmup_steps=0
    )
    ema = CRMEEmaShadow(exp, decay=0.95)
    proc_loss_fn = Oracle3DRelationalProcrustesLoss(dim=128, block_dim=16, max_roi_tokens=32)

    def _synth_batch(is_replay: bool) -> Dict[str, Any]:
        B, gh, gw = 2, 4, 4
        wu = torch.zeros(B, gh, gw, dtype=torch.bool)
        ec = torch.zeros(B, gh, gw, dtype=torch.long)
        if not is_replay:
            wu[:, :, :] = True
            ec[:, :, :2] = 1
            ec[:, :, 2:] = 2
        return {
            "x0": torch.randn(B, 4, 8, 8),
            "spatial_weight": torch.ones(B, gh * gw, 1),
            "weakness_union": wu,
            "entity_cluster": ec,
            "trie_leaves": ["precision_grip", "open_palm"] if not is_replay else ["", ""],
            "split_names": ["v21_real_hand_crops_from_vol_cc0"] * B if not is_replay else ["core"] * B,
            "is_uncond": torch.zeros(B, dtype=torch.bool),
            "is_replay": is_replay,
            "cond": torch.randn(B, 5, 64),
            "cmask": torch.ones(B, 5, dtype=torch.bool),
            "sec_embs": torch.randn(B, 4, 64),
            "sec_roles": torch.zeros(B, 4, dtype=torch.long),
            "sec_facets": torch.zeros(B, 4, dtype=torch.long),
            "sec_provs": torch.zeros(B, 4, dtype=torch.long),
            "sec_valid": torch.ones(B, 4, dtype=torch.bool),
            "reasoning_level": torch.full((B,), 2, dtype=torch.long),
            "facet_only": torch.zeros(B, dtype=torch.bool),
        }

    dit.train()
    g_t = torch.Generator(device=device).manual_seed(77)
    for st in range(3):
        opt.zero_grad(set_to_none=True)
        b = _synth_batch(is_replay=(st == 2))
        x0 = b["x0"]
        t = _sample_dual_regime_t(2, generator=g_t, device=device)
        eps = torch.randn(x0.shape, generator=g_t)
        xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        v_tgt = eps - x0
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
        gt_masks, union_flat, gt_ent, has_ent = build_crme_domain_targets(
            b, domains=domains, gh=gh, gw=gw, device=device, num_entity_slots=4
        )
        gt_mix_p = 1.0 if st == 0 else 0.0
        with torch.no_grad():
            dit.set_causal_expansion_scale("crme_smoke", 0.0)
            sc_enc = dit.scene_encoder(b["sec_embs"], b["sec_roles"], b["sec_facets"], b["sec_provs"], b["sec_valid"], reasoning_level=b["reasoning_level"], facet_only_mask=b["facet_only"])
            v_ref: Optional[torch.Tensor] = None
            if gt_mix_p < 1.0:
                v_ref = dit(
                    x_tok, t, gh, gw,
                    cond=b["cond"], cond_valid_mask=b["cmask"],
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=1.0,
                )[0].detach()
            dit._capture_post_blocks_h = True
            _ = dit(
                x_tok, t, gh, gw,
                cond=b["cond"], cond_valid_mask=b["cmask"],
                scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                scene_global=sc_enc.scene_global, scene_scale=1.0,
                imprint3d_undertone=None,
                imprint3d_looseness=torch.zeros((2,), device=device),
                imprint3d_active_mask=torch.zeros((2,), device=device),
                imprint3d_token_cluster_map=None,
                scene_blob_coop_scale=1.0,
            )[0]
            h_ora = (dit._last_post_blocks_h.detach() + 0.1 * torch.randn_like(dit._last_post_blocks_h))
            dit._capture_post_blocks_h = False
            dit.set_causal_expansion_scale("crme_smoke", 1.0)

        with exp.step_context(gt_domain_masks=gt_masks, gt_entity_cluster_map=gt_ent, gt_mix_prob=gt_mix_p, capture_h_final=True):
            v_pred = dit(x_tok, t, gh, gw, cond=b["cond"], cond_valid_mask=b["cmask"], scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global, scene_scale=1.0)[0]
        rt = exp.last_routing
        h_fin = exp.last_h_final
        l_vel, l_grad, l_abs = _compute_crme_flow_and_abstain_loss(
            v_pred, v_tgt_tok, v_ref, t, gh, gw,
            spatial_weight=b["spatial_weight"], union_mask=union_flat,
            is_replay=b["is_replay"], channels=4, patch_size=2,
        )
        gt_dom_stack = torch.stack([gt_masks[d].reshape(2, gh * gw) for d in domains], dim=-1)
        l_gate = 0.25 * (
            F.binary_cross_entropy_with_logits(rt.domain_logits.float(), gt_dom_stack, pos_weight=torch.tensor(1.25))
            + _dice_loss_with_logits(rt.domain_logits, gt_dom_stack)
        )
        l_proc = 0.10 * float(dit.config.hidden_dim) * proc_loss_fn(h_fin, h_ora, union_flat) if h_fin is not None else v_pred.new_zeros(())
        if st == 0:
            assert float(l_proc.item()) > 1e-4, f"dim-scaled Procrustes loss unexpectedly tiny: {float(l_proc.item())}"
        # Exercise detached wrong-donor counterfactual SceneDoc margin loss on non-replay steps
        l_cf_sc = v_pred.float().new_zeros(())
        if not b["is_replay"]:
            with torch.no_grad():
                sc_tok_w = torch.roll(sc_enc.scene_tokens, shifts=1, dims=0)
                sc_msk_w = torch.roll(sc_enc.scene_mask, shifts=1, dims=0)
                sc_glb_w = torch.roll(sc_enc.scene_global, shifts=1, dims=0)
                with exp.step_context(
                    gt_domain_masks=(gt_masks if gt_mix_p >= 1.0 else None),
                    gt_entity_cluster_map=(gt_ent if gt_mix_p >= 1.0 else None),
                    gt_mix_prob=(1.0 if gt_mix_p >= 1.0 else 0.0),
                    gate_override_mode=("gt" if gt_mix_p >= 1.0 else "aleph_only"),
                ):
                    v_wrong = dit(x_tok, t, gh, gw, cond=b["cond"], cond_valid_mask=b["cmask"], scene_cond=sc_tok_w, scene_valid_mask=sc_msk_w, scene_global=sc_glb_w, scene_scale=1.0)[0]
            um_sc = union_flat.unsqueeze(-1)
            denom_sc = um_sc.sum().clamp(min=1.0) * float(v_pred.shape[-1])
            mse_t = ((v_pred.float() - v_tgt_tok.float()).pow(2) * um_sc).sum() / denom_sc
            mse_w = ((v_wrong.float() - v_tgt_tok.float()).pow(2) * um_sc).sum() / denom_sc
            l_cf_sc = 0.50 * F.relu(mse_t - mse_w.detach() + 0.003)

        loss = l_vel + l_grad + l_abs + l_gate + l_proc + l_cf_sc
        loss.backward()
        opt.step()
        ema.update(exp)
        print(
            f"  [SMOKE step={st}] loss={float(loss.item()):.4f} vel={float(l_vel.item()):.4f} "
            f"abs={float(l_abs.item()):.4f} gate={float(l_gate.item()):.4f} "
            f"proc={float(l_proc.item()):.4f} cf_sc={float(l_cf_sc.item()):.4f}",
            flush=True,
        )

    # Save + reload roundtrip + causal falsification suite
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ema.copy_to(exp)
    bundle_p = save_causal_expansion_bundle(dit, "crme_smoke", out_dir / "smoke_crme.safetensors", parent_ckpt_sha256="smoke_sha")
    dit.detach_causal_relational_expansion("crme_smoke")
    exp2 = load_causal_expansion_bundle(dit, bundle_p, expected_parent_sha256="smoke_sha")
    rep = run_causal_falsification_suite(
        dit, exp2,
        trait_probes=[_synth_batch(False), _synth_batch(False)],
        neg_probes=[_synth_batch(True)],
        device=device, use_ac=False,
    )
    assert rep["verdicts"]["gate1_scale0_bit_exact"], f"scale0 parity failed: {rep}"
    print(f"[CRME SMOKE PASS] bundle={bundle_p.stat().st_size/1e6:.2f}MB | verdicts={rep['verdicts']} | muon={len(manifest['muon_2d'])} adam={len(manifest['adam_readout_gate'])}", flush=True)
    return 0


# --------------------------------------------------------------------------- Main Production Trainer

def main(args: argparse.Namespace) -> int:
    if bool(args.smoke_synthetic):
        return _run_synthetic_cpu_smoke(args)

    import train_chicken_run_apache_ddp as td
    import train_chicken_run_v2_ddp as v2t
    from lucia_flow_exp.chicken_run.core_v2_store import CORE_V2_PRODUCTION_MIX, CoreV2WindowedStore
    from lucia_flow_exp.chicken_run.v21_trait_store import V21TraitWindowedStore

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_ac = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(args.resume_ckpt)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Parent checkpoint not found: {ckpt_p}")
    parent_sha = _sha256_file(ckpt_p)
    if str(args.expected_resume_sha256 or "").strip():
        exp_sha = str(args.expected_resume_sha256).strip()
        if parent_sha != exp_sha:
            raise ValueError(f"Parent SHA-256 mismatch! got={parent_sha} expected={exp_sha}")
    print(f"[CRME-v1] Verified bare frozen parent {ckpt_p.name} (sha256={parent_sha[:16]}...)", flush=True)

    # 1. Build bare UnifiedFlowDiT-706M and FREEZE 100% of trunk weights
    dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
    dit.scene_encoder.enable_reasoning_strength()
    dit.scene_encoder.to(device)
    td.load_resume_weights(dit, str(ckpt_p), hf_token=os.environ.get("HF_TOKEN") or None)
    for p in dit.parameters():
        p.requires_grad_(False)
    trunk_fp = compute_crme_trunk_fingerprint(dit)

    # 2. Configure & attach compact zero-born CRME-v1 (< 100 MB standalone!)
    domains = ("hands",) if args.wave == "hands" else ("hands", "pose_limbs", "multi_entity", "niche_contact")
    exp_name = str(args.expansion_name or f"crme_v1_{args.wave}")
    crme_cfg = CausalRelationalExpansionConfig(
        name=exp_name,
        domains=domains,
        layer_indices=(12, 14, 16, 18, 20, 23),
        layer_modes=("spectral_chordal", "polar_chordal", "spectral_chordal", "polar_chordal", "spectral_chordal", "polar_chordal"),
        gate_layer_idx=11,
        dim=int(dit.config.hidden_dim),
        attn_dim=int(args.attn_dim),
        num_heads=int(args.num_heads),
        cond_dim=int(dit.config.cond_dim),
        scene_dim=int(dit.config.hidden_dim),
        time_dim=int(dit.config.hidden_dim),
        ffn_mult=float(args.ffn_mult),
        gate_hidden_dim=int(args.gate_hidden_dim),
        svd_rank=int(args.svd_rank),
        polar_block_size=int(args.polar_block_size),
        noise_xfade=float(args.noise_xfade),
        num_entity_slots=int(args.num_entity_slots),
        use_triton=(device.type == "cuda"),
        fast_sdpa=True,
        enforce_polar_last=True,
    )
    exp = dit.attach_causal_relational_expansion(crme_cfg, scale=1.0)
    # Keep trainable CRME parameters in fp32 master weights (autocast handles bf16 compute cleanly!)
    exp.float()
    for p in exp.parameters():
        p.requires_grad_(True)
    n_crme_params = sum(p.numel() for p in exp.parameters())
    n_trainable = sum(p.numel() for p in dit.parameters() if p.requires_grad)
    assert n_trainable == n_crme_params, f"Trunk leak! trainable={n_trainable} != crme={n_crme_params}"
    print(
        f"[CRME-v1] Attached {exp_name} (wave={args.wave}, domains={domains}) | "
        f"trainable={n_crme_params/1e6:.2f}M (~{n_crme_params*2/1e6:.1f} MB bf16) | trunk_fp={trunk_fp[:16]}...",
        flush=True,
    )

    # 3. Optimizer (`NorMuonNS8` + norm-matched `Triton-SAMuon-16`) + fp32 EMA + Procrustes loss
    opt, opt_manifest = build_crme_normuon_optimizer(
        exp,
        lr_muon=float(args.lr_muon),
        lr_adam=float(args.lr_adam),
        muon_weight_decay=float(args.weight_decay),
        normuon_beta2=0.95,
        ns_steps=8,
        compute_dtype="fp16",
        samuon=True,
        samuon_rank=16,
        samuon_gamma=0.35,
        samuon_warmup_steps=int(args.samuon_warmup_steps),
        samuon_preserve_norm=True,
    )
    base_lrs = [float(g["lr"]) for g in opt.param_groups]
    ema = CRMEEmaShadow(exp, decay=float(args.ema_decay))
    proc_loss_fn = Oracle3DRelationalProcrustesLoss(
        dim=int(dit.config.hidden_dim),
        block_dim=32,
        max_roi_tokens=256,
    ).to(device)

    # 4. Data Stores (respecting quarantine_rows.json + leaf/split weights + 20% Core v2 pure-negatives)
    split_mults = v2t.parse_split_weight_mults(args.split_weight_mults)
    replay_split_mults = v2t.parse_split_weight_mults(args.replay_split_weight_mults)
    leaf_mults: Dict[str, float] = {}
    if args.leaf_weight_json and Path(args.leaf_weight_json).is_file():
        raw_lm = json.loads(Path(args.leaf_weight_json).read_text(encoding="utf-8"))
        for k, v in raw_lm.items():
            fv = float(v)
            if args.wave == "hands":
                # Keep hands leaves strong while preserving non-hand rows at 0.35x as in-domain negatives!
                leaf_mults[str(k)] = fv * (1.25 if k in HANDS_LEAVES else 0.35)
            else:
                leaf_mults[str(k)] = fv

    trait_store = V21TraitWindowedStore(
        Path(args.trait_cache_dir),
        uncond_pt=Path(args.uncond_pt),
        rank=0,
        world_size=1,
        seed=int(args.seed),
        window_shards=int(args.trait_window_shards),
        rotate_count=int(args.trait_rotate_count),
        active_3d_prob=0.0,  # Student runs 100% blind (Oracle 3D uses u_gt explicitly!)
        async_rotate=False,  # sync-rotate for deterministic disk & RAM hygiene
        split_weight_mults=split_mults,
        leaf_weight_mults=leaf_mults,
        bg_teacher_weight=0.10,
        roi_power=1.0,
    )
    replay_store = CoreV2WindowedStore(
        Path(args.replay_cache_dir),
        stage="1024",
        rank=0,
        world_size=1,
        seed=int(args.seed) + 777,
        window_shards=int(args.replay_window_shards),
        rotate_count=int(args.replay_rotate_count),
        modality_mix=CORE_V2_PRODUCTION_MIX,
        active_3d_prob=0.0,
        async_rotate=False,
        split_weight_mults=replay_split_mults or None,
    )

    # Sample deterministic held-out probe batches BEFORE training (using dedicated seed)
    rng_probe = random.Random(int(args.seed) + 99991)
    probe_trait_batches: List[Dict[str, Any]] = []
    for i_p in range(int(args.n_causal_probes)):
        bn_p = rng_probe.choices(trait_store.bucket_names, weights=trait_store.bucket_probs, k=1)[0]
        probe_trait_batches.append(trait_store.sample_microbatch_cpu(bn_p, int(args.probe_batch_size), rng_probe, pin_memory=False))
    probe_neg_batches: List[Dict[str, Any]] = []
    for i_n in range(int(args.n_neg_probes)):
        bn_n = rng_probe.choices(replay_store.bucket_names, weights=replay_store.bucket_probs, k=1)[0]
        pb_n = replay_store.sample_microbatch_cpu(bn_n, int(args.probe_batch_size), rng_probe, pin_memory=False)
        pb_n["is_replay"] = True
        probe_neg_batches.append(pb_n)
    print(f"[CRME-v1] Captured {len(probe_trait_batches)} trait probes + {len(probe_neg_batches)} pure-negative probes for pre-registered causal falsification.", flush=True)

    # 5. Training Loop (Half-Trunk Free Autograd!)
    steps = int(args.steps)
    micro_batch = int(args.micro_batch)
    grad_accum = int(args.grad_accum)
    replay_frac = float(args.replay_frac)
    rotate_every = int(args.rotate_every)
    half_rot = max(1, rotate_every // 2) if rotate_every > 0 else 0

    dit.train()
    if int(args.grad_ckpt_every) > 0:
        dit.set_gradient_checkpointing(True, every=int(args.grad_ckpt_every))
    else:
        dit.set_gradient_checkpointing(False)

    rng_tr = random.Random(int(args.seed) + 17)
    g_t = torch.Generator(device=device).manual_seed(int(args.seed) + 31337)
    pos_w = torch.tensor(float(args.gate_pos_weight), device=device, dtype=torch.float32)
    cond_dt_global = torch.bfloat16 if use_ac else torch.float32
    uncond_emb_dev = trait_store.uncond_emb.to(device=device, dtype=cond_dt_global)
    uncond_mask_dev = trait_store.uncond_mask.to(device=device, dtype=torch.bool)

    hist = collections.defaultdict(list)
    non_finite_skips = 0
    t0 = time.monotonic()

    print(
        f"\n=== CRME-v1 TRAINING ({args.run_tag} | wave={args.wave} | domains={domains}) ===\n"
        f"  steps={steps} | B_micro={micro_batch} x GA={grad_accum} -> B_eff={micro_batch*grad_accum} ({steps*micro_batch*grad_accum:,} views)\n"
        f"  lr_muon={args.lr_muon:.1e} lr_adam={args.lr_adam:.1e} wd={args.weight_decay} | muon_groups={len(opt_manifest['muon_2d'])} adam_groups={len(opt_manifest['adam_readout_gate'])}\n"
        f"  loss_w: grad={args.grad_weight} abstain={args.abstain_weight} proc={args.procrustes_weight}(x{dit.config.hidden_dim}) "
        f"3d_vel={args.vel3d_weight} gate={args.gate_weight}(pw={args.gate_pos_weight}) ent={args.entity_weight} "
        f"sc_only={args.scene_only_prob} cf_sc={args.cf_scene_weight}(m={args.cf_scene_margin},p={args.cf_scene_prob})\n"
        f"  curriculum: GT 1.0 (0..40%, skip Pass-1 ref) -> 0.5 (40..70%) -> 0.0 mask-free Aleph (70..100%) | replay_frac={replay_frac:.2f}",
        flush=True,
    )

    try:
        for step in range(steps):
            if rotate_every > 0 and step > 0:
                if (step % rotate_every) == 0:
                    trait_store.rotate_sync()
                if ((step + half_rot) % rotate_every) == 0:
                    replay_store.rotate_sync()

            lr_mult = _cosine_lr_scale(step, steps, warmup_steps=int(args.warmup_steps), min_ratio=float(args.min_lr_ratio))
            for g_opt, b_lr in zip(opt.param_groups, base_lrs):
                g_opt["lr"] = b_lr * lr_mult
            gt_mix_p = _mask_curriculum_gt_prob(step, steps)

            opt.zero_grad(set_to_none=True)
            step_logs: Dict[str, float] = collections.defaultdict(float)
            step_ok = True

            for ga in range(grad_accum):
                is_rep = rng_tr.random() < replay_frac
                if is_rep:
                    bkt = rng_tr.choices(replay_store.bucket_names, weights=replay_store.bucket_probs, k=1)[0]
                    raw_b = replay_store.sample_microbatch_cpu(bkt, micro_batch, rng_tr, pin_memory=False)
                    raw_b["is_replay"] = True
                else:
                    bkt = rng_tr.choices(trait_store.bucket_names, weights=trait_store.bucket_probs, k=1)[0]
                    raw_b = trait_store.sample_microbatch_cpu(bkt, micro_batch, rng_tr, pin_memory=False)

                x0 = raw_b["x0"].to(device=device, dtype=torch.float32)
                B = int(x0.shape[0])
                t = _sample_dual_regime_t(
                    B,
                    flow_shift=float(args.flow_shift),
                    low_t_frac=float(args.low_t_frac),
                    low_t_max=float(args.low_t_max),
                    generator=g_t,
                    device=device,
                )
                eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
                xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
                v_tgt = eps - x0
                x_tok, gh, gw = _patchify_4d(xt, 2)
                v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

                cond_dt = cond_dt_global
                cond = raw_b["cond"].to(device=device, dtype=cond_dt)
                cmask = raw_b["cmask"].to(device=device)
                sec_embs = raw_b["sec_embs"].to(device=device, dtype=cond_dt)
                sec_roles = raw_b["sec_roles"].to(device=device)
                sec_facets = raw_b["sec_facets"].to(device=device)
                sec_provs = raw_b["sec_provs"].to(device=device)
                sec_valid = raw_b["sec_valid"].to(device=device)
                r_lvl = raw_b["reasoning_level"].to(device=device)
                f_only = raw_b["facet_only"].to(device=device)

                sw = (
                    raw_b["spatial_weight"].to(device=device, dtype=torch.float32)
                    if "spatial_weight" in raw_b
                    else torch.ones((B, gh * gw, 1), device=device, dtype=torch.float32)
                )
                gt_masks, union_flat, gt_ent, has_ent = build_crme_domain_targets(
                    raw_b, domains=domains, gh=gh, gw=gw, device=device, num_entity_slots=crme_cfg.num_entity_slots
                )
                has_roi = bool((union_flat > 0.5).any())
                roi_tok_count = int((union_flat > 0.5).sum().item())

                # SceneDoc-Reliance Text Dropout (`scene_only_prob`): zero-overhead direct signal for `scene_k/v_proj`!
                if (not is_rep) and has_roi and float(args.scene_only_prob) > 0.0 and bool(sec_valid.any()):
                    is_unc_b = raw_b.get("is_uncond")
                    has_sc_row = sec_valid.any(dim=1)
                    pad_l = int(cond.shape[1])
                    l_u = min(pad_l, int(uncond_emb_dev.shape[1]))
                    for i_r in range(B):
                        if bool(has_sc_row[i_r]) and (is_unc_b is None or not bool(is_unc_b[i_r])):
                            if rng_tr.random() < float(args.scene_only_prob):
                                cond[i_r].zero_()
                                cmask[i_r].zero_()
                                cond[i_r, :l_u] = uncond_emb_dev[0, :l_u]
                                cmask[i_r, :l_u] = uncond_mask_dev[0, :l_u]

                # Frozen SceneDoc encode + Optional Bare Frozen v2.1-r3 reference + Oracle-3D Teacher (ALL no_grad!)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                    sc_tok = sc_msk = sc_glb = None
                    sc_scale = 0.0
                    if bool(sec_valid.any()):
                        sc_enc = dit.scene_encoder(
                            sec_embs, sec_roles, sec_facets, sec_provs, sec_valid,
                            reasoning_level=r_lvl, facet_only_mask=f_only,
                        )
                        sc_tok, sc_msk, sc_glb = sc_enc.scene_tokens, sc_enc.scene_mask, sc_enc.scene_global
                        sc_scale = 1.0

                    dit.set_causal_expansion_scale(exp_name, 0.0)
                    # During Phase 1 (gt_mix == 1.0), outside-mask & pure-negative write_gate is bit-exact 0.0 -> skip Pass-1 ref!
                    v_ref_blind: Optional[torch.Tensor] = None
                    if gt_mix_p < 1.0:
                        v_ref_blind = dit(
                            x_tok, t, gh, gw,
                            cond=cond, cond_valid_mask=cmask,
                            scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                            scene_scale=sc_scale,
                        )[0].detach()

                    # Oracle-3D teacher pass ONLY when valid 3D spine + active ROI exist!
                    v_oracle_3d: Optional[torch.Tensor] = None
                    h_oracle_L23: Optional[torch.Tensor] = None
                    valid_3d = raw_b.get("valid_3d_spine")
                    do_oracle = (
                        (not is_rep)
                        and has_roi
                        and roi_tok_count >= 32
                        and valid_3d is not None
                        and bool(valid_3d.any())
                        and (float(args.procrustes_weight) > 0.0 or float(args.vel3d_weight) > 0.0)
                    )
                    if do_oracle:
                        u_gt = raw_b["u_gt"].to(device=device, dtype=torch.float32)
                        cm_in = raw_b["cm_in"].to(device=device, dtype=torch.long)
                        v3d_f = valid_3d.to(device=device, dtype=torch.float32)
                        dit._capture_post_blocks_h = True
                        try:
                            v_oracle_3d = dit(
                                x_tok, t, gh, gw,
                                cond=cond, cond_valid_mask=cmask,
                                scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                                scene_scale=sc_scale,
                                imprint3d_undertone=u_gt,
                                imprint3d_looseness=torch.zeros((B,), device=device, dtype=torch.float32),
                                imprint3d_active_mask=v3d_f,
                                imprint3d_token_cluster_map=cm_in,
                                scene_blob_coop_scale=1.0,
                            )[0].detach()
                            h_oracle_L23 = dit._last_post_blocks_h.detach() if dit._last_post_blocks_h is not None else None
                        finally:
                            dit._capture_post_blocks_h = False
                            dit._last_post_blocks_h = None

                    dit.set_causal_expansion_scale(exp_name, 1.0)

                # Student Blind (3D_OFF) CRME-v1 Forward (half-trunk free autograd from L11 gate_head + L12..L23!)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                    with exp.step_context(
                        gt_domain_masks=gt_masks,
                        gt_entity_cluster_map=gt_ent,
                        gt_mix_prob=gt_mix_p,
                        gate_override_mode="auto",
                        capture_h_final=(h_oracle_L23 is not None),
                    ):
                        v_pred = dit(
                            x_tok, t, gh, gw,
                            cond=cond, cond_valid_mask=cmask,
                            scene_cond=sc_tok, scene_valid_mask=sc_msk, scene_global=sc_glb,
                            scene_scale=sc_scale,
                        )[0]

                rt = exp.last_routing
                h_final_st = exp.last_h_final
                assert rt is not None

                l_vel, l_grad, l_abs = _compute_crme_flow_and_abstain_loss(
                    v_pred, v_tgt_tok, v_ref_blind, t, gh, gw,
                    spatial_weight=sw, union_mask=union_flat, is_replay=is_rep,
                    channels=32, patch_size=2,
                    grad_weight=float(args.grad_weight),
                    abstain_weight=float(args.abstain_weight),
                    roi_focus_boost=float(args.roi_focus_boost),
                )

                # Aleph Gate Supervision: BCE + Soft Dice aligned to Aleph threshold `tau`, PLUS direct `aleph_weights` calibration!
                gt_dom_stack = torch.stack([gt_masks[d].reshape(B, gh * gw) for d in domains], dim=-1)
                tau_det = exp.gate_head.tau.detach().float().clamp(min=0.05).view(1, 1, -1)
                centered_logits = rt.domain_logits.float() - tau_det
                l_bce = F.binary_cross_entropy_with_logits(centered_logits, gt_dom_stack, pos_weight=pos_w)
                l_dice = _dice_loss_with_logits(centered_logits, gt_dom_stack)
                l_aleph_cal = (rt.aleph_weights.float() - gt_dom_stack).pow(2).mean()
                l_gate = float(args.gate_weight) * (l_bce + l_dice + 0.5 * l_aleph_cal)

                # Entity Slot Supervision (for FHRR key binding)
                if float(args.entity_weight) > 0.0 and bool(has_ent.any()):
                    em = has_ent
                    l_ent = float(args.entity_weight) * F.cross_entropy(
                        rt.entity_logits[em].float().reshape(-1, crme_cfg.num_entity_slots),
                        gt_ent[em].reshape(-1),
                    )
                else:
                    l_ent = v_pred.float().new_zeros(())

                # Oracle-3D-to-Blind Relational Procrustes (dim-scaled unit-sphere squared chord distance in [0, 2]!)
                if h_oracle_L23 is not None and h_final_st is not None and float(args.procrustes_weight) > 0.0:
                    v3d_m = union_flat * raw_b["valid_3d_spine"].to(device=device, dtype=torch.float32)[:, None]
                    l_proc = float(args.procrustes_weight) * float(dit.config.hidden_dim) * proc_loss_fn(h_final_st, h_oracle_L23, v3d_m)
                else:
                    l_proc = v_pred.float().new_zeros(())

                if v_oracle_3d is not None and float(args.vel3d_weight) > 0.0:
                    v3d_m = (union_flat * raw_b["valid_3d_spine"].to(device=device, dtype=torch.float32)[:, None]).unsqueeze(-1)
                    if bool((v3d_m > 0.5).any()):
                        l_3dv = float(args.vel3d_weight) * (
                            ((v_pred.float() - v_oracle_3d.float()).pow(2) * v3d_m).sum()
                            / (v3d_m.sum().clamp(min=1.0) * float(v_pred.shape[-1]))
                        )
                    else:
                        l_3dv = v_pred.float().new_zeros(())
                else:
                    l_3dv = v_pred.float().new_zeros(())

                # Detached Wrong-Donor Counterfactual SceneDoc Margin (pushes true SceneDoc strictly below wrong donor!)
                l_cf_sc = v_pred.float().new_zeros(())
                if (
                    (not is_rep)
                    and has_roi
                    and sc_tok is not None
                    and float(args.cf_scene_weight) > 0.0
                    and (gt_mix_p >= 1.0 or gt_mix_p <= 0.0)
                    and rng_tr.random() < float(args.cf_scene_prob)
                ):
                    v_sc_idx = torch.nonzero(sec_valid.any(dim=1), as_tuple=False).squeeze(-1)
                    if v_sc_idx.numel() >= 2:
                        um_sc = union_flat.unsqueeze(-1) * sec_valid.any(dim=1).float()[:, None, None]
                        if bool((um_sc > 0.5).any()):
                            d_sc_idx = torch.roll(v_sc_idx, shifts=1, dims=0)
                            sc_tok_w = sc_tok.clone()
                            sc_msk_w = sc_msk.clone()
                            sc_glb_w = sc_glb.clone()
                            sc_tok_w[v_sc_idx] = sc_tok[d_sc_idx]
                            sc_msk_w[v_sc_idx] = sc_msk[d_sc_idx]
                            sc_glb_w[v_sc_idx] = sc_glb[d_sc_idx]
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                                with exp.step_context(
                                    gt_domain_masks=(gt_masks if gt_mix_p >= 1.0 else None),
                                    gt_entity_cluster_map=(gt_ent if gt_mix_p >= 1.0 else None),
                                    gt_mix_prob=(1.0 if gt_mix_p >= 1.0 else 0.0),
                                    gate_override_mode=("gt" if gt_mix_p >= 1.0 else "aleph_only"),
                                ):
                                    v_pred_wrong = dit(
                                        x_tok, t, gh, gw,
                                        cond=cond, cond_valid_mask=cmask,
                                        scene_cond=sc_tok_w, scene_valid_mask=sc_msk_w, scene_global=sc_glb_w,
                                        scene_scale=sc_scale,
                                    )[0].detach()
                            denom_sc = um_sc.sum().clamp(min=1.0) * float(v_pred.shape[-1])
                            mse_true_sc = ((v_pred.float() - v_tgt_tok.float()).pow(2) * um_sc).sum() / denom_sc
                            mse_wrong_sc = ((v_pred_wrong.float() - v_tgt_tok.float()).pow(2) * um_sc).sum() / denom_sc
                            l_cf_sc = float(args.cf_scene_weight) * F.relu(
                                mse_true_sc - mse_wrong_sc.detach() + float(args.cf_scene_margin)
                            )

                total_mb = l_vel + l_grad + l_abs + l_gate + l_ent + l_proc + l_3dv + l_cf_sc
                if not torch.isfinite(total_mb):
                    step_ok = False
                    break
                (total_mb / float(grad_accum)).backward()

                step_logs["total"] += float(total_mb.item()) / float(grad_accum)
                step_logs["vel"] += float(l_vel.item()) / float(grad_accum)
                step_logs["grad"] += float(l_grad.item()) / float(grad_accum)
                step_logs["abs"] += float(l_abs.item()) / float(grad_accum)
                step_logs["gate"] += float(l_gate.item()) / float(grad_accum)
                step_logs["ent"] += float(l_ent.item()) / float(grad_accum)
                step_logs["proc"] += float(l_proc.item()) / float(grad_accum)
                step_logs["v3d"] += float(l_3dv.item()) / float(grad_accum)
                step_logs["cf_sc"] += float(l_cf_sc.item()) / float(grad_accum)
                step_logs["wg_mean"] += float(rt.write_gate.float().mean().item()) / float(grad_accum)
                exp.last_h_final = None

            if not step_ok:
                non_finite_skips += 1
                opt.zero_grad(set_to_none=True)
                continue

            gnorm = float(torch.nn.utils.clip_grad_norm_(exp.parameters(), max_norm=float(args.grad_clip)).item())
            if not math.isfinite(gnorm):
                non_finite_skips += 1
                opt.zero_grad(set_to_none=True)
                continue

            opt.step()
            ema.update(exp)

            for k_l, v_l in step_logs.items():
                hist[k_l].append(v_l)
            hist["gnorm"].append(gnorm)

            if ((step + 1) % int(args.log_every) == 0) or step == 0 or (step + 1) == steps:
                el = time.monotonic() - t0
                sps = el / float(step + 1)
                eta_m = sps * float(steps - step - 1) / 60.0
                vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                print(
                    f"[CRME st={step+1:4d}/{steps}] gt_mix={gt_mix_p:.1f} lr={lr_mult:.3f} | "
                    f"tot={step_logs['total']:.4f} vel={step_logs['vel']:.4f} grad={step_logs['grad']:.4f} "
                    f"abs={step_logs['abs']:.4f} gate={step_logs['gate']:.4f} proc={step_logs['proc']:.4f} "
                    f"v3d={step_logs['v3d']:.4f} cf={step_logs['cf_sc']:.4f} "
                    f"wg={step_logs['wg_mean']:.3f} gn={gnorm:.2f} | {sps:.2f}s/st ETA={eta_m:.1f}m VRAM={vram_gb:.1f}G",
                    flush=True,
                )

            if int(args.save_every) > 0 and (step + 1) % int(args.save_every) == 0 and (step + 1) < steps:
                mid_p = out_dir / f"{args.run_tag}_step{step+1:06d}_crme_v1_ema.safetensors"
                bkp = ema.copy_to(exp)
                save_causal_expansion_bundle(
                    dit, exp_name, mid_p,
                    parent_ckpt_sha256=parent_sha,
                    dtype=torch.bfloat16,
                    extra_meta={"run_tag": str(args.run_tag), "wave": str(args.wave), "step": str(step + 1)},
                )
                exp.load_state_dict(bkp, strict=True)
                print(f"  [CKPT] Saved mid standalone CRME-v1 EMA -> {mid_p.name} ({mid_p.stat().st_size/1e6:.2f} MB)", flush=True)
    finally:
        trait_store.close()
        replay_store.close()

    wall_s = time.monotonic() - t0
    # 6. Apply EMA weights & Save Final Standalone `< 100 MB` bf16 `.safetensors`
    ema.copy_to(exp)
    final_bundle = out_dir / f"{args.run_tag}_crme_v1_ema.safetensors"
    save_causal_expansion_bundle(
        dit,
        exp_name,
        final_bundle,
        parent_ckpt_sha256=parent_sha,
        dtype=torch.bfloat16,
        extra_meta={
            "codename": "chicken-run-v2.1",
            "run_tag": str(args.run_tag),
            "wave": str(args.wave),
            "steps": str(steps),
            "ema_decay": str(args.ema_decay),
        },
    )
    bundle_mb = final_bundle.stat().st_size / 1e6
    bundle_sha = _sha256_file(final_bundle)
    print(f"[CRME-v1 SAVED] {final_bundle} ({bundle_mb:.2f} MB bf16 | sha256={bundle_sha[:16]}...)", flush=True)
    assert bundle_mb <= 105.0, f"CRME bundle exceeded 100 MB compact target: {bundle_mb:.2f} MB!"

    # Reload via fail-closed loader to verify roundtrip BEFORE running causal falsification suite!
    dit.detach_causal_relational_expansion(exp_name)
    exp_reloaded = load_causal_expansion_bundle(dit, final_bundle, expected_parent_sha256=parent_sha, scale=1.0)
    print("[CRME-v1 RELOAD] Fail-closed SHA-256 + trunk_fingerprint + content_sha256 roundtrip VERIFIED!", flush=True)

    # 7. Run Pre-Registered Causal Falsification & bmo Grounding Suite
    print("[CRME-v1 CAUSAL SUITE] Running all 6 pre-registered causal falsification & bmo grounding gates...", flush=True)
    causal_report = run_causal_falsification_suite(
        dit,
        exp_reloaded,
        trait_probes=probe_trait_batches,
        neg_probes=probe_neg_batches,
        device=device,
        use_ac=use_ac,
    )
    causal_path = out_dir / f"{args.run_tag}_causal_falsification_report.json"
    causal_path.write_text(json.dumps(causal_report, indent=2), encoding="utf-8")
    print(f"[CRME-v1 CAUSAL REPORT] {causal_path}\n{json.dumps(causal_report, indent=2)}", flush=True)

    receipt = {
        "codename": "chicken-run-v2.1",
        "run_tag": str(args.run_tag),
        "wave": str(args.wave),
        "expansion_name": exp_name,
        "domains": list(domains),
        "parent_ckpt": str(ckpt_p),
        "parent_ckpt_sha256": parent_sha,
        "trunk_fingerprint": trunk_fp,
        "bundle_path": str(final_bundle),
        "bundle_sha256": bundle_sha,
        "bundle_mb": round(bundle_mb, 2),
        "crme_params": int(n_crme_params),
        "steps": steps,
        "effective_batch": micro_batch * grad_accum,
        "wall_sec": round(wall_s, 1),
        "sec_per_step": round(wall_s / max(1, steps), 4),
        "non_finite_skips": int(non_finite_skips),
        "final_losses_tail25": {k: round(float(np.mean(v[-25:])), 5) for k, v in hist.items() if v},
        "causal_verdicts": causal_report["verdicts"],
        "upload_hf": bool(args.upload_hf),
    }
    receipt_path = out_dir / f"{args.run_tag}_train_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Free training memory before optional Core v2 256-Holdout Gate
    del opt, ema, exp_reloaded, dit, probe_trait_batches, probe_neg_batches
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if bool(args.run_core_gate):
        stats_js = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
        mean_32 = torch.tensor(stats_js.get("mean_32") or stats_js["mean"], dtype=torch.float32)
        std_32 = torch.tensor(stats_js.get("std_32") or stats_js["std"], dtype=torch.float32)
        gate_out = out_dir / "core_v2_gate_standalone"
        gate_out.mkdir(parents=True, exist_ok=True)
        print(f"[CRME-v1 CORE-V2 GATE] Running standalone Core v2 256-Holdout Gate -> {gate_out}", flush=True)
        g_res = v2t.evaluate_v2_stage_gate(
            ckpt_path=ckpt_p,
            cache_root=Path(args.replay_cache_dir),
            mean_32=mean_32,
            std_32=std_32,
            stage="1024",
            flow_shift=float(args.flow_shift),
            out_dir=gate_out,
            device=device,
            arch=str(args.arch),
            hf_token=os.environ.get("HF_TOKEN", ""),
            causal_expansions=[(str(final_bundle), 1.0)],
        )
        (gate_out / "core_v2_gate_summary.json").write_text(json.dumps(g_res, indent=2, default=str), encoding="utf-8")

        if str(args.stack_oplora or "").strip():
            from lucia_flow_exp.chicken_run.svd_oplora import parse_oplora_adapter_specs
            op_specs = parse_oplora_adapter_specs(str(args.stack_oplora))
            stack_out = out_dir / "core_v2_gate_stacked"
            stack_out.mkdir(parents=True, exist_ok=True)
            print(f"[CRME-v1 CORE-V2 GATE STACKED] Running CRME-v1 + OP-LoRA ({op_specs}) -> {stack_out}", flush=True)
            gs_res = v2t.evaluate_v2_stage_gate(
                ckpt_path=ckpt_p,
                cache_root=Path(args.replay_cache_dir),
                mean_32=mean_32,
                std_32=std_32,
                stage="1024",
                flow_shift=float(args.flow_shift),
                out_dir=stack_out,
                device=device,
                arch=str(args.arch),
                hf_token=os.environ.get("HF_TOKEN", ""),
                causal_expansions=[(str(final_bundle), 1.0)],
                oplora_adapters=op_specs,
            )
            (stack_out / "core_v2_gate_summary.json").write_text(json.dumps(gs_res, indent=2, default=str), encoding="utf-8")

    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wave", default="hands", choices=["hands", "full4"])
    ap.add_argument("--run-tag", default="v21_crme_v1_wave1_hands")
    ap.add_argument("--expansion-name", default="")
    ap.add_argument("--resume-ckpt", default="/workspace/runs/chicken_run_v21_r3/chicken_run_v21_706m_stage_1024px_v21_r3_phema_g8.safetensors")
    ap.add_argument("--expected-resume-sha256", default="35aadd82ff472e5ddcb0c7340a56ae0869c254f6c8a2adfbdbc807d1a39a37ee")
    ap.add_argument("--arch", default="706m")
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--trait-cache-dir", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--replay-cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--uncond-pt", default="/workspace/caches/core_v2_unified/text_3depth/uncond.pt")
    ap.add_argument("--leaf-weight-json", default="/content/exp/scripts/v21_traits/phase4_human_audit_leaf_weights.json")
    ap.add_argument("--split-weight-mults", default="v21_megalith_cc0_traits=0.0,v21_real_hand_crops_from_vol_cc0=2.5,v21_synth_hands_apache=1.8,v21_megalith_cc0_traits_v2=0.5,v21_owned_apache_wave9_synth=0.5")
    ap.add_argument("--replay-split-weight-mults", default="wave_d_z_text_scenes=2.0,v11_hands_anatomy=1.5,infinigen_3d_v2_clean=1.2")
    ap.add_argument("--out-dir", default="/workspace/runs/v21_crme_v1_wave1_hands")

    # Architecture (45.20M / 90.4 MB bf16 default)
    ap.add_argument("--attn-dim", type=int, default=512)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--ffn-mult", type=float, default=2.0)
    ap.add_argument("--gate-hidden-dim", type=int, default=256)
    ap.add_argument("--svd-rank", type=int, default=32)
    ap.add_argument("--polar-block-size", type=int, default=32)
    ap.add_argument("--noise-xfade", type=float, default=0.06)
    ap.add_argument("--num-entity-slots", type=int, default=8)

    # Optimization
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-muon", type=float, default=8e-4)
    ap.add_argument("--lr-adam", type=float, default=2.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.15)
    ap.add_argument("--warmup-steps", type=int, default=60)
    ap.add_argument("--samuon-warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--low-t-frac", type=float, default=0.50)
    ap.add_argument("--low-t-max", type=float, default=0.55)
    ap.add_argument("--replay-frac", type=float, default=0.20)
    ap.add_argument("--grad-ckpt-every", type=int, default=0)

    # Loss weights
    ap.add_argument("--grad-weight", type=float, default=0.30)
    ap.add_argument("--abstain-weight", type=float, default=0.80)
    ap.add_argument("--roi-focus-boost", type=float, default=2.0)
    ap.add_argument("--procrustes-weight", type=float, default=0.10)
    ap.add_argument("--vel3d-weight", type=float, default=0.15)
    ap.add_argument("--gate-weight", type=float, default=0.25)
    ap.add_argument("--gate-pos-weight", type=float, default=1.25)
    ap.add_argument("--entity-weight", type=float, default=0.08)
    ap.add_argument("--scene-only-prob", type=float, default=0.25, help="Prob of dropping text to uncond on valid-SceneDoc trait rows to force direct scene_k/v grounding.")
    ap.add_argument("--cf-scene-weight", type=float, default=0.50, help="Detached wrong-donor counterfactual SceneDoc margin weight.")
    ap.add_argument("--cf-scene-margin", type=float, default=0.003, help="Required ROI MSE margin for correct vs wrong-donor SceneDoc.")
    ap.add_argument("--cf-scene-prob", type=float, default=0.25, help="Per-microbatch probability of computing detached wrong-donor counterfactual SceneDoc margin.")

    # Store windowing & logging
    ap.add_argument("--trait-window-shards", type=int, default=20)
    ap.add_argument("--trait-rotate-count", type=int, default=5)
    ap.add_argument("--replay-window-shards", type=int, default=12)
    ap.add_argument("--replay-rotate-count", type=int, default=3)
    ap.add_argument("--rotate-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261229)

    # Causal verification & optional Core v2 gate
    ap.add_argument("--n-causal-probes", type=int, default=12)
    ap.add_argument("--n-neg-probes", type=int, default=6)
    ap.add_argument("--probe-batch-size", type=int, default=4)
    ap.add_argument("--run-core-gate", action="store_true", default=False)
    ap.add_argument("--stack-oplora", default="", help="Optional standalone OP-LoRA/Sigma-OPLoRA adapter spec to stack during Core v2 gate.")
    ap.add_argument("--upload-hf", action="store_true", default=False, help="Disabled by default until local visual + numeric readback passes.")
    ap.add_argument("--smoke-synthetic", action="store_true", default=False)
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
