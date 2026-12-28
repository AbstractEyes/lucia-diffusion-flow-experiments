#!/usr/bin/env python3
"""Comprehensive Two-Phase Component Autopsy & OP-LoRA Collision Diagnostic for `chicken-run-v2.1` (706M).

Executes strictly in TWO sequential phases on a single 96 GB RTX PRO 6000 Blackwell:

  PHASE A — Primary Model ONLY (`v2.1-r3`, ZERO OP-LoRA):
    - A1: Complete 674-tensor spectral, eRank, condition-number, dead-row, gate, Pentachoron
          simplex-volume, and `v2-1024-polished -> v2.1-r3` weight-drift census across all 19 organs.
    - A2: Per-layer (`L=0..23`) residual contribution, MLP dead-neuron rate, `ada_ln` gate activity,
          hidden-state inter-component update cosine collisions (`cos(dh_i, dh_j)`), and 18 causal
          component ablations across 6 splits (`hands`, `poses`, `multi_entity`, `niche_ocr`,
          `race_skin`, `core_v2_holdout`) x 3 timestep regimes (`HIGH_t=0.85`, `MID_t=0.50`, `LOW_t=0.15`),
          including live **blind-3D-spine self-feedback** (`CoreSubPredictor3DHead` -> `Imprint3D` +
          `SceneBlobBridge` with zero external 3D) and train-vs-holdout overfitting gap!
    - A3: Backprop gradient-rank census, Law-D nullspace-noise parity (`NS_5 bf16`, `NS_8 bf16`,
          `NS_8 fp16`, `NorMuon NS_8 fp16`), 6x6 Task x Task gradient cosine collision matrix,
          3x3 Timestep x Timestep gradient cosine collision matrix, and gradient energy projection
          onto `W_0`'s top-55% / top-75% singular subspaces `(joint, left, right, pure_complement)`.
    - A4: 12-prompt x 5-intervention visual proof sheet on primary `v2.1-r3` (`bare_text`,
          `scenedoc_deep`, `scenedoc_high_mid_only`, `blind_3d_self_feedback`, `cond_bridge_off`).

  PHASE B — Differentiated OP-LoRA Pathways & Subspace Collisions (`Arm 3/4/5` vs `v2.1-r3`):
    - B1: Exact `(joint, left ||U_k^T dW||, right ||dW V_k||)` leaks (standalone + post-cast FP32
          readback), per-layer `||dW||/||W_0||`, `eRank(dW)`, and Intruder Dimensions (Shuttleworth).
    - B2: 14 selective component/depth/WiSE-FT pathway isolations on `Arm 5` (and `Arm 4`) across
          all 6 splits x 3 timestep regimes + differentiated per-component offset search
          `(s_attn, s_w1, s_w2, s_scene)`.
    - B3: Full inter-component & cross-arm subspace collision matrix (principal angles & Grassmann
          overlap across `Arm 3/4/5`, `cos(dW_arm5, -grad_task)` across tasks x timesteps, and
          activation-space collision shifts vs primary `v2.1-r3`).
    - B4: 12-prompt x 5-pathway visual comparison sheet (`base`, `arm5_full`, `arm5_low_t_only`,
          `arm5_attn_w1_no_w2_no_scene`, `arm5_best_diff_offset`).
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# --------------------------------------------------------------------------- Pure-Math & Structural Helpers (Unit-Testable on CPU)

def component_group_of(param_name: str) -> str:
    """Map any UnifiedFlowDiT parameter/module name to one of 19 canonical organ groups."""
    k = param_name.replace("_orig_mod.", "").removeprefix("model.")
    if k.startswith("blocks."):
        if ".find_attn.find_gain" in k or k.endswith(".find_gain"):
            return "blocks.find_gain"
        if ".find_attn." in k:
            return "blocks.find_attn"
        if ".chord_alpha" in k:
            return "blocks.self_attn.chord_alpha"
        if ".qkv." in k or k.endswith(".qkv"):
            return "blocks.self_attn.qkv"
        if ".proj." in k or k.endswith(".proj"):
            return "blocks.self_attn.proj"
        if ".q_norm." in k or ".k_norm." in k:
            return "blocks.self_attn.qk_norm"
        if ".w1." in k or k.endswith(".w1"):
            return "blocks.mlp.w1"
        if ".w2." in k or k.endswith(".w2"):
            return "blocks.mlp.w2"
        if ".ada_ln." in k:
            return "blocks.ada_ln"
        return "blocks.other"
    if k.startswith("scene_conditioners."):
        if ".global_ada." in k:
            return "scene_conditioners.global_ada"
        return "scene_conditioners.xattn"
    if k.startswith("scene_encoder."):
        return "scene_encoder"
    if k.startswith("cond_bridge."):
        if ".scene_fusers." in k or ".scene_fusion." in k:
            return "cond_bridge.scene_fusers"
        return "cond_bridge.backbone"
    if k.startswith("scene_blob_bridge."):
        if ".s2b_" in k:
            return "scene_blob_bridge.s2b"
        if ".b2s_" in k:
            return "scene_blob_bridge.b2s"
        return "scene_blob_bridge.slots"
    if k.startswith("imprint3d_encoder."):
        return "imprint3d_encoder"
    if k.startswith("imprint3d_looseness_embed."):
        return "imprint3d_looseness"
    if k.startswith("imprint3d_injectors."):
        return "imprint3d_injectors"
    if k.startswith("imprint3d_subpredictor."):
        return "imprint3d_subpredictor"
    return "io_head"


def block_index_of(name: str) -> Optional[int]:
    k = name.replace("_orig_mod.", "").removeprefix("model.")
    for pref in ("blocks.", "scene_conditioners."):
        if k.startswith(pref):
            seg = k[len(pref):].split(".", 1)[0]
            if seg.isdigit():
                return int(seg)
    return None


@torch.no_grad()
def svd_matrix_stats(w: torch.Tensor) -> Dict[str, Any]:
    """Compute exact FP32 singular spectrum health metrics for a 2D weight matrix."""
    wf = w.detach().float()
    if wf.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape={tuple(wf.shape)}")
    s = torch.linalg.svdvals(wf)
    s = s.clamp_min(0.0)
    frob = float(wf.norm().item())
    smax = float(s[0].item()) if s.numel() > 0 else 0.0
    s_sum = float(s.sum().item())
    if s_sum > 1e-12:
        p = (s / s_sum).clamp_min(1e-12)
        erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    else:
        erank = 0.0
    e_sq = s.pow(2)
    e_tot = float(e_sq.sum().item())
    if e_tot > 1e-12:
        cum = torch.cumsum(e_sq, dim=0) / e_tot
        k55 = int(torch.searchsorted(cum, torch.tensor(0.55, device=cum.device)).item()) + 1
        k75 = int(torch.searchsorted(cum, torch.tensor(0.75, device=cum.device)).item()) + 1
        k90 = int(torch.searchsorted(cum, torch.tensor(0.90, device=cum.device)).item()) + 1
        k99 = min(int(s.numel()) - 1, int(torch.searchsorted(cum, torch.tensor(0.99, device=cum.device)).item()))
        cond99 = float(smax / max(float(s[k99].item()), 1e-8))
    else:
        k55 = k75 = k90 = 0
        cond99 = 0.0
    row_norms = wf.norm(dim=1)
    dead_rows = int((row_norms < 1e-4).sum().item())
    near_zero = float((wf.abs() < 1e-4).float().mean().item())
    return {
        "shape": [int(wf.shape[0]), int(wf.shape[1])],
        "frob": round(frob, 6),
        "sigma_max": round(smax, 6),
        "erank": round(erank, 3),
        "erank_frac": round(erank / max(1, min(wf.shape)), 4),
        "k_55": k55,
        "k_75": k75,
        "k_90": k90,
        "cond_99": round(cond99, 2),
        "dead_out_rows": dead_rows,
        "near_zero_frac": round(near_zero, 5),
    }


@torch.no_grad()
def top_energy_basis(w: torch.Tensor, energy_threshold: float) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Compute exact fp64 SVD top-k singular basis `(U_k, V_k, k, S)` preserving >= `energy_threshold` energy."""
    w64 = w.detach().to(device="cpu", dtype=torch.float64)
    U, S, Vh = torch.linalg.svd(w64, full_matrices=False)
    e = S.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-24:
        return U[:, :0], Vh[:0, :].T, 0, S
    cum = torch.cumsum(e, dim=0) / tot
    k = int(torch.searchsorted(cum, torch.tensor(float(energy_threshold), dtype=torch.float64)).item()) + 1
    k = max(1, min(k, int(S.numel())))
    return U[:, :k].contiguous(), Vh[:k, :].T.contiguous(), k, S


@torch.no_grad()
def one_sided_and_joint_leaks(
    dw: torch.Tensor,
    U_k: torch.Tensor,
    V_k: torch.Tensor,
) -> Dict[str, float]:
    """Measure joint, left-only, right-only, and pure-complement energy fractions (per bmo 20261227T155900Z)."""
    d64 = dw.detach().to(device=U_k.device, dtype=torch.float64)
    u64 = U_k.detach().to(dtype=torch.float64)
    v64 = V_k.detach().to(dtype=torch.float64)
    dn = float(d64.norm().item())
    denom = dn + 1e-18
    left_m = u64.T @ d64
    right_m = d64 @ v64
    joint_m = left_m @ v64
    left_abs = float(left_m.norm().item())
    right_abs = float(right_m.norm().item())
    joint_abs = float(joint_m.norm().item())
    # Pure complement energy: ||P_L dW P_R||_F^2 = ||dW||^2 - ||U_k^T dW||^2 - ||dW V_k||^2 + ||U_k^T dW V_k||^2
    comp_sq = max(0.0, dn * dn - left_abs * left_abs - right_abs * right_abs + joint_abs * joint_abs)
    return {
        "dw_frob": dn,
        "joint_leak_norm": joint_abs / denom,
        "left_leak_norm": left_abs / denom,
        "right_leak_norm": right_abs / denom,
        "joint_leak_abs": joint_abs,
        "left_leak_abs": left_abs,
        "right_leak_abs": right_abs,
        "pure_complement_frac": math.sqrt(comp_sq) / denom,
    }


@torch.no_grad()
def intruder_dimensions_report(
    w_base: torch.Tensor,
    dw: torch.Tensor,
    *,
    top_m: int = 8,
    base_k: int = 64,
    cos_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Detect Shuttleworth et al. (2410.21228) Intruder Dimensions in `W_merged = W_base + dW`."""
    wb = w_base.detach().float()
    wm = (w_base.detach().float() + dw.detach().float())
    Ub, Sb, _ = torch.linalg.svd(wb, full_matrices=False)
    Um, Sm, _ = torch.linalg.svd(wm, full_matrices=False)
    kb = min(int(base_k), int(Ub.shape[1]))
    km = min(int(top_m), int(Um.shape[1]))
    cos_mat = (Um[:, :km].T @ Ub[:, :kb]).abs()  # [km, kb]
    max_cos = cos_mat.max(dim=1).values  # [km]
    intruders = int((max_cos < float(cos_threshold)).sum().item())
    sigma1_ratio = float(Sm[0].item() / max(float(Sb[0].item()), 1e-12)) if Sb.numel() > 0 else 1.0
    return {
        "intruder_count_top8": intruders,
        "min_top8_base_cos": round(float(max_cos.min().item()), 5) if km > 0 else 1.0,
        "mean_top8_base_cos": round(float(max_cos.mean().item()), 5) if km > 0 else 1.0,
        "sigma1_merged_over_base": round(sigma1_ratio, 6),
    }


@torch.no_grad()
def grassmann_principal_angles(
    dw_a: torch.Tensor,
    dw_b: torch.Tensor,
    *,
    rank_cap: int = 32,
) -> Dict[str, float]:
    """Compute left/right principal-angle cosines, Grassmann overlap, and Frobenius cosine between two deltas."""
    a = dw_a.detach().float()
    b = dw_b.detach().float()
    na = float(a.norm().item())
    nb = float(b.norm().item())
    frob_cos = float((a * b).sum().item() / max(na * nb, 1e-12))
    Ua, Sa, Vha = torch.linalg.svd(a, full_matrices=False)
    Ub, Sb, Vhb = torch.linalg.svd(b, full_matrices=False)
    ra = min(int(rank_cap), int((Sa > max(float(Sa[0].item()) * 1e-3, 1e-9)).sum().item()))
    rb = min(int(rank_cap), int((Sb > max(float(Sb[0].item()) * 1e-3, 1e-9)).sum().item()))
    r = min(ra, rb)
    if r <= 0:
        return {"frob_cos": round(frob_cos, 6), "left_mean_cos": 0.0, "left_max_cos": 0.0, "right_mean_cos": 0.0, "right_max_cos": 0.0, "grassmann_lr": 0.0}
    sv_l = torch.linalg.svdvals(Ua[:, :r].T @ Ub[:, :r]).clamp(0.0, 1.0)
    sv_r = torch.linalg.svdvals(Vha[:r, :] @ Vhb[:r, :].T).clamp(0.0, 1.0)
    g_l = float(sv_l.pow(2).mean().sqrt().item())
    g_r = float(sv_r.pow(2).mean().sqrt().item())
    return {
        "frob_cos": round(frob_cos, 6),
        "left_mean_cos": round(float(sv_l.mean().item()), 5),
        "left_max_cos": round(float(sv_l[0].item()), 5),
        "right_mean_cos": round(float(sv_r.mean().item()), 5),
        "right_max_cos": round(float(sv_r[0].item()), 5),
        "grassmann_lr": round(0.5 * (g_l + g_r), 5),
    }


def cosine_sim_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(af, bf).item() / denom)


def detrended_pearson_r(pred_depth: torch.Tensor, gt_depth: torch.Tensor) -> float:
    """Mean per-sample Pearson correlation between predicted & ground-truth inverse depth."""
    p = pred_depth.detach().float()
    g = gt_depth.detach().float()
    if p.shape[-2:] != g.shape[-2:]:
        g = F.interpolate(g, size=p.shape[-2:], mode="area")
    B = int(p.shape[0])
    vals: List[float] = []
    for i in range(B):
        pi = p[i].reshape(-1)
        gi = g[i].reshape(-1)
        pi = pi - pi.mean()
        gi = gi - gi.mean()
        den = float(pi.norm().item() * gi.norm().item())
        if den > 1e-8:
            vals.append(float(torch.dot(pi, gi).item() / den))
    return float(sum(vals) / max(1, len(vals)))


def synthesize_blind_3d_undertone_batch(
    pred_3d: Mapping[str, torch.Tensor],
    *,
    lat_h: int,
    lat_w: int,
    patch_size: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert `CoreSubPredictor3DHead` blind prediction into exact 16-ch 3D undertone + cluster map."""
    from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image

    d_all = pred_3d["depth_inv"].detach().float()  # [B, 1, H, W]
    fg_all = pred_3d["fg_mask_prob"].detach().float()  # [B, 1, H, W]
    B = int(d_all.shape[0])
    dev = d_all.device
    d_cpu = d_all.cpu()
    fg_cpu = fg_all.cpu()
    u_list: List[torch.Tensor] = []
    cm_list: List[torch.Tensor] = []
    for bi in range(B):
        bdl = extract_undertone_from_real_image(
            d_cpu[bi, 0],
            fg_mask=fg_cpu[bi, 0],
            out_h=int(lat_h),
            out_w=int(lat_w),
            patch_size=int(patch_size),
        )
        u_list.append(bdl.undertone)
        cm_list.append(bdl.token_cluster_map)
    return torch.stack(u_list, dim=0).to(dev), torch.stack(cm_list, dim=0).to(dev)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- Forward Hook Telemetry Recorder

class ComponentHookRecorder:
    """Captures exact per-layer & per-organ residual delta norms, MLP dead-neuron rates,
    ada_ln gate magnitudes, adjacent-layer cosines, and pairwise hidden-state update collisions."""

    def __init__(self, dit: nn.Module) -> None:
        self.dit = dit
        self.handles: List[Any] = []
        self.reset()

    def reset(self) -> None:
        self.layer_h_in: Dict[int, torch.Tensor] = {}
        self.layer_h_out: Dict[int, torch.Tensor] = {}
        self.layer_deltas: Dict[int, Dict[str, torch.Tensor]] = collections.defaultdict(dict)
        self.mlp_dead_frac: Dict[int, List[float]] = collections.defaultdict(list)
        self.ada_gate_norms: Dict[int, Dict[str, List[float]]] = collections.defaultdict(lambda: {"msa": [], "mlp": []})
        self.organ_rel_deltas: Dict[str, List[float]] = collections.defaultdict(list)
        self._last_block_x: Dict[int, torch.Tensor] = {}
        self._last_sc_x: Dict[int, torch.Tensor] = {}
        self._last_i3d_x: Dict[str, torch.Tensor] = {}
        self._last_cb_in: Optional[torch.Tensor] = None
        self._last_sbb_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def attach(self) -> None:
        self.remove()
        dit = self.dit

        for idx, blk in enumerate(dit.blocks):
            def _make_blk_pre(i: int):
                def _pre(_m, args):
                    x = args[0]
                    self._last_block_x[i] = x.detach().float()
                    self.layer_h_in[i] = x.detach().float()
                return _pre

            def _make_blk_post(i: int):
                def _post(_m, _args, out):
                    h_out = out[0] if isinstance(out, tuple) else out
                    self.layer_h_out[i] = h_out.detach().float()
                return _post

            self.handles.append(blk.register_forward_pre_hook(_make_blk_pre(idx)))
            self.handles.append(blk.register_forward_hook(_make_blk_post(idx)))

            # Capture self_attn.proj output (weighted by gate_msa via ada_ln hook)
            def _make_ada_post(i: int):
                def _post(_m, _args, out):
                    chunks = out.detach().float().chunk(6, dim=-1)
                    gate_msa, gate_mlp = chunks[2], chunks[5]
                    self.ada_gate_norms[i]["msa"].append(float(gate_msa.abs().mean().item()))
                    self.ada_gate_norms[i]["mlp"].append(float(gate_mlp.abs().mean().item()))
                    self.layer_deltas[i]["_gate_msa"] = gate_msa
                    self.layer_deltas[i]["_gate_mlp"] = gate_mlp
                return _post

            self.handles.append(blk.ada_ln.register_forward_hook(_make_ada_post(idx)))

            def _make_proj_post(i: int):
                def _post(_m, _args, out):
                    gm = self.layer_deltas[i].get("_gate_msa")
                    dh = out.detach().float()
                    if gm is not None and gm.shape[0] == dh.shape[0]:
                        dh = dh * gm[:, None, :]
                    self.layer_deltas[i]["self_attn"] = dh
                return _post

            self.handles.append(blk.proj.register_forward_hook(_make_proj_post(idx)))

            if blk.find_attn is not None:
                def _make_find_post(i: int):
                    def _post(_m, _args, out):
                        fo = out[0] if isinstance(out, tuple) else out
                        self.layer_deltas[i]["find_attn"] = fo.detach().float()
                    return _post
                self.handles.append(blk.find_attn.register_forward_hook(_make_find_post(idx)))

            def _make_w1_post(i: int):
                def _post(_m, _args, out):
                    # Fraction of hidden units identically zero across all tokens & batch after ReLU
                    act = F.relu(out.detach().float())
                    dead = float((act.amax(dim=(0, 1)) <= 0.0).float().mean().item())
                    self.mlp_dead_frac[i].append(dead)
                return _post

            self.handles.append(blk.w1.register_forward_hook(_make_w1_post(idx)))

            def _make_w2_post(i: int):
                def _post(_m, _args, out):
                    gm = self.layer_deltas[i].get("_gate_mlp")
                    dh = out.detach().float()
                    if gm is not None and gm.shape[0] == dh.shape[0]:
                        dh = dh * gm[:, None, :]
                    self.layer_deltas[i]["mlp"] = dh
                return _post

            self.handles.append(blk.w2.register_forward_hook(_make_w2_post(idx)))

        # Scene conditioners (even layers) — split xattn vs total (xattn + global_ada)
        for sidx, sc_mod in dit.scene_conditioners.items():
            li = int(sidx)
            def _make_sc_pre(i: int):
                def _pre(_m, args):
                    self._last_sc_x[i] = args[0].detach().float()
                return _pre

            def _make_sc_post(i: int):
                def _post(_m, _args, out):
                    x0 = self._last_sc_x.get(i)
                    if x0 is not None:
                        dh = out.detach().float() - x0
                        self.layer_deltas[i]["scene_cond"] = dh
                        rel = float(dh.norm().item() / max(float(x0.norm().item()), 1e-8))
                        self.organ_rel_deltas[f"scene_cond.L{i}"].append(rel)
                return _post

            def _make_sc_xattn(i: int):
                def _post(_m, _args, out):
                    self.layer_deltas[i]["scene_xattn_raw"] = out.detach().float()
                return _post

            def _make_sc_gada(i: int):
                def _post(_m, _args, out):
                    self.layer_deltas[i]["scene_global_ada_raw"] = out.detach().float()
                return _post

            self.handles.append(sc_mod.register_forward_pre_hook(_make_sc_pre(li)))
            self.handles.append(sc_mod.register_forward_hook(_make_sc_post(li)))
            self.handles.append(sc_mod.out_proj.register_forward_hook(_make_sc_xattn(li)))
            self.handles.append(sc_mod.global_ada.register_forward_hook(_make_sc_gada(li)))

        # Imprint3D injectors
        for key_i, inj_mod in dit.imprint3d_injectors.items():
            def _make_i3d_pre(k: str):
                def _pre(_m, args):
                    self._last_i3d_x[k] = args[0].detach().float()
                return _pre

            def _make_i3d_post(k: str):
                def _post(_m, _args, out):
                    x0 = self._last_i3d_x.get(k)
                    h_out = out[0] if isinstance(out, tuple) else out
                    if x0 is not None:
                        dh = h_out.detach().float() - x0
                        rel = float(dh.norm().item() / max(float(x0.norm().item()), 1e-8))
                        self.organ_rel_deltas[f"imprint3d.{k}"].append(rel)
                        if k.isdigit():
                            self.layer_deltas[int(k)]["imprint3d"] = dh
                return _post

            self.handles.append(inj_mod.register_forward_pre_hook(_make_i3d_pre(key_i)))
            self.handles.append(inj_mod.register_forward_hook(_make_i3d_post(key_i)))

        # Cond bridge + scene_fusers
        if dit.cond_bridge is not None:
            def _cb_pre(_m, args):
                self._last_cb_in = args[0].detach().float()
            def _cb_post(_m, _args, out):
                if self._last_cb_in is not None:
                    dh = out.detach().float() - self._last_cb_in
                    self.organ_rel_deltas["cond_bridge.total"].append(
                        float(dh.norm().item() / max(float(self._last_cb_in.norm().item()), 1e-8))
                    )
            self.handles.append(dit.cond_bridge.register_forward_pre_hook(_cb_pre))
            self.handles.append(dit.cond_bridge.register_forward_hook(_cb_post))

        # SceneBlobBridge
        if dit.scene_blob_bridge is not None:
            def _sbb_pre(_m, args):
                f3 = args[0].detach().float() if args[0] is not None else None
                sc = args[1].detach().float() if len(args) > 1 and args[1] is not None else None
                self._last_sbb_in = (f3, sc)
            def _sbb_post(_m, _args, out):
                if self._last_sbb_in is not None:
                    f3_0, sc_0 = self._last_sbb_in
                    f3_1, sc_1 = out[0], out[1]
                    if f3_0 is not None and f3_1 is not None:
                        self.organ_rel_deltas["scene_blob_bridge.s2b"].append(
                            float((f3_1.detach().float() - f3_0).norm().item() / max(float(f3_0.norm().item()), 1e-8))
                        )
                    if sc_0 is not None and sc_1 is not None:
                        self.organ_rel_deltas["scene_blob_bridge.b2s"].append(
                            float((sc_1.detach().float() - sc_0).norm().item() / max(float(sc_0.norm().item()), 1e-8))
                        )
            self.handles.append(dit.scene_blob_bridge.register_forward_pre_hook(_sbb_pre))
            self.handles.append(dit.scene_blob_bridge.register_forward_hook(_sbb_post))

    def remove(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles.clear()

    def summarize(self) -> Dict[str, Any]:
        n_layers = len(self.dit.blocks)
        per_layer: Dict[str, Dict[str, Any]] = {}
        collision_agg: Dict[str, List[float]] = collections.defaultdict(list)
        for i in range(n_layers):
            h_in = self.layer_h_in.get(i)
            h_out = self.layer_h_out.get(i)
            h_norm = float(h_in.norm().item()) if h_in is not None else 1.0
            dmap = self.layer_deltas.get(i, {})
            rec: Dict[str, Any] = {
                "h_in_norm": round(h_norm, 4),
                "adj_layer_cos": round(cosine_sim_flat(h_in, h_out), 5) if (h_in is not None and h_out is not None) else None,
                "mlp_dead_frac": round(float(np.mean(self.mlp_dead_frac[i])), 5) if self.mlp_dead_frac[i] else None,
                "gate_msa_abs_mean": round(float(np.mean(self.ada_gate_norms[i]["msa"])), 5) if self.ada_gate_norms[i]["msa"] else None,
                "gate_mlp_abs_mean": round(float(np.mean(self.ada_gate_norms[i]["mlp"])), 5) if self.ada_gate_norms[i]["mlp"] else None,
            }
            for comp in ("self_attn", "find_attn", "mlp", "scene_cond", "scene_xattn_raw", "scene_global_ada_raw", "imprint3d"):
                if comp in dmap:
                    rec[f"rel_{comp}"] = round(float(dmap[comp].norm().item() / max(h_norm, 1e-8)), 5)
            # Pairwise hidden-state update cosines (detect destructive inter-component cancellation!)
            pairs = [
                ("self_attn", "find_attn"),
                ("self_attn", "mlp"),
                ("find_attn", "mlp"),
                ("scene_cond", "self_attn"),
                ("scene_cond", "mlp"),
                ("imprint3d", "self_attn"),
                ("imprint3d", "scene_cond"),
            ]
            pair_cos: Dict[str, float] = {}
            for a, b in pairs:
                if a in dmap and b in dmap:
                    c = cosine_sim_flat(dmap[a], dmap[b])
                    pair_cos[f"{a}_vs_{b}"] = round(c, 5)
                    collision_agg[f"{a}_vs_{b}"].append(c)
            rec["update_cosines"] = pair_cos
            per_layer[f"L{i:02d}"] = rec

        return {
            "per_layer": per_layer,
            "organ_rel_deltas_mean": {k: round(float(np.mean(v)), 5) for k, v in sorted(self.organ_rel_deltas.items())},
            "mean_update_cosines": {k: round(float(np.mean(v)), 5) for k, v in sorted(collision_agg.items())},
            "min_update_cosines": {k: round(float(np.min(v)), 5) for k, v in sorted(collision_agg.items())},
        }


# --------------------------------------------------------------------------- Real Cached Batch Loaders (Zero Leakage, Deterministic)

def _load_fixed_trait_batches(
    trait_cache_root: Path,
    uncond_pt: Path,
    *,
    splits: Sequence[str],
    batch_size: int = 4,
    n_batches: int = 2,
    device: torch.device,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load deterministic `1024x1024` cached microbatches per trait split directly from `core_v2_1_traits`."""
    from lucia_flow_exp.chicken_run.v21_trait_store import V21TraitWindowedStore
    from lucia_flow_exp.chicken_run.core_v2_store import move_v2_microbatch_to_device

    specs = json.loads((trait_cache_root / "shard_specs.json").read_text(encoding="utf-8"))
    avail_splits = sorted({str(sp["split_name"]) for sp in specs})
    out: Dict[str, List[Dict[str, Any]]] = {}

    for sp_name in splits:
        if sp_name not in avail_splits:
            print(f"  [DATA WARN] Split {sp_name!r} not in trait cache ({avail_splits}) -> skip", flush=True)
            continue
        mults = {s: (1.0 if s == sp_name else 0.0) for s in avail_splits}
        store = V21TraitWindowedStore(
            trait_cache_root,
            uncond_pt=uncond_pt,
            rank=0,
            world_size=1,
            seed=4242,
            window_shards=4,
            rotate_count=1,
            active_3d_prob=1.0,
            async_rotate=False,
            split_weight_mults=mults,
            bg_teacher_weight=0.10,
            roi_power=1.0,
        )
        rng = random.Random(7777 + abs(hash(sp_name)) % 10000)
        b_list: List[Dict[str, Any]] = []
        # Pick 1024x1024 if available, else largest bucket
        bname = "1024x1024" if "1024x1024" in store._bucket_entries else sorted(store._bucket_entries.keys())[0]
        # Sample directly from underlying shard with BOTH text AND deep SceneDoc forced active so ablations are paired!
        entries = store._bucket_entries[bname]
        for bi in range(n_batches):
            chosen = [entries[(bi * batch_size + j * 17) % len(entries)] for j in range(batch_size)]
            b_cpu = _pack_forced_full_v21_batch(chosen, bname, store.uncond_emb, store.uncond_mask)
            b_dev = {
                k: (v.to(device=device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in b_cpu.items()
            }
            b_list.append(b_dev)
        store.close()
        out[sp_name] = b_list
        print(f"  [DATA] Loaded {sp_name}: {len(b_list)}x B={batch_size} ({bname})", flush=True)
    return out


def _pack_forced_full_v21_batch(
    chosen: Sequence[Tuple[Any, int, int]],
    bname: str,
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
) -> Dict[str, Any]:
    """Pack exact paired microbatch containing plain text, quick/medium/deep SceneDocs, GT 3D undertone, cluster map, and weakness ROI mask."""
    from lucia_flow_exp.chicken_run.core_v2_store import _resize_undertone_and_cm
    from lucia_flow_exp.chicken_run.corpus import ALL_CHICKEN_BUCKETS, MAX_SCENE_SECTIONS, MAX_SEQ_LEN

    spec = ALL_CHICKEN_BUCKETS[bname]
    lat_h, lat_w = spec.lat_h, spec.lat_w
    gh, gw = lat_h // 2, lat_w // 2
    B = len(chosen)

    lats, sws, u_gts, cm_ins, valid_3d = [], [], [], [], []
    c_rows = []
    sec_by_depth: Dict[str, List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]] = {
        "quick": [], "medium": [], "deep": []
    }
    max_l = 1
    for bdl, loc_r, lat_pos in chosen:
        vis, geo, txt = bdl.vis, bdl.geo, bdl.txt
        lats.append(vis["latents_by_bucket"][bname][lat_pos].float())
        sw_2d = vis["spatial_weight_by_bucket"][bname][lat_pos].float()
        sws.append(sw_2d.reshape(gh * gw, 1))
        ec_2d = vis["entity_cluster_by_bucket"][bname][lat_pos].long()
        g_bn = str(geo["bucket_names"][int(geo["row_bucket_idx"][loc_r].item())])
        g_pos = int(geo["row_bucket_pos"][loc_r].item())
        u0_i, cm0_i = _resize_undertone_and_cm(geo["u_l0_by_bucket"][g_bn][g_pos], geo["cm_l0_by_bucket"][g_bn][g_pos], lat_h, lat_w)
        u_gts.append(u0_i)
        cm_ins.append(ec_2d if int(ec_2d.max().item()) >= 2 else cm0_i)
        valid_3d.append(float(geo["depth_std"][loc_r].item()) >= 0.06)

        a0, a1 = int(txt["plain_offsets"][loc_r].item()), int(txt["plain_offsets"][loc_r + 1].item())
        c_i = txt["plain_cond"][a0:a1]
        c_rows.append(c_i)
        max_l = max(max_l, int(c_i.shape[0]))

        for dn in ("quick", "medium", "deep"):
            pref = f"sec_{dn}"
            s0, s1 = int(txt[f"{pref}_offsets"][loc_r].item()), int(txt[f"{pref}_offsets"][loc_r + 1].item())
            if s1 > s0:
                sec_by_depth[dn].append((
                    txt[f"{pref}_embs"][s0:s1],
                    txt[f"{pref}_roles"][s0:s1],
                    txt[f"{pref}_facets"][s0:s1],
                    txt[f"{pref}_provs"][s0:s1],
                ))
            else:
                sec_by_depth[dn].append(None)

    pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
    cond = torch.zeros((B, pad_l, 2048), dtype=torch.bfloat16)
    cmask = torch.zeros((B, pad_l), dtype=torch.bool)
    for i, c_i in enumerate(c_rows):
        li = min(pad_l, int(c_i.shape[0]))
        cond[i, :li] = c_i[:li]
        cmask[i, :li] = True

    def _pack_sec(items):
        ms = max(1, max((int(s[0].shape[0]) for s in items if s is not None), default=1))
        ps = min(MAX_SCENE_SECTIONS, ms)
        se = torch.zeros((B, ps, 2048), dtype=torch.bfloat16)
        sr = torch.zeros((B, ps), dtype=torch.long)
        sf = torch.zeros((B, ps), dtype=torch.long)
        sp = torch.full((B, ps), 3, dtype=torch.long)
        sv = torch.zeros((B, ps), dtype=torch.bool)
        for i, s in enumerate(items):
            if s is not None:
                ns = min(ps, int(s[0].shape[0]))
                if ns > 0:
                    se[i, :ns] = s[0][:ns]
                    sr[i, :ns] = s[1][:ns].long()
                    sf[i, :ns] = s[2][:ns].long()
                    sp[i, :ns] = s[3][:ns].long()
                    sv[i, :ns] = True
        return {"embs": se, "roles": sr, "facets": sf, "provs": sp, "valid": sv}

    out = {
        "lat_h": lat_h,
        "lat_w": lat_w,
        "gh": gh,
        "gw": gw,
        "x0": torch.stack(lats, dim=0),
        "spatial_weight": torch.stack(sws, dim=0),
        "u_gt": torch.stack(u_gts, dim=0),
        "cm_in": torch.stack(cm_ins, dim=0),
        "valid_3d": torch.tensor(valid_3d, dtype=torch.bool),
        "cond": cond,
        "cmask": cmask,
    }
    for dn in ("quick", "medium", "deep"):
        pk = _pack_sec(sec_by_depth[dn])
        for k, v in pk.items():
            out[f"sec_{dn}_{k}"] = v
    return out


def _load_core_v2_holdout_batches(
    replay_cache_root: Path,
    *,
    batch_size: int = 4,
    n_batches: int = 4,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Load frozen leak-free 1024px holdout batches from `/workspace/caches/core_v2_unified`."""
    import run_3level_reasoning_crucible as c3

    val_txt = torch.load(replay_cache_root / "text_3depth" / "val256_text.pt", map_location="cpu", weights_only=False)
    val_vis = torch.load(replay_cache_root / "vision" / "val256_vision_1024.pt", map_location="cpu", weights_only=True)
    vd = {**val_txt, **val_vis}
    N = len(vd["sample_ids"])
    lats_all = vd["latents"].float()
    _, _, lat_h, lat_w = lats_all.shape
    gh, gw = lat_h // 2, lat_w // 2
    batches: List[Dict[str, Any]] = []
    for bi in range(n_batches):
        idxs = [(bi * batch_size + j * 7) % N for j in range(batch_size)]
        vc, vm = c3._pack_val_text(vd, idxs, device)
        b: Dict[str, Any] = {
            "lat_h": lat_h,
            "lat_w": lat_w,
            "gh": gh,
            "gw": gw,
            "x0": lats_all[idxs].to(device),
            "spatial_weight": torch.ones((batch_size, gh * gw, 1), device=device, dtype=torch.float32),
            "u_gt": vd["u_l0"][idxs].float().to(device),
            "cm_in": vd["cm_l2"][idxs].long().to(device),
            "valid_3d": torch.ones((batch_size,), device=device, dtype=torch.bool),
            "cond": vc,
            "cmask": vm,
        }
        for dn in ("quick", "medium", "deep"):
            se, sr, sf, sp, sv = c3._pack_val_scene(vd[f"sec_{dn}"], idxs, device)
            b[f"sec_{dn}_embs"] = se
            b[f"sec_{dn}_roles"] = sr
            b[f"sec_{dn}_facets"] = sf
            b[f"sec_{dn}_provs"] = sp
            b[f"sec_{dn}_valid"] = sv
        batches.append(b)
    print(f"  [DATA] Loaded core_v2_holdout: {len(batches)}x B={batch_size} ({lat_h*8}x{lat_w*8})", flush=True)
    return batches


def _load_core_v2_train_batches(
    replay_cache_root: Path,
    *,
    batch_size: int = 4,
    n_batches: int = 2,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Load training-split 1024x1024 Core v2 batches for direct train-vs-holdout overfitting measurement."""
    from lucia_flow_exp.chicken_run.core_v2_store import CoreV2WindowedStore, ThreeLevelModalityMix, move_v2_microbatch_to_device

    full_mix = ThreeLevelModalityMix(
        p_uncond=0.0, p_text_only=0.0, p_scene_only=0.0, p_dual=1.0,
        p_depth_quick=0.0, p_depth_medium=0.0, p_depth_deep=1.0, p_facet_only=0.0,
    )
    store = CoreV2WindowedStore(
        replay_cache_root,
        stage="1024",
        rank=0,
        world_size=1,
        seed=9090,
        window_shards=4,
        rotate_count=1,
        modality_mix=full_mix,
        active_3d_prob=1.0,
        async_rotate=False,
    )
    rng = random.Random(9090)
    out: List[Dict[str, Any]] = []
    bname = "1024x1024"
    for _ in range(n_batches):
        mb = move_v2_microbatch_to_device(store.sample_microbatch_cpu(bname, batch_size, rng), device)
        spec = mb["spec"]
        lh, lw = spec.lat_h, spec.lat_w
        gh, gw = lh // 2, lw // 2
        b = {
            "lat_h": lh, "lat_w": lw, "gh": gh, "gw": gw,
            "x0": mb["x0"].float(),
            "spatial_weight": torch.ones((batch_size, gh * gw, 1), device=device, dtype=torch.float32),
            "u_gt": mb["u_gt"].float(),
            "cm_in": mb["cm_in"].long(),
            "valid_3d": mb["valid_3d_spine"].bool(),
            "cond": mb["cond"],
            "cmask": mb["cmask"],
            "sec_deep_embs": mb["sec_embs"],
            "sec_deep_roles": mb["sec_roles"],
            "sec_deep_facets": mb["sec_facets"],
            "sec_deep_provs": mb["sec_provs"],
            "sec_deep_valid": mb["sec_valid"],
            "sec_quick_embs": mb["sec_embs"],
            "sec_quick_roles": mb["sec_roles"],
            "sec_quick_facets": mb["sec_facets"],
            "sec_quick_provs": mb["sec_provs"],
            "sec_quick_valid": mb["sec_valid"],
            "sec_medium_embs": mb["sec_embs"],
            "sec_medium_roles": mb["sec_roles"],
            "sec_medium_facets": mb["sec_facets"],
            "sec_medium_provs": mb["sec_provs"],
            "sec_medium_valid": mb["sec_valid"],
        }
        out.append(b)
    store.close()
    print(f"  [DATA] Loaded core_v2_train: {len(out)}x B={batch_size}", flush=True)
    return out


# --------------------------------------------------------------------------- Forward Helper with Causal Ablation Modes

@torch.no_grad()
def eval_batch_mode(
    dit: Any,
    batch: Mapping[str, Any],
    *,
    t_val: float,
    eps: torch.Tensor,
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    mode: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Run one exact matched-noise forward pass under the specified causal component intervention."""
    from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d

    x0 = batch["x0"].float()
    B = int(x0.shape[0])
    gh, gw = int(batch["gh"]), int(batch["gw"])
    lh, lw = int(batch["lat_h"]), int(batch["lat_w"])
    t_vec = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
    x_t = (1.0 - float(t_val)) * x0 + float(t_val) * eps
    v_target = eps - x0
    x_tok, _, _ = _patchify_4d(x_t, 2)
    vt_tok, _, _ = _patchify_4d(v_target, 2)
    sw = batch["spatial_weight"].float()  # [B, N, 1]

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    uc = uncond_emb[0:1].expand(B, -1, -1).to(device=device, dtype=cond_dt)
    um = uncond_mask[0:1].expand(B, -1).to(device=device)
    pc = batch["cond"].to(device=device, dtype=cond_dt)
    pm = batch["cmask"].to(device=device)

    def _enc_sc(depth: str, *, lvl: int, facet_only: bool = False, shuffle: bool = False):
        se = batch[f"sec_{depth}_embs"].to(device=device, dtype=cond_dt)
        sr = batch[f"sec_{depth}_roles"].to(device=device)
        sf = batch[f"sec_{depth}_facets"].to(device=device)
        sp = batch[f"sec_{depth}_provs"].to(device=device)
        sv = batch[f"sec_{depth}_valid"].to(device=device)
        if shuffle and B > 1:
            perm = torch.roll(torch.arange(B, device=device), shifts=1)
            se, sr, sf, sp, sv = se[perm], sr[perm], sf[perm], sp[perm], sv[perm]
        fo_m = torch.ones((B,), device=device, dtype=torch.bool) if facet_only else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            so = dit.scene_encoder(se, sr, sf, sp, sv, reasoning_level=lvl, facet_only_mask=fo_m)
        return so.scene_tokens, so.scene_mask, so.scene_global

    # Optional temporary hooks for surgical ablations
    tmp_handles: List[Any] = []
    try:
        c_in, m_in = pc, pm
        sc_t = None
        sc_scale = 0.0
        sf_scale: Optional[float] = None
        cb_scale = 1.0
        u_in = None
        cm_in = None
        loose_in: Any = 0.0
        act_in = None
        coop_scale = 0.0
        ret_3d = False

        if mode == "full_text_scene_3d_coop":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            u_in = batch["u_gt"]
            cm_in = batch["cm_in"]
            loose_in = torch.zeros((B,), device=device)
            act_in = torch.ones((B,), device=device)
            coop_scale = 1.0
            ret_3d = True
        elif mode == "t2i_scenedoc_deep":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            ret_3d = True
        elif mode == "t2i_bare_text":
            ret_3d = True
        elif mode == "scenedoc_only_no_text":
            c_in, m_in = uc, um
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
        elif mode == "scenedoc_lvl1_quick":
            sc_t = _enc_sc("quick", lvl=1)
            sc_scale = 1.0
        elif mode == "scenedoc_lvl2_medium":
            sc_t = _enc_sc("medium", lvl=2)
            sc_scale = 1.0
        elif mode == "scenedoc_facet_only":
            sc_t = _enc_sc("deep", lvl=3, facet_only=True)
            sc_scale = 1.0
        elif mode == "scenedoc_shuffled_wrong":
            sc_t = _enc_sc("deep", lvl=3, shuffle=True)
            sc_scale = 1.0
        elif mode == "scenedoc_no_global_ada":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            for sc_m in dit.scene_conditioners.values():
                tmp_handles.append(sc_m.global_ada.register_forward_hook(lambda _m, _a, o: torch.zeros_like(o)))
        elif mode == "scenedoc_no_xattn":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            for sc_m in dit.scene_conditioners.values():
                tmp_handles.append(sc_m.out_proj.register_forward_hook(lambda _m, _a, o: torch.zeros_like(o)))
        elif mode == "scenedoc_no_bridge_fuser":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            sf_scale = 0.0
        elif mode == "cond_bridge_off":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            cb_scale = 0.0
        elif mode == "3d_on_no_coop":
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            u_in = batch["u_gt"]
            cm_in = batch["cm_in"]
            loose_in = torch.zeros((B,), device=device)
            act_in = torch.ones((B,), device=device)
            coop_scale = 0.0
        elif mode in ("blind_self_3d_feedback_l60", "blind_self_3d_feedback_l40"):
            # Pass 1: blind T2I SceneDoc -> read CoreSubPredictor3DHead from L12!
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, p3d_blind, _ = dit.forward_with_imprint3d(
                    x_tok, t_vec, gh, gw,
                    cond=c_in, cond_valid_mask=m_in,
                    scene_cond=sc_t[0], scene_valid_mask=sc_t[1], scene_global=sc_t[2],
                    scene_scale=1.0,
                    imprint3d_undertone=None,
                    scene_blob_coop_scale=0.0,
                    return_imprint3d_pred=True,
                    return_imprint3d_writes=False,
                )
            u_in, cm_in = synthesize_blind_3d_undertone_batch(p3d_blind, lat_h=lh, lat_w=lw)
            lval = 0.60 if mode.endswith("l60") else 0.40
            loose_in = torch.full((B,), lval, device=device)
            act_in = torch.ones((B,), device=device)
            coop_scale = 1.0
            ret_3d = True
        elif mode.startswith("skip_L"):
            # e.g. skip_L0_5 -> bypass those blocks cleanly
            sc_t = _enc_sc("deep", lvl=3)
            sc_scale = 1.0
            lo_s, hi_s = mode.replace("skip_L", "").split("_")
            lo_i, hi_i = int(lo_s), int(hi_s)
            for bi in range(lo_i, hi_i + 1):
                tmp_handles.append(dit.blocks[bi].register_forward_hook(lambda _m, a, o: (a[0], o[1]) if isinstance(o, tuple) else a[0]))
        else:
            raise ValueError(f"Unknown ablation mode: {mode!r}")

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            v_pred, pred_3d, _ = dit.forward_with_imprint3d(
                x_tok, t_vec, gh, gw,
                cond=c_in, cond_valid_mask=m_in,
                scene_cond=(sc_t[0] if sc_t is not None else None),
                scene_valid_mask=(sc_t[1] if sc_t is not None else None),
                scene_global=(sc_t[2] if sc_t is not None else None),
                scene_scale=sc_scale,
                cond_bridge_scale=cb_scale,
                scene_fusion_scale=sf_scale,
                imprint3d_undertone=u_in,
                imprint3d_looseness=loose_in,
                imprint3d_active_mask=act_in,
                imprint3d_token_cluster_map=cm_in,
                scene_blob_coop_scale=coop_scale,
                return_imprint3d_pred=ret_3d,
                return_imprint3d_writes=False,
            )
    finally:
        for h in tmp_handles:
            h.remove()

    vf = v_pred.float()
    sq = (vf - vt_tok).pow(2)
    mse = float(sq.mean().item())
    roi_mse = float((sq * sw).mean().item() / max(float(sw.mean().item()), 1e-8))
    r3d = None
    if pred_3d is not None and "depth_inv" in pred_3d:
        gt_d = ((batch["u_gt"][:, 0:1].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        r3d = round(detrended_pearson_r(pred_3d["depth_inv"], gt_d), 5)
    return {"mse": mse, "roi_mse": roi_mse, "v_pred": vf, "r_detrend": r3d}


# --------------------------------------------------------------------------- Phase A1: Full 674-Tensor Spectral & Drift Census

@torch.no_grad()
def run_phase_a1_spectral_census(
    dit: nn.Module,
    *,
    polished_ckpt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    from safetensors import safe_open

    pol_sd: Dict[str, torch.Tensor] = {}
    if polished_ckpt_path is not None and polished_ckpt_path.is_file():
        with safe_open(str(polished_ckpt_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                pol_sd[k.replace("_orig_mod.", "").removeprefix("model.")] = f.get_tensor(k)
        print(f"  [A1] Loaded v2-polished drift baseline ({len(pol_sd)} tensors) from {polished_ckpt_path}", flush=True)

    by_group: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    flatlined_flags: List[Dict[str, Any]] = []
    drift_by_group: Dict[str, List[float]] = collections.defaultdict(list)
    total_params = 0

    for raw_name, p in dit.named_parameters():
        name = raw_name.replace("_orig_mod.", "").removeprefix("model.")
        grp = component_group_of(name)
        total_params += int(p.numel())
        pf = p.detach().float()
        frob = float(pf.norm().item())
        drift_rel = None
        if name in pol_sd and tuple(pol_sd[name].shape) == tuple(pf.shape):
            p0 = pol_sd[name].float().to(pf.device)
            drift_rel = float((pf - p0).norm().item() / max(float(p0.norm().item()), 1e-12))
            drift_by_group[grp].append(drift_rel)

        entry: Dict[str, Any] = {
            "name": name,
            "numel": int(p.numel()),
            "frob": round(frob, 6),
            "abs_max": round(float(pf.abs().max().item()), 6),
            "drift_vs_v2_polished": round(drift_rel, 6) if drift_rel is not None else None,
        }
        if pf.ndim == 2 and min(pf.shape) >= 2:
            st = svd_matrix_stats(pf)
            entry.update(st)
            if st["dead_out_rows"] > 0 or st["frob"] < 1e-4 or st["erank_frac"] < 0.08:
                flatlined_flags.append({"name": name, "group": grp, **{k: st[k] for k in ("shape", "frob", "erank", "erank_frac", "dead_out_rows", "near_zero_frac")}})
        else:
            entry["mean"] = round(float(pf.mean().item()), 6)
            entry["std"] = round(float(pf.std().item()), 6) if pf.numel() > 1 else 0.0
            if frob < 1e-4:
                flatlined_flags.append({"name": name, "group": grp, "shape": list(pf.shape), "frob": round(frob, 6)})
        by_group[grp].append(entry)

    # Special architectural gate / organ probes
    find_gains = [
        round(float((blk.find_attn.find_gain.detach().float() - 8.0).abs().max().item()), 7)
        for blk in dit.blocks if blk.find_attn is not None
    ]
    chord_alphas = [
        round(float(blk.chord_alpha.detach().float().mean().item()), 5)
        for blk in dit.blocks if getattr(blk, "chord_alpha", None) is not None
    ]
    sc_enc = dit.scene_encoder
    le = sc_enc.level_emb.weight.detach().float()
    le_cos = []
    for i in range(int(le.shape[0])):
        row = []
        for j in range(int(le.shape[0])):
            row.append(round(cosine_sim_flat(le[i], le[j]), 5))
        le_cos.append(row)
    fq = sc_enc.facet_query_emb.detach().float().unsqueeze(0)
    pent_vol = float(sc_enc.facet_simplex_volume(fq).item())

    group_summary: Dict[str, Any] = {}
    for grp, items in sorted(by_group.items()):
        mats = [x for x in items if "erank" in x]
        group_summary[grp] = {
            "n_tensors": len(items),
            "params_m": round(sum(x["numel"] for x in items) / 1e6, 3),
            "mean_frob": round(float(np.mean([x["frob"] for x in items])), 4),
            "mean_erank_frac": round(float(np.mean([x["erank_frac"] for x in mats])), 4) if mats else None,
            "min_erank_frac": round(float(np.min([x["erank_frac"] for x in mats])), 4) if mats else None,
            "mean_cond_99": round(float(np.mean([x["cond_99"] for x in mats])), 2) if mats else None,
            "total_dead_out_rows": int(sum(x["dead_out_rows"] for x in mats)),
            "mean_drift_vs_v2_polished": round(float(np.mean(drift_by_group[grp])), 5) if drift_by_group[grp] else None,
            "max_drift_vs_v2_polished": round(float(np.max(drift_by_group[grp])), 5) if drift_by_group[grp] else None,
        }

    return {
        "total_params": total_params,
        "group_summary": group_summary,
        "special_organs": {
            "find_gain_max_abs_diff_from_init_8": find_gains,
            "find_gain_completely_dead": all(v < 1e-6 for v in find_gains),
            "chord_alpha_means_even_layers": chord_alphas,
            "scene_level_emb_norms": [round(float(le[i].norm().item()), 5) for i in range(int(le.shape[0]))],
            "scene_level_emb_cosine_matrix": le_cos,
            "scene_level_facet_gate": [[round(float(v), 5) for v in row] for row in sc_enc.level_facet_gate.detach().float().tolist()],
            "scene_prov_gate": [round(float(v), 5) for v in sc_enc.prov_gate.detach().float().tolist()],
            "scene_pentachoron_simplex_volume": round(pent_vol, 6),
        },
        "flatlined_or_lowrank_flags": flatlined_flags[:60],
        "flatlined_flag_count": len(flatlined_flags),
    }


# --------------------------------------------------------------------------- Phase A3: Primary Gradient-Rank, Task/t Collisions & Base Subspace Overlap

def run_phase_a3_gradient_collisions(
    dit: Any,
    task_batches: Mapping[str, List[Dict[str, Any]]],
    *,
    t_regimes: Sequence[Tuple[str, float]],
    device: torch.device,
) -> Dict[str, Any]:
    """Measure exact per-component gradient eRank, Law-D NS_8 bf16/fp16 parity, TaskxTask & txT cosine collisions,
    and base-subspace projection energy fractions (`joint / left / right / pure_complement`)."""
    from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d

    # Select representative layers across early/mid/late depths + every major organ for crisp tractable SVD/cosine stats!
    tracked_groups = (
        "blocks.self_attn.qkv",
        "blocks.self_attn.proj",
        "blocks.find_attn",
        "blocks.mlp.w1",
        "blocks.mlp.w2",
        "blocks.ada_ln",
        "scene_conditioners.xattn",
        "scene_conditioners.global_ada",
        "scene_encoder",
        "cond_bridge.backbone",
        "cond_bridge.scene_fusers",
        "imprint3d_injectors",
        "scene_blob_bridge.s2b",
        "scene_blob_bridge.b2s",
        "io_head",
    )
    probe_layer_indices = {1, 6, 12, 18, 22, 23}
    svd_probe_params: Dict[str, Tuple[str, torch.nn.Parameter]] = {}
    for name, p in dit.named_parameters():
        p.requires_grad_(True)
        grp = component_group_of(name)
        if p.ndim == 2 and min(p.shape) >= 64:
            bi = block_index_of(name)
            if bi is None or bi in probe_layer_indices:
                if grp in (
                    "blocks.self_attn.qkv", "blocks.self_attn.proj", "blocks.find_attn",
                    "blocks.mlp.w1", "blocks.mlp.w2", "scene_conditioners.xattn",
                ):
                    if name.endswith(".weight") and len(svd_probe_params) < 42:
                        svd_probe_params[name] = (grp, p)

    # Precompute W_0 top-55% and top-75% bases on CPU for exact gradient-subspace overlap
    bases_55: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    bases_75: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for pname, (_grp, p) in svd_probe_params.items():
        u55, v55, _, _ = top_energy_basis(p.data, 0.55)
        u75, v75, _, _ = top_energy_basis(p.data, 0.75)
        bases_55[pname] = (u55, v55)
        bases_75[pname] = (u75, v75)

    # Store flattened per-group gradient vectors on CPU for TaskxTask and TimestepxTimestep collision cosines
    grad_vecs: Dict[Tuple[str, str], Dict[str, torch.Tensor]] = {}
    grad_norms: Dict[str, Dict[str, Dict[str, float]]] = collections.defaultdict(lambda: collections.defaultdict(dict))
    grad_rank_records: List[Dict[str, Any]] = []
    subspace_overlap_agg: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))

    dit.eval()
    dit.set_gradient_checkpointing(True, every=1)
    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    try:
      for t_name, t_val in t_regimes:
        for task_name, b_list in task_batches.items():
            dit.zero_grad(set_to_none=True)
            b = b_list[0]
            x0 = b["x0"].float()
            B = int(x0.shape[0])
            gh, gw = int(b["gh"]), int(b["gw"])
            g_cpu = torch.Generator(device="cpu").manual_seed(5150 + abs(hash(task_name)) % 997)
            eps = torch.randn(x0.shape, generator=g_cpu, dtype=torch.float32).to(device)
            t_vec = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            x_t = (1.0 - float(t_val)) * x0 + float(t_val) * eps
            v_target = eps - x0
            x_tok, _, _ = _patchify_4d(x_t, 2)
            vt_tok, _, _ = _patchify_4d(v_target, 2)
            sw = b["spatial_weight"].float()

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                so = dit.scene_encoder(
                    b["sec_deep_embs"].to(device=device, dtype=cond_dt),
                    b["sec_deep_roles"].to(device=device),
                    b["sec_deep_facets"].to(device=device),
                    b["sec_deep_provs"].to(device=device),
                    b["sec_deep_valid"].to(device=device),
                    reasoning_level=3,
                )
                v_pred, pred_3d, _ = dit.forward_with_imprint3d(
                    x_tok, t_vec, gh, gw,
                    cond=b["cond"].to(device=device, dtype=cond_dt),
                    cond_valid_mask=b["cmask"].to(device=device),
                    scene_cond=so.scene_tokens,
                    scene_valid_mask=so.scene_mask,
                    scene_global=so.scene_global,
                    scene_scale=1.0,
                    imprint3d_undertone=b["u_gt"],
                    imprint3d_looseness=torch.zeros((B,), device=device),
                    imprint3d_active_mask=torch.ones((B,), device=device),
                    imprint3d_token_cluster_map=b["cm_in"],
                    scene_blob_coop_scale=1.0,
                    return_imprint3d_pred=True,
                    return_imprint3d_writes=False,
                )
                loss = ((v_pred.float() - vt_tok).pow(2) * sw).mean()
            loss.backward()

            # Collect per-group gradient norm and compact deterministic random-projected or full sketch for cosine
            g_by_grp: Dict[str, List[torch.Tensor]] = collections.defaultdict(list)
            for name, p in dit.named_parameters():
                grp = component_group_of(name)
                if grp not in tracked_groups:
                    continue
                if p.grad is None:
                    continue
                gf = p.grad.detach().float()
                # Subsample large groups deterministically (stride so total vector <= 250k floats/group -> fast exact cosines)
                flat = gf.reshape(-1)
                stride = max(1, int(flat.numel() // 16384))
                g_by_grp[grp].append(flat[::stride].cpu())

            vec_map: Dict[str, torch.Tensor] = {}
            for grp, parts in g_by_grp.items():
                v = torch.cat(parts, dim=0)
                vec_map[grp] = v
                grad_norms[t_name][task_name][grp] = round(float(v.norm().item()), 6)
            grad_vecs[(t_name, task_name)] = vec_map

            # Measure exact gradient rank + W_0 subspace overlap on probe layers
            for pname, (grp, p) in svd_probe_params.items():
                if p.grad is None:
                    continue
                gf = p.grad.detach().float()
                if float(gf.norm().item()) < 1e-12:
                    continue
                st = svd_matrix_stats(gf)
                u55, v55 = bases_55[pname]
                u75, v75 = bases_75[pname]
                lk55 = one_sided_and_joint_leaks(gf, u55, v55)
                lk75 = one_sided_and_joint_leaks(gf, u75, v75)
                subspace_overlap_agg[f"{grp}|e55"]["joint"].append(lk55["joint_leak_norm"])
                subspace_overlap_agg[f"{grp}|e55"]["left"].append(lk55["left_leak_norm"])
                subspace_overlap_agg[f"{grp}|e55"]["right"].append(lk55["right_leak_norm"])
                subspace_overlap_agg[f"{grp}|e55"]["comp"].append(lk55["pure_complement_frac"])
                subspace_overlap_agg[f"{grp}|e75"]["joint"].append(lk75["joint_leak_norm"])
                subspace_overlap_agg[f"{grp}|e75"]["left"].append(lk75["left_leak_norm"])
                subspace_overlap_agg[f"{grp}|e75"]["right"].append(lk75["right_leak_norm"])
                subspace_overlap_agg[f"{grp}|e75"]["comp"].append(lk75["pure_complement_frac"])
                if task_name in ("v21_synth_hands_apache", "v21_synth_fullbody_poses_apache", "core_v2_holdout"):
                    grad_rank_records.append({
                        "t": t_name, "task": task_name, "group": grp, "layer": pname,
                        "erank": st["erank"], "erank_frac": st["erank_frac"], "cond_99": st["cond_99"],
                        "e55_comp_frac": round(lk55["pure_complement_frac"], 4),
                        "e75_comp_frac": round(lk75["pure_complement_frac"], 4),
                    })

            dit.zero_grad(set_to_none=True)
    finally:
        dit.set_gradient_checkpointing(False)
        for p in dit.parameters():
            p.requires_grad_(False)

    # Compute 6x6 Task x Task collision matrices per (t_name, grp) and aggregated across groups
    tasks = list(task_batches.keys())
    task_collisions_by_t_grp: Dict[str, Dict[str, Dict[str, float]]] = collections.defaultdict(lambda: collections.defaultdict(dict))
    for t_name, _ in t_regimes:
        for grp in tracked_groups:
            for i, ta in enumerate(tasks):
                va = grad_vecs.get((t_name, ta), {}).get(grp)
                if va is None:
                    continue
                for tb in tasks[i + 1:]:
                    vb = grad_vecs.get((t_name, tb), {}).get(grp)
                    if vb is None:
                        continue
                    task_collisions_by_t_grp[t_name][grp][f"{ta}__vs__{tb}"] = round(cosine_sim_flat(va, vb), 5)

    # Compute 3x3 Timestep x Timestep collision matrices (HIGH vs MID vs LOW) per (task, grp)
    t_names = [tn for tn, _ in t_regimes]
    t_collisions: Dict[str, Dict[str, Dict[str, float]]] = collections.defaultdict(lambda: collections.defaultdict(dict))
    for task_name in tasks:
        for grp in tracked_groups:
            for i, ta in enumerate(t_names):
                va = grad_vecs.get((ta, task_name), {}).get(grp)
                if va is None:
                    continue
                for tb in t_names[i + 1:]:
                    vb = grad_vecs.get((tb, task_name), {}).get(grp)
                    if vb is None:
                        continue
                    t_collisions[task_name][grp][f"{ta}_vs_{tb}"] = round(cosine_sim_flat(va, vb), 5)

    # Law-D NS_8 bf16 vs fp16 nullspace-noise probe on a genuine hands fine-tuning gradient
    law_d_probe: Dict[str, Any] = {}
    try:
        import geolip_svd_triton.dispatch as svd_disp
        # Recompute 1 hands MID_t gradient on mid-block w1.weight for exact Law-D check
        probe_blk_idx = min(12, len(dit.blocks) - 1)
        p_test = dit.blocks[probe_blk_idx].w1.weight
        p_test.requires_grad_(True)
        dit.zero_grad(set_to_none=True)
        b = task_batches.get("v21_synth_hands_apache", next(iter(task_batches.values())))[0]
        x0 = b["x0"].float()
        B = int(x0.shape[0])
        gh, gw = int(b["gh"]), int(b["gw"])
        eps = torch.randn(x0.shape, generator=torch.Generator("cpu").manual_seed(777)).to(device)
        t_vec = torch.full((B,), 0.50, device=device)
        x_tok, _, _ = _patchify_4d(0.5 * x0 + 0.5 * eps, 2)
        vt_tok, _, _ = _patchify_4d(eps - x0, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            v_p, _, _ = dit.forward_with_imprint3d(
                x_tok, t_vec, gh, gw,
                cond=b["cond"].to(device=device, dtype=cond_dt),
                cond_valid_mask=b["cmask"].to(device=device),
                scene_scale=0.0, imprint3d_undertone=None, scene_blob_coop_scale=0.0,
            )
            loss = ((v_p.float() - vt_tok).pow(2) * b["spatial_weight"].float()).mean()
        loss.backward()
        G = p_test.grad.detach().float().unsqueeze(0)  # [1, M, N]
        p_test.requires_grad_(False)
        dit.zero_grad(set_to_none=True)
        M, N = int(G.shape[1]), int(G.shape[2])
        adj = 0.2 * math.sqrt(max(M, N))
        st_g = svd_matrix_stats(G[0])
        with torch.no_grad():
            U_g, S_g, Vh_g = torch.linalg.svd(G[0].double(), full_matrices=False)
            eff_mask = S_g > (S_g[0] * 1e-3)
            true_polar = (U_g[:, eff_mask] @ Vh_g[eff_mask, :]).float()
            true_rms = float((true_polar * adj).pow(2).mean().sqrt().item())
            law_d_probe = {
                "probe_layer": f"blocks.{probe_blk_idx}.w1.weight",
                "grad_erank": st_g["erank"],
                "grad_erank_frac": st_g["erank_frac"],
                "true_polar_match_rms": round(true_rms, 5),
                "forced_target_rms_0_2_inflation": round(0.2 / max(true_rms, 1e-6), 3),
            }
            for tag, steps_n, dt_c, s8 in [
                ("ns5_bf16_match_rms", 5, torch.bfloat16, False),
                ("ns8_bf16_match_rms", 8, torch.bfloat16, False),
                ("ns8_fp16_match_rms", 8, torch.float16, False),
                ("ns7_s8_fp16_forced_0_2", 7, torch.float16, True),
            ]:
                q = svd_disp.newton_schulz_polar(
                    G, steps=steps_n, compute_dtype=dt_c, schatten8_norm=s8,
                    use_triton_ops=(device.type == "cuda"),
                    target_rms=(0.2 if "forced" in tag else None),
                )[0].float()
                if "forced" not in tag:
                    q = q * adj
                q_rms = float(q.pow(2).mean().sqrt().item())
                law_d_probe[tag] = {
                    "step_rms": round(q_rms, 5),
                    "ratio_vs_true": round(q_rms / max(true_rms, 1e-6), 3),
                }
    except Exception as exc:
        law_d_probe["error"] = str(exc)

    subspace_summary = {
        k: {m: round(float(np.mean(vs)), 4) for m, vs in mdict.items()}
        for k, mdict in sorted(subspace_overlap_agg.items())
    }
    return {
        "grad_norms": {t: dict(v) for t, v in grad_norms.items()},
        "subspace_overlap_by_group": subspace_summary,
        "task_collisions_by_t_group": {t: dict(v) for t, v in task_collisions_by_t_grp.items()},
        "timestep_collisions_by_task_group": {tk: dict(v) for tk, v in t_collisions.items()},
        "grad_rank_samples": grad_rank_records[:90],
        "law_d_nullspace_probe": law_d_probe,
        "_grad_vecs_mem": grad_vecs,  # kept in-memory for Phase B3 alignment check, stripped before JSON write!
    }


# --------------------------------------------------------------------------- Visual Intervention Sheets (A4 & B4)

FLAGSHIP_12_IDS = (
    "s3_04_palm_photo",
    "s3_07_pinch_photo",
    "s3_11_grasp_anime",
    "s3_22_reach_photo",
    "s5_08_wheelchair",
    "s5_09_prosthetic",
    "s5_15_contrapposto",
    "s5_16_crosslegged",
    "s5_26_crouching",
    "s6_07_swap1_a",
    "s7b_hands_open__composite_deep",
    "s8_01_petbus_sq",
)


def _render_grid_sheet(
    rows_imgs: Sequence[Tuple[str, Sequence[Image.Image]]],
    col_labels: Sequence[str],
    title: str,
    out_path: Path,
    *,
    tile_px: int = 256,
) -> None:
    n_rows = len(rows_imgs)
    n_cols = len(col_labels)
    pad, hdr, lbl_w, col_h = 6, 36, 150, 24
    W = lbl_w + n_cols * (tile_px + pad) + pad
    H = hdr + col_h + n_rows * (tile_px + pad) + pad
    cv = Image.new("RGB", (W, H), (14, 16, 20))
    dr = ImageDraw.Draw(cv)
    dr.text((12, 10), title, fill=(240, 244, 255))
    for ci, cl in enumerate(col_labels):
        x = lbl_w + pad + ci * (tile_px + pad)
        dr.text((x + 4, hdr + 4), cl[:32], fill=(165, 220, 255))
    for ri, (rname, imgs) in enumerate(rows_imgs):
        y = hdr + col_h + ri * (tile_px + pad)
        dr.text((8, y + tile_px // 2 - 6), rname[:20], fill=(225, 232, 242))
        for ci, im in enumerate(imgs):
            x = lbl_w + pad + ci * (tile_px + pad)
            th = ImageOps.contain(im.convert("RGB"), (tile_px, tile_px), method=Image.Resampling.LANCZOS)
            cv.paste(th, (x + (tile_px - th.width) // 2, y + (tile_px - th.height) // 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv.save(out_path, format="PNG")
    print(f"  [SHEET] Saved {out_path} ({W}x{H})", flush=True)


@torch.no_grad()
def _sample_with_custom_intervention(
    dit: Any,
    *,
    lat_h: int,
    lat_w: int,
    cond: torch.Tensor,
    cmask: torch.Tensor,
    uncond: torch.Tensor,
    umask: torch.Tensor,
    scene_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mode: str,
    seed: int,
    steps: int = 20,
    shift: float = 3.0,
    cfg_scale: float = 4.0,
    step_callback: Optional[Any] = None,
    device: torch.device,
) -> torch.Tensor:
    """Clean 20-step DPM-Solver++ 2M sampler supporting causal component interventions (no zero-compute bug!)."""
    from geofractal.model.unified_flow_dit import apply_reasoning_strength_guidance
    from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d

    B = int(cond.shape[0])
    gh, gw = lat_h // 2, lat_w // 2
    g = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn((B, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)

    u_grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    t_grid = (shift * u_grid) / (1.0 + (shift - 1.0) * u_grid)

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    uc = uncond.expand(B, -1, -1).to(device=device, dtype=cond_dt)
    um = umask.expand(B, -1).to(device=device)
    pc = cond.to(device=device, dtype=cond_dt)
    pm = cmask.to(device=device)

    blind_u: Optional[torch.Tensor] = None
    blind_cm: Optional[torch.Tensor] = None
    prev_x0: Optional[torch.Tensor] = None
    prev_h: Optional[float] = None

    for i in range(steps):
        t_cur = float(t_grid[i].item())
        t_nxt = float(t_grid[i + 1].item())
        if step_callback is not None:
            step_callback(t_cur)
        t_vec = torch.full((B,), t_cur, device=device, dtype=torch.float32)
        x_tok, _, _ = _patchify_4d(x, 2)

        cb_s = 0.0 if mode == "cond_bridge_off" else 1.0
        use_sc = scene_tuple is not None and mode in ("scenedoc_deep", "scenedoc_high_mid_only", "blind_3d_self_feedback", "cond_bridge_off")
        sc_s = 1.0 if use_sc else 0.0
        if mode == "scenedoc_high_mid_only" and t_cur < 0.35:
            sc_s = 0.0

        capture_3d = (mode == "blind_3d_self_feedback") and (blind_u is None) and (t_cur <= 0.70)
        use_3d_now = (mode == "blind_3d_self_feedback") and (blind_u is not None)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            vp, p3d, _ = dit.forward_with_imprint3d(
                x_tok, t_vec, gh, gw,
                cond=pc, cond_valid_mask=pm,
                scene_cond=(scene_tuple[0] if sc_s > 0.0 else None),
                scene_valid_mask=(scene_tuple[1] if sc_s > 0.0 else None),
                scene_global=(scene_tuple[2] if sc_s > 0.0 else None),
                scene_scale=sc_s,
                cond_bridge_scale=cb_s,
                imprint3d_undertone=(blind_u if use_3d_now else None),
                imprint3d_looseness=(torch.full((B,), 0.60, device=device) if use_3d_now else 0.0),
                imprint3d_active_mask=(torch.ones((B,), device=device) if use_3d_now else None),
                imprint3d_token_cluster_map=(blind_cm if use_3d_now else None),
                scene_blob_coop_scale=(1.0 if (use_3d_now and sc_s > 0.0) else 0.0),
                return_imprint3d_pred=capture_3d,
                return_imprint3d_writes=False,
            )
            vu, _, _ = dit.forward_with_imprint3d(
                x_tok, t_vec, gh, gw,
                cond=uc, cond_valid_mask=um,
                scene_scale=0.0, cond_bridge_scale=cb_s,
                imprint3d_undertone=None, scene_blob_coop_scale=0.0,
                return_imprint3d_pred=False, return_imprint3d_writes=False,
            )

        if capture_3d and p3d is not None:
            blind_u, blind_cm = synthesize_blind_3d_undertone_batch(p3d, lat_h=lat_h, lat_w=lat_w)

        v_comb = apply_reasoning_strength_guidance(
            vp.float(), v_uncond=vu.float(), x_t=x_tok, t=t_cur,
            text_scale=cfg_scale, guidance_mode="apg", apg_eta=0.35, apg_norm_cap=2.5,
        )
        v_4d = _unpatchify_4d(v_comb, gh, gw, 32, 2)
        x0_hat = x - t_cur * v_4d
        if prev_x0 is None or i == steps - 1 or t_nxt <= 1e-6:
            x = (1.0 - t_nxt) * x0_hat + t_nxt * (x0_hat + v_4d)
        else:
            lam_c = math.log(max(1.0 - t_cur, 1e-6) / max(t_cur, 1e-6))
            lam_n = math.log(max(1.0 - t_nxt, 1e-6) / max(t_nxt, 1e-6))
            h_cur = lam_n - lam_c
            r_h = prev_h / max(h_cur, 1e-6) if prev_h is not None else 1.0
            d0 = x0_hat + (0.5 / max(r_h, 1e-4)) * (x0_hat - prev_x0)
            ratio = t_nxt / max(t_cur, 1e-6)
            x = ratio * x + (1.0 - ratio) * d0
            prev_h = h_cur
        prev_x0 = x0_hat
        if prev_h is None and i < steps - 1:
            lam_c = math.log(max(1.0 - t_cur, 1e-6) / max(t_cur, 1e-6))
            lam_n = math.log(max(1.0 - t_nxt, 1e-6) / max(t_nxt, 1e-6))
            prev_h = lam_n - lam_c
    return x


# --------------------------------------------------------------------------- Phase B: OP-LoRA Differentiated Pathways & Collisions

def _filter_adapter_layers(
    raw_layers: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    meta: Mapping[str, str],
    predicate: Any,
    scale_override: float = 1.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    from lucia_flow_exp.chicken_run.svd_oplora import _adapter_base_scale

    out_sd: Dict[str, torch.Tensor] = {}
    first_A: Optional[torch.Tensor] = None
    for lname, (B, A) in raw_layers.items():
        if first_A is None:
            first_A = A
        if predicate(lname):
            out_sd[f"{lname}.lora_B"] = B
            out_sd[f"{lname}.lora_A"] = A
    new_meta = dict(meta)
    base_s = _adapter_base_scale(meta, first_A) if first_A is not None else 1.0
    new_meta["scale"] = str(base_s * float(scale_override))
    return out_sd, new_meta


@torch.no_grad()
def run_phase_b_oplora_audit(
    dit: Any,
    *,
    base_ckpt_sha: str,
    adapter_paths: Mapping[str, Path],
    task_batches: Mapping[str, List[Dict[str, Any]]],
    t_regimes: Sequence[Tuple[str, float]],
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    phase_a_grad_vecs: Optional[Mapping[Tuple[str, str], Mapping[str, torch.Tensor]]],
    device: torch.device,
) -> Dict[str, Any]:
    from lucia_flow_exp.chicken_run.svd_oplora import (
        OPLoRAStackManager,
        _adapter_base_scale,
        _parse_adapter_layers,
        load_oplora_adapter,
    )

    param_map = {n.replace("_orig_mod.", "").removeprefix("model."): p for n, p in dit.named_parameters()}
    loaded_arms: Dict[str, Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, str]]] = {}
    for arm_name, apath in adapter_paths.items():
        if not apath.is_file():
            print(f"  [B WARN] Missing adapter {arm_name}: {apath}", flush=True)
            continue
        sd, meta = load_oplora_adapter(apath, device="cpu")
        parent_sha = str(meta.get("parent_ckpt_sha256") or "").strip()
        if parent_sha and parent_sha != base_ckpt_sha:
            raise RuntimeError(f"Parent SHA256 mismatch for {arm_name}: {parent_sha} != {base_ckpt_sha}")
        loaded_arms[arm_name] = (_parse_adapter_layers(sd), meta)
        print(f"  [B1] Loaded {arm_name} ({len(loaded_arms[arm_name][0])} layers, e={meta.get('energy_threshold')}, parent_ok={parent_sha == base_ckpt_sha})", flush=True)

    # ---- B1: Exact One-Sided + Joint Leak, FP32 Readback, & Intruder Dimensions ----
    b1_arms: Dict[str, Any] = {}
    arm_dws_cpu: Dict[str, Dict[str, torch.Tensor]] = {}
    # Cache W_0 SVDs by (layer_name, e_thr) to avoid recomputing
    svd_cache: Dict[Tuple[str, float], Tuple[torch.Tensor, torch.Tensor, int]] = {}

    for arm_name, (layers, meta) in loaded_arms.items():
        e_thr = float(meta.get("energy_threshold") or 0.55)
        leaks_standalone: Dict[str, List[float]] = collections.defaultdict(list)
        leaks_fp32_readback: Dict[str, List[float]] = collections.defaultdict(list)
        rel_dw_by_group: Dict[str, List[float]] = collections.defaultdict(list)
        intruder_list: List[Dict[str, Any]] = []
        dws_this: Dict[str, torch.Tensor] = {}

        for lname, (B_t, A_t) in sorted(layers.items()):
            w0 = param_map[f"{lname}.weight"].detach().cpu().float()
            sc = _adapter_base_scale(meta, A_t)
            dw64 = sc * (B_t.to(torch.float64) @ A_t.to(torch.float64))
            dws_this[lname] = dw64.float()
            # Post-cast FP32 stored-delta readback (per bmo 20261227T155900Z!)
            w_merged_fp32 = (w0.double() + dw64).float()
            dw_readback = w_merged_fp32.double() - w0.double()

            ck = (lname, round(e_thr, 3))
            if ck not in svd_cache:
                uk, vk, k_p, _ = top_energy_basis(w0, e_thr)
                svd_cache[ck] = (uk, vk, k_p)
            uk, vk, _ = svd_cache[ck]

            lk_s = one_sided_and_joint_leaks(dw64, uk, vk)
            lk_r = one_sided_and_joint_leaks(dw_readback, uk, vk)
            for mk in ("joint_leak_norm", "left_leak_norm", "right_leak_norm", "pure_complement_frac"):
                leaks_standalone[mk].append(lk_s[mk])
                leaks_fp32_readback[mk].append(lk_r[mk])

            grp = component_group_of(f"{lname}.weight")
            rel_dw = float(dw64.norm().item() / max(float(w0.norm().item()), 1e-12))
            rel_dw_by_group[grp].append(rel_dw)

            # Intruder check on every 4th block + scene_conds (fast & representative)
            bi = block_index_of(lname)
            if bi is None or (bi % 4 == 0) or bi == 23:
                intr = intruder_dimensions_report(w0, dw64.float())
                if intr["intruder_count_top8"] > 0 or intr["sigma1_merged_over_base"] > 1.005:
                    intruder_list.append({"layer": lname, "group": grp, "rel_dw": round(rel_dw, 5), **intr})

        arm_dws_cpu[arm_name] = dws_this
        b1_arms[arm_name] = {
            "energy_threshold": e_thr,
            "n_layers": len(layers),
            "standalone_leak_max": {k: float(max(v)) for k, v in leaks_standalone.items()},
            "standalone_leak_mean": {k: float(np.mean(v)) for k, v in leaks_standalone.items()},
            "fp32_readback_leak_max": {k: float(max(v)) for k, v in leaks_fp32_readback.items()},
            "fp32_readback_leak_mean": {k: float(np.mean(v)) for k, v in leaks_fp32_readback.items()},
            "rel_dw_by_group_mean": {k: round(float(np.mean(v)), 5) for k, v in sorted(rel_dw_by_group.items())},
            "rel_dw_by_group_max": {k: round(float(np.max(v)), 5) for k, v in sorted(rel_dw_by_group.items())},
            "intruder_flagged_layers": sorted(intruder_list, key=lambda x: (-x["intruder_count_top8"], -x["rel_dw"]))[:25],
            "intruder_layer_count": len(intruder_list),
        }

    # ---- B3a: Cross-Arm Subspace Collision Matrix (Arm 3 vs Arm 4 vs Arm 5) ----
    arm_names = sorted(arm_dws_cpu.keys())
    cross_arm_collisions: Dict[str, Dict[str, Any]] = {}
    for i, aa in enumerate(arm_names):
        for ab in arm_names[i + 1:]:
            per_grp: Dict[str, List[Dict[str, float]]] = collections.defaultdict(list)
            for lname in sorted(set(arm_dws_cpu[aa].keys()) & set(arm_dws_cpu[ab].keys())):
                bi = block_index_of(lname)
                if bi is not None and (bi % 4 != 0) and bi != 23:
                    continue
                grp = component_group_of(f"{lname}.weight")
                per_grp[grp].append(grassmann_principal_angles(arm_dws_cpu[aa][lname], arm_dws_cpu[ab][lname]))
            cross_arm_collisions[f"{aa}__vs__{ab}"] = {
                grp: {mk: round(float(np.mean([x[mk] for x in lst])), 5) for mk in lst[0].keys()}
                for grp, lst in sorted(per_grp.items()) if lst
            }

    # ---- B2: Differentiated Pathway Isolation & Parameterized Offset Sweeps on Arm 5 ----
    primary_arm = "arm5" if "arm5" in loaded_arms else arm_names[-1]
    p_layers, p_meta = loaded_arms[primary_arm]
    mgr = OPLoRAStackManager(dit)

    pathway_specs: List[Tuple[str, Any, float]] = [
        ("base_v21_r3", lambda _n: False, 0.0),
        ("full_s0.5", lambda _n: True, 0.5),
        ("full_s1.0", lambda _n: True, 1.0),
        ("full_s1.5", lambda _n: True, 1.5),
        ("self_attn_only", lambda n: n.startswith("blocks.") and (n.endswith(".qkv") or n.endswith(".proj")), 1.0),
        ("mlp_w1_only", lambda n: n.startswith("blocks.") and n.endswith(".w1"), 1.0),
        ("mlp_w2_only", lambda n: n.startswith("blocks.") and n.endswith(".w2"), 1.0),
        ("mlp_both", lambda n: n.startswith("blocks.") and (n.endswith(".w1") or n.endswith(".w2")), 1.0),
        ("scene_cond_only", lambda n: n.startswith("scene_conditioners."), 1.0),
        ("trunk_no_scene", lambda n: n.startswith("blocks."), 1.0),
        ("attn_plus_w1_no_w2", lambda n: n.startswith("blocks.") and (n.endswith(".qkv") or n.endswith(".proj") or n.endswith(".w1")), 1.0),
        ("early_0_7", lambda n: (block_index_of(n) is not None) and (0 <= block_index_of(n) <= 7), 1.0),
        ("mid_8_15", lambda n: (block_index_of(n) is not None) and (8 <= block_index_of(n) <= 15), 1.0),
        ("late_16_23", lambda n: (block_index_of(n) is not None) and (16 <= block_index_of(n) <= 23), 1.0),
    ]

    # Pre-generate matched noise per task so every pathway comparison is bit-exact!
    fixed_eps: Dict[str, torch.Tensor] = {}
    for tk, bl in task_batches.items():
        x0 = bl[0]["x0"]
        fixed_eps[tk] = torch.randn(x0.shape, generator=torch.Generator("cpu").manual_seed(8080 + abs(hash(tk)) % 997)).to(device)

    b2_results: Dict[str, Any] = {}
    base_metrics: Dict[Tuple[str, str], Dict[str, float]] = {}

    for pname, pred, sc in pathway_specs:
        if sc == 0.0:
            mgr.clear()
        else:
            sub_sd, sub_meta = _filter_adapter_layers(p_layers, p_meta, pred, scale_override=sc)
            if sub_sd:
                mgr.set_adapters([((sub_sd, sub_meta), 1.0)])
            else:
                mgr.clear()

        p_res: Dict[str, Dict[str, Any]] = {}
        for t_name, t_val in t_regimes:
            t_map: Dict[str, Any] = {}
            for tk, bl in task_batches.items():
                r = eval_batch_mode(
                    dit, bl[0], t_val=t_val, eps=fixed_eps[tk],
                    uncond_emb=uncond_emb, uncond_mask=uncond_mask,
                    mode="t2i_scenedoc_deep", device=device,
                )
                if pname == "base_v21_r3":
                    base_metrics[(t_name, tk)] = {"mse": r["mse"], "roi_mse": r["roi_mse"], "r_detrend": r["r_detrend"]}
                bm = base_metrics[(t_name, tk)]
                t_map[tk] = {
                    "mse": round(r["mse"], 6),
                    "roi_mse": round(r["roi_mse"], 6),
                    "delta_mse": round(r["mse"] - bm["mse"], 6),
                    "delta_roi_mse": round(r["roi_mse"] - bm["roi_mse"], 6),
                    "r_detrend": r["r_detrend"],
                }
            p_res[t_name] = t_map
        b2_results[pname] = p_res
        print(f"  [B2] Pathway {pname:24s} | MID hands dROI={p_res['MID_t'].get('v21_synth_hands_apache', {}).get('delta_roi_mse')} | LOW hands dROI={p_res['LOW_t'].get('v21_synth_hands_apache', {}).get('delta_roi_mse')} | MID niche dROI={p_res['MID_t'].get('v21_synth_niche_ocr_apache', {}).get('delta_roi_mse')} | holdout dMSE={p_res['MID_t'].get('core_v2_holdout', {}).get('delta_mse')}", flush=True)

    # Differentiated per-component offset grid search (s_attn, s_w1, s_w2, s_scene)
    # Use small clean grid on MID_t + LOW_t hands/poses/niche/holdout to find optimal differentiated parameterization!
    diff_candidates = [
        ("diff_attn1.2_w1_1.2_w2_0.0_sc0.0", 1.2, 1.2, 0.0, 0.0),
        ("diff_attn1.2_w1_1.2_w2_0.5_sc0.0", 1.2, 1.2, 0.5, 0.0),
        ("diff_attn1.0_w1_1.5_w2_0.5_sc0.0", 1.0, 1.5, 0.5, 0.0),
        ("diff_attn1.5_w1_1.0_w2_0.5_sc0.5", 1.5, 1.0, 0.5, 0.5),
        ("diff_attn0.5_w1_1.5_w2_1.0_sc0.0", 0.5, 1.5, 1.0, 0.0),
        ("diff_attn1.0_w1_1.0_w2_1.0_sc-0.5", 1.0, 1.0, 1.0, -0.5),
    ]
    diff_results: Dict[str, Any] = {}
    best_diff_name = "attn_plus_w1_no_w2"
    best_diff_obj = 1e9
    best_diff_scales = (1.0, 1.0, 0.0, 0.0)

    def _apply_4group_scales(sa: float, sw1: float, sw2: float, ssc: float) -> None:
        sd_c: Dict[str, torch.Tensor] = {}
        first_A = next(iter(p_layers.values()))[1] if p_layers else torch.zeros((1, 1))
        base_s = _adapter_base_scale(p_meta, first_A)
        for lname, (B_t, A_t) in p_layers.items():
            if lname.startswith("scene_conditioners."):
                mult = ssc
            elif lname.endswith(".qkv") or lname.endswith(".proj"):
                mult = sa
            elif lname.endswith(".w1"):
                mult = sw1
            elif lname.endswith(".w2"):
                mult = sw2
            else:
                mult = 0.0
            if mult == 0.0:
                continue
            sd_c[f"{lname}.lora_B"] = B_t * float(mult)
            sd_c[f"{lname}.lora_A"] = A_t
        m_c = dict(p_meta)
        m_c["scale"] = str(base_s)
        if sd_c:
            mgr.set_adapters([((sd_c, m_c), 1.0)])
        else:
            mgr.clear()

    for dname, sa, sw1, sw2, ssc in diff_candidates:
        _apply_4group_scales(sa, sw1, sw2, ssc)
        d_map: Dict[str, Any] = {}
        gain_hp = 0.0
        pen_nr = 0.0
        for t_name, t_val in t_regimes:
            d_map[t_name] = {}
            for tk, bl in task_batches.items():
                r = eval_batch_mode(
                    dit, bl[0], t_val=t_val, eps=fixed_eps[tk],
                    uncond_emb=uncond_emb, uncond_mask=uncond_mask,
                    mode="t2i_scenedoc_deep", device=device,
                )
                bm = base_metrics[(t_name, tk)]
                d_roi = r["roi_mse"] - bm["roi_mse"]
                d_map[t_name][tk] = {"delta_mse": round(r["mse"] - bm["mse"], 6), "delta_roi_mse": round(d_roi, 6)}
                if tk in ("v21_synth_hands_apache", "v21_synth_fullbody_poses_apache"):
                    gain_hp += d_roi
                elif tk in ("v21_synth_niche_ocr_apache", "core_v2_holdout"):
                    pen_nr += max(0.0, d_roi) * 2.0
        obj = gain_hp + pen_nr
        diff_results[dname] = {"scales": [sa, sw1, sw2, ssc], "objective": round(obj, 6), "per_t": d_map}
        if obj < best_diff_obj:
            best_diff_obj = obj
            best_diff_name = dname
            best_diff_scales = (sa, sw1, sw2, ssc)

    # ---- B3b: Activation-space collision shift on Arm 5 full vs Primary ----
    mgr.set_adapters([((
        {f"{k}.lora_B": v[0] for k, v in p_layers.items()} | {f"{k}.lora_A": v[1] for k, v in p_layers.items()},
        p_meta,
    ), 1.0)])
    rec_arm5 = ComponentHookRecorder(dit)
    rec_arm5.attach()
    h_key = "v21_synth_hands_apache" if "v21_synth_hands_apache" in task_batches else next(iter(task_batches.keys()))
    b_h = task_batches[h_key][0]
    _ = eval_batch_mode(
        dit, b_h, t_val=0.50, eps=fixed_eps[h_key],
        uncond_emb=uncond_emb, uncond_mask=uncond_mask,
        mode="full_text_scene_3d_coop", device=device,
    )
    arm5_act_collisions = rec_arm5.summarize()
    rec_arm5.remove()

    # ---- B3c: Alignment of Arm 5 dW with Phase A task gradients (-grad_task) ----
    dw_vs_grad: Dict[str, Dict[str, Dict[str, float]]] = collections.defaultdict(lambda: collections.defaultdict(dict))
    if phase_a_grad_vecs:
        # Build matched-stride group vectors from Arm 5 dW
        dw_grp_vecs: Dict[str, List[torch.Tensor]] = collections.defaultdict(list)
        for name, p in dit.named_parameters():
            cname = name.replace("_orig_mod.", "").removeprefix("model.")
            grp = component_group_of(cname)
            lname = cname[:-len(".weight")] if cname.endswith(".weight") else ""
            if lname in arm_dws_cpu[primary_arm]:
                flat = arm_dws_cpu[primary_arm][lname].reshape(-1)
            else:
                flat = torch.zeros(p.numel(), dtype=torch.float32)
            stride = max(1, int(flat.numel() // 16384))
            dw_grp_vecs[grp].append(flat[::stride])
        dw_vec_by_grp = {g: torch.cat(vs, dim=0) for g, vs in dw_grp_vecs.items() if float(torch.cat(vs).norm().item()) > 1e-12}
        for (t_name, tk), gmap in phase_a_grad_vecs.items():
            for grp, dw_v in dw_vec_by_grp.items():
                if grp in gmap and gmap[grp].numel() == dw_v.numel():
                    # Positive cosine with -grad means dW moves downhill on that task!
                    dw_vs_grad[t_name][grp][tk] = round(cosine_sim_flat(dw_v, -gmap[grp]), 5)

    mgr.clear()
    return {
        "primary_arm_analyzed": primary_arm,
        "b1_leak_and_intruders": b1_arms,
        "b2_pathway_isolation": b2_results,
        "b2_differentiated_offset_sweep": diff_results,
        "best_diff_offset": {"name": best_diff_name, "scales_attn_w1_w2_scene": list(best_diff_scales), "objective": round(best_diff_obj, 6)},
        "b3_cross_arm_subspace_collisions": cross_arm_collisions,
        "b3_arm5_dw_vs_neg_task_grad": {t: dict(v) for t, v in dw_vs_grad.items()},
        "b3_arm5_activation_collisions": {
            "mean_update_cosines": arm5_act_collisions["mean_update_cosines"],
            "min_update_cosines": arm5_act_collisions["min_update_cosines"],
            "organ_rel_deltas_mean": arm5_act_collisions["organ_rel_deltas_mean"],
        },
    }


# --------------------------------------------------------------------------- Main Orchestrator

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("all", "primary", "oplora", "visuals"), default="all")
    ap.add_argument("--ckpt", required=True, help="Path to primary v2.1-r3 safetensors checkpoint.")
    ap.add_argument("--expected-sha256", default="35aadd82ff472e5ddcb0c7340a56ae0869c254f6c8a2adfbdbc807d1a39a37ee")
    ap.add_argument("--polished-ckpt", default="/workspace/runs/chicken_run_v2_stage_1024px_polished/chicken_run_v2_706m_stage_1024px_polished_phema_g8.safetensors")
    ap.add_argument("--arm3-adapter", default="")
    ap.add_argument("--arm4-adapter", default="")
    ap.add_argument("--arm5-adapter", default="")
    ap.add_argument("--trait-cache-dir", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--replay-cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--uncond-pt", default="/workspace/caches/core_v2_unified/text_3depth/uncond.pt")
    ap.add_argument("--out-dir", default="/workspace/runs/v21_component_autopsy_20261228")
    ap.add_argument("--arch", default="706m")
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--skip-visuals", action="store_true")
    args = ap.parse_args()

    import eval_v2_trait_weakness_battery as ev2
    import run_3level_reasoning_crucible as c3
    import train_chicken_run_apache_ddp as td

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(args.ckpt)
    ckpt_sha = sha256_file(ckpt_p)
    if args.expected_sha256 and ckpt_sha != args.expected_sha256:
        raise RuntimeError(f"Primary checkpoint SHA256 mismatch: {ckpt_sha} != {args.expected_sha256}")
    print(f"[AUTOPSY] Primary ckpt={ckpt_p} sha256={ckpt_sha[:16]} device={device}", flush=True)

    # Load primary UnifiedFlowDiT-706M ONLY (zero OP-LoRA!)
    dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
    dit.scene_encoder.enable_reasoning_strength()
    dit.scene_encoder.to(device)
    td.load_resume_weights(dit, str(ckpt_p))
    dit.eval()

    u_obj = torch.load(Path(args.uncond_pt), map_location="cpu", weights_only=True)
    unc_e, unc_m = u_obj["uncond_emb"], u_obj["uncond_mask"]
    if unc_e.ndim == 2:
        unc_e = unc_e.unsqueeze(0)
    if unc_m.ndim == 1:
        unc_m = unc_m.unsqueeze(0)

    t_regimes = [("HIGH_t", 0.85), ("MID_t", 0.50), ("LOW_t", 0.15)]
    trait_splits = (
        "v21_synth_hands_apache",
        "v21_synth_fullbody_poses_apache",
        "v21_synth_multi_entity_apache",
        "v21_synth_niche_ocr_apache",
        "v21_synth_race_mst_light_apache",
    )
    task_batches: Dict[str, List[Dict[str, Any]]] = {}
    core_train_batches: List[Dict[str, Any]] = []
    if args.phase != "visuals":
        task_batches = _load_fixed_trait_batches(
            Path(args.trait_cache_dir), Path(args.uncond_pt),
            splits=trait_splits, batch_size=int(args.batch_size), n_batches=1, device=device,
        )
        task_batches["core_v2_holdout"] = _load_core_v2_holdout_batches(
            Path(args.replay_cache_dir), batch_size=int(args.batch_size), n_batches=2, device=device,
        )
        core_train_batches = _load_core_v2_train_batches(
            Path(args.replay_cache_dir), batch_size=int(args.batch_size), n_batches=1, device=device,
        )

    phase_a_grad_vecs = None
    phase_a_report: Dict[str, Any] = {}

    # =========================================================================
    # PHASE A — PRIMARY MODEL ONLY (`v2.1-r3`, ZERO OP-LoRA)
    # =========================================================================
    if args.phase in ("all", "primary"):
        print("\n=== [PHASE A1] Complete 674-Tensor Spectral, Flatline & Drift Census ===", flush=True)
        pol_p = Path(args.polished_ckpt) if args.polished_ckpt else None
        a1 = run_phase_a1_spectral_census(dit, polished_ckpt_path=pol_p)
        print(f"  [A1 DONE] total_params={a1['total_params']:,} | flatlined_flags={a1['flatlined_flag_count']} | find_gain_dead={a1['special_organs']['find_gain_completely_dead']} | pentachoron_vol={a1['special_organs']['scene_pentachoron_simplex_volume']}", flush=True)

        print("\n=== [PHASE A2] Per-Layer Telemetry, Hidden-State Collisions & 17 Causal Ablations ===", flush=True)
        ablation_modes = (
            "full_text_scene_3d_coop",
            "t2i_scenedoc_deep",
            "t2i_bare_text",
            "scenedoc_only_no_text",
            "scenedoc_lvl1_quick",
            "scenedoc_lvl2_medium",
            "scenedoc_facet_only",
            "scenedoc_shuffled_wrong",
            "scenedoc_no_global_ada",
            "scenedoc_no_xattn",
            "scenedoc_no_bridge_fuser",
            "cond_bridge_off",
            "3d_on_no_coop",
            "blind_self_3d_feedback_l60",
            "blind_self_3d_feedback_l40",
            "skip_L0_5",
            "skip_L6_11",
            "skip_L12_17",
            "skip_L18_23",
        )
        fixed_eps_a2 = {
            tk: torch.randn(bl[0]["x0"].shape, generator=torch.Generator("cpu").manual_seed(3030 + abs(hash(tk)) % 997)).to(device)
            for tk, bl in task_batches.items()
        }
        a2_ablations: Dict[str, Any] = collections.defaultdict(lambda: collections.defaultdict(dict))
        a2_hooks: Dict[str, Any] = {}

        # Hook telemetry on `hands` & `multi_entity` across HIGH/MID/LOW t under full_text_scene_3d_coop
        rec = ComponentHookRecorder(dit)
        rec.attach()
        for t_name, t_val in t_regimes:
            for probe_tk in ("v21_synth_hands_apache", "v21_synth_multi_entity_apache", "core_v2_holdout"):
                if probe_tk not in task_batches:
                    continue
                rec.reset()
                _ = eval_batch_mode(
                    dit, task_batches[probe_tk][0], t_val=t_val, eps=fixed_eps_a2[probe_tk],
                    uncond_emb=unc_e, uncond_mask=unc_m, mode="full_text_scene_3d_coop", device=device,
                )
                a2_hooks[f"{probe_tk}|{t_name}"] = rec.summarize()
        rec.remove()

        # Causal ablation matrix
        for t_name, t_val in t_regimes:
            for tk, bl in task_batches.items():
                ref_v = None
                ref_mse = 0.0
                ref_roi = 0.0
                for md in ablation_modes:
                    r = eval_batch_mode(
                        dit, bl[0], t_val=t_val, eps=fixed_eps_a2[tk],
                        uncond_emb=unc_e, uncond_mask=unc_m, mode=md, device=device,
                    )
                    if md == "t2i_scenedoc_deep":
                        ref_v = r["v_pred"]
                        ref_mse = r["mse"]
                        ref_roi = r["roi_mse"]
                    v_shift = (
                        float((r["v_pred"] - ref_v).norm().item() / max(float(ref_v.norm().item()), 1e-8))
                        if ref_v is not None else None
                    )
                    a2_ablations[t_name][tk][md] = {
                        "mse": round(r["mse"], 6),
                        "roi_mse": round(r["roi_mse"], 6),
                        "v_shift_vs_scenedoc": round(v_shift, 5) if v_shift is not None else None,
                        "r_detrend": r["r_detrend"],
                    }
                # Fill delta_mse vs t2i_scenedoc_deep cleanly
                for md in ablation_modes:
                    a2_ablations[t_name][tk][md]["delta_mse_vs_scenedoc"] = round(
                        a2_ablations[t_name][tk][md]["mse"] - ref_mse, 6
                    )
                    a2_ablations[t_name][tk][md]["delta_roi_vs_scenedoc"] = round(
                        a2_ablations[t_name][tk][md]["roi_mse"] - ref_roi, 6
                    )
            print(
                f"  [A2 {t_name}] hands: bare={a2_ablations[t_name]['v21_synth_hands_apache']['t2i_bare_text']['roi_mse']:.5f} "
                f"sc={a2_ablations[t_name]['v21_synth_hands_apache']['t2i_scenedoc_deep']['roi_mse']:.5f} "
                f"blind3d={a2_ablations[t_name]['v21_synth_hands_apache']['blind_self_3d_feedback_l60']['roi_mse']:.5f} "
                f"gt3d={a2_ablations[t_name]['v21_synth_hands_apache']['full_text_scene_3d_coop']['roi_mse']:.5f}",
                flush=True,
            )

        # Train-vs-Holdout overfitting check on Core v2
        overfit_check: Dict[str, Any] = {}
        eps_tr = torch.randn(core_train_batches[0]["x0"].shape, generator=torch.Generator("cpu").manual_seed(4444)).to(device)
        for t_name, t_val in t_regimes:
            overfit_check[t_name] = {}
            for md in ("t2i_bare_text", "t2i_scenedoc_deep", "full_text_scene_3d_coop"):
                rt = eval_batch_mode(dit, core_train_batches[0], t_val=t_val, eps=eps_tr, uncond_emb=unc_e, uncond_mask=unc_m, mode=md, device=device)
                rh = a2_ablations[t_name]["core_v2_holdout"][md]
                overfit_check[t_name][md] = {
                    "train_mse": round(rt["mse"], 6),
                    "holdout_mse": rh["mse"],
                    "gap_holdout_minus_train": round(rh["mse"] - rt["mse"], 6),
                    "train_r3d": rt["r_detrend"],
                    "holdout_r3d": rh["r_detrend"],
                }

        print("\n=== [PHASE A3] Primary Gradient-Rank, TaskxTask / TimestepxTimestep Collisions & Base Subspace Overlap ===", flush=True)
        a3 = run_phase_a3_gradient_collisions(dit, task_batches, t_regimes=t_regimes, device=device)
        phase_a_grad_vecs = a3.pop("_grad_vecs_mem", None)
        print(f"  [A3 DONE] Law-D probe={json.dumps(a3['law_d_nullspace_probe'])}", flush=True)

        phase_a_report = {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_ckpt": str(ckpt_p),
            "primary_ckpt_sha256": ckpt_sha,
            "a1_spectral_and_drift": a1,
            "a2_causal_ablations": {t: dict(v) for t, v in a2_ablations.items()},
            "a2_hook_telemetry": a2_hooks,
            "a2_train_vs_holdout_overfit": overfit_check,
            "a3_gradient_collisions": a3,
        }
        (out_dir / "phase_a_primary_autopsy.json").write_text(json.dumps(phase_a_report, indent=2), encoding="utf-8")
        print(f"[PHASE A SAVED] {out_dir / 'phase_a_primary_autopsy.json'} ({(time.monotonic()-t0)/60.0:.1f}m)", flush=True)

    # =========================================================================
    # PHASE B — DIFFERENTIATED OP-LoRA PATHWAYS & COLLISIONS
    # =========================================================================
    phase_b_report: Dict[str, Any] = {}
    adapter_paths: Dict[str, Path] = {}
    for k, v in [("arm3", args.arm3_adapter), ("arm4", args.arm4_adapter), ("arm5", args.arm5_adapter)]:
        if v and Path(v).is_file():
            adapter_paths[k] = Path(v)

    if args.phase in ("all", "oplora") and adapter_paths:
        print("\n=== [PHASE B] Differentiated OP-LoRA Pathways, One-Sided Leaks, Intruders & Collisions ===", flush=True)
        phase_b_report = run_phase_b_oplora_audit(
            dit,
            base_ckpt_sha=ckpt_sha,
            adapter_paths=adapter_paths,
            task_batches=task_batches,
            t_regimes=t_regimes,
            uncond_emb=unc_e,
            uncond_mask=unc_m,
            phase_a_grad_vecs=phase_a_grad_vecs,
            device=device,
        )
        phase_b_report["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        phase_b_report["primary_ckpt_sha256"] = ckpt_sha
        (out_dir / "phase_b_oplora_collisions.json").write_text(json.dumps(phase_b_report, indent=2), encoding="utf-8")
        print(f"[PHASE B SAVED] {out_dir / 'phase_b_oplora_collisions.json'} ({(time.monotonic()-t0)/60.0:.1f}m)", flush=True)

    # =========================================================================
    # VISUAL CAUSAL PROOF SHEETS (A4 + B4) on 12 Flagship Failure Prompts
    # =========================================================================
    if not args.skip_visuals:
        print("\n=== [VISUALS A4 + B4] Encoding 12 Flagship Prompts + Rendering Causal Proof Sheets ===", flush=True)
        from diffusers import AutoencoderKLFlux2
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        from lucia_flow_exp.chicken_run.corpus import MAX_SEQ_LEN
        from lucia_flow_exp.chicken_run.svd_oplora import OPLoRAStackManager, _parse_adapter_layers, load_oplora_adapter

        core_104, ab_16 = ev2.build_phase0_battery()
        s7b_items, s8_items = ev2.build_v21_extended_eval_items()
        by_id = {x["id"]: x for x in (core_104 + ab_16 + s7b_items + s8_items)}
        vis_items = [by_id[i] for i in FLAGSHIP_12_IDS if i in by_id]

        # Build rich synthetic SceneDocs for prompts that don't carry one so we test SceneDoc on ALL 12!
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        try:
            bm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
        except Exception:
            bm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
        bm = PeftModel.from_pretrained(bm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
        inner = getattr(bm, "model", bm)
        lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

        enc_prompts: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        enc_scenedocs: Dict[str, Dict[str, torch.Tensor]] = {}
        for x in vis_items:
            enc = tok([x["prompt"]], padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
            enc_prompts[x["id"]] = (h, am.bool().cpu())
            sd_txt = str(x.get("scenedoc") or "").strip()
            if not sd_txt:
                sd_txt = f"see: {x['prompt']}\nform: anatomically accurate proportions, five cleanly separated fingers per hand, natural limbs\nlight: natural balanced lighting\ncheck: exact prompt match without anatomical defects"
            enc_scenedocs[x["id"]] = ev2._encode_scenedoc_bundle(sd_txt, tok, lm, device)

        del lm, bm, inner, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        stats_j = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
        mean_32 = torch.tensor(stats_j.get("mean_32") or stats_j["mean"], dtype=torch.float32, device=device)
        std_32 = torch.tensor(stats_j.get("std_32") or stats_j["std"], dtype=torch.float32, device=device)
        vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)

        def _sc_for(tid: str):
            sb = enc_scenedocs[tid]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                so = dit.scene_encoder(
                    sb["section_embs"].to(device), sb["role_ids"].to(device),
                    sb["facet_ids"].to(device), sb["prov_ids"].to(device),
                    sb["valid_mask"].to(device), reasoning_level=3,
                )
            return (so.scene_tokens, so.scene_mask, so.scene_global)

        # Sheet A4: Primary Model Interventions
        if args.phase in ("all", "primary", "visuals"):
            a4_modes = ["bare_text", "scenedoc_deep", "scenedoc_high_mid_only", "blind_3d_self_feedback", "cond_bridge_off"]
            a4_rows: List[Tuple[str, List[Image.Image]]] = []
            for x in vis_items:
                tid = x["id"]
                lh, lw = int(x["height"]) // 8, int(x["width"]) // 8
                c_i, m_i = enc_prompts[tid]
                sc_t = _sc_for(tid)
                imgs_r: List[Image.Image] = []
                for md in a4_modes:
                    z = _sample_with_custom_intervention(
                        dit, lat_h=lh, lat_w=lw, cond=c_i, cmask=m_i, uncond=unc_e, umask=unc_m,
                        scene_tuple=sc_t, mode=md, seed=int(x["seed"]), steps=20, shift=float(args.flow_shift), device=device,
                    )
                    imgs_r.append(c3._pil_from_norm_latent(vae, z, mean_32, std_32, device)[0])
                a4_rows.append((tid, imgs_r))
            _render_grid_sheet(
                a4_rows, a4_modes,
                "PHASE A4 PRIMARY MODEL (v2.1-r3) CAUSAL COMPONENT INTERVENTIONS",
                out_dir / "phase_a4_primary_interventions.png",
            )

        # Sheet B4: Differentiated OP-LoRA Pathways (including live sigma-band t<0.40 toggle!)
        if args.phase in ("all", "oplora", "visuals") and "arm5" in adapter_paths:
            if not phase_b_report and (out_dir / "phase_b_oplora_collisions.json").is_file():
                phase_b_report = json.loads((out_dir / "phase_b_oplora_collisions.json").read_text(encoding="utf-8"))
            sd5, meta5 = load_oplora_adapter(adapter_paths["arm5"], device="cpu")
            layers5 = _parse_adapter_layers(sd5)
            mgr = OPLoRAStackManager(dit)
            best_sc = phase_b_report.get("best_diff_offset", {}).get("scales_attn_w1_w2_scene", [1.2, 1.2, 0.0, 0.0])
            b4_cols = ["base_v21_r3", "arm5_full_s1.0", "arm5_low_t<0.40", "arm5_attn_w1_no_w2", "arm5_trunk_no_scene", f"arm5_diff_{best_sc}"]
            b4_rows: List[Tuple[str, List[Image.Image]]] = []

            def _set_b4(ci: int):
                if ci in (0, 2):
                    mgr.clear()
                elif ci == 1:
                    mgr.set_adapters([((sd5, meta5), 1.0)])
                elif ci == 3:
                    s_sd, s_m = _filter_adapter_layers(layers5, meta5, lambda n: n.startswith("blocks.") and (n.endswith(".qkv") or n.endswith(".proj") or n.endswith(".w1")), 1.0)
                    mgr.set_adapters([((s_sd, s_m), 1.0)])
                elif ci == 4:
                    s_sd, s_m = _filter_adapter_layers(layers5, meta5, lambda n: n.startswith("blocks."), 1.0)
                    mgr.set_adapters([((s_sd, s_m), 1.0)])
                elif ci == 5:
                    from lucia_flow_exp.chicken_run.svd_oplora import _adapter_base_scale
                    sa, sw1, sw2, ssc = [float(v) for v in best_sc]
                    first_A = next(iter(layers5.values()))[1] if layers5 else torch.zeros((1, 1))
                    base_s = _adapter_base_scale(meta5, first_A)
                    sd_c: Dict[str, torch.Tensor] = {}
                    for lname, (B_t, A_t) in layers5.items():
                        mult = ssc if lname.startswith("scene_conditioners.") else (sa if (lname.endswith(".qkv") or lname.endswith(".proj")) else (sw1 if lname.endswith(".w1") else (sw2 if lname.endswith(".w2") else 0.0)))
                        if mult != 0.0:
                            sd_c[f"{lname}.lora_B"] = B_t * mult
                            sd_c[f"{lname}.lora_A"] = A_t
                    m_c = dict(meta5); m_c["scale"] = str(base_s)
                    mgr.set_adapters([((sd_c, m_c), 1.0)])

            per_col_imgs: List[List[Image.Image]] = [[] for _ in b4_cols]
            for ci in range(len(b4_cols)):
                _set_b4(ci)
                for x in vis_items:
                    tid = x["id"]
                    lh, lw = int(x["height"]) // 8, int(x["width"]) // 8
                    c_i, m_i = enc_prompts[tid]
                    cb_fn = None
                    if ci == 2:
                        state_low = {"on": False}
                        mgr.clear()
                        def _cb_low(t_cur: float, st=state_low):
                            if (t_cur < 0.40) and (not st["on"]):
                                mgr.set_adapters([((sd5, meta5), 1.0)])
                                st["on"] = True
                        cb_fn = _cb_low
                    z = _sample_with_custom_intervention(
                        dit, lat_h=lh, lat_w=lw, cond=c_i, cmask=m_i, uncond=unc_e, umask=unc_m,
                        scene_tuple=None, mode="bare_text", seed=int(x["seed"]), steps=20,
                        shift=float(args.flow_shift), step_callback=cb_fn, device=device,
                    )
                    per_col_imgs[ci].append(c3._pil_from_norm_latent(vae, z, mean_32, std_32, device)[0])
            mgr.clear()
            for ri, x in enumerate(vis_items):
                b4_rows.append((x["id"], [per_col_imgs[ci][ri] for ci in range(len(b4_cols))]))
            _render_grid_sheet(
                b4_rows, b4_cols,
                "PHASE B4 DIFFERENTIATED OP-LoRA (ARM 5) PATHWAY ISOLATION & SIGMA-BANDING",
                out_dir / "phase_b4_oplora_pathways.png",
            )

    print(f"\n[AUTOPSY COMPLETE] Elapsed={(time.monotonic()-t0)/60.0:.2f}m -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
