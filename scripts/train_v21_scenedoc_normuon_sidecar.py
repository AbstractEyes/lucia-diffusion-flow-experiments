#!/usr/bin/env python3
"""Frozen-Trunk SceneDoc NorMuon Revival Sidecar (`v21_scenedoc_normuon_sidecar_v1`) for `chicken-run-v2.1`.

Directly tests Phil's Muon/NorMuon + SceneDoc rigidity hypothesis without any full retrain:
  - Freezes 100% of the DiT trunk (579.1M params -> mathematically 0.000000 drift on uncond & bare text).
  - Unfreezes ONLY the modular SceneDoc Sidecar (132.24M params: `scene_encoder.*`, `scene_conditioners.*`,
    `cond_bridge.scene_fusers.*`).
  - Fixes `is_imprint3d_readout_or_scalar` Adam starvation by routing EVERY 2D SceneDoc matrix — explicitly
    including `scene_conditioners.*.global_ada.weight` (50.36M, previously collapsed to erank=0.3769, cond99=36.61),
    `scene_conditioners.*.xattn.out_proj.weight` (12.58M, drowned at 0.16-0.90% residual norm), and
    `cond_bridge.scene_fusers.*.out_proj.weight` (6.30M) — through `triton_normuon_ns8_fp16`!
  - Adds Counterfactual Shuffled-SceneDoc Margin Loss (`relu(L_true - L_shuffled + margin)`) so `global_ada`
    cannot cheat as a content-agnostic norm damper (`L(shuffled) < L(true)` at MID_t/LOW_t).
  - Saves standalone `geofractal_scenedoc_sidecar_v1` safetensors (~265 MB bf16, `parent_ckpt_sha256` embedded),
    runs Before-vs-After spectral + counterfactual audits, AND runs Core v2 256-Holdout Gate (`quant` + `R1`/`R3`)
    on BOTH `r3 + SceneDoc Sidecar` AND `r3 + SceneDoc Sidecar + Sigma OP-LoRA Proto v1` stacked!
"""
from __future__ import annotations

import argparse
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
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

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

import train_chicken_run_apache_ddp as td
import train_chicken_run_v2_ddp as v2t
from lucia_flow_exp.chicken_run.core_v2_store import CoreV2WindowedStore
from lucia_flow_exp.chicken_run.reasoning_crucible import ThreeLevelModalityMix
from lucia_flow_exp.chicken_run.svd_oplora import DifferentialSVDMuonAdamOptimizer

SIDECAR_FORMAT = "geofractal_scenedoc_sidecar_v1"
SIDECAR_PREFIXES = (
    "scene_encoder.",
    "scene_conditioners.",
    "cond_bridge.scene_fusers.",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            ch = f.read(1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def _is_sidecar_param(name: str) -> bool:
    clean = name[len("model."):] if name.startswith("model.") else name
    return clean.startswith(SIDECAR_PREFIXES) or (".scene_fusers." in clean)


def _patchify_4d(x: torch.Tensor, patch_size: int = 2) -> Tuple[torch.Tensor, int, int]:
    """Canonical UnifiedFlowDiT C007 patchify: (B, C, H, W) -> (B, gh*gw, C*p*p) in (C, p, p) order."""
    B, C, H, W = x.shape
    gh, gw = H // patch_size, W // patch_size
    tok = (
        x.reshape(B, C, gh, patch_size, gw, patch_size)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(B, gh * gw, C * patch_size * patch_size)
    )
    return tok, gh, gw


def _unpatchify_tok(tok: torch.Tensor, gh: int, gw: int, channels: int = 32, patch_size: int = 2) -> torch.Tensor:
    """Canonical UnifiedFlowDiT C007 unpatchify: (B, gh*gw, C*p*p) -> (B, C, gh*p, gw*p)."""
    B = tok.shape[0]
    return (
        tok.reshape(B, gh, gw, channels, patch_size, patch_size)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(B, channels, gh * patch_size, gw * patch_size)
    )


def _sample_logit_normal_shifted(
    batch_size: int,
    *,
    flow_shift: float = 3.0,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    u = torch.sigmoid(torch.randn((batch_size,), generator=generator, device=device, dtype=torch.float32))
    s = float(flow_shift)
    t = (s * u) / (1.0 + (s - 1.0) * u)
    return t.clamp(0.005, 0.995)


@torch.no_grad()
def audit_scenedoc_spectra(dit: nn.Module) -> Dict[str, Any]:
    """Compute exact SVD effective rank, cond_99, and Frobenius norms for every SceneDoc subgroup."""
    groups: Dict[str, List[Dict[str, float]]] = {
        "scene_conditioners.global_ada": [],
        "scene_conditioners.xattn.out_proj": [],
        "scene_conditioners.xattn.qkv_other": [],
        "cond_bridge.scene_fusers.out_proj": [],
        "cond_bridge.scene_fusers.other": [],
        "scene_encoder": [],
    }
    for name, p in dit.named_parameters():
        if not _is_sidecar_param(name) or p.ndim != 2:
            continue
        w = p.detach().float().cpu()
        s = torch.linalg.svdvals(w)
        s2 = s.pow(2)
        tot = float(s2.sum().item())
        if tot <= 1e-24:
            continue
        probs = (s2 / tot).clamp_min(1e-24)
        erank = float(torch.exp(-(probs * probs.log()).sum()).item())
        min_d = min(int(w.shape[0]), int(w.shape[1]))
        erank_frac = erank / max(1, min_d)
        cum = torch.cumsum(s2, dim=0) / tot
        idx99 = min(int(torch.searchsorted(cum, torch.tensor(0.99)).item()), int(s.numel()) - 1)
        cond99 = float((s[0] / s[idx99].clamp_min(1e-12)).item())
        frob = float(w.norm().item())
        rec = {"erank_frac": erank_frac, "cond99": cond99, "frob": frob}
        low = name.lower()
        if low.startswith("scene_conditioners.") and low.endswith(".global_ada.weight"):
            groups["scene_conditioners.global_ada"].append(rec)
        elif low.startswith("scene_conditioners.") and low.endswith(".out_proj.weight"):
            groups["scene_conditioners.xattn.out_proj"].append(rec)
        elif low.startswith("scene_conditioners."):
            groups["scene_conditioners.xattn.qkv_other"].append(rec)
        elif "scene_fusers." in low and low.endswith(".out_proj.weight"):
            groups["cond_bridge.scene_fusers.out_proj"].append(rec)
        elif "scene_fusers." in low:
            groups["cond_bridge.scene_fusers.other"].append(rec)
        else:
            groups["scene_encoder"].append(rec)

    out: Dict[str, Any] = {}
    for gname, recs in groups.items():
        if not recs:
            continue
        out[gname] = {
            "n_matrices": len(recs),
            "mean_erank_frac": round(float(np.mean([r["erank_frac"] for r in recs])), 4),
            "min_erank_frac": round(float(np.min([r["erank_frac"] for r in recs])), 4),
            "mean_cond99": round(float(np.mean([r["cond99"] for r in recs])), 2),
            "mean_frob": round(float(np.mean([r["frob"] for r in recs])), 3),
        }
    return out


@torch.no_grad()
def audit_counterfactual_and_activations(
    dit: nn.Module,
    probe_batches: List[Dict[str, torch.Tensor]],
    *,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure exact `t2i_plain` vs `t2i_scenedoc_deep` vs `scenedoc_shuffled_wrong` MSE across
    HIGH_t (0.85), MID_t (0.50), LOW_t (0.18), PLUS live `scene_conditioners` xattn vs global_ada residual ratios!
    """
    dit.eval()
    bands = [("HIGH_t_0.85", 0.85), ("MID_t_0.50", 0.50), ("LOW_t_0.18", 0.18)]
    results: Dict[str, Any] = {}

    # Hook scene_conditioners to measure actual delta/residual norm ratio & xattn out_proj output norm!
    sc_delta_ratios: List[float] = []
    xattn_out_ratios: List[float] = []
    hooks: List[Any] = []

    def _make_sc_hook():
        def _hook(_mod, inp, out):
            x_in = inp[0]
            if isinstance(out, torch.Tensor) and isinstance(x_in, torch.Tensor) and out.shape == x_in.shape:
                dn = float((out.float() - x_in.float()).norm().item())
                xn = float(x_in.float().norm().item()) + 1e-8
                sc_delta_ratios.append(dn / xn)
        return _hook

    def _make_xattn_hook():
        def _hook(_mod, inp, out):
            if isinstance(out, torch.Tensor):
                xattn_out_ratios.append(float(out.float().norm().item()))
        return _hook

    for sc_mod in dit.scene_conditioners.values():
        hooks.append(sc_mod.register_forward_hook(_make_sc_hook()))
        if hasattr(sc_mod, "out_proj"):
            hooks.append(sc_mod.out_proj.register_forward_hook(_make_xattn_hook()))

    try:
        for bname, t_val in bands:
            mse_plain, mse_true, mse_shuf = [], [], []
            sc_delta_ratios.clear()
            xattn_out_ratios.clear()
            for bi, pb in enumerate(probe_batches):
                x0 = pb["x0"].to(device=device, dtype=torch.float32)
                eps = pb["eps"].to(device=device, dtype=torch.float32)
                cond = pb["cond"].to(device=device, dtype=torch.bfloat16)
                cmask = pb["cmask"].to(device=device)
                sec_embs = pb["sec_embs"].to(device=device, dtype=torch.bfloat16)
                sec_roles = pb["sec_roles"].to(device=device)
                sec_facets = pb["sec_facets"].to(device=device)
                sec_provs = pb["sec_provs"].to(device=device)
                sec_valid = pb["sec_valid"].to(device=device)
                r_lvl = pb["reasoning_level"].to(device=device)
                f_only = pb["facet_only"].to(device=device)

                B = int(x0.shape[0])
                t_vec = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
                xt = (1.0 - t_vec[:, None, None, None]) * x0 + t_vec[:, None, None, None] * eps
                v_tgt = eps - x0
                x_tok, gh, gw = _patchify_4d(xt, 2)
                v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # 1. Text-only (scene_scale=0)
                    v_p = dit(x_tok, t_vec, gh, gw, cond=cond, cond_valid_mask=cmask, scene_scale=0.0)
                    v_p = v_p[0] if isinstance(v_p, tuple) else v_p
                    mse_plain.append(float((v_p.float() - v_tgt_tok.float()).pow(2).mean().item()))

                    # 2. True SceneDoc
                    sc_enc = dit.scene_encoder(
                        sec_embs, sec_roles, sec_facets, sec_provs, sec_valid,
                        reasoning_level=r_lvl, facet_only_mask=f_only,
                    )
                    v_t = dit(
                        x_tok, t_vec, gh, gw,
                        cond=cond, cond_valid_mask=cmask,
                        scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                        scene_global=sc_enc.scene_global, scene_scale=1.0,
                    )
                    v_t = v_t[0] if isinstance(v_t, tuple) else v_t
                    mse_true.append(float((v_t.float() - v_tgt_tok.float()).pow(2).mean().item()))

                    # 3. Shuffled Wrong SceneDoc (roll across batch!)
                    v_s = dit(
                        x_tok, t_vec, gh, gw,
                        cond=cond, cond_valid_mask=cmask,
                        scene_cond=torch.roll(sc_enc.scene_tokens, shifts=1, dims=0),
                        scene_valid_mask=torch.roll(sc_enc.scene_mask, shifts=1, dims=0),
                        scene_global=torch.roll(sc_enc.scene_global, shifts=1, dims=0),
                        scene_scale=1.0,
                    )
                    v_s = v_s[0] if isinstance(v_s, tuple) else v_s
                    mse_shuf.append(float((v_s.float() - v_tgt_tok.float()).pow(2).mean().item()))

            mp = float(np.mean(mse_plain))
            mt = float(np.mean(mse_true))
            ms = float(np.mean(mse_shuf))
            results[bname] = {
                "mse_plain": round(mp, 6),
                "mse_true_doc": round(mt, 6),
                "mse_shuffled_wrong_doc": round(ms, 6),
                "delta_true_vs_plain": round(mt - mp, 6),
                "delta_true_vs_shuffled": round(mt - ms, 6),
                "true_beats_shuffled": bool(mt < ms),
                "mean_sc_delta_over_x": round(float(np.mean(sc_delta_ratios)) if sc_delta_ratios else 0.0, 5),
                "mean_xattn_out_norm": round(float(np.mean(xattn_out_ratios)) if xattn_out_ratios else 0.0, 3),
            }
    finally:
        for h in hooks:
            h.remove()
    return results


def build_scenedoc_normuon_param_groups(
    dit: nn.Module,
    *,
    lr_muon_interior: float = 1.2e-3,
    lr_muon_readout: float = 8.0e-4,
    lr_adam: float = 4.0e-4,
    weight_decay: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Freeze 100% of non-SceneDoc parameters and route ALL 2D SceneDoc matrices — INCLUDING
    `global_ada.weight`, `xattn.out_proj.weight`, and `scene_fusers.out_proj.weight` — to NorMuon!
    """
    for p in dit.parameters():
        p.requires_grad_(False)

    muon_interior: List[nn.Parameter] = []
    muon_readout: List[nn.Parameter] = []
    adam_1d_emb: List[nn.Parameter] = []

    emb_kw = ("emb", "level_facet_gate", "norm", "bias", "scale", "gain")
    for name, p in dit.named_parameters():
        if not _is_sidecar_param(name):
            continue
        p.requires_grad_(True)
        low = name.lower()
        is_emb_or_scalar = (p.ndim != 2) or any(k in low for k in emb_kw)
        if is_emb_or_scalar:
            adam_1d_emb.append(p)
        elif low.endswith(".global_ada.weight") or low.endswith(".out_proj.weight"):
            # Previously starved on 1x Adam -> now explicitly upgraded to NorMuon!
            muon_readout.append(p)
        else:
            muon_interior.append(p)

    groups: List[Dict[str, Any]] = []
    if muon_interior:
        groups.append({
            "name": "scenedoc_normuon_interior",
            "params": muon_interior,
            "lr": float(lr_muon_interior),
            "weight_decay": float(weight_decay),
            "muon": True,
        })
    if muon_readout:
        groups.append({
            "name": "scenedoc_normuon_global_ada_and_outproj",
            "params": muon_readout,
            "lr": float(lr_muon_readout),
            "weight_decay": float(weight_decay),
            "muon": True,
        })
    if adam_1d_emb:
        groups.append({
            "name": "scenedoc_adam_1d_emb",
            "params": adam_1d_emb,
            "lr": float(lr_adam),
            "weight_decay": 0.0,
            "muon": False,
        })

    counts = {
        "muon_interior_params": sum(int(p.numel()) for p in muon_interior),
        "muon_global_ada_and_outproj_params": sum(int(p.numel()) for p in muon_readout),
        "adam_1d_emb_params": sum(int(p.numel()) for p in adam_1d_emb),
        "total_trainable_params": sum(int(p.numel()) for g in groups for p in g["params"]),
        "total_frozen_params": sum(int(p.numel()) for p in dit.parameters() if not p.requires_grad),
    }
    return groups, counts


def save_scenedoc_sidecar(
    dit: nn.Module,
    ema_shadow: Optional[Dict[str, torch.Tensor]],
    dst_path: Path,
    *,
    parent_ckpt: str,
    parent_sha256: str,
    dtype: torch.dtype = torch.bfloat16,
    extra_meta: Optional[Dict[str, str]] = None,
) -> Path:
    """Save ONLY the 132.24M SceneDoc sidecar tensors (~265 MB bf16) with cryptographic parent binding."""
    sd: Dict[str, torch.Tensor] = {}
    for name, p in dit.named_parameters():
        if not _is_sidecar_param(name):
            continue
        src = ema_shadow[name] if (ema_shadow is not None and name in ema_shadow) else p.detach()
        sd[f"model.{name}"] = src.to(device="cpu", dtype=dtype).contiguous()
    meta: Dict[str, str] = {
        "adapter_format": SIDECAR_FORMAT,
        "parent_ckpt": str(parent_ckpt),
        "parent_ckpt_sha256": str(parent_sha256),
        "sidecar_prefixes": ",".join(SIDECAR_PREFIXES),
        "dtype": str(dtype).replace("torch.", ""),
        "n_tensors": str(len(sd)),
        "n_params": str(sum(int(t.numel()) for t in sd.values())),
    }
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items()})
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".tmp.safetensors")
    save_file(sd, str(tmp), metadata=meta)
    os.replace(tmp, dst_path)
    return dst_path


def apply_scenedoc_sidecar_in_place(
    dit: nn.Module,
    sidecar_path: Path,
    *,
    expected_parent_sha256: str = "",
) -> Dict[str, Any]:
    """Load standalone SceneDoc sidecar weights cleanly into `dit` with fail-closed parent SHA-256 verification."""
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if expected_parent_sha256:
            got_sha = str(meta.get("parent_ckpt_sha256", "")).strip()
            if got_sha != str(expected_parent_sha256).strip():
                raise ValueError(f"SceneDoc sidecar parent_ckpt_sha256 mismatch: {got_sha} != {expected_parent_sha256}")
        raw_sd = {k[len("model."):] if k.startswith("model.") else k: f.get_tensor(k) for k in f.keys()}

    loaded = 0
    with torch.no_grad():
        pmap = dict(dit.named_parameters())
        for k, val in raw_sd.items():
            if k in pmap:
                pmap[k].data.copy_(val.to(device=pmap[k].device, dtype=pmap[k].dtype))
                loaded += 1
    return {"sidecar_path": str(sidecar_path), "loaded_tensors": loaded, "metadata": meta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent-ckpt", required=True)
    ap.add_argument("--expected-parent-sha256", required=True)
    ap.add_argument("--sigma-oplora-adapter", default="")
    ap.add_argument("--core-cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--out-dir", default="/workspace/runs/v21_scenedoc_normuon_sidecar_v1")
    ap.add_argument("--nvme-dir", default="/content/v21_ckpts")
    ap.add_argument("--arch", default="706m")
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--muon-backend", default="triton_normuon_ns8_fp16")
    ap.add_argument("--lr-muon-interior", type=float, default=1.2e-3)
    ap.add_argument("--lr-muon-readout", type=float, default=8.0e-4)
    ap.add_argument("--lr-adam", type=float, default=4.0e-4)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--warmup-steps", type=int, default=36)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--window-shards", type=int, default=16)
    ap.add_argument("--w-cf-margin", type=float, default=0.25)
    ap.add_argument("--cf-margin", type=float, default=0.015)
    ap.add_argument("--w-grad", type=float, default=0.25)
    ap.add_argument("--w-x0", type=float, default=0.20)
    ap.add_argument("--sigma-gate-t-lo", type=float, default=0.0, help="If >0 (e.g. 0.25), damp SceneDoc velocity/CF loss below t_lo and ramp up to 1.0 at t_hi")
    ap.add_argument("--sigma-gate-t-hi", type=float, default=0.35, help="Upper ramp threshold for sigma-weighted SceneDoc supervision (default 0.35)")
    ap.add_argument("--w-low-t-anchor", type=float, default=0.0, help="If >0 (e.g. 0.50), anchor LOW_t < t_lo predictions to bare frozen trunk (zero fine-texture interference)")
    ap.add_argument("--ema-decay", type=float, default=0.985)
    ap.add_argument("--grad-ckpt-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-chicken-run-v2")
    ap.add_argument("--upload-hf", action="store_true", default=True)
    ap.add_argument("--no-upload-hf", dest="upload_hf", action="store_false")
    ap.add_argument("--fast-stacked-quant-only", action="store_true", default=False)
    args = ap.parse_args()

    t_start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

    parent_p = Path(args.parent_ckpt)
    parent_sha = _sha256_file(parent_p)
    if parent_sha != str(args.expected_parent_sha256).strip():
        raise ValueError(f"Parent SHA-256 mismatch: {parent_sha} != {args.expected_parent_sha256}")
    print(f"[SCENEDOC-NORMUON] Verified parent {parent_p.name} (sha256={parent_sha[:16]})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nvme_dir = Path(args.nvme_dir)
    nvme_dir.mkdir(parents=True, exist_ok=True)

    stats_d = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
    mean_32 = torch.tensor(stats_d.get("mean_32") or stats_d["mean"], dtype=torch.float32)
    std_32 = torch.tensor(stats_d.get("std_32") or stats_d["std"], dtype=torch.float32)

    # 1. Load UnifiedFlowDiT from verified v2.1-r3 parent
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
    dit.scene_encoder.enable_reasoning_strength()
    dit.scene_encoder.to(device)
    td.load_resume_weights(dit, str(parent_p), hf_token=hf_tok or None)

    # 2. Load 16 Core v2 1024px unified shards ONCE cleanly (100% SceneDoc active: 25% scene-only, 75% dual)
    revival_mix = ThreeLevelModalityMix(
        p_uncond=0.0,
        p_text_only=0.0,
        p_scene_only=0.25,
        p_dual=0.75,
        p_depth_quick=0.25,
        p_depth_medium=0.30,
        p_depth_deep=0.45,
        p_facet_only=0.10,
    )
    revival_mix.validate()
    store = CoreV2WindowedStore(
        Path(args.core_cache_dir),
        stage="1024",
        rank=0,
        world_size=1,
        seed=int(args.seed),
        window_shards=int(args.window_shards),
        rotate_count=0,
        modality_mix=revival_mix,
        active_3d_prob=0.0,  # Pure SceneDoc revival (3D off during training so SceneDoc carries full spatial load!)
        async_rotate=False,
    )

    # Build deterministic 64-sample fixed counterfactual probe batches (8 batches x 8 samples, 1024x1024)
    # Note: CoreV2WindowedStore.sample_microbatch_cpu already returns normalized `x0`!
    rng_probe = random.Random(int(args.seed) + 9999)
    g_probe = torch.Generator(device="cpu").manual_seed(int(args.seed) + 7777)
    probe_batches: List[Dict[str, torch.Tensor]] = []
    for _ in range(8):
        rb = store.sample_microbatch_cpu("1024x1024", 8, rng_probe, pin_memory=False)
        x0_norm = rb["x0"].float()
        probe_batches.append({
            "x0": x0_norm,
            "eps": torch.randn(x0_norm.shape, generator=g_probe, dtype=torch.float32),
            "cond": rb["cond"],
            "cmask": rb["cmask"],
            "sec_embs": rb["sec_embs"],
            "sec_roles": rb["sec_roles"],
            "sec_facets": rb["sec_facets"],
            "sec_provs": rb["sec_provs"],
            "sec_valid": rb["sec_valid"],
            "reasoning_level": rb["reasoning_level"],
            "facet_only": rb["facet_only"],
        })

    # 3. BEFORE Audits (Spectral + Phase A2 Counterfactual + Residual Norm Ratios)
    print("\n=== [BEFORE] Spectral & Counterfactual Audit on v2.1-r3 Parent ===", flush=True)
    spec_before = audit_scenedoc_spectra(dit)
    cf_before = audit_counterfactual_and_activations(dit, probe_batches, device=device)
    print("  [SPECTRA BEFORE]:", json.dumps(spec_before, indent=2), flush=True)
    print("  [CF+ACT  BEFORE]:", json.dumps(cf_before, indent=2), flush=True)

    # 4. Freeze trunk & build NorMuon + Adam param groups (upgrading global_ada + out_proj to NorMuon!)
    groups, p_counts = build_scenedoc_normuon_param_groups(
        dit,
        lr_muon_interior=float(args.lr_muon_interior),
        lr_muon_readout=float(args.lr_muon_readout),
        lr_adam=float(args.lr_adam),
        weight_decay=0.0,
    )
    print(f"\n=== [TRAIN] Frozen-Trunk SceneDoc NorMuon Revival ({args.muon_backend}) ===", flush=True)
    print(f"  Param routing: {json.dumps(p_counts)}", flush=True)
    print(
        f"  steps={args.steps} | B_eff={args.micro_batch * args.grad_accum} | "
        f"lr_muon_int={args.lr_muon_interior:.1e} lr_muon_readout={args.lr_muon_readout:.1e} lr_adam={args.lr_adam:.1e} | "
        f"w_cf={args.w_cf_margin} (margin={args.cf_margin})",
        flush=True,
    )

    opt = DifferentialSVDMuonAdamOptimizer(
        groups,
        muon_backend=str(args.muon_backend),
    )
    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    ema_shadow: Dict[str, torch.Tensor] = {
        n: p.detach().float().clone() for n, p in dit.named_parameters() if p.requires_grad
    }

    dit.train()
    dit.set_gradient_checkpointing(True, every=max(1, int(args.grad_ckpt_every)))
    g_t = torch.Generator(device=device).manual_seed(int(args.seed) + 31337)
    rng_tr = random.Random(int(args.seed) + 17)

    hist_vel, hist_cf, hist_cf_win = [], [], []
    t_tr0 = time.monotonic()

    for step in range(int(args.steps)):
        if step < int(args.warmup_steps):
            lr_mult = float(step + 1) / float(max(1, int(args.warmup_steps)))
        else:
            prog = float(step - int(args.warmup_steps)) / float(max(1, int(args.steps) - int(args.warmup_steps)))
            lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)

        step_vel = 0.0
        step_cf = 0.0
        step_cf_win = 0.0
        cf_cnt = 0

        for ga in range(int(args.grad_accum)):
            bn = rng_tr.choices(store.bucket_names, weights=store.bucket_probs, k=1)[0]
            rb = store.sample_microbatch_cpu(bn, int(args.micro_batch), rng_tr, pin_memory=False)
            x0 = rb["x0"].to(device=device, dtype=torch.float32)
            cond = rb["cond"].to(device=device, dtype=torch.bfloat16)
            cmask = rb["cmask"].to(device=device)
            sec_embs = rb["sec_embs"].to(device=device, dtype=torch.bfloat16)
            sec_roles = rb["sec_roles"].to(device=device)
            sec_facets = rb["sec_facets"].to(device=device)
            sec_provs = rb["sec_provs"].to(device=device)
            sec_valid = rb["sec_valid"].to(device=device)
            r_lvl = rb["reasoning_level"].to(device=device)
            f_only = rb["facet_only"].to(device=device)

            t = _sample_logit_normal_shifted(int(x0.shape[0]), flow_shift=float(args.flow_shift), generator=g_t, device=device)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, gh, gw = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

            sc_scale = float(rng_tr.uniform(0.25, 0.85)) if (rng_tr.random() < 0.15) else 1.0

            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc_enc = dit.scene_encoder(
                    sec_embs, sec_roles, sec_facets, sec_provs, sec_valid,
                    reasoning_level=r_lvl, facet_only_mask=f_only,
                )
                v_pred = dit(
                    x_tok, t, gh, gw,
                    cond=cond, cond_valid_mask=cmask,
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=sc_scale,
                )
                v_pred = v_pred[0] if isinstance(v_pred, tuple) else v_pred

            err2_tok = (v_pred.float() - v_tgt_tok.float()).pow(2)
            per_sample_vel = err2_tok.mean(dim=(1, 2))
            if float(args.sigma_gate_t_lo) > 0.0:
                t_lo = float(args.sigma_gate_t_lo)
                t_hi = max(t_lo + 1e-3, float(args.sigma_gate_t_hi))
                w_hi = ((t - t_lo) / (t_hi - t_lo)).clamp(0.0, 1.0)
                w_lo = 1.0 - w_hi
                l_vel = (per_sample_vel * (0.15 + 0.85 * w_hi)).mean()
            else:
                w_hi = torch.ones_like(t)
                w_lo = torch.zeros_like(t)
                l_vel = per_sample_vel.mean()

            # x0 + spatial gradient fidelity terms (sigma-gated so LOW_t doesn't fight frozen trunk textures!)
            v_pred_4d = _unpatchify_tok(v_pred.float(), gh, gw, 32, 2)
            x0_pred = xt - t[:, None, None, None] * v_pred_4d
            x0_w = (1.0 - t).clamp(0.05, 1.0).pow(2) * w_hi
            l_x0 = ((x0_pred - x0).pow(2).mean(dim=(1, 2, 3)) * x0_w).mean()
            gx_p = x0_pred[..., :, 1:] - x0_pred[..., :, :-1]
            gx_t = x0[..., :, 1:] - x0[..., :, :-1]
            gy_p = x0_pred[..., 1:, :] - x0_pred[..., :-1, :]
            gy_t = x0[..., 1:, :] - x0[..., :-1, :]
            grad_ps = 0.5 * ((gx_p - gx_t).abs().mean(dim=(1, 2, 3)) + (gy_p - gy_t).abs().mean(dim=(1, 2, 3)))
            l_grad = (grad_ps * w_hi).mean()

            l_total = l_vel + float(args.w_x0) * l_x0 + float(args.w_grad) * l_grad

            # Optional LOW_t < t_lo zero-drift abstention anchor against bare frozen trunk (scene_scale=0.0)
            if float(args.w_low_t_anchor) > 0.0 and float(w_lo.sum().item()) > 1e-4:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    v_bare = dit(
                        x_tok, t, gh, gw,
                        cond=cond, cond_valid_mask=cmask,
                        scene_cond=None, scene_valid_mask=None,
                        scene_global=None, scene_scale=0.0,
                    )
                    v_bare = v_bare[0] if isinstance(v_bare, tuple) else v_bare
                l_low_anc = ((v_pred.float() - v_bare.float()).pow(2).mean(dim=(1, 2)) * w_lo).mean()
                l_total = l_total + float(args.w_low_t_anchor) * l_low_anc

            # Counterfactual Shuffled-SceneDoc Margin Loss on ga==0 (sigma-gated to active layout/optics regime!)
            if ga == 0 and float(args.w_cf_margin) > 0.0 and sc_scale == 1.0 and int(x0.shape[0]) >= 2:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v_shuf = dit(
                        x_tok, t, gh, gw,
                        cond=cond, cond_valid_mask=cmask,
                        scene_cond=torch.roll(sc_enc.scene_tokens, shifts=1, dims=0),
                        scene_valid_mask=torch.roll(sc_enc.scene_mask, shifts=1, dims=0),
                        scene_global=torch.roll(sc_enc.scene_global, shifts=1, dims=0),
                        scene_scale=1.0,
                    )
                    v_shuf = v_shuf[0] if isinstance(v_shuf, tuple) else v_shuf
                per_sample_shuf = (v_shuf.float() - v_tgt_tok.float()).pow(2).mean(dim=(1, 2))
                l_cf = (F.relu(per_sample_vel - per_sample_shuf + float(args.cf_margin)) * w_hi).mean()
                l_total = l_total + float(args.w_cf_margin) * l_cf
                step_cf += float(l_cf.item())
                step_cf_win += float((per_sample_vel < per_sample_shuf).float().mean().item())
                cf_cnt += 1

            (l_total / float(args.grad_accum)).backward()
            step_vel += float(l_vel.item()) / float(args.grad_accum)

        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        if math.isfinite(gn):
            opt.step()
            with torch.no_grad():
                dec = float(args.ema_decay) if step >= 30 else 0.0
                for n, p in dit.named_parameters():
                    if p.requires_grad:
                        if dec <= 0.0:
                            ema_shadow[n].copy_(p.detach().float())
                        else:
                            ema_shadow[n].mul_(dec).add_(p.detach().float(), alpha=1.0 - dec)
        hist_vel.append(step_vel)
        if cf_cnt > 0:
            hist_cf.append(step_cf / cf_cnt)
            hist_cf_win.append(step_cf_win / cf_cnt)

        if step == 0 or (step + 1) % 25 == 0 or (step + 1) == int(args.steps):
            el = time.monotonic() - t_tr0
            s_per_st = el / float(step + 1)
            eta_m = s_per_st * float(int(args.steps) - step - 1) / 60.0
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"  [SCENEDOC-NORMUON | st {step+1:3d}/{args.steps}] "
                f"vel={np.mean(hist_vel[-25:]):.4f} cf_loss={np.mean(hist_cf[-25:]):.5f} "
                f"cf_win={np.mean(hist_cf_win[-25:]):.3f} | gn={gn:.2f} lr={lr_mult:.3f} | "
                f"{s_per_st:.2f}s/st VRAM={vram:.1f}GB ETA={eta_m:.1f}m",
                flush=True,
            )

    train_wall = time.monotonic() - t_tr0
    store.close()
    del store, opt
    gc.collect()
    torch.cuda.empty_cache()

    # Copy EMA weights into `dit` for saving & all AFTER evaluations!
    with torch.no_grad():
        for n, p in dit.named_parameters():
            if n in ema_shadow:
                p.data.copy_(ema_shadow[n].to(device=p.device, dtype=p.dtype))

    # 5. Save standalone bf16 SceneDoc Sidecar (~265 MB)
    sidecar_nvme = nvme_dir / "v21_scenedoc_normuon_sidecar_v1.safetensors"
    sidecar_ws = out_dir / "v21_scenedoc_normuon_sidecar_v1.safetensors"
    save_scenedoc_sidecar(
        dit,
        ema_shadow=None,  # already copied EMA into dit
        dst_path=sidecar_nvme,
        parent_ckpt=str(parent_p),
        parent_sha256=parent_sha,
        dtype=torch.bfloat16,
        extra_meta={
            "muon_backend": str(args.muon_backend),
            "steps": str(args.steps),
            "w_cf_margin": str(args.w_cf_margin),
            "cf_margin": str(args.cf_margin),
        },
    )
    import shutil
    shutil.copyfile(sidecar_nvme, sidecar_ws)
    sidecar_sha = _sha256_file(sidecar_nvme)
    sidecar_mb = sidecar_nvme.stat().st_size / 1e6
    print(f"\n[SAVED SIDECAR] {sidecar_ws} ({sidecar_mb:.1f} MB, sha256={sidecar_sha[:16]})", flush=True)

    # 6. AFTER Audits (Spectral + Phase A2 Counterfactual + Residual Norm Ratios)
    print("\n=== [AFTER] Spectral & Counterfactual Audit on SceneDoc NorMuon Sidecar ===", flush=True)
    spec_after = audit_scenedoc_spectra(dit)
    cf_after = audit_counterfactual_and_activations(dit, probe_batches, device=device)
    print("  [SPECTRA AFTER]:", json.dumps(spec_after, indent=2), flush=True)
    print("  [CF+ACT  AFTER]:", json.dumps(cf_after, indent=2), flush=True)

    # 7A. Quantitative 256-Holdout Paired MSE + CF1-CF4 on SceneDoc Sidecar ONLY (~90s!)
    print("\n=== [EVAL A/2] Core v2 256-Holdout Quantitative Audit: v2.1-r3 + SceneDoc Sidecar ONLY ===", flush=True)
    import run_3level_reasoning_crucible as c3
    cache_root = Path(args.core_cache_dir)
    val_txt = torch.load(cache_root / "text_3depth" / "val256_text.pt", map_location="cpu", weights_only=False)
    val_vis = torch.load(cache_root / "vision" / "val256_vision_1024.pt", map_location="cpu", weights_only=True)
    val_data: Dict[str, Any] = {**val_txt, **val_vis}
    u_pt = torch.load(cache_root / "text_3depth" / "uncond.pt", map_location="cpu", weights_only=True)
    unc_e, unc_m = u_pt["uncond_emb"], u_pt["uncond_mask"]
    dit.eval()
    quant_sidecar_only = c3.evaluate_paired_val_mse_for_model(
        dit, val_data, unc_e, unc_m, has_reasoning_toggle=True, device=device, batch_size=4,
    )
    (out_dir / "quant_256_sidecar_only.json").write_text(json.dumps(quant_sidecar_only, indent=2), encoding="utf-8")
    print(
        f"  [QUANT SIDECAR-ONLY] 3D_OFF_deep={quant_sidecar_only['matched_geometry_3d_off']['mean_mse_exact']['deep']:.6f} "
        f"3D_ON_deep={quant_sidecar_only['matched_geometry_3d_on']['mean_mse_exact']['deep']:.6f} "
        f"mono_off={quant_sidecar_only['matched_geometry_3d_off']['strict_monotonic_chain']} "
        f"cf1={quant_sidecar_only['cf1_shuffled_depth_label']['paired_deep_lbl_vs_quick_lbl']['mean_delta_exact']:.2e}",
        flush=True,
    )

    # 7B. Core v2 256-Holdout Gate on STACKED (SceneDoc Sidecar + Sigma OP-LoRA Proto v1)!
    stacked_eval_dir = out_dir / "eval_core_v2_stacked_sigma_plus_scenedoc"
    stacked_eval_dir.mkdir(parents=True, exist_ok=True)
    has_sigma = bool(args.sigma_oplora_adapter and Path(args.sigma_oplora_adapter).is_file())
    eval_label = "STACKED (SceneDoc Sidecar + Sigma OP-LoRA Proto v1)" if has_sigma else "SceneDoc Sidecar ONLY"
    quant_stacked: Optional[Dict[str, Any]] = None

    if args.fast_stacked_quant_only:
        if has_sigma:
            print(f"\n=== [EVAL B/2 FAST] Core v2 256-Holdout Quant (in-place): {eval_label} ===", flush=True)
            from lucia_flow_exp.chicken_run.sigma_oplora import apply_any_oplora_adapters
            a_info = apply_any_oplora_adapters(
                dit,
                [(str(args.sigma_oplora_adapter), 1.0)],
                hf_token=hf_tok or None,
                expected_parent_sha256=parent_sha,
                sigma_band_scales=(1.0, 1.0, 1.0),
            )
            print(f"  [STACKED-INPLACE] Composed Sigma OP-LoRA: {a_info}", flush=True)
            dit.eval()
            quant_stacked = c3.evaluate_paired_val_mse_for_model(
                dit, val_data, unc_e, unc_m, has_reasoning_toggle=True, device=device, batch_size=4,
            )
            (stacked_eval_dir / "quant_256_stacked_sigma_plus_scenedoc.json").write_text(
                json.dumps(quant_stacked, indent=2), encoding="utf-8"
            )
            print(
                f"  [QUANT STACKED] 3D_OFF_deep={quant_stacked['matched_geometry_3d_off']['mean_mse_exact']['deep']:.6f} "
                f"3D_ON_deep={quant_stacked['matched_geometry_3d_on']['mean_mse_exact']['deep']:.6f} "
                f"mono_off={quant_stacked['matched_geometry_3d_off']['strict_monotonic_chain']} "
                f"cf1={quant_stacked['cf1_shuffled_depth_label']['paired_deep_lbl_vs_quick_lbl']['mean_delta_exact']:.2e}",
                flush=True,
            )
        del dit, probe_batches, ema_shadow, val_txt, val_vis, val_data
        gc.collect()
        torch.cuda.empty_cache()
    else:
        del dit, probe_batches, ema_shadow, val_txt, val_vis, val_data
        gc.collect()
        torch.cuda.empty_cache()
        print(f"\n=== [EVAL B/2] Full Core v2 256-Holdout Gate + 7 Sheets: {eval_label} ===", flush=True)

        orig_load = td.load_resume_weights

        def _load_parent_plus_sidecar(m_obj, ckpt_s, hf_token=None, **kw):
            res = orig_load(m_obj, ckpt_s, hf_token=hf_token, **kw)
            info_sc = apply_scenedoc_sidecar_in_place(m_obj, sidecar_nvme, expected_parent_sha256=parent_sha)
            print(f"  [STACKED-COMPOSE] Applied SceneDoc NorMuon Sidecar ({info_sc['loaded_tensors']} tensors) onto parent!", flush=True)
            return res

        td.load_resume_weights = _load_parent_plus_sidecar
        try:
            res_gate = v2t.evaluate_v2_stage_gate(
                ckpt_path=parent_p,
                cache_root=cache_root,
                mean_32=mean_32,
                std_32=std_32,
                stage="1024",
                arch=args.arch,
                flow_shift=float(args.flow_shift),
                out_dir=stacked_eval_dir,
                device=device,
                hf_token=hf_tok,
                oplora_adapters=([(str(args.sigma_oplora_adapter), 1.0)] if has_sigma else ()),
                sigma_band_scales=(1.0, 1.0, 1.0),
            )
            if isinstance(res_gate, dict) and "quant" in res_gate:
                quant_stacked = res_gate["quant"]
        finally:
            td.load_resume_weights = orig_load

    def _q_sum(qd: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not qd:
            return None
        return {
            "3d_off_mse": qd["matched_geometry_3d_off"]["mean_mse_exact"],
            "3d_on_mse": qd["matched_geometry_3d_on"]["mean_mse_exact"],
            "strict_mono_off": qd["matched_geometry_3d_off"]["strict_monotonic_chain"],
            "strict_mono_on": qd["matched_geometry_3d_on"]["strict_monotonic_chain"],
            "cf1_deep_vs_quick": qd["cf1_shuffled_depth_label"]["paired_deep_lbl_vs_quick_lbl"]["mean_delta_exact"],
            "cf3_obs_vs_abs": qd["cf3_optics_observed_absent_muted"]["paired_observed_vs_absent"]["mean_delta_exact"],
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_ckpt": str(parent_p),
        "parent_ckpt_sha256": parent_sha,
        "sidecar_path": str(sidecar_ws),
        "sidecar_sha256": sidecar_sha,
        "sidecar_mb": round(sidecar_mb, 2),
        "muon_backend": str(args.muon_backend),
        "param_counts": p_counts,
        "steps": int(args.steps),
        "train_wall_sec": round(train_wall, 1),
        "total_wall_sec": round(time.monotonic() - t_start, 1),
        "vel_end": round(float(np.mean(hist_vel[-25:])), 5) if hist_vel else None,
        "cf_loss_end": round(float(np.mean(hist_cf[-25:])), 6) if hist_cf else None,
        "cf_win_end": round(float(np.mean(hist_cf_win[-25:])), 4) if hist_cf_win else None,
        "spectra_before": spec_before,
        "spectra_after": spec_after,
        "counterfactual_before": cf_before,
        "counterfactual_after": cf_after,
        "quant_256_sidecar_only_summary": _q_sum(quant_sidecar_only),
        "quant_256_stacked_summary": _q_sum(quant_stacked),
    }
    rep_p = out_dir / "scenedoc_normuon_revival_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[REPORT SAVED] {rep_p}", flush=True)

    sc_deep_mse = float(quant_sidecar_only["matched_geometry_3d_off"]["mean_mse_exact"]["deep"])
    if hf_tok and args.upload_hf:
        if sc_deep_mse <= 0.66255:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=hf_tok)
                api.upload_file(
                    path_or_fileobj=str(sidecar_nvme),
                    path_in_repo="loras/v21_scenedoc_normuon_sidecar_v1/v21_scenedoc_normuon_sidecar_v1.safetensors",
                    repo_id=str(args.hf_upload_repo),
                    repo_type="model",
                    commit_message="Add standalone Frozen-Trunk SceneDoc NorMuon Revival sidecar (geofractal_scenedoc_sidecar_v1)",
                )
                print(f"[HF] Uploaded standalone SceneDoc NorMuon sidecar -> {args.hf_upload_repo}/loras/v21_scenedoc_normuon_sidecar_v1/", flush=True)
            except Exception as exc:
                print(f"[HF WARN] {exc}", flush=True)
        else:
            print(f"[HF GATE BLOCKED] Sidecar 3D_OFF_deep={sc_deep_mse:.6f} > 0.66255; skipping HF upload (saved on /workspace only).", flush=True)

    print(f"[SCENEDOC NORMUON REVIVAL COMPLETE] total={((time.monotonic()-t_start)/60.0):.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
