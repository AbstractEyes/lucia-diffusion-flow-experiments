#!/usr/bin/env python3
"""Visual & Quantitative CFG + Negative-Prompting Calibration Suite (768px + 256px Before/After).

Validates the 4 geofractal guidance fixes live on pure-Apache clean weights (`stage_768px_v11` and `stage_256px`):
  1. Resolution-invariant per-element RMS cap (`apg_norm_cap=2.5`) vs old broken raw-L2 cap (`15.0`)
  2. Exact Rectified Flow `x0`-space APG projection (`ref = x_t - t * v_pos`) vs old noisy `v_pos` projection
  3. Independent `cfg_zero_star` scaling for positive & negative branches (zero bias when `v_neg == v_uncond`)
  4. Full-trajectory guidance (`t=1.0 -> 0.0`, no silent 4-step `t_hi=0.88` or `cfg_zero_init_t=0.95` cutoff)
     + `dpm2m` multistep history reset across `cfg_interval` transitions.

Generates 6 raw contact sheets + `cfg_calibration_metrics.json`:
  - `sheet_C1a_768_style_to_photo.png`   : 4 scenes x 6 CFG modes, repelling anime/cartoon -> photo
  - `sheet_C1b_768_style_to_illust.png`  : 4 scenes x 6 CFG modes, repelling photoreal/dslr -> illustration
  - `sheet_C2_768_object_suppression.png`: 4 scenes x 6 CFG modes, suppressing mugs/glasses/beard/hats/TV
  - `sheet_C3_768_palette_lighting.png`  : 2 scenes x 2 opposite negatives (cool vs warm) x 6 CFG modes
  - `sheet_C4_768_scale_sweep.png`       : Guidance stability sweep (`w_neg = 0.0 -> 7.5`) across 4 modes
  - `sheet_C5_256_before_vs_after.png`   : Direct BEFORE (old broken L2-cap/t_hi=0.88 APG) vs AFTER on 256px
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_ROOT_DIR / "apps"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit.flow_dit import _apg_project_delta, fp32_guard
import gradio_768_playground as pg
from gradio_768_playground import ModelManager, resolve_flow_shift


DEFAULT_768_CKPT = "AbstractPhil/lucia-diffusion-chicken-run::stages/stage_768px_v11/chicken_run_apache_706m_stage_768px_v11_phema_g8.safetensors"
DEFAULT_256_CKPT = "AbstractPhil/lucia-diffusion-chicken-run::stages/stage_256px/chicken_run_apache_706m_stage256_phema_g8.safetensors"


def _patchify_4d(x: torch.Tensor, patch_size: int = 2) -> Tuple[torch.Tensor, int, int]:
    B, C, H, W = x.shape
    gh, gw = H // patch_size, W // patch_size
    tok = x.view(B, C, gh, patch_size, gw, patch_size).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * patch_size * patch_size)
    return tok, gh, gw


def _unpatchify_4d(tok: torch.Tensor, gh: int, gw: int, channels: int = 32, patch_size: int = 2) -> torch.Tensor:
    B = tok.shape[0]
    return tok.view(B, gh, gw, channels, patch_size, patch_size).permute(0, 3, 1, 4, 2, 5).reshape(B, channels, gh * patch_size, gw * patch_size)


def _image_stats(im: Image.Image) -> Dict[str, float]:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    cmax = arr.max(axis=-1)
    cmin = arr.min(axis=-1)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    clip = float(((arr <= 0.004) | (arr >= 0.996)).mean())
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    lap = (
        np.abs(gray[1:-1, 1:-1] * 4.0 - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
    )
    warm_cool = float(arr[..., 0].mean() - arr[..., 2].mean())
    return {
        "sat": round(float(sat.mean()), 4),
        "clip": round(clip, 4),
        "sharp": round(float(lap.mean()), 5),
        "warm_cool": round(warm_cool, 4),
    }


def _img_l1(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return float(np.abs(aa - bb).mean())


def _compose_sheet(
    title: str,
    subtitle: str,
    col_headers: Sequence[str],
    rows: Sequence[Tuple[str, Sequence[Tuple[Image.Image, str]]]],
    *,
    tile_sz: int = 340,
) -> Image.Image:
    n_cols = len(col_headers)
    pad = 10
    hdr_h = 64
    row_lbl_h = 22
    cap_h = 30
    cell_h = tile_sz + cap_h
    w_tot = n_cols * tile_sz + (n_cols + 1) * pad
    h_tot = hdr_h + len(rows) * (row_lbl_h + cell_h + pad) + pad
    canvas = Image.new("RGB", (w_tot, h_tot), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(255, 226, 150))
    draw.text((pad, 24), subtitle, fill=(175, 190, 212))
    for ci, ch in enumerate(col_headers):
        draw.text((pad + ci * (tile_sz + pad) + 4, 44), ch, fill=(220, 234, 255))
    for ri, (row_lbl, cells) in enumerate(rows):
        y0 = hdr_h + ri * (row_lbl_h + cell_h + pad)
        draw.text((pad + 4, y0 + 2), row_lbl, fill=(150, 225, 255))
        for ci, (im, cap) in enumerate(cells[:n_cols]):
            thumb = ImageOps.contain(im.convert("RGB"), (tile_sz, tile_sz), method=Image.Resampling.LANCZOS)
            ox = pad + ci * (tile_sz + pad) + (tile_sz - thumb.width) // 2
            oy = y0 + row_lbl_h + (tile_sz - thumb.height) // 2
            canvas.paste(thumb, (ox, oy))
            for li, ln in enumerate(cap.splitlines()[:2]):
                draw.text((pad + ci * (tile_sz + pad) + 4, y0 + row_lbl_h + tile_sz + 2 + li * 13), ln, fill=(205, 212, 224))
    return canvas


@torch.no_grad()
def _sample_legacy_broken_apg(
    dit: Any,
    noise_tok: torch.Tensor,
    gh: int,
    gw: int,
    *,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    neg_cond: Optional[torch.Tensor],
    neg_mask: Optional[torch.Tensor],
    steps: int,
    shift: float,
    cfg: float,
    neg_scale: float,
) -> torch.Tensor:
    """Exact reproduction of the pre-fix broken APG (raw L2 norm_cap=15, v_pos ref, cfg_interval=(0.15, 0.88))."""
    x = noise_tok.float().clone()
    B = x.shape[0]
    dev = x.device
    x_dt = noise_tok.dtype
    with fp32_guard(dev):
        u = torch.linspace(0.0, 1.0, steps + 1, device=dev, dtype=torch.float32)
        ts = 1.0 - u
        if shift != 1.0:
            ts = (shift * ts) / (1.0 + (shift - 1.0) * ts)

    def _old_proj(delta: torch.Tensor, ref: torch.Tensor, eta: float) -> torch.Tensor:
        d_norm = delta.flatten(1).norm(dim=1).clamp_min(1e-8)
        scale = torch.clamp(15.0 / d_norm, max=1.0).view(-1, *([1] * (delta.ndim - 1)))
        delta = delta * scale
        r_norm = ref.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, *([1] * (ref.ndim - 1)))
        r_unit = ref / r_norm
        proj = (delta * r_unit).sum(dim=(1, 2), keepdim=True)
        d_par = proj * r_unit
        return (delta - d_par) + eta * d_par

    prev_v = None
    prev_dt = None
    for k in range(steps):
        t0, t1 = float(ts[k]), float(ts[k + 1])
        dt = t1 - t0
        tb = torch.full((B,), t0, device=dev, dtype=torch.float32)
        in_win = (0.15 <= t0 <= 0.88) and (t0 <= 0.95)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            vp = dit(x.to(x_dt), tb, gh, gw, cond=cond, cond_valid_mask=cond_mask, find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0)[0].float()
            if in_win:
                vu = dit(x.to(x_dt), tb, gh, gw, cond=uncond, cond_valid_mask=uncond_mask, find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0)[0].float()
                vn = (
                    dit(x.to(x_dt), tb, gh, gw, cond=neg_cond, cond_valid_mask=neg_mask, find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0)[0].float()
                    if (neg_cond is not None and neg_scale != 0.0)
                    else None
                )
            else:
                vu, vn = None, None
        if not in_win:
            v0 = vp
        else:
            assert vu is not None
            s_star = ((vp * vu).sum(dim=(1, 2), keepdim=True) / (vu * vu).sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)).clamp(0.5, 1.5)
            vu_cal = s_star * vu
            v0 = vp + (cfg - 1.0) * _old_proj(vp - vu_cal, vp, eta=0.1)
            if vn is not None:
                v0 = v0 - neg_scale * _old_proj(vn - vu_cal, vp, eta=0.0)
        if prev_v is None or prev_dt is None:
            x = x + dt * v0
        else:
            r = min(2.0, max(0.0, dt / prev_dt))
            x = x + dt * ((1.0 + 0.5 * r) * v0 - (0.5 * r) * prev_v)
        prev_v, prev_dt = v0, dt
    return x.to(x_dt)


@torch.no_grad()
def probe_delta_norms(
    mgr: ModelManager,
    prompt: str,
    neg_prompt: str,
    *,
    res: int,
    seed: int = 1100,
) -> Dict[str, Any]:
    """Measure real empirical RMS & raw L2 norms of `v_pos - v_uncond` and `v_neg - v_uncond` across timesteps."""
    dit = mgr.ensure_dit_loaded()
    dev = mgr.device
    lat_h = lat_w = res // 8
    pc, pm, _ = mgr.encode_prompt(prompt)
    uc, um = mgr.encode_uncond(" ")
    nc, nm = mgr.encode_uncond(neg_prompt)
    pc, pm = pc.to(dev), pm.to(dev)
    uc, um = uc.to(dev), um.to(dev)
    nc, nm = nc.to(dev), nm.to(dev)

    g = torch.Generator(device=dev).manual_seed(seed)
    x_lat = torch.randn((1, 32, lat_h, lat_w), generator=g, device=dev, dtype=torch.float32)
    x_tok, gh, gw = _patchify_4d(x_lat, 2)
    numel = int(x_tok.numel())

    rows = []
    for tv in (0.95, 0.70, 0.45, 0.20):
        tb = torch.full((1,), tv, device=dev, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            vp = dit(x_tok, tb, gh, gw, cond=pc, cond_valid_mask=pm, find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0)[0].float()
            vu = dit(x_tok, tb, gh, gw, cond=uc, cond_valid_mask=um, find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0)[0].float()
            vn = dit(x_tok, tb, gh, gw, cond=nc, cond_valid_mask=nm, find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0)[0].float()
        dp = vp - vu
        dn = vn - vu
        dp_l2 = float(dp.flatten(1).norm(dim=1).item())
        dn_l2 = float(dn.flatten(1).norm(dim=1).item())
        dp_rms = float(dp.flatten(1).pow(2).mean(dim=1).sqrt().item())
        dn_rms = float(dn.flatten(1).pow(2).mean(dim=1).sqrt().item())
        rows.append({
            "t": tv,
            "d_pos_l2": round(dp_l2, 2),
            "d_pos_rms": round(dp_rms, 4),
            "old_l2_cap15_scale_pos": round(min(1.0, 15.0 / max(dp_l2, 1e-8)), 4),
            "new_rms_cap2p5_scale_pos": round(min(1.0, 2.5 / max(dp_rms, 1e-8)), 4),
            "d_neg_l2": round(dn_l2, 2),
            "d_neg_rms": round(dn_rms, 4),
            "old_l2_cap15_scale_neg": round(min(1.0, 15.0 / max(dn_l2, 1e-8)), 4),
            "new_rms_cap2p5_scale_neg": round(min(1.0, 2.5 / max(dn_rms, 1e-8)), 4),
        })
    return {"res": res, "numel": numel, "sqrt_numel": round(math.sqrt(numel), 2), "timesteps": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-768", default=DEFAULT_768_CKPT)
    ap.add_argument("--ckpt-256", default=DEFAULT_256_CKPT)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=4.8)
    ap.add_argument("--out-dir", default="/content/cfg_calibration_out")
    ap.add_argument("--hf-repo", default="AbstractPhil/lucia-diffusion-chicken-run")
    ap.add_argument("--audit-tag", default="cfg_neg_fix_calibration")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args()

    t_start = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 768px v1.1 clean model (48 GB A40 holds DiT + Lucia 2B + FLUX.2 VAE cleanly with low_vram=False!)
    print(f"[CFG-CAL] Loading 768px v1.1: {args.ckpt_768}", flush=True)
    mgr = ModelManager(default_spec=args.ckpt_768, low_vram=False, autocast_dtype="bf16")
    dit = mgr.ensure_dit_loaded()
    dit.set_fast_sdpa(True)
    dev = mgr.device
    shift_768 = resolve_flow_shift(768, 768, 3.1, True)
    print(f"[CFG-CAL] Loaded 768px on {dev} | shift={shift_768} | steps={args.steps} | cfg={args.cfg}", flush=True)

    # Empirical delta norm diagnostic at 768px
    norm_768 = probe_delta_norms(
        mgr,
        "A red fox standing in a sunlit pine forest",
        "anime, cartoon, illustration, drawing, cel-shaded, comic",
        res=768,
    )
    print(f"[NORM-PROBE 768px] {json.dumps(norm_768)}", flush=True)

    # Pre-encode blank uncond once
    unc_c, unc_m = mgr.encode_uncond(" ")
    unc_c, unc_m = unc_c.to(dev), unc_m.to(dev)

    def _gen_one(
        prompt: str,
        neg: Optional[str],
        *,
        res: int,
        shift: float,
        seed: int,
        cfg: float = args.cfg,
        neg_scale: float = 3.0,
        mode: str = "bare",
        steps: int = args.steps,
    ) -> Tuple[Image.Image, float]:
        lat_h = lat_w = res // 8
        pc, pm, _ = mgr.encode_prompt(prompt)
        pc, pm = pc.to(dev), pm.to(dev)
        nc, nm = (None, None)
        if neg is not None:
            nc, nm = mgr.encode_uncond(neg)
            nc, nm = nc.to(dev), nm.to(dev)

        g = torch.Generator(device=dev).manual_seed(int(seed))
        x0_noise = torch.randn((1, 32, lat_h, lat_w), generator=g, device=dev, dtype=torch.float32)
        x_tok, gh, gw = _patchify_4d(x0_noise, 2)

        dit_cur = mgr.ensure_dit_loaded()
        t0 = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if mode == "old_broken_apg":
                z_tok = _sample_legacy_broken_apg(
                    dit_cur, x_tok, gh, gw,
                    cond=pc, cond_mask=pm, uncond=unc_c, uncond_mask=unc_m,
                    neg_cond=nc, neg_mask=nm, steps=18, shift=shift, cfg=cfg, neg_scale=neg_scale,
                )
            elif mode == "bare":
                z_tok = dit_cur.cfg_sample(
                    x_tok, gh, gw, steps=steps, method="dpm2m", cfg_scale=cfg, flow_shift=shift,
                    cond=pc, cond_valid_mask=pm, uncond=unc_c, uncond_valid_mask=unc_m,
                    find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                    guidance_mode="standard", batch_cfg=True, use_static_cache=True,
                )
            elif mode == "2br_std":
                z_tok = dit_cur.cfg_sample(
                    x_tok, gh, gw, steps=steps, method="dpm2m", cfg_scale=cfg, flow_shift=shift,
                    cond=pc, cond_valid_mask=pm, uncond=None, uncond_valid_mask=None,
                    neg_cond=nc, neg_valid_mask=nm,
                    find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                    guidance_mode="standard", batch_cfg=True, use_static_cache=True,
                )
            elif mode == "3br_std":
                z_tok = dit_cur.cfg_sample(
                    x_tok, gh, gw, steps=steps, method="dpm2m", cfg_scale=cfg, flow_shift=shift,
                    cond=pc, cond_valid_mask=pm, uncond=unc_c, uncond_valid_mask=unc_m,
                    neg_cond=nc, neg_valid_mask=nm, neg_scale=neg_scale,
                    find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                    guidance_mode="standard", batch_cfg=True, use_static_cache=True,
                )
            elif mode == "2br_x0apg":
                z_tok = dit_cur.cfg_sample(
                    x_tok, gh, gw, steps=steps, method="dpm2m", cfg_scale=cfg, flow_shift=shift,
                    cond=pc, cond_valid_mask=pm, uncond=None, uncond_valid_mask=None,
                    neg_cond=nc, neg_valid_mask=nm,
                    find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                    guidance_mode="apg", apg_eta=0.35, apg_norm_cap=2.5, cfg_zero_star=True,
                    batch_cfg=True, use_static_cache=True,
                )
            elif mode == "3br_x0apg_eta35":
                z_tok = dit_cur.cfg_sample(
                    x_tok, gh, gw, steps=steps, method="dpm2m", cfg_scale=cfg, flow_shift=shift,
                    cond=pc, cond_valid_mask=pm, uncond=unc_c, uncond_valid_mask=unc_m,
                    neg_cond=nc, neg_valid_mask=nm, neg_scale=neg_scale,
                    find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                    guidance_mode="apg", apg_eta=0.35, apg_neg_eta=0.35, apg_norm_cap=2.5, cfg_zero_star=True,
                    batch_cfg=True, use_static_cache=True,
                )
            elif mode == "3br_x0apg_orth":
                z_tok = dit_cur.cfg_sample(
                    x_tok, gh, gw, steps=steps, method="dpm2m", cfg_scale=cfg, flow_shift=shift,
                    cond=pc, cond_valid_mask=pm, uncond=unc_c, uncond_valid_mask=unc_m,
                    neg_cond=nc, neg_valid_mask=nm, neg_scale=neg_scale,
                    find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                    guidance_mode="apg", apg_eta=0.35, apg_neg_eta=0.0, apg_norm_cap=2.5, cfg_zero_star=True,
                    batch_cfg=True, use_static_cache=True,
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.monotonic() - t0
        z_4d = _unpatchify_4d(z_tok.float(), gh, gw, channels=32, patch_size=2)
        pil = mgr.vae_decode_latents(z_4d)[0]
        return pil, elapsed

    # 6 clean matched-solver columns for C1a, C1b, C2, C3
    COL_SPECS = [
        ("1. Bare (Std CFG)", "bare", 0.0),
        ("2. 2-Br Std Replace", "2br_std", 0.0),
        ("3. 3-Br Std (w_neg=3.0)", "3br_std", 3.0),
        ("4. 2-Br x0-APG (eta=0.35)", "2br_x0apg", 0.0),
        ("5. 3-Br x0-APG (eta=0.35)", "3br_x0apg_eta35", 3.0),
        ("6. 3-Br x0-APG (neg orth)", "3br_x0apg_orth", 3.5),
    ]
    COL_HEADERS = [c[0] for c in COL_SPECS]

    sheets: Dict[str, str] = {}
    summary: Dict[str, Any] = {
        "ckpt_768": args.ckpt_768,
        "ckpt_256": args.ckpt_256,
        "steps": args.steps,
        "cfg": args.cfg,
        "shift_768": shift_768,
        "norm_probe_768": norm_768,
        "sheets_metrics": {},
    }

    # --- Sheet C1a & C1b: Cross-Style & Domain Repulsion (768px) ---
    N1_CASES = [
        ("Fox Forest", "A red fox standing in a sunlit pine forest", 1100),
        ("Pet Bus", "A cheerful yellow vintage city bus packed with fluffy dogs, cats, and bunnies peeking out every window on a sunny lane", 1101),
        ("Coat Street", "A confident adult woman in an emerald wool coat walking along a cobblestone city street", 1102),
        ("Lake Cottage", "A cozy stone cottage beside a calm mountain lake on a clear morning", 1103),
    ]
    NEG_PHOTO = "anime, cartoon, illustration, drawing, cel-shaded, comic"
    NEG_ILLUST = "photorealistic, photograph, realistic, dslr camera, photo"

    c1_bare_cache: Dict[str, Image.Image] = {}
    for tag_key, neg_txt, title_str, fname in [
        ("C1a", NEG_PHOTO, "C1a (768px): Style Repulsion -> Photo (neg = anime, cartoon, illustration, drawing, comic)", "sheet_C1a_768_style_to_photo.png"),
        ("C1b", NEG_ILLUST, "C1b (768px): Style Repulsion -> Illustration (neg = photorealistic, photograph, dslr camera, photo)", "sheet_C1b_768_style_to_illust.png"),
    ]:
        rows_vis = []
        m_rows = []
        for label, prompt, seed in N1_CASES:
            cells = []
            row_stat = {"label": label, "cols": {}}
            for chdr, mkey, wneg in COL_SPECS:
                if mkey == "bare" and label in c1_bare_cache:
                    im, dt_s = c1_bare_cache[label], 0.0
                else:
                    im, dt_s = _gen_one(prompt, (None if mkey == "bare" else neg_txt), res=768, shift=shift_768, seed=seed, neg_scale=wneg, mode=mkey)
                    if mkey == "bare":
                        c1_bare_cache[label] = im
                st_i = _image_stats(im)
                l1 = 0.0 if mkey == "bare" else _img_l1(im, c1_bare_cache[label])
                cap = f"sat={st_i['sat']:.2f} clip={st_i['clip']:.3f}\nL1={l1:.3f} {dt_s:.2f}s"
                cells.append((im, cap))
                row_stat["cols"][mkey] = {**st_i, "l1_vs_bare": round(l1, 4), "sec": round(dt_s, 3)}
            rows_vis.append((f"{label}: \"{prompt[:78]}\"", cells))
            m_rows.append(row_stat)
            print(f"  [{tag_key} 768px] {label} | L1s: " + ", ".join(f"{k}={v['l1_vs_bare']:.3f}" for k, v in row_stat["cols"].items() if k != "bare"), flush=True)
        p_out = out_dir / fname
        _compose_sheet(title_str, f"768x768 | dpm2m {args.steps} steps | cfg={args.cfg} | shift={shift_768} | RMS cap=2.5 | x0-space APG", COL_HEADERS, rows_vis).save(p_out)
        sheets[tag_key] = str(p_out)
        summary["sheets_metrics"][tag_key] = m_rows

    # --- Sheet C2: Object & Attribute Suppression (768px) ---
    N2_CASES = [
        ("Cafe Table", "A sunlit wooden cafe table beside a bright window", "coffee mug, cup, laptop, phone, teacup", 2200),
        ("Studio Man", "An editorial studio portrait photograph of an adult man in his thirties", "glasses, sunglasses, beard, mustache, hat", 2201),
        ("Park Woman", "A candid photograph of an adult woman in a tailored wool coat in a city park", "hat, sunglasses, umbrella, handbag, glasses", 2202),
        ("Living Room", "A sunlit minimalist living room with a linen sofa and oak coffee table", "television, potted plant, floor lamp, rug", 2203),
    ]
    rows_c2, m_c2 = [], []
    for label, prompt, neg_txt, seed in N2_CASES:
        cells = []
        row_stat = {"label": label, "neg": neg_txt, "cols": {}}
        bare_im = None
        for chdr, mkey, wneg in COL_SPECS:
            im, dt_s = _gen_one(prompt, (None if mkey == "bare" else neg_txt), res=768, shift=shift_768, seed=seed, neg_scale=wneg, mode=mkey)
            if mkey == "bare":
                bare_im = im
            assert bare_im is not None
            st_i = _image_stats(im)
            l1 = 0.0 if mkey == "bare" else _img_l1(im, bare_im)
            cells.append((im, f"sat={st_i['sat']:.2f} clip={st_i['clip']:.3f}\nL1={l1:.3f} {dt_s:.2f}s"))
            row_stat["cols"][mkey] = {**st_i, "l1_vs_bare": round(l1, 4), "sec": round(dt_s, 3)}
        rows_c2.append((f"{label} | neg=\"{neg_txt}\"", cells))
        m_c2.append(row_stat)
        print(f"  [C2 768px] {label} | L1s: " + ", ".join(f"{k}={v['l1_vs_bare']:.3f}" for k, v in row_stat["cols"].items() if k != "bare"), flush=True)
    p_c2 = out_dir / "sheet_C2_768_object_suppression.png"
    _compose_sheet("C2 (768px): Object & Attribute Suppression (Fixed Un-Crushed CFG vs x0-Space RMS-APG)", f"768x768 | dpm2m {args.steps} steps | cfg={args.cfg} | shift={shift_768}", COL_HEADERS, rows_c2).save(p_c2)
    sheets["C2"] = str(p_c2)
    summary["sheets_metrics"]["C2"] = m_c2

    # --- Sheet C3: Palette & Lighting Repulsion (Cool vs Warm, Zero-Burn Check, 768px) ---
    N3_ROWS = [
        ("Coastal St -> Warm (neg=night/blue)", "A picturesque coastal village street overlooking the sea", "night, dark, blue, rain, cold, shadows, moon", 3300),
        ("Coastal St -> Cool (neg=sunset/orange)", "A picturesque coastal village street overlooking the sea", "sunset, orange, warm, golden, yellow, amber, fire", 3300),
        ("Forest Path -> Warm (neg=night/blue)", "A winding dirt path through tall pine and birch trees", "night, dark, blue, rain, cold, shadows, moon", 3301),
        ("Forest Path -> Cool (neg=sunset/orange)", "A winding dirt path through tall pine and birch trees", "sunset, orange, warm, golden, yellow, amber, fire", 3301),
    ]
    c3_bare_cache: Dict[int, Image.Image] = {}
    rows_c3, m_c3 = [], []
    for label, prompt, neg_txt, seed in N3_ROWS:
        cells = []
        row_stat = {"label": label, "cols": {}}
        for chdr, mkey, wneg in COL_SPECS:
            if mkey == "bare" and seed in c3_bare_cache:
                im, dt_s = c3_bare_cache[seed], 0.0
            else:
                im, dt_s = _gen_one(prompt, (None if mkey == "bare" else neg_txt), res=768, shift=shift_768, seed=seed, neg_scale=wneg, mode=mkey)
                if mkey == "bare":
                    c3_bare_cache[seed] = im
            st_i = _image_stats(im)
            l1 = 0.0 if mkey == "bare" else _img_l1(im, c3_bare_cache[seed])
            cells.append((im, f"sat={st_i['sat']:.2f} clip={st_i['clip']:.3f}\nwarm={st_i['warm_cool']:+.3f} L1={l1:.3f}"))
            row_stat["cols"][mkey] = {**st_i, "l1_vs_bare": round(l1, 4), "sec": round(dt_s, 3)}
        rows_c3.append((label, cells))
        m_c3.append(row_stat)
        print(f"  [C3 768px] {label} | warm: " + ", ".join(f"{k}={v['warm_cool']:+.3f}(clip={v['clip']:.3f})" for k, v in row_stat["cols"].items()), flush=True)
    p_c3 = out_dir / "sheet_C3_768_palette_lighting.png"
    _compose_sheet("C3 (768px): Palette & Lighting Repulsion — Chroma Burn vs Clean Shift", f"768x768 | dpm2m {args.steps} steps | cfg={args.cfg} | Checking warm/cool steering vs clipping", COL_HEADERS, rows_c3).save(p_c3)
    sheets["C3"] = str(p_c3)
    summary["sheets_metrics"]["C3"] = m_c3

    # --- Sheet C4: Scale Stability Sweep (`w_neg = 0.0 -> 7.5`, 768px) ---
    SWEEP_PROMPT = "A red fox sitting in a snowy pine forest in crisp daylight"
    SWEEP_NEG = "anime, cartoon, illustration, painting, blurry, oversaturated"
    SWEEP_SCALES = [0.0, 1.5, 3.0, 5.0, 7.5]
    SWEEP_ROWS_CFG = [
        ("Row 1: 3-Br Decoupled Standard", "3br_std"),
        ("Row 2: 3-Br x0-APG (eta=0.35 / neg_eta=0.35)", "3br_x0apg_eta35"),
        ("Row 3: 3-Br x0-APG (eta=0.35 / neg_eta=0.0 orth)", "3br_x0apg_orth"),
        ("Row 4: 2-Br x0-APG Replace (cfg=4.5 -> 9.0)", "2br_x0apg"),
    ]
    rows_c4, m_c4 = [], []
    for rlbl, mkey in SWEEP_ROWS_CFG:
        cells = []
        rstat = {"mode": mkey, "points": []}
        base_im = None
        for ws in SWEEP_SCALES:
            if ws == 0.0:
                # True matched-mode bare point (for 3br_std -> bare standard; for APG modes -> APG with neg=None)
                if mkey == "3br_std":
                    im, dt_s = _gen_one(SWEEP_PROMPT, None, res=768, shift=shift_768, seed=5500, cfg=4.5, mode="bare")
                else:
                    # 2-branch APG bare (neg=None -> standard positive+uncond with fixed x0-APG!)
                    pc, pm, _ = mgr.encode_prompt(SWEEP_PROMPT)
                    pc, pm = pc.to(dev), pm.to(dev)
                    g = torch.Generator(device=dev).manual_seed(5500)
                    x_tok, gh, gw = _patchify_4d(torch.randn((1, 32, 96, 96), generator=g, device=dev), 2)
                    t0 = time.monotonic()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        z_tok = dit.cfg_sample(
                            x_tok, gh, gw, steps=args.steps, method="dpm2m", cfg_scale=4.5, flow_shift=shift_768,
                            cond=pc, cond_valid_mask=pm, uncond=unc_c, uncond_valid_mask=unc_m,
                            find_enabled=False, imprint3d_scale=0.0, scene_scale=0.0,
                            guidance_mode="apg", apg_eta=0.35, apg_norm_cap=2.5, cfg_zero_star=True,
                            batch_cfg=True, use_static_cache=True,
                        )
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    dt_s = time.monotonic() - t0
                    im = mgr.vae_decode_latents(_unpatchify_4d(z_tok.float(), gh, gw, 32, 2))[0]
                base_im = im
                tag_w = "w=0.0 (Bare)"
            elif mkey == "2br_x0apg":
                cfg_cur = 4.5 + 0.6 * ws
                im, dt_s = _gen_one(SWEEP_PROMPT, SWEEP_NEG, res=768, shift=shift_768, seed=5500, cfg=cfg_cur, mode=mkey)
                tag_w = f"cfg={cfg_cur:.1f}"
            else:
                im, dt_s = _gen_one(SWEEP_PROMPT, SWEEP_NEG, res=768, shift=shift_768, seed=5500, cfg=4.5, neg_scale=ws, mode=mkey)
                tag_w = f"w_neg={ws:.1f}"
            assert base_im is not None
            st_i = _image_stats(im)
            l1 = 0.0 if ws == 0.0 else _img_l1(im, base_im)
            cells.append((im, f"{tag_w} | L1={l1:.3f}\nsat={st_i['sat']:.2f} clip={st_i['clip']:.3f}"))
            rstat["points"].append({"w_neg": ws, **st_i, "l1_vs_w0": round(l1, 4), "sec": round(dt_s, 3)})
        rows_c4.append((rlbl, cells))
        m_c4.append(rstat)
        print(f"  [C4 768px] {mkey} | sat={[p['sat'] for p in rstat['points']]} clip={[p['clip'] for p in rstat['points']]}", flush=True)
    p_c4 = out_dir / "sheet_C4_768_scale_sweep.png"
    _compose_sheet(
        "C4 (768px): Negative Guidance Scale Sweep (w_neg = 0.0 -> 7.5, Matched Seed)",
        f"Prompt: \"{SWEEP_PROMPT}\" | Neg: \"{SWEEP_NEG}\"",
        [f"w_neg = {w:.1f}" for w in SWEEP_SCALES],
        rows_c4,
    ).save(p_c4)
    sheets["C4"] = str(p_c4)
    summary["sheets_metrics"]["C4"] = m_c4

    # --- Sheet C5: Direct 256px BEFORE (Old Broken APG) vs AFTER (Fixed CFG/APG) ---
    print(f"\n[CFG-CAL] Switching to 256px checkpoint for direct Before/After verification: {args.ckpt_256}", flush=True)
    mgr.load_checkpoint(args.ckpt_256)
    dit256 = mgr.ensure_dit_loaded()
    dit256.set_fast_sdpa(True)
    shift_256 = 1.5
    norm_256 = probe_delta_norms(
        mgr,
        "A red fox standing in a sunlit pine forest",
        "anime, cartoon, illustration, drawing, cel-shaded, comic",
        res=256,
    )
    summary["norm_probe_256"] = norm_256
    print(f"[NORM-PROBE 256px] {json.dumps(norm_256)}", flush=True)

    C5_CASES = [
        ("Fox Forest (N1 R1)", "A red fox standing in a sunlit pine forest", NEG_PHOTO, 1100),
        ("Studio Man (N2 R2)", "An editorial studio portrait photograph of an adult man in his thirties", "glasses, sunglasses, beard, mustache, hat", 2201),
        ("Forest Path (N3 R2)", "A winding dirt path through tall pine and birch trees", "night, dark, blue, rain, cold, shadows, moon", 3301),
        ("Soft Portrait (N4 R2)", "Detailed studio portrait photograph of an adult woman smiling softly in natural window light", "blurry, out of focus, oversaturated, washed out, jpeg artifacts, deformed", 4401),
    ]
    C5_COLS = [
        ("1. OLD Broken APG (Bare)", "old_broken_apg", True, 0.0),
        ("2. OLD Broken APG (+Neg)", "old_broken_apg", False, 2.2),
        ("3. FIXED Bare (Std CFG)", "bare", True, 0.0),
        ("4. FIXED 3-Br Std (w=3.0)", "3br_std", False, 3.0),
        ("5. FIXED 2-Br x0-APG", "2br_x0apg", False, 0.0),
        ("6. FIXED 3-Br x0-APG (0.35)", "3br_x0apg_eta35", False, 3.0),
        ("7. FIXED 3-Br x0-APG (orth)", "3br_x0apg_orth", False, 3.5),
    ]
    rows_c5, m_c5 = [], []
    for label, prompt, neg_txt, seed in C5_CASES:
        cells = []
        rstat = {"label": label, "cols": {}}
        fixed_bare_im = None
        for chdr, mkey, is_bare, wneg in C5_COLS:
            im, dt_s = _gen_one(prompt, (None if is_bare else neg_txt), res=256, shift=shift_256, seed=seed, neg_scale=wneg, mode=mkey)
            if chdr.startswith("3. FIXED Bare"):
                fixed_bare_im = im
            st_i = _image_stats(im)
            l1 = 0.0 if (fixed_bare_im is None or chdr.startswith("3.")) else _img_l1(im, fixed_bare_im)
            cells.append((im, f"sat={st_i['sat']:.2f} clip={st_i['clip']:.3f}\nsharp={st_i['sharp']:.4f}"))
            rstat["cols"][chdr] = {**st_i, "l1_vs_fixed_bare": round(l1, 4)}
        rows_c5.append((f"{label} | neg=\"{neg_txt[:56]}\"", cells))
        m_c5.append(rstat)
        print(f"  [C5 256px] {label} done", flush=True)
    p_c5 = out_dir / "sheet_C5_256_before_vs_after.png"
    _compose_sheet(
        "C5 (256px): Direct BEFORE (Old Broken L2-cap=15 / t_hi=0.88 APG) vs AFTER (Fixed RMS x0-Space APG & CFG)",
        "Exact same 4 failure prompts from previous N1-N4 sheets — proving the root-cause fix visually",
        [c[0] for c in C5_COLS],
        rows_c5,
        tile_sz=256,
    ).save(p_c5)
    sheets["C5"] = str(p_c5)
    summary["sheets_metrics"]["C5"] = m_c5

    summary["sheets"] = sheets
    summary["total_wall_sec"] = round(time.monotonic() - t_start, 1)
    m_path = out_dir / "cfg_calibration_metrics.json"
    m_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[CFG-CAL DONE in {summary['total_wall_sec']:.1f}s] Saved {len(sheets)} sheets + metrics -> {out_dir}", flush=True)

    if args.upload_hf:
        tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
        from huggingface_hub import CommitOperationAdd, HfApi
        api = HfApi(token=tok or None)
        ops = [CommitOperationAdd(path_in_repo=f"audits/{args.audit_tag}/cfg_calibration_metrics.json", path_or_fileobj=str(m_path))]
        for k, sp in sheets.items():
            p = Path(sp)
            ops.append(CommitOperationAdd(path_in_repo=f"audits/{args.audit_tag}/{p.name}", path_or_fileobj=str(p)))
        info = api.create_commit(
            repo_id=args.hf_repo,
            repo_type="model",
            operations=ops,
            commit_message=f"Upload 6-sheet CFG & x0-space RMS-APG calibration suite ({args.audit_tag})",
        )
        print(f"[HF] Uploaded all {len(sheets)} sheets + metrics -> {info.commit_url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
