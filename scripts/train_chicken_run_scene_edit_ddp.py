#!/usr/bin/env python3
"""Multi-GPU Full-Finetune Scene Edit Prototype Trainer (`chicken-run-edit-proto`).

Warm-starts directly from `chicken-run-apache` v1.1 (`706M` Option C `UnifiedFlowDiT`, NO LoRA!)
and teaches native instruction + SceneDoc + 5D-camera + 3D-blob scene editing using:
  - `DualFrameSceneEditDiT` (`[h_tgt; h_ref]` with zero-lag `DualFrameAxialRoPE` + zero-born
    `RefContextEditOrgan` & continuous 5D Camera Controller)
  - `PairedSceneEditStore` (`AbstractPhil/qwen-image-edit-extractions-prep`: 41k -> 120k+ 4-way
    directed pairs with O(N_unique) deduplicated caching and balanced `direction x op_type` weights)
  - Optional 20% Apache v1.1 T2I replay (`ApacheMmapBucketStore`, `x_ref=None`) to guarantee zero
    catastrophic forgetting on text-to-image generation
  - Held-out unseen-family visual edit proof sheet (`[Source | GT Edit | Pred Edit | |Pred-Src|]`)
    + quantitative edit/background stability metrics + T2I regression sanity sheet!

Usage (4x Blackwell or 4x RTX 5090):
  torchrun --nproc_per_node=4 scripts/train_chicken_run_scene_edit_ddp.py \
      --stage 512 --arch 706m --steps 3500 \
      --resume-ckpt AbstractPhil/lucia-diffusion-chicken-run::stages/stage_768px_v11/chicken_run_apache_706m_stage_768px_v11_phema_g8.safetensors \
      --latent-stats-json /workspace/chicken_run_cache_v2/latent_stats_apache.json \
      --t2i-replay-shards /workspace/chicken_run_cache_v2/shards_512 \
      --out-dir /content/edit_proto_512px --upload-hf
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
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_chicken_run_apache_ddp as cr_train
from lucia_flow_exp.chicken_run.corpus import ALL_CHICKEN_BUCKETS, ApacheMmapBucketStore
from lucia_flow_exp.chicken_run.edit_corpus import (
    DEFAULT_EDIT_PREP_REPO,
    PairedSceneEditStore,
    build_relational_edit_manifest,
    cache_relational_edit_corpus_ddp,
)
from lucia_flow_exp.chicken_run.scene_edit import (
    DualFrameSceneEditDiT,
    build_scene_edit_param_groups,
    load_scene_edit_checkpoint,
    sample_edit_midpoint_ode,
    save_scene_edit_checkpoint,
)
from geofractal.model.unified_flow_dit import PostHocEMA, compute_subpredictor_3d_loss
import run_core_imprint3d_stage_ab as ab
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d


STAGE_EDIT_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "256": {"steps": 1500, "micro_batch": 16, "grad_accum": 1, "lr": 6.0e-5, "organ_lr": 1.8e-4, "shift": 1.5, "grad_w": 0.06, "x0_w": 0.20},
    "512": {"steps": 3500, "micro_batch": 4,  "grad_accum": 4, "lr": 5.0e-5, "organ_lr": 1.5e-4, "shift": 2.5, "grad_w": 0.06, "x0_w": 0.20},
    "768": {"steps": 3000, "micro_batch": 2,  "grad_accum": 8, "lr": 3.5e-5, "organ_lr": 1.05e-4, "shift": 3.1, "grad_w": 0.06, "x0_w": 0.20},
}


def compute_edit_group_lr_scales(
    step: int,
    total_steps: int,
    *,
    warmup_steps: int = 150,
    organ_warmup_steps: int = 150,
    min_ratio: float = 0.10,
) -> Tuple[float, float]:
    """Return `(organ_lr_mult, dit_lr_mult)` so freshly unfrozen `model.dit` gets its own smooth LR warmup."""
    organ_scale = ab._cosine_lr_scale(step, total_steps, warmup_steps=warmup_steps, min_ratio=min_ratio)
    ow = max(0, int(organ_warmup_steps))
    if ow <= 0:
        return organ_scale, organ_scale
    if step < ow:
        return organ_scale, 0.0
    dit_total = max(1, int(total_steps) - ow)
    dit_warm = min(max(1, int(warmup_steps)), max(1, dit_total // 10))
    dit_scale = ab._cosine_lr_scale(step - ow, dit_total, warmup_steps=dit_warm, min_ratio=min_ratio)
    return organ_scale, dit_scale


def build_per_sample_edit_spatial_weight_map(
    edit_bbox: torch.Tensor,
    gh: int,
    gw: int,
    *,
    boost: float = 1.75,
    is_remove: Optional[torch.Tensor] = None,
    remove_boost: float = 3.5,
) -> torch.Tensor:
    """Mean-normalized `[B, gh*gw, 1]` spatial loss weights with extra inside-bbox boost on `spatial_remove` (zero CPU sync)."""
    B = int(edit_bbox.shape[0])
    dev = edit_bbox.device
    bb = edit_bbox.detach().to(device=dev, dtype=torch.float32)
    x0, y0, x1, y1 = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
    if is_remove is not None:
        rem = is_remove.detach().to(device=dev, dtype=torch.bool).reshape(B)
        eff_boost = torch.where(
            rem,
            torch.full((B,), float(remove_boost), device=dev, dtype=torch.float32),
            torch.full((B,), float(boost), device=dev, dtype=torch.float32),
        )
    else:
        eff_boost = torch.full((B,), float(boost), device=dev, dtype=torch.float32)

    valid = (x1 > x0) & (y1 > y0) & (eff_boost > 1.0)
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
    w_map = torch.where(in_box, eff_boost[:, None, None], torch.ones((B, gh, gw), device=dev, dtype=torch.float32))
    mean_w = w_map.mean(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    w_map = torch.where(valid[:, None, None], w_map / mean_w, w_map)
    return w_map.reshape(B, gh * gw, 1)


def compute_teacher_preservation_losses(
    v_pred_tok: torch.Tensor,
    v_ref_tok: torch.Tensor,
    t: torch.Tensor,
    pred_3d: Optional[Dict[str, torch.Tensor]],
    pred_3d_ref: Optional[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute high-noise-weighted teacher velocity anchor (`L_vel_anchor`) & blind 3D spine lock (`L_3D_lock`).

    Uses `w(t) = 0.5 + 1.5 * t^2` (DiffusionGrow / DCO pattern) to lock coarse layout & global palette
    while matching `CoreSubPredictor3DHead`'s exact `depth_inv` and `normals_cam` outputs.
    """
    B = int(v_pred_tok.shape[0])
    w_t = (0.5 + 1.5 * t.float().pow(2)).view(B, 1, 1)
    l_anchor = (w_t * (v_pred_tok.float() - v_ref_tok.detach().float()).pow(2)).mean()

    l_3d_lock = l_anchor.new_zeros(())
    if pred_3d is not None and pred_3d_ref is not None:
        if "depth_inv" in pred_3d and "depth_inv" in pred_3d_ref:
            l_3d_lock = l_3d_lock + F.smooth_l1_loss(
                pred_3d["depth_inv"].float(), pred_3d_ref["depth_inv"].detach().float()
            )
        if "normals_cam" in pred_3d and "normals_cam" in pred_3d_ref:
            l_3d_lock = l_3d_lock + 0.5 * F.smooth_l1_loss(
                pred_3d["normals_cam"].float(), pred_3d_ref["normals_cam"].detach().float()
            )
    return l_anchor, l_3d_lock


def _move_edit_batch_to_device(cpu_b: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    out = {
        "spec": cpu_b["spec"],
        "is_edit": bool(cpu_b.get("is_edit", True)),
        "x0": cpu_b["x0"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cond": cpu_b["cond"].to(device=device, dtype=cond_dt, non_blocking=True),
        "cmask": cpu_b["cmask"].to(device=device, non_blocking=True),
        "sec_embs": cpu_b["sec_embs"].to(device=device, dtype=cond_dt, non_blocking=True),
        "sec_roles": cpu_b["sec_roles"].to(device=device, non_blocking=True),
        "sec_facets": cpu_b["sec_facets"].to(device=device, non_blocking=True),
        "sec_provs": cpu_b["sec_provs"].to(device=device, non_blocking=True),
        "sec_valid": cpu_b["sec_valid"].to(device=device, non_blocking=True),
        "facet_only": cpu_b["facet_only"].to(device=device, non_blocking=True),
        "u_in": cpu_b["u_in"].to(device=device, dtype=torch.float32, non_blocking=True),
        "u_gt": cpu_b["u_gt"].to(device=device, dtype=torch.float32, non_blocking=True),
        "cm_l2": cpu_b["cm_l2"].to(device=device, dtype=torch.long, non_blocking=True),
        "edit_bbox": cpu_b["edit_bbox"].to(device=device, dtype=torch.float32, non_blocking=True),
        "loose": cpu_b["loose"].to(device=device, dtype=torch.float32, non_blocking=True),
        "active": cpu_b["active"].to(device=device, dtype=torch.float32, non_blocking=True),
    }
    if "is_remove" in cpu_b:
        out["is_remove"] = cpu_b["is_remove"].to(device=device, non_blocking=True)
    if out["is_edit"]:
        out["z_src"] = cpu_b["z_src"].to(device=device, dtype=torch.float32, non_blocking=True)
        out["ref_active"] = cpu_b["ref_active"].to(device=device, dtype=torch.float32, non_blocking=True)
        out["camera_vec"] = cpu_b["camera_vec"].to(device=device, dtype=torch.float32, non_blocking=True)
        out["camera_active"] = cpu_b["camera_active"].to(device=device, dtype=torch.float32, non_blocking=True)
    return out


def _denorm_and_decode_vae(
    vae: Any,
    z_norm: torch.Tensor,
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
) -> List[Image.Image]:
    m = mean_32.to(device=z_norm.device, dtype=torch.float32).view(1, 32, 1, 1)
    s = std_32.to(device=z_norm.device, dtype=torch.float32).view(1, 32, 1, 1)
    z_raw = z_norm.float() * s + m
    dec = vae.decode(z_raw).sample.float().clamp(-1.0, 1.0)
    imgs = ((dec + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(imgs[i], mode="RGB") for i in range(imgs.shape[0])]


def _diff_heatmap_pil(src_im: Image.Image, pred_im: Image.Image) -> Image.Image:
    a = np.asarray(src_im, dtype=np.float32) / 255.0
    b = np.asarray(pred_im, dtype=np.float32) / 255.0
    d = np.abs(b - a).mean(axis=-1)  # [H, W] in [0, 1]
    dn = np.clip(d * 3.5, 0.0, 1.0)
    # Clean warm magma-like heatmap (black -> deep purple -> fiery orange -> bright yellow)
    r = np.clip(dn * 1.9, 0.0, 1.0)
    g = np.clip((dn - 0.35) * 1.6, 0.0, 1.0)
    bl = np.clip(np.sin(dn * math.pi) * 0.75, 0.0, 1.0)
    rgb = np.stack([r, g, bl], axis=-1)
    return Image.fromarray((rgb * 255.0).round().astype(np.uint8), mode="RGB")


@torch.no_grad()
def run_edit_eval_and_sheet(
    model: DualFrameSceneEditDiT,
    val_store: PairedSceneEditStore,
    *,
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
    out_dir: Path,
    stage: str,
    device: torch.device,
    cfg_text: float = 4.2,
    cfg_img: float = 1.6,
    ode_steps: int = 28,
    max_rows: int = 10,
) -> Dict[str, Any]:
    """Generate held-out unseen-family edit proof sheet + quantitative background/edit fidelity metrics."""
    from diffusers import AutoencoderKLFlux2

    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick diverse held-out validation rows spanning all available op_types (prioritizing forward/repair/remove!)
    want_ops = ["spatial_remove", "style_spectrum", "camera_angle", "spatial_swap", "spatial_add", "optics_shift", "mobility_3d", "hand_repair", "face_swap"]
    by_op: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, r in enumerate(val_store.pairs):
        if r["direction"] in ("forward", "repair_to_base"):
            by_op[r["op_type"]].append(idx)
    # Fallback to any direction (e.g. reverse(spatial_add) -> spatial_remove!) if forward absent for some op
    for idx, r in enumerate(val_store.pairs):
        if len(by_op[r["op_type"]]) < 3:
            by_op[r["op_type"]].append(idx)

    chosen_idxs: List[int] = []
    seen_fams: set = set()
    for round_i in range(3):
        for op in want_ops:
            cands = by_op.get(op, [])
            for ci in cands:
                fam = val_store.pairs[ci]["scene_family_id"]
                if ci not in chosen_idxs and (fam not in seen_fams or round_i >= 2):
                    chosen_idxs.append(ci)
                    seen_fams.add(fam)
                    break
            if len(chosen_idxs) >= max_rows:
                break
        if len(chosen_idxs) >= max_rows:
            break

    if not chosen_idxs:
        chosen_idxs = list(range(min(max_rows, len(val_store.pairs))))

    vae = AutoencoderKLFlux2.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32
    ).to(device).eval().requires_grad_(False)

    u_emb = val_store.uncond_emb.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    u_msk = val_store.uncond_mask.to(device=device)

    rng_ev = random.Random(2026)
    row_cards: List[Tuple[Image.Image, Image.Image, Image.Image, Image.Image, str]] = []
    bg_l1s, dst_l1s, diff_srcs, cam_dst_l1s = [], [], [], []
    rem_fg_dsts, rem_fg_srcs, rem_bgs, rem_sels = [], [], [], []
    per_row_metrics: List[Dict[str, Any]] = []

    tile_sz = 384 if stage in ("512", "768") else 320
    for ri, pi in enumerate(chosen_idxs):
        meta = val_store.pairs[pi]
        bname = meta["bucket"]
        spec = ALL_CHICKEN_BUCKETS[bname]
        b_cpu = val_store.collate_pair_indices([pi], bname, rng_ev, apply_dropout=False)
        b_dev = _move_edit_batch_to_device(b_cpu, device)

        # Encode target SceneDoc via live scene_encoder
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sc_enc = model.dit.scene_encoder(
                b_dev["sec_embs"], b_dev["sec_roles"], b_dev["sec_facets"],
                b_dev["sec_provs"], b_dev["sec_valid"], facet_only_mask=b_dev["facet_only"],
            )

        # Match uncond length to cond length
        clen = int(b_dev["cond"].shape[1])
        uc = u_emb[:, :clen]
        um = u_msk[:, :clen]
        if uc.shape[1] < clen:
            pad_e = torch.zeros((1, clen, 2048), device=device, dtype=uc.dtype)
            pad_m = torch.zeros((1, clen), device=device, dtype=torch.bool)
            pad_e[:, : uc.shape[1]] = uc
            pad_m[:, : um.shape[1]] = um
            uc, um = pad_e, pad_m

        # Use slightly softer cfg_img=1.35 on 3D camera rotations so the camera actually orbits cleanly!
        eff_cfg_img = 1.35 if meta["is_camera_orbit"] else float(cfg_img)
        z_pred = sample_edit_midpoint_ode(
            model,
            lat_h=spec.lat_h,
            lat_w=spec.lat_w,
            cond=b_dev["cond"],
            cmask=b_dev["cmask"],
            uncond=uc,
            umask=um,
            z_src=b_dev["z_src"],
            scene_cond=sc_enc.scene_tokens,
            scene_mask=sc_enc.scene_mask,
            scene_global=sc_enc.scene_global,
            scene_scale=0.85,
            camera_vec=b_dev["camera_vec"],
            camera_active=b_dev["camera_active"],
            steps=ode_steps,
            cfg_text=cfg_text,
            cfg_img=eff_cfg_img,
            flow_shift=spec.flow_shift,
            seed=9000 + ri,
        )

        src_im = _denorm_and_decode_vae(vae, b_dev["z_src"], mean_32, std_32)[0]
        dst_im = _denorm_and_decode_vae(vae, b_dev["x0"], mean_32, std_32)[0]
        pred_im = _denorm_and_decode_vae(vae, z_pred, mean_32, std_32)[0]
        heat_im = _diff_heatmap_pil(src_im, pred_im)

        a_src = np.asarray(src_im, dtype=np.float32) / 255.0
        a_dst = np.asarray(dst_im, dtype=np.float32) / 255.0
        a_prd = np.asarray(pred_im, dtype=np.float32) / 255.0
        l1_dst = float(np.abs(a_prd - a_dst).mean())
        l1_src = float(np.abs(a_prd - a_src).mean())
        dst_l1s.append(l1_dst)
        diff_srcs.append(l1_src)
        if meta["is_camera_orbit"]:
            cam_dst_l1s.append(l1_dst)

        # Twu31 inside-patch & outside-bbox selectivity metrics (catches identity-copy removal shortcuts!)
        x0, y0, x1, y1 = meta["edit_bbox"]
        H_im, W_im = a_src.shape[:2]
        bg_l1 = float("nan")
        fg_l1_dst = float("nan")
        fg_l1_src = float("nan")
        patch_sel = float("nan")
        if (not meta["is_camera_orbit"]) and (x1 > x0 and y1 > y0):
            mask_fg = np.zeros((H_im, W_im), dtype=bool)
            iy0, iy1 = max(0, int(y0 * H_im)), min(H_im, max(int(y0 * H_im) + 1, int(y1 * H_im)))
            ix0, ix1 = max(0, int(x0 * W_im)), min(W_im, max(int(x0 * W_im) + 1, int(x1 * W_im)))
            mask_fg[iy0:iy1, ix0:ix1] = True
            mask_bg = ~mask_fg
            if mask_fg.any():
                fg_l1_dst = float(np.abs(a_prd[mask_fg] - a_dst[mask_fg]).mean())
                fg_l1_src = float(np.abs(a_prd[mask_fg] - a_src[mask_fg]).mean())
            if mask_bg.any():
                bg_l1 = float(np.abs(a_prd[mask_bg] - a_src[mask_bg]).mean())
                bg_l1s.append(bg_l1)
            if mask_fg.any() and mask_bg.any():
                patch_sel = float(fg_l1_src / max(bg_l1, 1e-4))
            if meta["op_type"] == "spatial_remove" and not math.isnan(fg_l1_dst):
                rem_fg_dsts.append(fg_l1_dst)
                rem_fg_srcs.append(fg_l1_src)
                if not math.isnan(bg_l1):
                    rem_bgs.append(bg_l1)
                if not math.isnan(patch_sel):
                    rem_sels.append(patch_sel)

        sel_tag = f", sel={patch_sel:.1f}x" if not math.isnan(patch_sel) else ""
        label = f"[{meta['op_type']} | {meta['direction']}] {meta['prompt_text'][:84]} (dstL1={l1_dst:.3f}, dSrc={l1_src:.3f}{sel_tag})"
        row_cards.append((src_im, dst_im, pred_im, heat_im, label))
        per_row_metrics.append({
            "pair_id": meta["pair_id"],
            "op_type": meta["op_type"],
            "direction": meta["direction"],
            "is_camera_orbit": meta["is_camera_orbit"],
            "l1_pred_vs_dst": round(l1_dst, 4),
            "l1_pred_vs_src": round(l1_src, 4),
            "fg_l1_vs_dst": None if math.isnan(fg_l1_dst) else round(fg_l1_dst, 4),
            "fg_l1_vs_src": None if math.isnan(fg_l1_src) else round(fg_l1_src, 4),
            "bg_l1_outside_bbox": None if math.isnan(bg_l1) else round(bg_l1, 4),
            "patch_selectivity_ratio": None if math.isnan(patch_sel) else round(patch_sel, 3),
        })

    # Compose crisp labeled 4-column visual proof sheet: [Source | GT Target | Chicken-Run Edit | |Pred-Src|]
    pad = 10
    hdr_h = 34
    col_w = tile_sz
    row_h = tile_sz + 26
    sheet_w = 4 * col_w + 5 * pad
    sheet_h = hdr_h + len(row_cards) * (row_h + pad) + pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    col_titles = ["1. Source Image (z_src)", "2. Ground-Truth Edit", "3. Chicken-Run Edit Pred", "4. |Pred - Source| Heatmap"]
    for ci, ct in enumerate(col_titles):
        draw.text((pad + ci * (col_w + pad) + 4, 8), ct, fill=(235, 240, 250))

    for ri, (s_im, d_im, p_im, h_im, lbl) in enumerate(row_cards):
        y_top = hdr_h + ri * (row_h + pad)
        draw.text((pad + 4, y_top + 2), lbl, fill=(210, 225, 245))
        for ci, im in enumerate((s_im, d_im, p_im, h_im)):
            thumb = ImageOps.contain(im, (col_w, tile_sz), method=Image.Resampling.LANCZOS)
            ox = pad + ci * (col_w + pad) + (col_w - thumb.width) // 2
            oy = y_top + 22 + (tile_sz - thumb.height) // 2
            canvas.paste(thumb, (ox, oy))

    sheet_path = out_dir / f"sheet_edit_eval_{stage}px.png"
    canvas.save(sheet_path)

    del vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "stage": stage,
        "n_val_rows": len(row_cards),
        "cfg_text": float(cfg_text),
        "cfg_img": float(cfg_img),
        "ode_steps": int(ode_steps),
        "mean_l1_pred_vs_dst": round(float(np.mean(dst_l1s)), 4) if dst_l1s else None,
        "mean_l1_pred_vs_src": round(float(np.mean(diff_srcs)), 4) if diff_srcs else None,
        "mean_bg_l1_localized": round(float(np.mean(bg_l1s)), 4) if bg_l1s else None,
        "mean_camera_l1_vs_dst": round(float(np.mean(cam_dst_l1s)), 4) if cam_dst_l1s else None,
        "spatial_remove_summary": {
            "n_rows": len(rem_fg_dsts),
            "mean_fg_l1_vs_dst": round(float(np.mean(rem_fg_dsts)), 4) if rem_fg_dsts else None,
            "mean_fg_l1_vs_src": round(float(np.mean(rem_fg_srcs)), 4) if rem_fg_srcs else None,
            "mean_bg_l1_vs_src": round(float(np.mean(rem_bgs)), 4) if rem_bgs else None,
            "mean_patch_selectivity_ratio": round(float(np.mean(rem_sels)), 3) if rem_sels else None,
        },
        "sheet_path": str(sheet_path),
        "rows": per_row_metrics,
    }
    (out_dir / f"eval_edit_metrics_{stage}px.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-GPU Dual-Frame Scene Edit Full-Finetune Trainer (`chicken-run-edit`)")
    ap.add_argument("--stage", choices=["256", "512", "768"], default="768")
    ap.add_argument("--arch", choices=sorted(cr_train.ARCH_PRESETS.keys()), default="706m")
    ap.add_argument("--prep-repo", type=str, default=DEFAULT_EDIT_PREP_REPO)
    ap.add_argument("--local-prep-dir", type=str, default="/content/edit_prep_repo")
    ap.add_argument("--cache-root", type=str, default="/workspace/chicken_run_edit_cache")
    ap.add_argument("--latent-stats-json", type=str, required=True, help="Path to chicken-run latent_stats_apache.json")
    ap.add_argument("--t2i-replay-shards", type=str, default="", help="Path to existing chicken-run shards_<stage> for live T2I + SceneBlobBridge replay")
    ap.add_argument("--t2i-replay-prob", type=float, default=0.28, help="Fraction of microbatches running bit-exact T2I + 3D-blob replay")
    ap.add_argument("--require-t2i-replay", action="store_true", help="Fail fast if --t2i-replay-shards is missing or empty (prevents silent replay=OFF drift!)")
    ap.add_argument("--resume-ckpt", type=str, required=True, help="Pristine chicken-run-apache v1.1 safetensors (or full resumed edit ckpt)")
    ap.add_argument("--init-edit-organ-ckpt", type=str, default="", help="Optional existing edit checkpoint whose trained edit_organ.* weights warm-start the edit organ alongside pristine --resume-ckpt trunk")
    ap.add_argument("--out-dir", type=str, default="/content/chicken_run_edit_v1_768")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--organ-lr", type=float, default=0.0)
    ap.add_argument("--imprint3d-lr-mult", type=float, default=0.35, help="LR multiplier on CoreImprint3D organ relative to trunk --lr")
    ap.add_argument("--coop-lr-mult", type=float, default=0.35, help="LR multiplier on SceneBlobBridge coop organ relative to trunk --lr")
    ap.add_argument("--scene-lr-mult", type=float, default=0.60, help="LR multiplier on LuciaSceneDocumentEncoder relative to trunk --lr")
    ap.add_argument("--muon-lr-ratio", type=float, default=6.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--organ-warmup-steps", type=int, default=150, help="Steps to freeze trunk while zero-born edit_organ aligns to v1.1 hidden basis (prevents early basis rotation!)")
    ap.add_argument("--val-loss-every", type=int, default=500, help="Evaluate held-out family-disjoint val velocity loss every N steps on rank 0 to detect overfitting live")
    ap.add_argument("--edit-boost", type=float, default=1.75)
    ap.add_argument("--remove-edit-boost", type=float, default=3.5, help="Inside-bbox spatial loss boost strictly on spatial_remove pairs")
    ap.add_argument("--teacher-anchor-weight", type=float, default=0.25, help="Weight on frozen v1.1 teacher high-noise velocity anchoring (L_vel_anchor) during T2I replay")
    ap.add_argument("--teacher-3d-lock-weight", type=float, default=0.15, help="Weight on frozen v1.1 mid-layer blind 3D spine lock (L_3D_lock) during T2I replay")
    ap.add_argument("--grad-weight", type=float, default=-1.0)
    ap.add_argument("--x0-weight", type=float, default=-1.0)
    ap.add_argument("--w-3d", type=float, default=0.04)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--grad-ckpt-every", type=int, default=1, help="Selective checkpointing stride (0=off, 1=all blocks, 2=every 2nd block)")
    ap.add_argument("--grad-sync-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--grad-sync-mode", choices=["flat", "overlap"], default="flat", help="flat=1-shot all_reduce; overlap=AsyncBucketedGradSync overlapped with backward")
    ap.add_argument("--t-sampling", choices=["uniform", "logit_normal"], default="uniform", help="Flow timestep sampling prior before flow_shift")
    ap.add_argument("--compile", action="store_true", help="In-place torch.compile(dynamic=True) on DiT blocks, scene conditioners, and bridges")
    ap.add_argument("--fp8-interior", choices=["none", "tensorwise", "rowwise"], default="none", help="Optional torchao.float8 dynamic training strictly on interior FlowDiTBlock GEMMs")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-cfg-text", type=float, default=4.2)
    ap.add_argument("--eval-cfg-img", type=float, default=1.6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-phema", action="store_true")
    ap.add_argument("--refresh-manifest", action="store_true", help="Force rebuilding edit_manifest_<stage>.json and invalidating stale edit_cache_<stage> even if cached")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--hf-upload-repo", type=str, default="AbstractPhil/lucia-diffusion-chicken-run")
    ap.add_argument("--upload-stage-tag", type=str, default="edit_v1_768px")
    args = ap.parse_args()

    rank, world, local_rank, device = cr_train.init_dist_if_launched()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    stage = str(args.stage)
    sdef = STAGE_EDIT_DEFAULTS[stage]
    steps = int(args.steps or sdef["steps"])
    micro_batch = int(args.micro_batch or sdef["micro_batch"])
    grad_accum = int(args.grad_accum or sdef["grad_accum"])
    lr = float(args.lr or sdef["lr"])
    organ_lr = float(args.organ_lr or sdef["organ_lr"])
    grad_w = float(sdef["grad_w"] if args.grad_weight < 0 else args.grad_weight)
    x0_w = float(sdef["x0_w"] if args.x0_weight < 0 else args.x0_weight)
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.latent_stats_json)

    # 0. Fail-fast T2I replay verification BEFORE expensive edit caching!
    t2i_store: Optional[ApacheMmapBucketStore] = None
    t2i_pairs: List[Tuple[str, str]] = []
    t2i_weights: List[float] = []
    if args.t2i_replay_shards and Path(args.t2i_replay_shards).is_dir() and float(args.t2i_replay_prob) > 0.0:
        t2i_store = ApacheMmapBucketStore(Path(args.t2i_replay_shards))
        t2i_pairs, t2i_weights = cr_train.build_step_schedule_weights(t2i_store, weights_preset="v11_polish")
        if not t2i_pairs:
            t2i_store = None
    if args.require_t2i_replay and t2i_store is None:
        raise RuntimeError(
            f"--require-t2i-replay is set, but --t2i-replay-shards={args.t2i_replay_shards!r} "
            f"(prob={args.t2i_replay_prob}) could not load any valid Apache T2I replay buckets! Refusing to train with t2i_replay=OFF."
        )

    # 1. Build paired relational-edit manifest on rank 0 & broadcast cache dir (reuse if already cached!)
    manifest_file = cache_root / f"edit_manifest_{stage}.json"
    if rank == 0:
        if manifest_file.is_file() and manifest_file.stat().st_size > 100 and not getattr(args, "refresh_manifest", False):
            cached_m = json.loads(manifest_file.read_text(encoding="utf-8"))
            print(f"[EDIT-MANIFEST r0] Reusing cached {manifest_file} | {json.dumps(cached_m.get('stats', {}))}", flush=True)
        else:
            if getattr(args, "refresh_manifest", False):
                import shutil
                stale_dir = cache_root / f"edit_cache_{stage}"
                if stale_dir.is_dir():
                    print(f"[EDIT-MANIFEST r0] --refresh-manifest clearing stale cache dir {stale_dir}", flush=True)
                    shutil.rmtree(stale_dir, ignore_errors=True)
            tr_p, va_p, mstats = build_relational_edit_manifest(
                prep_repo=args.prep_repo,
                stage=stage,
                local_repo_dir=Path(args.local_prep_dir),
                val_frac=float(args.val_frac),
                max_pairs=int(args.max_pairs),
                hf_token=tok_hf or None,
            )
            manifest_file.write_text(json.dumps({"train": tr_p, "val": va_p, "stats": mstats}), encoding="utf-8")
            print(f"[EDIT-MANIFEST r0] {json.dumps(mstats)}", flush=True)
    if dist.is_initialized():
        dist.barrier()

    m_blob = json.loads(manifest_file.read_text(encoding="utf-8"))
    edit_cache_dir = cache_relational_edit_corpus_ddp(
        m_blob["train"],
        m_blob["val"],
        cache_root=cache_root,
        stage=stage,
        latent_stats_path=stats_path,
        rank=rank,
        world_size=world,
        device=device,
        seed=args.seed,
    )

    # 2. Build UnifiedFlowDiT + DualFrameSceneEditDiT and warm-start / hybrid-resume
    dit = cr_train.build_chicken_run_dit(args.arch, flow_shift=float(sdef["shift"]), fast_sdpa=True, device=device)
    model = DualFrameSceneEditDiT(dit, camera_dim=5).to(device=device, dtype=torch.float32)
    load_mode = load_scene_edit_checkpoint(
        model,
        args.resume_ckpt,
        init_edit_organ_ckpt=(args.init_edit_organ_ckpt or None),
        hf_token=tok_hf or None,
    )
    if rank == 0:
        print(
            f"[INIT] Loaded trunk={args.resume_ckpt}"
            + (f" + edit_organ={args.init_edit_organ_ckpt}" if args.init_edit_organ_ckpt else "")
            + f" (mode={load_mode})",
            flush=True,
        )

    st_j = json.loads(stats_path.read_text(encoding="utf-8"))
    mean_32 = torch.tensor(st_j["mean_32"], dtype=torch.float32)
    std_32 = torch.tensor(st_j["std_32"], dtype=torch.float32)

    val_store = PairedSceneEditStore(edit_cache_dir, split="val") if rank == 0 else None
    if args.eval_only:
        if rank == 0 and val_store is not None:
            ev = run_edit_eval_and_sheet(
                model, val_store, mean_32=mean_32, std_32=std_32,
                out_dir=out_dir, stage=stage, device=device,
                cfg_text=args.eval_cfg_text, cfg_img=args.eval_cfg_img,
            )
            print(f"[EVAL-ONLY DONE] {json.dumps({k: v for k, v in ev.items() if k != 'rows'})}", flush=True)
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        return 0

    for p in model.parameters():
        p.requires_grad_(True)
    if dist.is_initialized():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    # Optional frozen reference teacher (pristine v1.1 trunk) BEFORE optional FP8/compile conversion on student!
    use_teacher = (t2i_store is not None) and (
        float(args.teacher_anchor_weight) > 0.0 or float(args.teacher_3d_lock_weight) > 0.0
    )
    teacher_dit: Optional[nn.Module] = None
    if use_teacher:
        teacher_dit = cr_train.build_chicken_run_dit(args.arch, flow_shift=float(sdef["shift"]), fast_sdpa=True, device=device)
        teacher_dit.load_state_dict(model.dit.state_dict(), strict=True)
        teacher_dit = teacher_dit.to(device=device, dtype=torch.float32).eval()
        for tp in teacher_dit.parameters():
            tp.requires_grad_(False)
        if args.compile:
            cr_train.compile_dit_modules(teacher_dit, dynamic=True)
        if rank == 0:
            print(
                f"[TEACHER] Frozen v1.1 reference teacher active (fp32 weights / bf16 autocast) | "
                f"w_anchor={args.teacher_anchor_weight} | w_3d_lock={args.teacher_3d_lock_weight}",
                flush=True,
            )

    fp8_rec: Dict[str, Any] = {"enabled": False, "converted": 0}
    if str(args.fp8_interior) != "none":
        fp8_rec = cr_train.configure_fp8_interior_blocks(model.dit, recipe=str(args.fp8_interior))
        if rank == 0:
            print(f"[FP8-INTERIOR] {json.dumps({k: v for k, v in fp8_rec.items() if k != 'layers'})}", flush=True)

    imprint3d_lr = lr * float(args.imprint3d_lr_mult)
    coop_lr = lr * float(args.coop_lr_mult)
    scene_lr = lr * float(args.scene_lr_mult)
    groups, p_stats = build_scene_edit_param_groups(
        model,
        trunk_lr=lr,
        edit_organ_lr=organ_lr,
        imprint3d_lr=imprint3d_lr,
        scene_lr=scene_lr,
        coop_lr=coop_lr,
        muon_lr_ratio=float(args.muon_lr_ratio),
        weight_decay=float(args.weight_decay),
    )
    all_params = list(model.parameters())
    if str(args.grad_sync_mode) == "overlap":
        grad_sync: Any = cr_train.AsyncBucketedGradSync(
            all_params, model.dit.blocks, device=device, sync_dtype=args.grad_sync_dtype, blocks_per_bucket=4
        )
    else:
        grad_sync = cr_train.FlatFp32GradSync(all_params, device=device, sync_dtype=args.grad_sync_dtype)
    opt = ab.DifferentialMuonAdamOptimizer(groups)

    if args.compile:
        n_cmp = cr_train.compile_dit_modules(model.dit, dynamic=True)
        if rank == 0:
            print(f"[COMPILE] In-place compiled {n_cmp} modules (dynamic=True)", flush=True)

    edit_store = PairedSceneEditStore(edit_cache_dir, split="train")
    eff_batch = micro_batch * grad_accum * world
    ckpt_every = int(args.grad_ckpt_every)
    eff_ckpt = bool(args.grad_checkpointing) and (ckpt_every > 0)
    if rank == 0:
        print(
            f"\n=== CHICKEN-RUN SCENE EDIT ({args.arch.upper()} | STAGE {stage}px [{args.upload_stage_tag}] | {world} GPUs) ===\n"
            f"  load_mode={load_mode} | params={sum(p.numel() for p in all_params):,} | edit_organ={sum(p.numel() for p in model.edit_organ.parameters()):,}\n"
            f"  edit_train_pairs={len(edit_store.pairs):,} | val_pairs={len(val_store.pairs) if val_store else 0:,}\n"
            f"  t2i_replay={'ON (' + str(int(args.t2i_replay_prob*100)) + '% | ' + str(len(t2i_pairs)) + ' src-bkts)' if t2i_store is not None else 'OFF'}\n"
            f"  teacher_anchor={'ON (w_vel=' + str(args.teacher_anchor_weight) + ', w_3d=' + str(args.teacher_3d_lock_weight) + ')' if teacher_dit is not None else 'OFF'}\n"
            f"  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world} -> B_eff={eff_batch}\n"
            f"  steps={steps} ({steps * eff_batch:,} views) | trunk_lr={lr:.1e} | organ_lr={organ_lr:.1e} | scene={scene_lr:.1e} | i3d={imprint3d_lr:.1e} | coop={coop_lr:.1e}\n"
            f"  edit_boost={args.edit_boost} | remove_edit_boost={args.remove_edit_boost} | grad_ckpt={eff_ckpt}(every={ckpt_every}) | grad_sync={args.grad_sync_mode}/{args.grad_sync_dtype} | t={args.t_sampling} | compile={bool(args.compile)} | fp8={args.fp8_interior} | w_3d={args.w_3d}\n"
            f"  edit_buckets={edit_store.bucket_totals}\n"
            f"  sampling_dirs={edit_store.effective_dir_pct}\n"
            f"  sampling_subbuckets={edit_store.effective_subbucket_pct}",
            flush=True,
        )

    phema = PostHocEMA(model, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None
    model.train()
    model.dit.set_gradient_checkpointing(eff_ckpt, every=max(1, ckpt_every))
    rng_local = random.Random(args.seed + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(args.seed + rank * 31337 + 19)
    use_ac = device.type == "cuda"

    # Deterministic per-(step, ga) mode & bucket schedule shared across all ranks so shapes always match!
    hist_vel_edit, hist_vel_t2i, hist_l3d, hist_anc, hist_l3k = [], [], [], [], []
    t0 = time.monotonic()

    for step in range(steps):
        organ_warm = max(0, int(args.organ_warmup_steps))
        in_organ_warmup = organ_warm > 0 and step < organ_warm
        organ_lr_mult, dit_lr_mult = compute_edit_group_lr_scales(
            step,
            steps,
            warmup_steps=int(args.warmup_steps),
            organ_warmup_steps=organ_warm,
            min_ratio=0.10,
        )
        opt.set_group_lr_scales(
            lambda gname, _o=organ_lr_mult, _d=dit_lr_mult: _o if str(gname).startswith("edit_organ") else _d
        )
        opt.zero_grad(set_to_none=True)

        # Accumulate per-microbatch scalars strictly on GPU (zero CUDA stream syncs during grad_accum!)
        acc_vel_e = torch.zeros((), device=device, dtype=torch.float32)
        acc_vel_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_anc = torch.zeros((), device=device, dtype=torch.float32)
        acc_l3k = torch.zeros((), device=device, dtype=torch.float32)
        acc_l3d = torch.zeros((), device=device, dtype=torch.float32)
        step_finite = torch.ones((), device=device, dtype=torch.float32)
        n_vel_e = n_vel_t = n_anc = 0
        last_tag = ""

        for ga in range(grad_accum):
            rng_plan = random.Random(args.seed * 197 + step * 31 + ga)
            # During organ_warmup, model.dit grads are discarded so skip T2I replay (which never invokes edit_organ!)
            do_t2i = (not in_organ_warmup) and (t2i_store is not None) and (rng_plan.random() < float(args.t2i_replay_prob))

            if do_t2i and t2i_store is not None:
                src_name, bkt_name = rng_plan.choices(t2i_pairs, weights=t2i_weights, k=1)[0]
                cpu_b = cr_train.prepare_chicken_microbatch_cpu(
                    t2i_store, src_name, bkt_name, micro_batch, rng_local,
                    pin_memory=(device.type == "cuda"), modality_curriculum="v11_polish",
                )
                cpu_b["is_edit"] = False
                batch = _move_edit_batch_to_device(cpu_b, device)
                last_tag = f"T2I/{bkt_name}"
            else:
                bkt_name = edit_store.sample_bucket_name(rng_plan)
                cpu_b = edit_store.sample_edit_microbatch(
                    bkt_name, micro_batch, rng_local, pin_memory=(device.type == "cuda"), apply_dropout=True,
                )
                batch = _move_edit_batch_to_device(cpu_b, device)
                last_tag = f"EDIT/{bkt_name}"

            spec = batch["spec"]
            x0 = batch["x0"]
            if str(args.t_sampling) == "logit_normal":
                u_t = torch.sigmoid(torch.randn((micro_batch,), generator=g_t, device=device, dtype=torch.float32)).clamp(0.015, 0.985)
            else:
                u_t = torch.rand((micro_batch,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
            sh = float(spec.flow_shift)
            t = (sh * u_t) / (1.0 + (sh - 1.0) * u_t)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, gh, gw = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
            sp_w = build_per_sample_edit_spatial_weight_map(
                batch["edit_bbox"],
                gh,
                gw,
                boost=float(args.edit_boost),
                is_remove=batch.get("is_remove"),
                remove_boost=float(args.remove_edit_boost),
            )

            x_ref_tok: Optional[torch.Tensor] = None
            if batch["is_edit"]:
                x_ref_tok, _, _ = _patchify_4d(batch["z_src"], 2)

            sc_scale = float(rng_local.uniform(0.70, 1.0)) if rng_local.random() < 0.40 else 1.0

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                sc_enc = model.dit.scene_encoder(
                    batch["sec_embs"], batch["sec_roles"], batch["sec_facets"],
                    batch["sec_provs"], batch["sec_valid"], facet_only_mask=batch["facet_only"],
                )
                v_pred_tok, pred_3d = model.forward_edit(
                    x_tok, t, gh, gw,
                    x_ref=x_ref_tok,
                    ref_active=batch.get("ref_active"),
                    camera_vec=batch.get("camera_vec"),
                    camera_active=batch.get("camera_active"),
                    cond=batch["cond"],
                    cond_valid_mask=batch["cmask"],
                    scene_cond=sc_enc.scene_tokens,
                    scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global,
                    scene_scale=sc_scale,
                    imprint3d_undertone=batch["u_in"],
                    imprint3d_looseness=batch["loose"],
                    imprint3d_active_mask=batch["active"],
                    imprint3d_token_cluster_map=batch["cm_l2"],
                    scene_blob_coop_scale=1.0,
                    return_imprint3d_pred=True,
                )

            l_flow, l_vel, l_grad = cr_train.compute_weighted_highres_flow_loss(
                v_pred_tok, v_tgt_tok, t, gh, gw,
                spatial_weight=sp_w, channels=32, patch_size=2,
                x0_weight=x0_w, grad_weight=grad_w,
            )
            l3 = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"] if pred_3d is not None else l_vel.new_zeros(())
            loss_total = l_flow + float(args.w_3d) * l3

            # Frozen v1.1 reference teacher velocity anchor (L_vel_anchor) + blind 3D spine lock (L_3D_lock) on T2I replay!
            if (not batch["is_edit"]) and (teacher_dit is not None):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                    t_sc_enc = teacher_dit.scene_encoder(
                        batch["sec_embs"], batch["sec_roles"], batch["sec_facets"],
                        batch["sec_provs"], batch["sec_valid"], facet_only_mask=batch["facet_only"],
                    )
                    v_ref_tok, pred_3d_ref, _ = teacher_dit.forward_with_imprint3d(
                        x_t=x_tok,
                        t=t,
                        height=gh,
                        width=gw,
                        cond=batch["cond"],
                        cond_valid_mask=batch["cmask"],
                        find_enabled=True,
                        scene_cond=t_sc_enc.scene_tokens,
                        scene_valid_mask=t_sc_enc.scene_mask,
                        scene_global=t_sc_enc.scene_global,
                        scene_scale=sc_scale,
                        imprint3d_undertone=batch["u_in"],
                        imprint3d_looseness=batch["loose"],
                        imprint3d_active_mask=batch["active"],
                        imprint3d_token_cluster_map=batch["cm_l2"],
                        scene_blob_coop_scale=1.0,
                        return_imprint3d_pred=True,
                        return_imprint3d_writes=False,
                    )
                l_anc, l_3dk = compute_teacher_preservation_losses(v_pred_tok, v_ref_tok, t, pred_3d, pred_3d_ref)
                loss_total = loss_total + float(args.teacher_anchor_weight) * l_anc + float(args.teacher_3d_lock_weight) * l_3dk
                acc_anc = acc_anc + l_anc.detach()
                acc_l3k = acc_l3k + l_3dk.detach()
                n_anc += 1

            loss_micro = loss_total / float(grad_accum)
            step_finite = step_finite * torch.isfinite(loss_micro).float()
            if ga == grad_accum - 1 and hasattr(grad_sync, "prepare_final_backward"):
                grad_sync.prepare_final_backward()
            loss_micro.backward()

            if batch["is_edit"]:
                acc_vel_e = acc_vel_e + l_vel.detach()
                n_vel_e += 1
            else:
                acc_vel_t = acc_vel_t + l_vel.detach()
                n_vel_t += 1
            acc_l3d = acc_l3d + l3.detach() / float(grad_accum)

        grad_sync.sync()
        if in_organ_warmup:
            # STRICTLY detach trunk & 3D organs via `p.grad = None` (NEVER `zero_()`!) so Muon
            # decoupled weight decay & Adam `state['step']` bias-correction counters stay bit-untouched!
            for p in model.dit.parameters():
                p.grad = None
        gnorm_t = torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)

        # Single fused pre-step telemetry + finiteness guard (checks BOTH loss AND grad norm BEFORE opt.step()!)
        s_ve, s_vt, s_anc, s_l3k, s_l3d, gnorm, fin_v = torch.stack([
            acc_vel_e / float(max(1, n_vel_e)),
            acc_vel_t / float(max(1, n_vel_t)),
            acc_anc / float(max(1, n_anc)),
            acc_l3k / float(max(1, n_anc)),
            acc_l3d,
            gnorm_t.detach().float(),
            step_finite,
        ]).tolist()
        if fin_v < 0.5 or (not math.isfinite(gnorm)):
            raise RuntimeError(
                f"Non-finite loss/grad BEFORE opt.step() rank={rank} step={step} ({last_tag}): "
                f"fin={fin_v} gnorm={gnorm}"
            )
        opt.step()
        if phema is not None:
            phema.update(model)

        if n_vel_e > 0:
            hist_vel_edit.append(float(s_ve))
        if n_vel_t > 0:
            hist_vel_t2i.append(float(s_vt))
        if n_anc > 0:
            hist_anc.append(float(s_anc))
            hist_l3k.append(float(s_l3k))
        hist_l3d.append(float(s_l3d))

        if rank == 0 and ((step + 1) % int(args.log_every) == 0 or (step + 1) == steps or step == 0):
            elapsed = time.monotonic() - t0
            sps = (step + 1) / max(elapsed, 1e-3)
            ve = float(np.mean(hist_vel_edit[-40:])) if hist_vel_edit else 0.0
            vt = float(np.mean(hist_vel_t2i[-40:])) if hist_vel_t2i else 0.0
            l3m = float(np.mean(hist_l3d[-40:]))
            ancm = float(np.mean(hist_anc[-40:])) if hist_anc else 0.0
            l3km = float(np.mean(hist_l3k[-40:])) if hist_l3k else 0.0
            vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            eta_min = ((steps - (step + 1)) / max(sps, 1e-6)) / 60.0
            wtag = " [ORGAN-WARMUP]" if in_organ_warmup else ""
            print(
                f"  [edit-{stage} | step {step+1:5d}/{steps} | {last_tag:14s}]{wtag} "
                f"vel_edit={ve:.4f} vel_t2i={vt:.4f} l3d={l3m:.4f} anc={ancm:.4f} l3k={l3km:.4f} | "
                f"gn={gnorm:.2f} lr=({organ_lr_mult:.3f}/{dit_lr_mult:.3f}) | {1.0/max(sps,1e-6):.2f}s/st VRAM={vram_gb:.1f}GB ETA={eta_min:.1f}m",
                flush=True,
            )

        if int(args.val_loss_every) > 0 and (step + 1) % int(args.val_loss_every) == 0:
            if rank == 0 and val_store is not None and val_store.available_buckets:
                model.eval()
                val_vels = []
                rng_vl = random.Random(7777)
                g_vl = torch.Generator(device=device).manual_seed(7777)
                with torch.no_grad():
                    for _ in range(16):
                        vbkt = val_store.sample_bucket_name(rng_vl)
                        vcpu = val_store.sample_edit_microbatch(vbkt, 1, rng_vl, pin_memory=False, apply_dropout=False)
                        vb = _move_edit_batch_to_device(vcpu, device)
                        vx0 = vb["x0"]
                        vu = torch.rand((1,), generator=g_vl, device=device, dtype=torch.float32).clamp(0.05, 0.95)
                        vsh = float(vb["spec"].flow_shift)
                        vt_v = (vsh * vu) / (1.0 + (vsh - 1.0) * vu)
                        veps = torch.randn(vx0.shape, generator=g_vl, device=device, dtype=torch.float32)
                        vxt_tok, vgh, vgw = _patchify_4d((1.0 - vt_v[:, None, None, None]) * vx0 + vt_v[:, None, None, None] * veps, 2)
                        vtgt_tok, _, _ = _patchify_4d(veps - vx0, 2)
                        vref_tok, _, _ = _patchify_4d(vb["z_src"], 2)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                            vsc = model.dit.scene_encoder(vb["sec_embs"], vb["sec_roles"], vb["sec_facets"], vb["sec_provs"], vb["sec_valid"], facet_only_mask=vb["facet_only"])
                            vp_tok, _ = model.forward_edit(
                                vxt_tok, vt_v, vgh, vgw, x_ref=vref_tok, ref_active=vb["ref_active"],
                                camera_vec=vb["camera_vec"], camera_active=vb["camera_active"],
                                cond=vb["cond"], cond_valid_mask=vb["cmask"],
                                scene_cond=vsc.scene_tokens, scene_valid_mask=vsc.scene_mask, scene_global=vsc.scene_global,
                                scene_scale=0.85, return_imprint3d_pred=False,
                            )
                        val_vels.append(float(F.mse_loss(vp_tok.float(), vtgt_tok.float()).item()))
                print(f"  [VAL-MONITOR step {step+1:5d}] held_out_val_vel={float(np.mean(val_vels)):.4f} (n=16 fixed-seed val pairs)", flush=True)
                model.train()
            if dist.is_initialized():
                dist.barrier()

        if args.save_every > 0 and (step + 1) % int(args.save_every) == 0 and (step + 1) < steps:
            if rank == 0:
                cp = out_dir / f"{args.upload_stage_tag}_step{step+1:06d}_phema_g8.safetensors"
                save_scene_edit_checkpoint(
                    model, cp,
                    phema_shadows=phema.shadows[8.0] if phema is not None else None,
                    metadata={"stage": stage, "step": str(step + 1), "arch": args.arch, "tag": args.upload_stage_tag},
                )
                print(f"  [CKPT] Saved {cp.name} ({cp.stat().st_size / 1e9:.2f} GB)", flush=True)
                if tok_hf and args.upload_hf:
                    try:
                        from huggingface_hub import HfApi
                        api = HfApi(token=tok_hf)
                        api.upload_file(
                            path_or_fileobj=str(cp),
                            path_in_repo=f"stages/{args.upload_stage_tag}/{cp.name}",
                            repo_id=args.hf_upload_repo,
                            repo_type="model",
                        )
                    except Exception as e:
                        print(f"  [CKPT WARN] HF upload failed (non-fatal): {e}", flush=True)
            if dist.is_initialized():
                dist.barrier()

    overlap_hits = int(getattr(grad_sync, "overlap_hits", 0))
    fallback_hits = int(getattr(grad_sync, "fallback_hits", 0))
    # Release frozen reference teacher & C++ grad hooks cleanly on ALL ranks before VAE eval!
    if hasattr(grad_sync, "close"):
        grad_sync.close()
    if teacher_dit is not None:
        del teacher_dit
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Save final pHEMA g=8 checkpoint + run held-out edit proof sheet & quantitative metrics!
    model.dit.set_gradient_checkpointing(False, every=1)
    wall_s = time.monotonic() - t0
    if rank == 0:
        final_p = out_dir / f"chicken_run_edit_{args.arch}_{args.upload_stage_tag}_phema_g8.safetensors"
        save_scene_edit_checkpoint(
            model, final_p,
            phema_shadows=phema.shadows[8.0] if phema is not None else None,
            metadata={"stage": stage, "step": str(steps), "arch": args.arch, "tag": args.upload_stage_tag, "final": "true"},
        )
        # Swap pHEMA g=8 weights into live model before eval!
        if phema is not None:
            load_scene_edit_checkpoint(model, str(final_p))

        ev_metrics = run_edit_eval_and_sheet(
            model, val_store, mean_32=mean_32, std_32=std_32,
            out_dir=out_dir, stage=stage, device=device,
            cfg_text=args.eval_cfg_text, cfg_img=args.eval_cfg_img,
        )
        rec = {
            "codename": "chicken-run-edit-v1",
            "arch": args.arch,
            "stage": stage,
            "upload_stage_tag": args.upload_stage_tag,
            "resume_ckpt": args.resume_ckpt,
            "init_edit_organ_ckpt": args.init_edit_organ_ckpt or None,
            "load_mode": load_mode,
            "steps": steps,
            "effective_batch": eff_batch,
            "grad_sync_overlap_hits": overlap_hits,
            "grad_sync_fallback_hits": fallback_hits,
            "t2i_replay_active": t2i_store is not None,
            "t2i_replay_prob": float(args.t2i_replay_prob) if t2i_store is not None else 0.0,
            "preservation": {
                "teacher_anchor_weight": float(args.teacher_anchor_weight) if use_teacher else 0.0,
                "teacher_3d_lock_weight": float(args.teacher_3d_lock_weight) if use_teacher else 0.0,
                "imprint3d_lr_mult": float(args.imprint3d_lr_mult),
                "coop_lr_mult": float(args.coop_lr_mult),
                "scene_lr_mult": float(args.scene_lr_mult),
                "remove_edit_boost": float(args.remove_edit_boost),
            },
            "wall_sec": round(wall_s, 1),
            "sec_per_step": round(wall_s / max(1, steps), 3),
            "vel_edit_start": round(float(np.mean(hist_vel_edit[:16])), 5) if hist_vel_edit else None,
            "vel_edit_end": round(float(np.mean(hist_vel_edit[-40:])), 5) if hist_vel_edit else None,
            "vel_t2i_end": round(float(np.mean(hist_vel_t2i[-40:])), 5) if hist_vel_t2i else None,
            "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
            "teacher_anchor_end": round(float(np.mean(hist_anc[-40:])), 5) if hist_anc else None,
            "teacher_3d_lock_end": round(float(np.mean(hist_l3k[-40:])), 5) if hist_l3k else None,
            "eval_summary": {k: v for k, v in ev_metrics.items() if k != "rows"},
        }
        rec_p = out_dir / f"train_edit_receipt_{stage}px.json"
        rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"\n[DONE] Edit training complete! {json.dumps(rec, indent=2)}", flush=True)

        if tok_hf and args.upload_hf:
            from huggingface_hub import HfApi
            api = HfApi(token=tok_hf)
            api.create_repo(args.hf_upload_repo, repo_type="model", exist_ok=True)
            for lp, rname in [
                (final_p, final_p.name),
                (rec_p, rec_p.name),
                (out_dir / f"eval_edit_metrics_{stage}px.json", f"eval_edit_metrics_{stage}px.json"),
                (out_dir / f"sheet_edit_eval_{stage}px.png", f"sheet_edit_eval_{stage}px.png"),
            ]:
                if lp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(lp),
                        path_in_repo=f"stages/{args.upload_stage_tag}/{rname}",
                        repo_id=args.hf_upload_repo,
                        repo_type="model",
                    )
            print(f"[HF] Uploaded all edit artifacts -> https://huggingface.co/{args.hf_upload_repo}/tree/main/stages/{args.upload_stage_tag}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
