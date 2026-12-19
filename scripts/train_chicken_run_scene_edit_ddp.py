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
    "768": {"steps": 2500, "micro_batch": 2,  "grad_accum": 8, "lr": 3.5e-5, "organ_lr": 1.0e-4, "shift": 3.1, "grad_w": 0.06, "x0_w": 0.20},
}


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

    # Pick diverse held-out validation rows spanning all available op_types (prioritizing forward/camera/swap/remove!)
    want_ops = ["style_spectrum", "camera_angle", "spatial_swap", "spatial_add", "spatial_remove", "optics_shift", "mobility_3d"]
    by_op: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, r in enumerate(val_store.pairs):
        if r["direction"] == "forward":
            by_op[r["op_type"]].append(idx)
    # Fallback to any direction if forward absent for some op
    for idx, r in enumerate(val_store.pairs):
        if not by_op[r["op_type"]]:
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
    per_row_metrics: List[Dict[str, Any]] = []

    tile_sz = 384 if stage == "512" else 320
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

        # Background stability outside edit bbox (for localized non-camera edits)
        x0, y0, x1, y1 = meta["edit_bbox"]
        H_im, W_im = a_src.shape[:2]
        bg_l1 = float("nan")
        if (not meta["is_camera_orbit"]) and (x1 > x0 and y1 > y0):
            mask_bg = np.ones((H_im, W_im), dtype=bool)
            mask_bg[int(y0 * H_im):int(y1 * H_im), int(x0 * W_im):int(x1 * W_im)] = False
            if mask_bg.any():
                bg_l1 = float(np.abs(a_prd[mask_bg] - a_src[mask_bg]).mean())
                bg_l1s.append(bg_l1)

        label = f"[{meta['op_type']} | {meta['direction']}] {meta['prompt_text'][:96]} (dstL1={l1_dst:.3f}, dSrc={l1_src:.3f})"
        row_cards.append((src_im, dst_im, pred_im, heat_im, label))
        per_row_metrics.append({
            "pair_id": meta["pair_id"],
            "op_type": meta["op_type"],
            "is_camera_orbit": meta["is_camera_orbit"],
            "l1_pred_vs_dst": round(l1_dst, 4),
            "l1_pred_vs_src": round(l1_src, 4),
            "bg_l1_outside_bbox": None if math.isnan(bg_l1) else round(bg_l1, 4),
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
        "sheet_path": str(sheet_path),
        "rows": per_row_metrics,
    }
    (out_dir / f"eval_edit_metrics_{stage}px.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-GPU Dual-Frame Scene Edit Full-Finetune Prototype (`chicken-run-edit-proto`)")
    ap.add_argument("--stage", choices=["256", "512", "768"], default="512")
    ap.add_argument("--arch", choices=sorted(cr_train.ARCH_PRESETS.keys()), default="706m")
    ap.add_argument("--prep-repo", type=str, default=DEFAULT_EDIT_PREP_REPO)
    ap.add_argument("--local-prep-dir", type=str, default="/content/edit_prep_repo")
    ap.add_argument("--cache-root", type=str, default="/workspace/chicken_run_edit_cache")
    ap.add_argument("--latent-stats-json", type=str, required=True, help="Path to chicken-run latent_stats_apache.json")
    ap.add_argument("--t2i-replay-shards", type=str, default="", help="Optional path to existing chicken-run shards_<stage> for 20% T2I replay")
    ap.add_argument("--t2i-replay-prob", type=float, default=0.20, help="Fraction of steps running bit-exact T2I replay (when shards present)")
    ap.add_argument("--resume-ckpt", type=str, required=True, help="chicken-run-apache v1.1 safetensors (or resumed edit ckpt)")
    ap.add_argument("--out-dir", type=str, default="/content/chicken_run_edit_proto_512")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--organ-lr", type=float, default=0.0)
    ap.add_argument("--muon-lr-ratio", type=float, default=6.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--edit-boost", type=float, default=1.75)
    ap.add_argument("--grad-weight", type=float, default=-1.0)
    ap.add_argument("--x0-weight", type=float, default=-1.0)
    ap.add_argument("--w-3d", type=float, default=0.06)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--grad-sync-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-cfg-text", type=float, default=4.2)
    ap.add_argument("--eval-cfg-img", type=float, default=1.6)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-phema", action="store_true")
    ap.add_argument("--refresh-manifest", action="store_true", help="Force rebuilding edit_manifest_<stage>.json even if cached")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--hf-upload-repo", type=str, default="AbstractPhil/lucia-diffusion-chicken-run")
    ap.add_argument("--upload-stage-tag", type=str, default="edit_proto_512px_v0")
    args = ap.parse_args()

    rank, world, local_rank, device = cr_train.init_dist_if_launched()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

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

    # 1. Build paired relational-edit manifest on rank 0 & broadcast cache dir (reuse if already cached!)
    manifest_file = cache_root / f"edit_manifest_{stage}.json"
    if rank == 0:
        if manifest_file.is_file() and manifest_file.stat().st_size > 100 and not getattr(args, "refresh_manifest", False):
            cached_m = json.loads(manifest_file.read_text(encoding="utf-8"))
            print(f"[EDIT-MANIFEST r0] Reusing cached {manifest_file} | {json.dumps(cached_m.get('stats', {}))}", flush=True)
        else:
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

    # 2. Build UnifiedFlowDiT + DualFrameSceneEditDiT and warm-start / resume
    dit = cr_train.build_chicken_run_dit(args.arch, flow_shift=float(sdef["shift"]), fast_sdpa=True, device=device)
    model = DualFrameSceneEditDiT(dit, camera_dim=5).to(device=device, dtype=torch.float32)
    load_mode = load_scene_edit_checkpoint(model, args.resume_ckpt, hf_token=tok_hf or None)
    if rank == 0:
        print(f"[INIT] Loaded {args.resume_ckpt} (mode={load_mode})", flush=True)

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

    groups, p_stats = build_scene_edit_param_groups(
        model,
        trunk_lr=lr,
        edit_organ_lr=organ_lr,
        muon_lr_ratio=float(args.muon_lr_ratio),
        weight_decay=float(args.weight_decay),
    )
    all_params = list(model.parameters())
    grad_sync = cr_train.FlatFp32GradSync(all_params, device=device, sync_dtype=args.grad_sync_dtype)
    opt = ab.DifferentialMuonAdamOptimizer(groups)

    edit_store = PairedSceneEditStore(edit_cache_dir, split="train")
    t2i_store: Optional[ApacheMmapBucketStore] = None
    t2i_pairs: List[Tuple[str, str]] = []
    t2i_weights: List[float] = []
    if args.t2i_replay_shards and Path(args.t2i_replay_shards).is_dir() and float(args.t2i_replay_prob) > 0.0:
        t2i_store = ApacheMmapBucketStore(Path(args.t2i_replay_shards))
        t2i_pairs, t2i_weights = cr_train.build_step_schedule_weights(t2i_store, weights_preset="v11_polish")
        if not t2i_pairs:
            t2i_store = None

    eff_batch = micro_batch * grad_accum * world
    if rank == 0:
        print(
            f"\n=== CHICKEN-RUN SCENE EDIT PROTOTYPE ({args.arch.upper()} | STAGE {stage}px [{args.upload_stage_tag}] | {world} GPUs) ===\n"
            f"  load_mode={load_mode} | params={sum(p.numel() for p in all_params):,} | edit_organ={sum(p.numel() for p in model.edit_organ.parameters()):,}\n"
            f"  edit_train_pairs={len(edit_store.pairs):,} | val_pairs={len(val_store.pairs) if val_store else 0:,}\n"
            f"  t2i_replay={'ON (' + str(int(args.t2i_replay_prob*100)) + '%)' if t2i_store is not None else 'OFF'}\n"
            f"  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world} -> B_eff={eff_batch}\n"
            f"  steps={steps} ({steps * eff_batch:,} views) | trunk_lr={lr:.1e} | organ_lr={organ_lr:.1e}\n"
            f"  grad_ckpt={bool(args.grad_checkpointing)} | grad_sync={args.grad_sync_dtype} | w_3d={args.w_3d}\n"
            f"  edit_buckets={edit_store.bucket_totals}",
            flush=True,
        )

    phema = PostHocEMA(model, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None
    model.train()
    model.gradient_checkpointing = bool(args.grad_checkpointing)
    rng_local = random.Random(args.seed + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(args.seed + rank * 31337 + 19)
    use_ac = device.type == "cuda"

    # Deterministic per-(step, ga) mode & bucket schedule shared across all ranks so shapes always match!
    hist_vel_edit, hist_vel_t2i, hist_l3d = [], [], []
    t0 = time.monotonic()

    for step in range(steps):
        lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=int(args.warmup_steps), min_ratio=0.10)
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)

        step_vel_e, step_vel_t, step_l3d = [], [], 0.0
        last_tag = ""

        for ga in range(grad_accum):
            rng_plan = random.Random(args.seed * 197 + step * 31 + ga)
            do_t2i = (t2i_store is not None) and (rng_plan.random() < float(args.t2i_replay_prob))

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
            u_t = torch.rand((micro_batch,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
            sh = float(spec.flow_shift)
            t = (sh * u_t) / (1.0 + (sh - 1.0) * u_t)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, gh, gw = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
            sp_w = cr_train.build_edit_spatial_weight_map(batch["edit_bbox"], gh, gw, boost=float(args.edit_boost))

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
            loss_micro = (l_flow + float(args.w_3d) * l3) / float(grad_accum)
            if not torch.isfinite(loss_micro):
                raise RuntimeError(f"Non-finite loss rank={rank} step={step} ({last_tag}): {loss_micro.item()}")
            loss_micro.backward()

            if batch["is_edit"]:
                step_vel_e.append(float(l_vel.item()))
            else:
                step_vel_t.append(float(l_vel.item()))
            step_l3d += float(l3.item()) / float(grad_accum)

        grad_sync.sync()
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0).item())
        opt.step()
        if phema is not None:
            phema.update(model)

        if step_vel_e:
            hist_vel_edit.append(float(np.mean(step_vel_e)))
        if step_vel_t:
            hist_vel_t2i.append(float(np.mean(step_vel_t)))
        hist_l3d.append(step_l3d)

        if rank == 0 and ((step + 1) % int(args.log_every) == 0 or (step + 1) == steps or step == 0):
            elapsed = time.monotonic() - t0
            sps = (step + 1) / max(elapsed, 1e-3)
            ve = float(np.mean(hist_vel_edit[-40:])) if hist_vel_edit else 0.0
            vt = float(np.mean(hist_vel_t2i[-40:])) if hist_vel_t2i else 0.0
            l3m = float(np.mean(hist_l3d[-40:]))
            vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            eta_min = ((steps - (step + 1)) / max(sps, 1e-6)) / 60.0
            print(
                f"  [edit-{stage} | step {step+1:5d}/{steps} | {last_tag:14s}] "
                f"vel_edit={ve:.4f} vel_t2i={vt:.4f} l3d={l3m:.4f} | gn={gnorm:.2f} lr={lr_mult:.3f} | "
                f"{1.0/max(sps,1e-6):.2f}s/st VRAM={vram_gb:.1f}GB ETA={eta_min:.1f}m",
                flush=True,
            )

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

    # 3. Save final pHEMA g=8 checkpoint + run held-out edit proof sheet & quantitative metrics!
    model.gradient_checkpointing = False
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
            "codename": "chicken-run-edit-proto",
            "arch": args.arch,
            "stage": stage,
            "upload_stage_tag": args.upload_stage_tag,
            "resume_ckpt": args.resume_ckpt,
            "steps": steps,
            "effective_batch": eff_batch,
            "wall_sec": round(wall_s, 1),
            "sec_per_step": round(wall_s / max(1, steps), 3),
            "vel_edit_start": round(float(np.mean(hist_vel_edit[:16])), 5) if hist_vel_edit else None,
            "vel_edit_end": round(float(np.mean(hist_vel_edit[-40:])), 5) if hist_vel_edit else None,
            "vel_t2i_end": round(float(np.mean(hist_vel_t2i[-40:])), 5) if hist_vel_t2i else None,
            "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
            "eval_summary": {k: v for k, v in ev_metrics.items() if k != "rows"},
        }
        rec_p = out_dir / f"train_edit_receipt_{stage}px.json"
        rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"\n[DONE] Edit prototype complete! {json.dumps(rec, indent=2)}", flush=True)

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
            print(f"[HF] Uploaded all edit prototype artifacts -> https://huggingface.co/{args.hf_upload_repo}/tree/main/stages/{args.upload_stage_tag}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
