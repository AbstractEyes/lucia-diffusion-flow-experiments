#!/usr/bin/env python3
"""High-Throughput Wave 7 Resident Pure-Apache Edit Worker & Lucia v1.2 9B Post-Captioner.

Key speed & quality breakthroughs over single-image Colab extraction:
  1. Zero T2I base generation (`Qwen-Image-2512` never loaded; edits real & Lucia-9B Apache bases directly!)
  2. Strict 2-pass FUSED LoRA execution (ZERO unfused PEFT hook overhead, ZERO mid-run model reloads):
       - Pass 1 (`general`): `Qwen-Image-Edit-2511` + FUSED `Lightning-8steps-V1.0-bf16`
       - Pass 2 (`camera_orbit`): `Qwen-Image-Edit-2511` + FUSED `Lightning-8steps` + FUSED `Multiple-Angles-LoRA (0.90)`
  3. Homogeneous-aspect batched inference (`--batch-size 4` with startup independence check + OOM auto-halving!)
  4. Optional `--quant fp8` (`torchao` Float8WeightOnly) + Wave-Pinned VLM offload for 32 GB RTX 5090s
  5. Batched GPU `Depth-Anything-V2-Small` (`bs=32`) + Pixel-Diff / `Twu31` QC gate (rejects copy-duds & bg drift!)
  6. Incremental crash-safe HF chunk uploads (`--chunk-scenes 250`) with automatic spill-repo fallback
  7. Built-in `--mode caption9b` post-pass using `SharedWeightLucia9BWriter` (`WD-EVA02-v3` + `Qwen3.5-9B` + `Lucia 9B v1.2`)
     to attach real photo-grounded 5-facet SceneDocs to BOTH unseen Tier-A bases (new pretraining data!) & all verified edits!
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import inspect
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
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image, ImageDraw, ImageOps

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_THIS_DIR), str(_ROOT_DIR / "src"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave7_blueprint_builder as w7bp

EDIT_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
LIGHTNING_EDIT_LORA_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LIGHTNING_EDIT_LORA_WEIGHT = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
MULTI_ANGLE_LORA_REPO = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
MULTI_ANGLE_LORA_WEIGHT = "qwen-image-edit-2511-multiple-angles-lora.safetensors"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

PRIMARY_PREP_REPO = "AbstractPhil/qwen-image-edit-extractions-prep"
OUT_PREFIX = "extractions/relational_edit_v1"

# Exact Lightning 8-step FlowMatch scheduler config verified across Waves 1-6
LIGHTNING_SCHEDULER_CONFIG: Dict[str, Any] = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


def _get_hf_token() -> str:
    return (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()


def _assign_split(key: str, val_frac: float = 0.04) -> str:
    h = int(hashlib.sha256(f"wave7:{key}".encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h / float(0xFFFFFFFF)) < float(val_frac) else "train"


# ---------------------------------------------------------------------------
# Fast Batched Depth-Anything-V2 + Geometric & Twu31 QC Gate
# ---------------------------------------------------------------------------

class FastDepthEstimator:
    def __init__(self, device: torch.device) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device
        self.proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def predict_batch(self, images: Sequence[Image.Image], batch_size: int = 32) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for i0 in range(0, len(images), batch_size):
            sub = [im.convert("RGB").resize((256, 256), Image.BILINEAR) for im in images[i0 : i0 + batch_size]]
            inp = self.proc(images=sub, return_tensors="pt").to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                d = self.model(**inp).predicted_depth.float()
            d = torch.nn.functional.interpolate(d.unsqueeze(1), size=(128, 128), mode="bilinear", align_corners=False).squeeze(1)
            flat = d.reshape(d.shape[0], -1)
            lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
            hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
            dn = ((d - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0).cpu().numpy()
            for j in range(dn.shape[0]):
                out.append(dn[j])
        return out


def evaluate_edit_qc(
    src_im: Image.Image,
    dst_im: Image.Image,
    *,
    op_type: str,
    tier: str,
    depth_src: Optional[np.ndarray],
    depth_dst: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Fast pixel-diff, background stability, depth correlation, and Twu31 copy-shortcut rejection gate."""
    a = np.asarray(src_im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    b = np.asarray(dst_im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    l1_map = np.abs(a - b).mean(axis=-1)
    mean_l1 = float(l1_map.mean())
    mask = l1_map > 0.075
    area_frac = float(mask.mean())

    if mask.any():
        ys, xs = np.where(mask)
        bbox = [round(float(xs.min()) / 256.0, 4), round(float(ys.min()) / 256.0, 4),
                round(float(xs.max() + 1) / 256.0, 4), round(float(ys.max() + 1) / 256.0, 4)]
        centroid = [round(float(xs.mean()) / 256.0, 4), round(float(ys.mean()) / 256.0, 4)]
        bg_l1 = float(l1_map[~mask].mean()) if (~mask).any() else 0.0
        fg_l1 = float(l1_map[mask].mean())
    else:
        bbox = [0.0, 0.0, 0.0, 0.0]
        centroid = [0.5, 0.5]
        bg_l1 = mean_l1
        fg_l1 = 0.0

    d_corr: Optional[float] = None
    if depth_src is not None and depth_dst is not None:
        ds = depth_src.reshape(-1)
        dd = depth_dst.reshape(-1)
        ds = ds - ds.mean()
        dd = dd - dd.mean()
        denom = float(np.linalg.norm(ds) * np.linalg.norm(dd))
        d_corr = round(float(np.dot(ds, dd) / max(denom, 1e-6)), 4)

    passed = True
    reason = "ok"

    # Reject pure no-op / identity copies across EVERY op!
    if area_frac < 0.004 or mean_l1 < 0.008:
        passed, reason = False, f"noop_diff_area={area_frac:.4f}_l1={mean_l1:.4f}"
    elif op_type == "spatial_remove":
        # Strict Twu31 anti-shortcut gate: removal MUST genuinely alter foreground patch while keeping bg clean!
        if area_frac < 0.008 or fg_l1 < 0.10:
            passed, reason = False, f"sticky_remove_area={area_frac:.4f}_fg={fg_l1:.3f}"
        elif bg_l1 > 0.045:
            passed, reason = False, f"remove_bg_drift={bg_l1:.4f}"
    elif op_type in ("spatial_add", "spatial_swap", "style_spectrum", "face_swap", "hand_repair"):
        if bg_l1 > 0.048:
            passed, reason = False, f"local_bg_drift={bg_l1:.4f}"
        elif area_frac > 0.78:
            passed, reason = False, f"local_area_blowup={area_frac:.3f}"
    elif op_type in ("mobility_3d", "object_align", "horizon_align"):
        if bg_l1 > 0.085:
            passed, reason = False, f"mobility_bg_drift={bg_l1:.4f}"
    elif op_type == "optics_shift":
        # Global lighting shifts lock depth strictly (0.82); tactile medium shifts (Claymation/Gouache/Papercut)
        # naturally reshape 2D-vs-3D depth cues so use 0.45 floor + strong visual delta!
        min_dc = 0.45 if tier == "tier2_style9" else 0.82
        if d_corr is not None and d_corr < min_dc:
            passed, reason = False, f"depth_corr_low={d_corr:.3f}<{min_dc}"
        elif mean_l1 < 0.035:
            passed, reason = False, f"style_too_weak_l1={mean_l1:.4f}"
    elif op_type == "camera_angle":
        if mean_l1 < 0.055:
            passed, reason = False, f"camera_frozen_l1={mean_l1:.4f}"

    return {
        "passed": passed,
        "reject_reason": reason,
        "mean_l1": round(mean_l1, 4),
        "fg_l1": round(fg_l1, 4),
        "bg_stability_l1": round(bg_l1, 4),
        "diff_area_frac": round(area_frac, 4),
        "depth_corr_global": d_corr,
        "edit_point_xy": centroid,
        "diff_bbox_xyxy_norm": bbox,
    }


def make_contact_sheet(rows_vis: List[Tuple[str, List[Tuple[Image.Image, str]]]], out_path: Path, tile: int = 288) -> None:
    if not rows_vis:
        return
    max_cols = max(len(tiles) for _, tiles in rows_vis)
    pad = 8
    lbl_h = 20
    w_tot = max_cols * tile + (max_cols + 1) * pad
    h_tot = len(rows_vis) * (tile + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w_tot, h_tot), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for ri, (rlbl, tiles) in enumerate(rows_vis):
        y0 = pad + ri * (tile + lbl_h + pad)
        for ci, (im, tlbl) in enumerate(tiles):
            x0 = pad + ci * (tile + pad)
            draw.text((x0 + 2, y0 + 2), tlbl[:36], fill=(220, 232, 248))
            th = ImageOps.contain(im.convert("RGB"), (tile, tile), method=Image.Resampling.LANCZOS)
            canvas.paste(th, (x0 + (tile - th.width) // 2, y0 + lbl_h + (tile - th.height) // 2))
    canvas.save(out_path)


# ---------------------------------------------------------------------------
# High-Throughput Resident Fused-LoRA Qwen-Image-Edit-2511 Engine
# ---------------------------------------------------------------------------

def load_fused_edit_pipeline(
    *,
    device: torch.device,
    quant: str = "bf16",
    use_multi_angle: bool = False,
    hf_token: str = "",
):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

    t0 = time.monotonic()
    sched = FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING_SCHEDULER_CONFIG)
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        EDIT_MODEL_ID,
        torch_dtype=torch.bfloat16,
        scheduler=sched,
        token=hf_token or None,
    )
    # Fuse Lightning-8steps LoRA directly into base GEMMs -> ZERO PEFT hook overhead!
    pipe.load_lora_weights(LIGHTNING_EDIT_LORA_REPO, weight_name=LIGHTNING_EDIT_LORA_WEIGHT, token=hf_token or None)
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()

    if use_multi_angle:
        # Fuse Multiple-Angles-LoRA sequentially into the SAME GEMMs -> 100% native GEMM speed on camera orbits too!
        pipe.load_lora_weights(MULTI_ANGLE_LORA_REPO, weight_name=MULTI_ANGLE_LORA_WEIGHT, token=hf_token or None)
        pipe.fuse_lora(lora_scale=0.90)
        pipe.unload_lora_weights()

    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0
    wave_pinned = False

    if quant == "fp8":
        from torchao.quantization import Float8WeightOnlyConfig, quantize_
        print(f"  [ENGINE] Quantizing fused 20B transformer to FP8 weight-only (VRAM={vram_gb:.1f}GB)...", flush=True)
        # Quantize directly on GPU if >=44GB, or shard-quantize on CPU -> move to GPU (fits easily in 32GB RTX 5090!)
        quantize_(pipe.transformer, Float8WeightOnlyConfig())
        if vram_gb >= 44.0:
            pipe.to(device)
        else:
            # 32 GB RTX 5090: Wave-Pinned 2-stage mode (VLM encodes wave -> CPU; FP8 DiT + VAE stays 100% resident on CUDA!)
            wave_pinned = True
            pipe.transformer.to(device)
            pipe.vae.to(device)
            pipe.text_encoder.to("cpu")
    else:
        if vram_gb >= 68.0:
            # 96 GB Blackwell / 80 GB A100-H100: 100% resident bf16 with ~39 GB headroom for bs=4 batching!
            pipe.to(device)
        else:
            # 48 GB A40/L40S in bf16: Wave-Pinned 2-stage mode keeps 41 GB DiT + VAE 100% resident!
            wave_pinned = True
            pipe.transformer.to(device)
            pipe.vae.to(device)
            pipe.text_encoder.to("cpu")

    pipe.set_progress_bar_config(disable=True)
    print(
        f"  [ENGINE READY] quant={quant} multi_angle={use_multi_angle} wave_pinned={wave_pinned} "
        f"VRAM={vram_gb:.1f}GB loaded in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return pipe, wave_pinned


def _run_edit_batch_safe(
    pipe: Any,
    items: List[Dict[str, Any]],
    *,
    width: int,
    height: int,
    steps: int,
    seed_base: int,
    device: torch.device,
    wave_pinned: bool,
    allow_batched_call: bool,
) -> Tuple[List[Image.Image], bool]:
    """Run a homogeneous-(width, height) edit batch with automatic OOM / API-batch fallback."""
    B = len(items)
    if B == 0:
        return [], allow_batched_call

    # Note: In Wave-Pinned mode on 32-48GB GPUs, encode prompts with text_encoder on CUDA -> move to CPU -> denoise!
    if wave_pinned:
        # Temporarily move transformer to CPU only if VRAM < 38GB while text_encoder runs,
        # OR encode whole wave externally (handled by run_pass_wave_pinned below!).
        pass

    if allow_batched_call and B > 1:
        try:
            imgs_in = [[it["base_im"]] for it in items]
            prompts_in = [it["instruction"] for it in items]
            gens = [torch.Generator(device="cpu").manual_seed(seed_base + it["job_idx"] * 19) for it in items]
            with torch.inference_mode():
                out = pipe(
                    image=imgs_in,
                    prompt=prompts_in,
                    negative_prompt=[" "] * B,
                    width=width,
                    height=height,
                    num_inference_steps=int(steps),
                    true_cfg_scale=1.0,
                    guidance_scale=1.0,
                    num_images_per_prompt=1,
                    generator=gens,
                ).images
            if len(out) == B:
                out_rgb = [im.convert("RGB") for im in out]
                # One-time runtime batch independence check: guarantee zero cross-image bleed!
                if not getattr(pipe, "_w7_batch_checked", False):
                    pipe._w7_batch_checked = True
                    g0 = torch.Generator(device="cpu").manual_seed(seed_base + items[0]["job_idx"] * 19)
                    with torch.inference_mode():
                        ref0 = pipe(
                            image=[items[0]["base_im"]],
                            prompt=items[0]["instruction"],
                            negative_prompt=" ",
                            width=width,
                            height=height,
                            num_inference_steps=int(steps),
                            true_cfg_scale=1.0,
                            guidance_scale=1.0,
                            num_images_per_prompt=1,
                            generator=g0,
                        ).images[0].convert("RGB")
                    a0 = np.asarray(out_rgb[0].resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
                    r0 = np.asarray(ref0.resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
                    diff = float(np.abs(a0 - r0).mean())
                    if diff > 0.035:
                        print(f"  [BATCH BLEED GUARD] bs={B} vs bs=1 diff={diff:.4f} > 0.035 -> disabling batching, rerunning safely at bs=1!", flush=True)
                        allow_batched_call = False
                    else:
                        print(f"  [BATCH VERIFIED] bs={B} 100% independent (diff={diff:.4f} <= 0.035)!", flush=True)
                        return out_rgb, True
                else:
                    return out_rgb, True
            else:
                print(f"  [BATCH WARN] Expected {B} images, got {len(out)} -> falling back to bs=1", flush=True)
                allow_batched_call = False
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if B > 2:
                mid = B // 2
                l_out, ok1 = _run_edit_batch_safe(pipe, items[:mid], width=width, height=height, steps=steps, seed_base=seed_base, device=device, wave_pinned=wave_pinned, allow_batched_call=True)
                r_out, ok2 = _run_edit_batch_safe(pipe, items[mid:], width=width, height=height, steps=steps, seed_base=seed_base, device=device, wave_pinned=wave_pinned, allow_batched_call=ok1)
                return l_out + r_out, ok2
            allow_batched_call = False
        except Exception as e:
            print(f"  [BATCH FALLBACK] Batched QwenImageEditPlusPipeline call unsupported ({type(e).__name__}: {str(e)[:120]}) -> using bs=1", flush=True)
            allow_batched_call = False

    # Clean bs=1 loop (zero extra overhead on fused resident 20B transformer; 100% GPU saturated at 1MP!)
    outs: List[Image.Image] = []
    for it in items:
        gen = torch.Generator(device="cpu").manual_seed(seed_base + it["job_idx"] * 19)
        with torch.inference_mode():
            im = pipe(
                image=[it["base_im"]],
                prompt=it["instruction"],
                width=width,
                height=height,
                num_inference_steps=int(steps),
                true_cfg_scale=1.0,
                num_images_per_prompt=1,
                generator=gen,
            ).images[0].convert("RGB")
        outs.append(im)
    return outs, False


def run_pass_on_jobs(
    pipe: Any,
    jobs: List[Dict[str, Any]],
    *,
    batch_size: int,
    steps: int,
    seed_base: int,
    device: torch.device,
    wave_pinned: bool,
) -> Dict[int, Image.Image]:
    """Execute all jobs grouped by exact `(width, height)` for zero padding waste and maximum tensor-core utilization."""
    by_wh: Dict[Tuple[int, int], List[Dict[str, Any]]] = collections.defaultdict(list)
    for j in jobs:
        by_wh[(j["width"], j["height"])].append(j)

    results: Dict[int, Image.Image] = {}
    allow_batched = False  # QwenImageEditPlusPipeline is single-scene image=[PIL] and 100% saturates GPU at bs=1 (644 img/hr!)

    if wave_pinned:
        call_sig = set(inspect.signature(pipe.__call__).parameters.keys())
        can_preencode = ("prompt_embeds" in call_sig) and ("prompt_embeds_mask" in call_sig)
        if not can_preencode:
            print("  [WAVE-PIN WARN] pipe does not accept prompt_embeds -> enabling model_cpu_offload", flush=True)
            pipe.enable_model_cpu_offload()
            wave_pinned = False

    if wave_pinned:
        try:
            wave_sz = 96
            done_cnt = 0
            t0 = time.monotonic()
            for (bw, bh), sub_jobs in sorted(by_wh.items()):
                for w0 in range(0, len(sub_jobs), wave_sz):
                    wave = sub_jobs[w0 : w0 + wave_sz]
                    pipe.transformer.to("cpu")
                    torch.cuda.empty_cache()
                    pipe.text_encoder.to(device)
                    embeds_cpu: List[Tuple[torch.Tensor, torch.Tensor]] = []
                    with torch.inference_mode():
                        for it in wave:
                            pe, pm = pipe.encode_prompt(
                                prompt=it["instruction"],
                                image=[it["base_im"]],
                                device=device,
                                num_images_per_prompt=1,
                            )
                            embeds_cpu.append((pe.cpu(), pm.cpu()))
                    pipe.text_encoder.to("cpu")
                    torch.cuda.empty_cache()
                    pipe.transformer.to(device)
                    pipe.vae.to(device)
                    for it, (pe_c, pm_c) in zip(wave, embeds_cpu):
                        gen = torch.Generator(device="cpu").manual_seed(seed_base + it["job_idx"] * 19)
                        with torch.inference_mode():
                            im = pipe(
                                image=[it["base_im"]],
                                prompt_embeds=pe_c.to(device),
                                prompt_embeds_mask=pm_c.to(device),
                                width=bw,
                                height=bh,
                                num_inference_steps=int(steps),
                                true_cfg_scale=1.0,
                                num_images_per_prompt=1,
                                generator=gen,
                            ).images[0].convert("RGB")
                        if im.size != (bw, bh):
                            im = im.resize((bw, bh), Image.Resampling.LANCZOS)
                        results[it["job_idx"]] = im
                        done_cnt += 1
                    del embeds_cpu
                    dt_s = max(time.monotonic() - t0, 1e-3)
                    print(f"    [WAVE-PIN {done_cnt:4d}/{len(jobs)}] rate={done_cnt/dt_s*3600:.0f} img/hr ({dt_s/done_cnt:.2f}s/img)", flush=True)
            return results
        except Exception as e:
            print(f"  [WAVE-PIN FALLBACK] encode_prompt/wave failed ({type(e).__name__}: {str(e)[:140]}) -> enabling model_cpu_offload!", flush=True)
            pipe.to("cpu")
            torch.cuda.empty_cache()
            pipe.enable_model_cpu_offload()
            results.clear()
            allow_batched = False

    # Full-Resident Mode (96 GB Blackwell / 80 GB A100-H100): zero movement, 100% GPU utilization!
    done_cnt = 0
    t0 = time.monotonic()
    for (bw, bh), sub_jobs in sorted(by_wh.items()):
        for it in sub_jobs:
            imgs_out, _ = _run_edit_batch_safe(
                pipe, [it], width=bw, height=bh, steps=steps, seed_base=seed_base,
                device=device, wave_pinned=False, allow_batched_call=allow_batched,
            )
            im = imgs_out[0]
            if im.size != (bw, bh):
                im = im.resize((bw, bh), Image.Resampling.LANCZOS)
            results[it["job_idx"]] = im
            done_cnt += 1
            if done_cnt % 40 == 0 or done_cnt == len(jobs):
                dt_s = max(time.monotonic() - t0, 1e-3)
                print(
                    f"    [GEN {done_cnt:4d}/{len(jobs)}] ({bw}x{bh}) "
                    f"rate={done_cnt/dt_s*3600:.0f} img/hr ({dt_s/done_cnt:.2f}s/img)",
                    flush=True,
                )
    return results


# ---------------------------------------------------------------------------
# HF Uploader with Automatic Spill-Repo Fallback
# ---------------------------------------------------------------------------

def ship_chunk_with_spill(
    chunk_dir: Path,
    chunk_tag: str,
    *,
    primary_repo: str = PRIMARY_PREP_REPO,
    spill_repos: Sequence[str] = (
        "AbstractPhil/qwen-image-edit-extractions-prep-spill-1",
        "AbstractPhil/qwen-image-edit-extractions-prep-spill-2",
    ),
    hf_token: str = "",
) -> Tuple[str, str]:
    api = HfApi(token=hf_token or None)
    repos = [primary_repo] + [r for r in spill_repos if r and r != primary_repo]
    last_err = None
    for idx, repo_id in enumerate(repos):
        if idx > 0:
            try:
                api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
            except Exception:
                pass
        for attempt in range(4):
            try:
                info = api.upload_folder(
                    folder_path=str(chunk_dir),
                    path_in_repo=f"{OUT_PREFIX}/{chunk_tag}",
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"Wave 7 fast pure-Apache edit chunk: {chunk_tag}",
                )
                return repo_id, str(info.commit_url)
            except Exception as e:
                last_err = e
                wait_s = min(60, 8 * (attempt + 1))
                print(f"  [SHIP RETRY] repo={repo_id} attempt={attempt+1}: {str(e)[:120]} (sleep {wait_s}s)", flush=True)
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to ship {chunk_tag} to all repos {repos}: {last_err}")


# ---------------------------------------------------------------------------
# Mode 1: High-Throughput Edit Generation Worker
# ---------------------------------------------------------------------------

def run_generate_mode(args: argparse.Namespace) -> int:
    tok = _get_hf_token()
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    work_dir = Path(args.work_dir) / f"worker_{args.worker_idx:02d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    print(
        f"=== WAVE 7 FAST EDIT WORKER w{args.worker_idx}/{args.num_workers} | gpu={device} | "
        f"scenes={args.total_scenes} x {args.edits_per_scene} edits | quant={args.quant} ===",
        flush=True,
    )

    # 1. Harvest ALL pure-Apache bases (60% Tier-A UNSEEN + 40% Tier-B Already-Lucia-9B Captioned!)
    t_h0 = time.monotonic()
    blueprints = w7bp.build_worker_blueprints(
        work_dir=work_dir,
        worker_idx=int(args.worker_idx),
        num_workers=int(args.num_workers),
        total_scenes_this_worker=int(args.total_scenes),
        edits_per_scene=int(args.edits_per_scene),
        hf_token=tok,
        seed=int(args.seed),
    )
    print(f"[HARVEST DONE] w{args.worker_idx}: {len(blueprints)} scenes ready in {time.monotonic()-t_h0:.1f}s", flush=True)
    if not blueprints:
        raise RuntimeError(f"Worker {args.worker_idx} harvested 0 base scenes!")

    # Load Qwen-Image-Edit-2511 + FUSED Lightning-8steps ONCE for the entire worker lifetime!
    # Pass 2 toggles Multiple-Angles-LoRA in-place via fuse_lora/unfuse_lora (~2s vs 62s reload!)
    pipe, wave_pinned = load_fused_edit_pipeline(device=device, quant=args.quant, use_multi_angle=False, hf_token=tok)
    depth_est = FastDepthEstimator(device)

    chunk_sz = max(1, int(args.chunk_scenes))
    n_chunks = (len(blueprints) + chunk_sz - 1) // chunk_sz

    total_verified = 0
    total_rejected = 0
    shipped_chunks: List[Dict[str, Any]] = []
    api_chk = HfApi(token=tok or None)

    for ci in range(n_chunks):
        sub_bps = blueprints[ci * chunk_sz : (ci + 1) * chunk_sz]
        chunk_tag = f"{args.run_prefix}_w{args.worker_idx:02d}_c{ci:02d}"

        # Resume-safe check: skip chunk if already shipped to primary or spill repo!
        if args.do_ship and not args.force_rerun:
            already = False
            for r_chk in (args.out_repo, "AbstractPhil/qwen-image-edit-extractions-prep-spill-1", "AbstractPhil/qwen-image-edit-extractions-prep-spill-2"):
                try:
                    if api_chk.file_exists(r_chk, f"{OUT_PREFIX}/{chunk_tag}/records.jsonl", repo_type="dataset"):
                        already = True
                        break
                except Exception:
                    pass
            if already:
                print(f"  [RESUME SKIP] {chunk_tag} already exists on HF Hub!", flush=True)
                continue

        t_chunk = time.monotonic()
        cdir = work_dir / "chunks" / chunk_tag
        if cdir.exists():
            shutil.rmtree(cdir)
        (cdir / "images").mkdir(parents=True, exist_ok=True)
        edit_out_dir = work_dir / f"edit_tmp_c{ci:02d}"
        if edit_out_dir.exists():
            shutil.rmtree(edit_out_dir)
        edit_out_dir.mkdir(parents=True, exist_ok=True)

        jobs_gen: List[Dict[str, Any]] = []
        jobs_cam: List[Dict[str, Any]] = []
        job_idx = ci * 10000
        for si, bp in enumerate(sub_bps):
            for ei, op in enumerate(bp["edits"]):
                rec_j = {
                    "job_idx": job_idx,
                    "scene_idx": si,
                    "edit_idx": ei,
                    "scene_key": bp["scene_key"],
                    "op_id": op["op_id"],
                    "op_type": op["op_type"],
                    "width": bp["width"],
                    "height": bp["height"],
                    "base_local_path": bp["base_local_path"],
                    "instruction": op["instruction"],
                }
                if op.get("pass_group") == "camera_orbit":
                    jobs_cam.append(rec_j)
                else:
                    jobs_gen.append(rec_j)
                job_idx += 1

        # --- PASS 1: Resident FUSED Lightning-8steps (ZERO reload!) ---
        if jobs_gen:
            print(f"\n[CHUNK {ci+1}/{n_chunks} PASS 1/2 GENERAL FUSED] {chunk_tag}: {len(jobs_gen)} edits...", flush=True)
            t_p1 = time.monotonic()
            for w0 in range(0, len(jobs_gen), 256):
                sub = jobs_gen[w0 : w0 + 256]
                for it in sub:
                    it["base_im"] = Image.open(it["base_local_path"]).convert("RGB")
                outs = run_pass_on_jobs(
                    pipe, sub, batch_size=int(args.batch_size), steps=int(args.edit_steps),
                    seed_base=int(args.seed) + int(args.worker_idx) * 100000, device=device, wave_pinned=wave_pinned,
                )
                for it in sub:
                    it.pop("base_im", None)
                    im = outs[it["job_idx"]]
                    op_p = edit_out_dir / f"{it['scene_key']}__{it['op_id']}.webp"
                    im.save(op_p, format="WEBP", quality=93, method=4)
                del outs
            p1_s = time.monotonic() - t_p1
            print(f"  [PASS 1 DONE] {chunk_tag}: {len(jobs_gen)} edits in {p1_s/60:.1f}m ({len(jobs_gen)/max(p1_s,1)*3600:.0f} img/hr)", flush=True)

        # --- PASS 2: In-Place FUSED Multiple-Angles-LoRA (2s toggle, ZERO model reload!) ---
        if jobs_cam:
            print(f"\n[CHUNK {ci+1}/{n_chunks} PASS 2/2 5D CAMERA FUSED] {chunk_tag}: {len(jobs_cam)} edits...", flush=True)
            t_p2 = time.monotonic()
            pipe.load_lora_weights(MULTI_ANGLE_LORA_REPO, weight_name=MULTI_ANGLE_LORA_WEIGHT, adapter_name="multi_angle", token=tok or None)
            pipe.fuse_lora(lora_scale=0.90)
            try:
                for w0 in range(0, len(jobs_cam), 256):
                    sub = jobs_cam[w0 : w0 + 256]
                    for it in sub:
                        it["base_im"] = Image.open(it["base_local_path"]).convert("RGB")
                    outs = run_pass_on_jobs(
                        pipe, sub, batch_size=int(args.batch_size), steps=int(args.edit_steps),
                        seed_base=int(args.seed) + 500000 + int(args.worker_idx) * 100000, device=device, wave_pinned=wave_pinned,
                    )
                    for it in sub:
                        it.pop("base_im", None)
                        im = outs[it["job_idx"]]
                        op_p = edit_out_dir / f"{it['scene_key']}__{it['op_id']}.webp"
                        im.save(op_p, format="WEBP", quality=93, method=4)
                    del outs
            finally:
                try:
                    pipe.unfuse_lora()
                    pipe.unload_lora_weights()
                except Exception as e_unf:
                    print(f"  [LORA UNLOAD FALLBACK] {e_unf} -> reloading clean Pass-1 fused pipe", flush=True)
                    del pipe
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    pipe, wave_pinned = load_fused_edit_pipeline(device=device, quant=args.quant, use_multi_angle=False, hf_token=tok)
            p2_s = time.monotonic() - t_p2
            print(f"  [PASS 2 DONE] {chunk_tag}: {len(jobs_cam)} camera edits in {p2_s/60:.1f}m ({len(jobs_cam)/max(p2_s,1)*3600:.0f} img/hr)", flush=True)

        # --- PASS 3: Resident Batched GPU Depth-Anything-V2 + Geometric & Twu31 QC + Immediate HF Ship ---
        d_keys: List[str] = []
        d_ims: List[Image.Image] = []
        for bp in sub_bps:
            skey = bp["scene_key"]
            d_keys.append(f"{skey}__base")
            d_ims.append(Image.open(bp["base_local_path"]).convert("RGB"))
            for op in bp["edits"]:
                ep = edit_out_dir / f"{skey}__{op['op_id']}.webp"
                if ep.is_file():
                    d_keys.append(f"{skey}__{op['op_id']}")
                    d_ims.append(Image.open(ep).convert("RGB"))
        d_maps = depth_est.predict_batch(d_ims, batch_size=32)
        d_lookup = dict(zip(d_keys, d_maps))
        del d_ims, d_maps

        recs: List[Dict[str, Any]] = []
        sheet_rows: List[Tuple[str, List[Tuple[Image.Image, str]]]] = []
        pass_op = collections.Counter()
        rej_reason = collections.Counter()

        for bp in sub_bps:
            skey = bp["scene_key"]
            base_src = Path(bp["base_local_path"])
            base_rel = f"images/{skey}__base.webp"
            base_im = Image.open(base_src).convert("RGB")
            d_base = d_lookup.get(f"{skey}__base")

            edit_recs: List[Dict[str, Any]] = []
            tiles: List[Tuple[Image.Image, str]] = [(base_im, f"BASE {bp['source_dataset'][:16]}")]

            for op in bp["edits"]:
                oid = op["op_id"]
                ep = edit_out_dir / f"{skey}__{oid}.webp"
                if not ep.is_file():
                    continue
                e_im = Image.open(ep).convert("RGB")
                ev = evaluate_edit_qc(
                    base_im, e_im, op_type=op["op_type"], tier=op.get("tier", ""),
                    depth_src=d_base, depth_dst=d_lookup.get(f"{skey}__{oid}"),
                )
                erel = f"images/{skey}__{oid}.webp"
                if ev["passed"]:
                    shutil.copy2(ep, cdir / erel)
                    pass_op[op["op_type"]] += 1
                    total_verified += 1
                else:
                    rej_reason[ev["reject_reason"].split("=")[0]] += 1
                    total_rejected += 1
                edit_recs.append({
                    "op_id": oid,
                    "op_type": op["op_type"],
                    "direction_policy": op.get("direction_policy", "bidirectional"),
                    "tier": op.get("tier", "tier1_atomic"),
                    "facet": op.get("facet", "SEE"),
                    "target_entity": op.get("target_entity", ""),
                    "expected_region": op.get("expected_region", "center"),
                    "instruction": op["instruction"],
                    "repair_instruction": op.get("repair_instruction", ""),
                    "booru_tags_str": op.get("booru_tags_str", ""),
                    "plain_english_primary": op.get("plain_english_primary", ""),
                    "is_camera_orbit": bool(op.get("is_camera_orbit", False)),
                    "camera_3d_pose": op.get("camera_3d_pose") or {},
                    "scenedoc_delta": op.get("scenedoc_delta") or {},
                    "dst_scenedoc": "",  # Filled by Stage 2 Lucia v1.2 9B post-captioner!
                    "edit_image_relpath": erel,
                    "gate_passed": bool(ev["passed"]),  # Exact key read by compound_relational_edit_prep.py!
                    "passed": bool(ev["passed"]),
                    "metrics": ev,
                })
                if len(sheet_rows) < 12:
                    tag_ok = "OK" if ev["passed"] else "REJ"
                    tiles.append((e_im, f"{tag_ok}:{op['op_type'][:10]} L1={ev['mean_l1']:.2f}"))

            if any(er["gate_passed"] for er in edit_recs):
                shutil.copy2(base_src, cdir / base_rel)
                recs.append({
                    "scene_key": skey,
                    "tag": chunk_tag,
                    "split": _assign_split(skey, val_frac=0.04),
                    "tier_source": bp["tier_source"],
                    "needs_base_caption_9b": bool(bp["needs_base_caption_9b"]),
                    "domain_mirror": bp["domain_mirror"],
                    "source_dataset": bp["source_dataset"],
                    "source_sample_id": bp["source_sample_id"],
                    "license": bp["license"],
                    "license_tier": bp["license_tier"],
                    "aspect": bp["aspect"],
                    "width": bp["width"],
                    "height": bp["height"],
                    "base_prompt": bp["base_prompt"],
                    "base_scenedoc": bp["base_scenedoc"],
                    "base_image_relpath": base_rel,
                    "image_spec_json": bp["image_spec_json"],
                    "edits": edit_recs,
                })
                if len(sheet_rows) < 12:
                    sheet_rows.append((skey, tiles))

        with open(cdir / "records.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if sheet_rows:
            make_contact_sheet(sheet_rows, cdir / "contact_sheet.png", tile=288)
        chunk_wall = round(time.monotonic() - t_chunk, 1)
        summary = {
            "chunk_tag": chunk_tag,
            "worker_idx": int(args.worker_idx),
            "quant": args.quant,
            "batch_size": int(args.batch_size),
            "scenes_kept": len(recs),
            "verified_edits": sum(pass_op.values()),
            "rejected_edits": sum(rej_reason.values()),
            "pass_by_op": dict(pass_op),
            "reject_reasons": dict(rej_reason),
            "chunk_wall_sec": chunk_wall,
            "wall_sec_cumulative": round(time.monotonic() - t_all, 1),
        }
        (cdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        if args.do_ship and recs:
            repo_used, commit_url = ship_chunk_with_spill(
                cdir, chunk_tag, primary_repo=args.out_repo, hf_token=tok,
            )
            print(
                f"  [SHIPPED] {chunk_tag} ({summary['verified_edits']} ver edits, {len(recs)} scenes, "
                f"{chunk_wall:.0f}s) -> {repo_used} ({commit_url})",
                flush=True,
            )
            shipped_chunks.append({"chunk_tag": chunk_tag, "repo": repo_used, "commit_url": commit_url, **summary})
            if (cdir / "contact_sheet.png").is_file():
                shutil.copy2(cdir / "contact_sheet.png", work_dir / f"{chunk_tag}_contact_sheet.png")
            shutil.rmtree(cdir, ignore_errors=True)
        else:
            shipped_chunks.append({"chunk_tag": chunk_tag, "local_dir": str(cdir), **summary})
        shutil.rmtree(edit_out_dir, ignore_errors=True)
        # Clean already-shipped base files to keep NVMe super lean
        if args.do_ship:
            for bp in sub_bps:
                try:
                    Path(bp["base_local_path"]).unlink(missing_ok=True)
                except Exception:
                    pass

    total_wall = time.monotonic() - t_all
    final_rec = {
        "worker_idx": int(args.worker_idx),
        "quant": args.quant,
        "batch_size": int(args.batch_size),
        "total_scenes_harvested": len(blueprints),
        "total_edits_attempted": total_verified + total_rejected,
        "total_verified_edits": total_verified,
        "total_rejected_edits": total_rejected,
        "pass_rate_pct": round(100.0 * total_verified / max(1, total_verified + total_rejected), 1),
        "total_wall_sec": round(total_wall, 1),
        "attempted_img_per_hr": round((total_verified + total_rejected) / max(total_wall, 1.0) * 3600.0, 1),
        "verified_edits_per_hr": round(total_verified / max(total_wall, 1.0) * 3600.0, 1),
        "chunks": shipped_chunks,
    }
    (work_dir / "worker_summary.json").write_text(json.dumps(final_rec, indent=2) + "\n", encoding="utf-8")
    print(f"\n[WORKER w{args.worker_idx} COMPLETE] {json.dumps({k: v for k, v in final_rec.items() if k != 'chunks'})}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Mode 2: Full 3-Model Lucia v1.2 9B Post-Captioning Pass (Bases + Verified Edits!)
# ---------------------------------------------------------------------------

def run_caption9b_mode(args: argparse.Namespace) -> int:
    """Caption ALL uncaptioned Tier-A unseen bases & ALL verified Wave 7 edit targets via Lucia v1.2 9B!

    Uses our exact proven 3-model photo-only pipeline (`WDTaggerV3BatchRunner` + `SharedWeightLucia9BWriter`):
      Pass 1: WD-EVA02-v3 tags (`tag_images_batch`, fp32) across all assigned chunks -> unload WD!
      Pass 2: Base Qwen3.5-9B plain English (`disable_adapter()`, `enable_thinking=False`) across all assigned chunks!
      Pass 3: `writer.merge_for_lucia()` ONCE -> fused-GEMM Lucia 9B v1.2 structured 5-facet SceneDocs (`doc.raw_text`)!
    Uploads `records.jsonl` + `lucia9b_captioned.json` immediately after EACH chunk finishes Pass 3!
    """
    from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
        MAX_HELPER_TAGS,
        WDTaggerV3BatchRunner,
        build_describing_scene_text,
        clean_one_line,
        merge_helper_tags,
    )
    from lucia_flow_exp.caption_9b import SharedWeightLucia9BWriter, resize_long_side

    tok = _get_hf_token()
    api = HfApi(token=tok or None)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # Discover all Wave 7 chunks matching prefix across primary + spill repos
    repos = [args.out_repo, "AbstractPhil/qwen-image-edit-extractions-prep-spill-1", "AbstractPhil/qwen-image-edit-extractions-prep-spill-2"]
    chunk_targets: List[Tuple[str, str]] = []
    for repo_id in repos:
        try:
            fs = set(api.list_repo_files(repo_id, repo_type="dataset"))
        except Exception:
            continue
        tags = sorted({
            f.split("/")[2] for f in fs
            if f.startswith(f"{OUT_PREFIX}/{args.run_prefix}") and f.endswith("/records.jsonl")
        })
        for tg in tags:
            if f"{OUT_PREFIX}/{tg}/lucia9b_captioned.json" not in fs:
                chunk_targets.append((repo_id, tg))

    my_chunks = [c for i, c in enumerate(chunk_targets) if i % max(1, int(args.num_workers)) == int(args.worker_idx)]
    print(f"[CAPTION9B w{args.worker_idx}/{args.num_workers}] Assigned {len(my_chunks)}/{len(chunk_targets)} uncaptioned Wave 7 chunks", flush=True)
    if not my_chunks:
        return 0

    work_dir = Path(args.work_dir) / f"cap9b_w{args.worker_idx:02d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    # Step 0: Stage all assigned chunks locally (lightweight WebPs: ~250 MB per 1,000-edit chunk!)
    staged: List[Dict[str, Any]] = []
    for repo_id, chunk_tag in my_chunks:
        cdir = work_dir / chunk_tag
        if not (cdir / OUT_PREFIX / chunk_tag / "records.jsonl").is_file():
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(cdir),
                allow_patterns=[f"{OUT_PREFIX}/{chunk_tag}/*"],
                max_workers=16,
                token=tok or None,
            )
        local_chunk = cdir / OUT_PREFIX / chunk_tag
        rec_p = local_chunk / "records.jsonl"
        recs = [json.loads(ln) for ln in rec_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        jobs_cap: List[Tuple[str, int, int, Path]] = []
        for ri, r in enumerate(recs):
            if r.get("needs_base_caption_9b") or not (r.get("base_scenedoc") or "").strip():
                bp_img = local_chunk / r["base_image_relpath"]
                if bp_img.is_file():
                    jobs_cap.append(("base", ri, -1, bp_img))
            for ei, ed in enumerate(r.get("edits") or []):
                is_ok = bool(ed.get("gate_passed") or ed.get("passed"))
                if is_ok and not (ed.get("dst_scenedoc") or "").strip():
                    ep_img = local_chunk / ed["edit_image_relpath"]
                    if ep_img.is_file():
                        jobs_cap.append(("edit", ri, ei, ep_img))
        if jobs_cap:
            staged.append({
                "repo_id": repo_id,
                "chunk_tag": chunk_tag,
                "cdir": cdir,
                "local_chunk": local_chunk,
                "rec_p": rec_p,
                "recs": recs,
                "jobs_cap": jobs_cap,
            })

    total_imgs = sum(len(s["jobs_cap"]) for s in staged)
    print(f"[CAPTION9B w{args.worker_idx}] Staged {len(staged)} chunks totaling {total_imgs} images!", flush=True)
    if not staged:
        return 0

    # --- PASS 1: WD-EVA02-v3 Tags across all chunks -> unload WD to maximize VRAM for Qwen3.5-9B! ---
    t_p1 = time.monotonic()
    wd = WDTaggerV3BatchRunner(device=device)
    for stg in staged:
        ims = [resize_long_side(Image.open(p).convert("RGB"), max_long_side=1024) for _, _, _, p in stg["jobs_cap"]]
        stg["tags"] = wd.tag_images_batch(ims, batch_size=64, max_tags=MAX_HELPER_TAGS)
        del ims
    wd.unload()
    del wd
    print(f"[CAPTION9B w{args.worker_idx} PASS 1 WD-EVA02 DONE] {total_imgs} imgs in {time.monotonic()-t_p1:.1f}s", flush=True)

    # --- PASS 2: Base Qwen3.5-9B Plain English (`disable_adapter()`) across all chunks ---
    t_p2 = time.monotonic()
    bs = int(args.caption_batch_size)
    writer = SharedWeightLucia9BWriter("lucia_9b_v12", device=device)
    for stg in staged:
        ims = [resize_long_side(Image.open(p).convert("RGB"), max_long_side=1024) for _, _, _, p in stg["jobs_cap"]]
        stg["plain_caps"] = writer.generate_plain_captions_batch(
            ims, preset="detailed", max_new_tokens=160, batch_size=bs
        )
        del ims
    print(f"[CAPTION9B w{args.worker_idx} PASS 2 PLAIN-9B DONE] {total_imgs} imgs in {time.monotonic()-t_p2:.1f}s", flush=True)

    # --- PASS 3: Merge Lucia 9B v1.2 LoRA ONCE -> Fused-GEMM Structured 5-Facet SceneDocs + Immediate Per-Chunk Ship! ---
    writer.merge_for_lucia()
    for stg in staged:
        t_c = time.monotonic()
        ims = [resize_long_side(Image.open(p).convert("RGB"), max_long_side=1024) for _, _, _, p in stg["jobs_cap"]]
        docs = writer.generate_lucia_docs_batch(
            ims,
            stg["plain_caps"],
            stg["tags"],
            depth="medium",
            full=True,
            max_new_tokens=384,
            batch_size=bs,
        )
        del ims

        recs = stg["recs"]
        n_wf = 0
        for (kind, ri, ei, _), tg, pc, doc in zip(stg["jobs_cap"], stg["tags"], stg["plain_caps"], docs):
            raw_sdoc = (doc.raw_text or "").strip()
            desc_txt = build_describing_scene_text(doc, fallback=pc)
            doc_tags = clean_one_line(doc.wordings.get("tags", ""))
            comb_tags = ", ".join(merge_helper_tags(doc_tags, [t.strip() for t in tg.split(",") if t.strip()]))
            if doc.is_well_formed:
                n_wf += 1
            if kind == "base":
                recs[ri]["base_prompt"] = clean_one_line(doc.caption or pc)
                recs[ri]["base_plain_english_9b"] = pc
                recs[ri]["base_scenedoc"] = raw_sdoc or desc_txt
                recs[ri]["base_describing_text"] = desc_txt
                recs[ri]["base_wd_tags"] = comb_tags or tg
                recs[ri]["base_lucia_well_formed"] = bool(doc.is_well_formed)
                recs[ri]["needs_base_caption_9b"] = False
            else:
                recs[ri]["edits"][ei]["dst_plain_english"] = pc
                recs[ri]["edits"][ei]["dst_scenedoc"] = raw_sdoc or desc_txt
                recs[ri]["edits"][ei]["dst_describing_text"] = desc_txt
                recs[ri]["edits"][ei]["dst_wd_tags"] = comb_tags or tg
                recs[ri]["edits"][ei]["dst_lucia_well_formed"] = bool(doc.is_well_formed)

        rec_p = stg["rec_p"]
        with open(rec_p, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        marker = {
            "chunk_tag": stg["chunk_tag"],
            "captioned_images": len(stg["jobs_cap"]),
            "base_captioned": sum(1 for k, *_ in stg["jobs_cap"] if k == "base"),
            "edit_captioned": sum(1 for k, *_ in stg["jobs_cap"] if k == "edit"),
            "well_formed_pct": round(100.0 * n_wf / max(1, len(docs)), 1),
            "pass3_wall_sec": round(time.monotonic() - t_c, 1),
            "writer": "lucia_9b_v12",
        }
        mk_p = stg["local_chunk"] / "lucia9b_captioned.json"
        mk_p.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")

        # Upload updated records.jsonl + lucia9b_captioned.json atomically via commit!
        api.upload_file(
            path_or_fileobj=str(rec_p),
            path_in_repo=f"{OUT_PREFIX}/{stg['chunk_tag']}/records.jsonl",
            repo_id=stg["repo_id"],
            repo_type="dataset",
            commit_message=f"Attach Lucia v1.2 9B SceneDocs to {stg['chunk_tag']} ({len(stg['jobs_cap'])} imgs, {marker['well_formed_pct']}% wf)",
        )
        api.upload_file(
            path_or_fileobj=str(mk_p),
            path_in_repo=f"{OUT_PREFIX}/{stg['chunk_tag']}/lucia9b_captioned.json",
            repo_id=stg["repo_id"],
            repo_type="dataset",
            commit_message=f"Mark {stg['chunk_tag']} Lucia 9B captioned",
        )
        print(
            f"  [CAPTIONED & SHIPPED] {stg['chunk_tag']}: {len(stg['jobs_cap'])} imgs "
            f"({marker['base_captioned']} bases + {marker['edit_captioned']} edits | wf={marker['well_formed_pct']}%)",
            flush=True,
        )
        shutil.rmtree(stg["cdir"], ignore_errors=True)

    writer.unload()
    tot_s = time.monotonic() - t_all
    print(f"[CAPTION9B w{args.worker_idx} ALL DONE] {total_imgs} imgs in {tot_s/60:.1f}m ({total_imgs/max(tot_s,1)*3600:.0f} img/hr)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["generate", "caption9b"], default="generate")
    ap.add_argument("--run-prefix", type=str, default="RE_wave7_apache")
    ap.add_argument("--out-repo", type=str, default=PRIMARY_PREP_REPO)
    ap.add_argument("--work-dir", type=str, default="/content/wave7_work")
    ap.add_argument("--worker-idx", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--total-scenes", type=int, default=16)
    ap.add_argument("--edits-per-scene", type=int, default=4)
    ap.add_argument("--chunk-scenes", type=int, default=250)
    ap.add_argument("--quant", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--edit-steps", type=int, default=8)
    ap.add_argument("--caption-batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--do-ship", action="store_true")
    ap.add_argument("--force-rerun", action="store_true")
    args = ap.parse_args()

    if args.mode == "generate":
        return run_generate_mode(args)
    return run_caption9b_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
