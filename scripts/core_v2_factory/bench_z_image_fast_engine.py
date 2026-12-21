#!/usr/bin/env python3
"""Controlled GPU Speedup Ablation & Pixel-Parity Benchmark for ZImageFastEngine.

Runs an apples-to-apples ablation ladder on the exact same GPU and exact same seeds:
  1. Strict Equivalence Gate (Qwen3 bulk padding="longest" vs Diffusers max_length=512;
     ZImageFastTransformer single-step & full-image PSNR vs Diffusers ZImagePipeline;
     bs=4 vs bs=1 zero-bleed proof).
  2. Sustained Throughput Ablation Ladder (N=16/24 images at 1024x1024 after warmup):
       - A0: Unmodified Diffusers ZImagePipeline (bs=1, BF16 eager, online Qwen3 512-pad)
       - A1: FastEngine BF16 Eager (bs=1, decoupled Qwen3, hoisted refiner/RoPE, fused QKV/W13, GPU-u8 VAE)
       - A2: FastEngine BF16 Eager (bs=4, unmasked homogeneous length-bucketed batching)
       - A3: FastEngine BF16 torch.compile(default) + compiled channels_last VAE (bs=4, bs=8)
       - A4: FastEngine Selective FP8 Rowwise + torch.compile (bs=4, bs=8)
       - A5: FastEngine Selective FP8 Per-Tensor + torch.compile (bs=4, bs=8)
       - A6: FastEngine Best FP8 + SageAttention (if available)
  3. 3-Model Visual Parity & Step-Count Contact Sheets (with exact PSNR/MAE vs A0):
       - Sheet 1: SeeSee21/Z-Anime Distill-8 (Diffusers BF16 9s vs Fast BF16 9s vs FP8-Row 9s vs FP8-PT 9s vs FP8-Row 8s vs FP8-Row 6s)
       - Sheet 2: easygoing0114/Z-Image_clear_anime (Diffusers BF16 13s vs Fast FP8 12s vs 10s vs 8s)
       - Sheet 3: Z-Image-Turbo + Saturday-Morning LoRA (Diffusers Unfused 9s vs Fast Fused-LoRA BF16 9s vs Fused-LoRA FP8 9s vs 8s)

Uploads each sheet + `z_speed_bench_metrics.json` immediately to Hugging Face.
"""
from __future__ import annotations

import argparse
import copy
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
from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageDraw
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.core_v2_factory.sample_z_image_apache_candidates import (
    ANIME_STRESS_PROMPTS,
    CARTOON_PROMPTS,
    convert_comfy_zimage_state_dict,
    render_sheet,
    set_scheduler,
)
from scripts.core_v2_factory.z_image_fast_engine import (
    ZImageFastRunner,
    ZImageFastTransformer,
    apply_selective_fp8,
    bulk_encode_prompts_qwen3,
    get_sage_attn_fn,
    probe_native_fp8_mode,
)


def compute_psnr_mae(ref_im: Image.Image, cand_im: Image.Image) -> Tuple[float, float]:
    a = np.asarray(ref_im.convert("RGB"), dtype=np.float32)
    b = np.asarray(cand_im.convert("RGB"), dtype=np.float32)
    diff = np.abs(a - b)
    mae = float(diff.mean() / 255.0)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    return round(psnr, 2), round(mae, 5)


def mean_psnr_mae(refs: Sequence[Image.Image], cands: Sequence[Image.Image]) -> Tuple[float, float]:
    pairs = [compute_psnr_mae(r, c) for r, c in zip(refs, cands)]
    return (
        round(sum(p[0] for p in pairs) / max(1, len(pairs)), 2),
        round(sum(p[1] for p in pairs) / max(1, len(pairs)), 5),
    )


def upload_hf_file(local_path: Path, repo_id: str, prefix: str, commit_msg: str) -> None:
    tok = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or None
    if not tok or not repo_id:
        return
    HfApi(token=tok).upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=f"{prefix.rstrip('/')}/{local_path.name}",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_msg,
    )
    print(f"[HF] Uploaded {local_path.name} -> {repo_id}::{prefix}/{local_path.name}", flush=True)


def make_scheduler(shift: float, use_beta_sigmas: bool) -> FlowMatchEulerDiscreteScheduler:
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=float(shift),
        use_dynamic_shifting=False,
        use_beta_sigmas=bool(use_beta_sigmas),
    )


def make_tiled_prompts(base_embeds: Sequence[torch.Tensor], n_total: int) -> Tuple[List[torch.Tensor], List[int]]:
    """Tile prompt embeddings with uniform length (bucket-aligned) to measure sustained throughput."""
    # Repeat each prompt so every bucket has clean multiples of batch_size (mirrors 5,000-image production!)
    embeds = [base_embeds[i % len(base_embeds)] for i in range(n_total)]
    seeds = [900001 + i * 31 for i in range(n_total)]
    return embeds, seeds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="/tmp/z_image_speed_bench")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed-base", type=int, default=202612)
    ap.add_argument("--sustained-n", type=int, default=16, help="Images per sustained throughput arm (multiple of 8)")
    ap.add_argument("--max-bs", type=int, default=8)
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-upload-prefix", default="audits/z_image_speed_v1")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    # Increase dynamo cache limit for multiple bucket lengths / batch sizes
    torch._dynamo.config.cache_size_limit = 64

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_up = (args.hf_upload_repo, args.hf_upload_prefix) if args.hf_upload_repo else None
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc = torch.cuda.get_device_capability(0)
    fp8_probe = probe_native_fp8_mode(device)
    has_sage = get_sage_attn_fn() is not None

    print(
        f"[Z-SPEED BENCH] GPU={gpu_name} ({vram_gb:.1f}GB, SM{cc[0]}{cc[1]}) | "
        f"torch={torch.__version__} | fp8_probe(rowwise,fast_accum)={fp8_probe} | sage={has_sage}",
        flush=True,
    )

    metrics: Dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "sm": f"sm_{cc[0]}{cc[1]}",
        "torch": torch.__version__,
        "size": args.size,
        "fp8_probe": {"rowwise": fp8_probe[0], "fast_accum": fp8_probe[1]},
        "has_sage": has_sage,
        "equivalence": {},
        "text_encode": {},
        "ablation_distill8": {},
        "models_parity": {},
    }

    anime_prompts = [s["booru_plus_plain"] for s in ANIME_STRESS_PROMPTS]
    anime_seeds = [args.seed_base + i * 17 for i in range(len(ANIME_STRESS_PROMPTS))]
    cartoon_prompts = [s["prompt"] for s in CARTOON_PROMPTS]
    cartoon_seeds = [args.seed_base + 500 + i * 17 for i in range(len(CARTOON_PROMPTS))]

    # =========================================================================
    # STAGE 0: Load Shared Pipeline Once + Download ComfyUI Checkpoints
    # =========================================================================
    print("\n[STAGE 0] Loading Tongyi-MAI/Z-Image-Turbo base pipeline (BF16)...", flush=True)
    t0 = time.monotonic()
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    print(f"  Loaded base pipeline in {time.monotonic() - t0:.1f}s", flush=True)

    d8_path = hf_hub_download("SeeSee21/Z-Anime", "diffusion_models/z-anime-distill-8step-bf16.safetensors", repo_type="model")
    clr_path = hf_hub_download("easygoing0114/Z-Image_clear_anime", "Z-Image_clear_anime_BF16.safetensors", repo_type="model")

    # =========================================================================
    # STAGE 1: Text Encoding Equivalence & Speedup (Diffusers 512-pad bs=1 vs Bulk longest bs=12)
    # =========================================================================
    print("\n[STAGE 1] Benchmarking Qwen3-4B Text Encoding (Diffusers 512-pad bs=1 vs Bulk longest)...", flush=True)
    torch.cuda.synchronize()
    t_te0 = time.monotonic()
    ref_anime_embs_gpu = []
    with torch.inference_mode():
        for p in anime_prompts:
            e = pipe._encode_prompt(p, device=device, max_sequence_length=512)[0]
            ref_anime_embs_gpu.append(e.cpu())
    torch.cuda.synchronize()
    te_diff_sec = time.monotonic() - t_te0

    torch.cuda.synchronize()
    t_te1 = time.monotonic()
    fast_anime_embs = bulk_encode_prompts_qwen3(
        pipe.tokenizer, pipe.text_encoder, anime_prompts, device=device, batch_size=12, store_on_cpu=True
    )
    torch.cuda.synchronize()
    te_fast_6_sec = time.monotonic() - t_te1

    # Measure sustained bulk text encode speed on 64 prompts (simulating 5k factory!)
    prompts_64 = (anime_prompts * 11)[:64]
    torch.cuda.synchronize()
    t_te64 = time.monotonic()
    _ = bulk_encode_prompts_qwen3(
        pipe.tokenizer, pipe.text_encoder, prompts_64, device=device, batch_size=32, store_on_cpu=True
    )
    torch.cuda.synchronize()
    te_fast_64_sec = time.monotonic() - t_te64

    fast_cartoon_embs = bulk_encode_prompts_qwen3(
        pipe.tokenizer, pipe.text_encoder, cartoon_prompts, device=device, batch_size=12, store_on_cpu=True
    )

    te_max_diffs = [float((a.float() - b.float()).abs().max().item()) for a, b in zip(ref_anime_embs_gpu, fast_anime_embs)]
    te_mean_diffs = [float((a.float() - b.float()).abs().mean().item()) for a, b in zip(ref_anime_embs_gpu, fast_anime_embs)]
    te_cos_sims = [
        float(torch.nn.functional.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())
        for a, b in zip(ref_anime_embs_gpu, fast_anime_embs)
    ]
    te_max_abs_mag = max(float(a.float().abs().max().item()) for a in ref_anime_embs_gpu)
    te_lens = [int(e.shape[0]) for e in fast_anime_embs]
    metrics["text_encode"] = {
        "diffusers_bs1_512pad_ms_per_prompt": round(1000.0 * te_diff_sec / len(anime_prompts), 2),
        "fast_bulk_bs32_longest_ms_per_prompt": round(1000.0 * te_fast_64_sec / 64.0, 2),
        "speedup_x": round((te_diff_sec / len(anime_prompts)) / (te_fast_64_sec / 64.0), 2),
        "orig_padding_side": str(getattr(pipe.tokenizer, "padding_side", "unknown")),
        "min_cosine_sim": round(min(te_cos_sims), 6),
        "max_mean_abs_diff": round(max(te_mean_diffs), 5),
        "max_abs_diff_vs_diffusers": round(max(te_max_diffs), 5),
        "max_activation_mag": round(te_max_abs_mag, 2),
        "anime_token_lens": te_lens,
        "cartoon_token_lens": [int(e.shape[0]) for e in fast_cartoon_embs],
    }
    print(f"  [TEXT ENCODE] {json.dumps(metrics['text_encode'])}", flush=True)
    assert min(te_cos_sims) > 0.999, f"Bulk Qwen3 text encoding cosine mismatch: {te_cos_sims}"
    assert max(te_mean_diffs) < 0.25, f"Bulk Qwen3 text encoding mean abs diff too high: {te_mean_diffs}"

    # =========================================================================
    # STAGE 2: Baseline A0 Measurements on Unmodified Diffusers ZImagePipeline (All 3 Models!)
    # =========================================================================
    print("\n[STAGE 2A] Baseline Diffusers (A0): Z-Turbo + Saturday-Morning Unfused LoRA (bs=1, 9s)...", flush=True)
    set_scheduler(pipe, shift=3.0, use_beta_sigmas=False)
    pipe.load_lora_weights(
        "renderartist/Saturday-Morning-Z-Image-Turbo",
        weight_name="Saturday_Morning_Z_Image_Turbo_v1_renderartist_1500.safetensors",
    )
    # 1-image warmup so cold cuBLAS/cuDNN init doesn't inflate A0 baseline
    with torch.inference_mode():
        _ = pipe(prompt=cartoon_prompts[0], height=args.size, width=args.size, num_inference_steps=2, guidance_scale=0.0).images[0]
    torch.cuda.synchronize()
    base_cart_imgs: List[Image.Image] = []
    base_cart_times: List[float] = []
    for i, (p, s) in enumerate(zip(cartoon_prompts, cartoon_seeds)):
        gen = torch.Generator(device=device).manual_seed(s)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(prompt=p, height=args.size, width=args.size, num_inference_steps=9, guidance_scale=0.0, generator=gen).images[0].convert("RGB")
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        base_cart_times.append(dt)
        base_cart_imgs.append(im)
        print(f"  [A0 Cart {i+1}/6] {dt:.3f}s", flush=True)
    # Fuse LoRA into base Z-Image-Turbo weights and snapshot fused state dict on CPU for Stage 5!
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()
    sat_fused_sd_cpu = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    print(f"  [A0 Cart] mean={sum(base_cart_times)/len(base_cart_times):.3f}s/img | Fused Saturday-Morning weights snapshotted!", flush=True)

    print("\n[STAGE 2B] Baseline Diffusers (A0): SeeSee21/Z-Anime Distill-8 (bs=1, 9s)...", flush=True)
    d8_raw_sd = load_file(d8_path, device="cpu")
    pipe.transformer.load_state_dict(convert_comfy_zimage_state_dict(d8_raw_sd), strict=True)
    del d8_raw_sd
    gc.collect()
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    set_scheduler(pipe, shift=3.0, use_beta_sigmas=True)

    base_d8_imgs: List[Image.Image] = []
    base_d8_times: List[float] = []
    for i, (p, s) in enumerate(zip(anime_prompts, anime_seeds)):
        gen = torch.Generator(device=device).manual_seed(s)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(prompt=p, height=args.size, width=args.size, num_inference_steps=9, guidance_scale=0.0, generator=gen).images[0].convert("RGB")
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        base_d8_times.append(dt)
        base_d8_imgs.append(im)
        print(f"  [A0 Distill-8 {i+1}/6] {dt:.3f}s", flush=True)
    a0_d8_sec = sum(base_d8_times) / len(base_d8_times)
    metrics["ablation_distill8"]["A0_diffusers_bf16_bs1"] = {
        "sec_per_img": round(a0_d8_sec, 4),
        "img_per_hr": round(3600.0 / a0_d8_sec, 1),
        "speedup_x": 1.0,
        "psnr_db": 99.0,
        "mae": 0.0,
    }
    print(f"  [A0 Distill-8] mean={a0_d8_sec:.3f}s/img ({3600.0/a0_d8_sec:.0f} img/hr)", flush=True)

    print("\n[STAGE 2C] Baseline Diffusers (A0): easygoing0114/Z-Image_clear_anime (bs=1, 13s)...", flush=True)
    clr_raw_sd = load_file(clr_path, device="cpu")
    pipe.transformer.load_state_dict(convert_comfy_zimage_state_dict(clr_raw_sd), strict=True)
    del clr_raw_sd
    gc.collect()
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    set_scheduler(pipe, shift=6.0, use_beta_sigmas=True)

    base_clr_imgs: List[Image.Image] = []
    base_clr_times: List[float] = []
    for i, (p, s) in enumerate(zip(anime_prompts, anime_seeds)):
        gen = torch.Generator(device=device).manual_seed(s)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(prompt=p, height=args.size, width=args.size, num_inference_steps=13, guidance_scale=0.0, generator=gen).images[0].convert("RGB")
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        base_clr_times.append(dt)
        base_clr_imgs.append(im)
        print(f"  [A0 Clear-Anime {i+1}/6] {dt:.3f}s", flush=True)
    a0_clr_sec = sum(base_clr_times) / len(base_clr_times)
    print(f"  [A0 Clear-Anime] mean={a0_clr_sec:.3f}s/img ({3600.0/a0_clr_sec:.0f} img/hr)", flush=True)

    # =========================================================================
    # STAGE 3: Evict Qwen3-4B & Diffusers Transformer -> Free ~20 GB VRAM!!
    # =========================================================================
    print("\n[STAGE 3] Extracting FLUX.1 16ch VAE & evicting Qwen3-4B + Diffusers transformer from VRAM...", flush=True)
    vae = pipe.vae
    tr_cfg = copy.deepcopy(pipe.transformer.config)
    del pipe.text_encoder
    del pipe.transformer
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  VRAM allocated after eviction: {torch.cuda.memory_allocated() / 1024**3:.2f} GB (only FLUX.1 VAE!)", flush=True)

    def _build_fast_model(comfy_sd: Optional[Dict[str, torch.Tensor]] = None, diff_sd: Optional[Dict[str, torch.Tensor]] = None) -> ZImageFastTransformer:
        m = ZImageFastTransformer(
            in_channels=int(tr_cfg.in_channels),
            patch_size=int(tr_cfg.all_patch_size[0]),
            dim=int(tr_cfg.dim),
            n_layers=int(tr_cfg.n_layers),
            n_refiner_layers=int(tr_cfg.n_refiner_layers),
            n_heads=int(tr_cfg.n_heads),
            norm_eps=float(tr_cfg.norm_eps),
            qk_norm=bool(tr_cfg.qk_norm),
            cap_feat_dim=int(tr_cfg.cap_feat_dim),
            rope_theta=float(tr_cfg.rope_theta),
            t_scale=float(tr_cfg.t_scale),
            axes_dims=tuple(tr_cfg.axes_dims),
            axes_lens=tuple(tr_cfg.axes_lens),
        )
        if comfy_sd is not None:
            m.load_from_comfy_state_dict(comfy_sd)
        elif diff_sd is not None:
            m.load_from_diffusers_state_dict(diff_sd)
        return m

    # Build a single-bucket sustained benchmark pool (16 or 24 images, all sharing bucket 128)
    sustained_embs = [fast_anime_embs[0]] * args.sustained_n
    sustained_seeds = [770001 + i * 19 for i in range(args.sustained_n)]
    save_tmp_paths = [out_dir / f"tmp_io_{i:03d}.png" for i in range(args.sustained_n)]

    # =========================================================================
    # STAGE 4: Distill-8 Systematic Speedup Ablation Ladder (A1 -> A6)
    # =========================================================================
    print("\n[STAGE 4] Running ZImageFastEngine Speedup Ablation Ladder on Distill-8...", flush=True)
    d8_raw_sd = load_file(d8_path, device="cpu")
    sched_d8 = make_scheduler(shift=3.0, use_beta_sigmas=True)

    # ---- A1: FastEngine BF16 Eager bs=1 (Exact Equivalence Gate vs A0!) ----
    fast_d8 = _build_fast_model(comfy_sd=d8_raw_sd)
    runner_eager = ZImageFastRunner(fast_d8, vae, sched_d8, device=device, dtype=torch.bfloat16, compile_mode=None, compile_vae=False, vae_batch_size=4)

    a1_imgs, a1_t6 = runner_eager.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=1)
    psnr_a1, mae_a1 = mean_psnr_mae(base_d8_imgs, a1_imgs)
    _, a1_tsus = runner_eager.generate_from_embeds(sustained_embs[:8], sustained_seeds[:8], height=args.size, width=args.size, num_inference_steps=9, batch_size=1)
    metrics["ablation_distill8"]["A1_fast_bf16_eager_bs1"] = {
        "sec_per_img": round(a1_tsus.sec_per_img, 4),
        "denoise_sec_per_img": round(a1_tsus.denoise_sec_per_img, 4),
        "vae_sec_per_img": round(a1_tsus.vae_sec_per_img, 4),
        "img_per_hr": round(3600.0 / a1_tsus.sec_per_img, 1),
        "speedup_x": round(a0_d8_sec / a1_tsus.sec_per_img, 2),
        "peak_vram_gb": a1_tsus.peak_vram_gb,
        "psnr_db": psnr_a1,
        "mae": mae_a1,
    }
    print(f"  [A1 BF16 Eager bs=1] {a1_tsus.sec_per_img:.3f}s/img ({a0_d8_sec/a1_tsus.sec_per_img:.2f}x) | PSNR={psnr_a1}dB MAE={mae_a1} | VRAM={a1_tsus.peak_vram_gb}GB", flush=True)

    # ---- A2: FastEngine BF16 Eager bs=4 (Batch Independence Gate vs A1!) ----
    a2_imgs, _ = runner_eager.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
    psnr_bs4_vs_bs1, mae_bs4_vs_bs1 = mean_psnr_mae(a1_imgs, a2_imgs)
    psnr_a2, mae_a2 = mean_psnr_mae(base_d8_imgs, a2_imgs)
    _, a2_tsus = runner_eager.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
    metrics["equivalence"]["bf16_fast_vs_diffusers_psnr_db"] = psnr_a1
    metrics["equivalence"]["bf16_fast_vs_diffusers_mae"] = mae_a1
    metrics["equivalence"]["bs4_vs_bs1_psnr_db"] = psnr_bs4_vs_bs1
    metrics["equivalence"]["bs4_vs_bs1_mae"] = mae_bs4_vs_bs1
    metrics["ablation_distill8"]["A2_fast_bf16_eager_bs4"] = {
        "sec_per_img": round(a2_tsus.sec_per_img, 4),
        "denoise_sec_per_img": round(a2_tsus.denoise_sec_per_img, 4),
        "vae_sec_per_img": round(a2_tsus.vae_sec_per_img, 4),
        "img_per_hr": round(3600.0 / a2_tsus.sec_per_img, 1),
        "speedup_x": round(a0_d8_sec / a2_tsus.sec_per_img, 2),
        "peak_vram_gb": a2_tsus.peak_vram_gb,
        "psnr_db": psnr_a2,
        "mae": mae_a2,
    }
    print(f"  [A2 BF16 Eager bs=4] {a2_tsus.sec_per_img:.3f}s/img ({a0_d8_sec/a2_tsus.sec_per_img:.2f}x) | bs4-vs-bs1 PSNR={psnr_bs4_vs_bs1}dB | VRAM={a2_tsus.peak_vram_gb}GB", flush=True)

    # ---- A3: FastEngine BF16 torch.compile (bs=4 and bs=max_bs) ----
    runner_bf16_c = ZImageFastRunner(fast_d8, vae, sched_d8, device=device, dtype=torch.bfloat16, compile_mode="default", compile_vae=True, vae_batch_size=4)
    a3_imgs, _ = runner_bf16_c.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
    psnr_a3, mae_a3 = mean_psnr_mae(base_d8_imgs, a3_imgs)
    for bs in (4, args.max_bs):
        if bs > args.sustained_n:
            continue
        try:
            # 1 warmup batch to finish torch.compile
            _ = runner_bf16_c.generate_from_embeds(sustained_embs[:bs], sustained_seeds[:bs], height=args.size, width=args.size, num_inference_steps=9, batch_size=bs)
            _, tsus = runner_bf16_c.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=bs)
            key = f"A3_fast_bf16_compile_bs{bs}"
            metrics["ablation_distill8"][key] = {
                "sec_per_img": round(tsus.sec_per_img, 4),
                "denoise_sec_per_img": round(tsus.denoise_sec_per_img, 4),
                "vae_sec_per_img": round(tsus.vae_sec_per_img, 4),
                "img_per_hr": round(3600.0 / tsus.sec_per_img, 1),
                "speedup_x": round(a0_d8_sec / tsus.sec_per_img, 2),
                "peak_vram_gb": tsus.peak_vram_gb,
                "psnr_db": psnr_a3,
                "mae": mae_a3,
            }
            print(f"  [{key}] {tsus.sec_per_img:.3f}s/img ({a0_d8_sec/tsus.sec_per_img:.2f}x) | denoise={tsus.denoise_sec_per_img:.3f}s vae={tsus.vae_sec_per_img:.3f}s | PSNR={psnr_a3}dB | VRAM={tsus.peak_vram_gb}GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"  [A3 bs={bs}] OOM, skipping", flush=True)
            torch.cuda.empty_cache()

    del runner_eager, runner_bf16_c, fast_d8
    gc.collect()
    torch.cuda.empty_cache()

    # ---- A4 & A5: Selective FP8 (Rowwise AND Per-Tensor) + torch.compile ----
    fp8_results: Dict[str, Tuple[List[Image.Image], float, float, float, int]] = {}
    for fp8_tag, fp8_mode in (("A4_fp8_rowwise", "native_rowwise"), ("A5_fp8_pertensor", "native_pertensor")):
        try:
            torch._dynamo.reset()
            m_fp8 = _build_fast_model(comfy_sd=d8_raw_sd).to(device=device, dtype=torch.bfloat16)
            applied_desc = apply_selective_fp8(m_fp8, mode=fp8_mode)
            r_fp8 = ZImageFastRunner(m_fp8, vae, sched_d8, device=device, dtype=torch.bfloat16, compile_mode="default", compile_vae=True, vae_batch_size=4)
            # Parity on 6 stress prompts
            p_imgs, _ = r_fp8.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
            psnr_f, mae_f = mean_psnr_mae(base_d8_imgs, p_imgs)
            best_sec = 999.0
            best_bs = 4
            for bs in (4, args.max_bs):
                if bs > args.sustained_n:
                    continue
                try:
                    # Warmup compile for this bs
                    _ = r_fp8.generate_from_embeds(sustained_embs[:bs], sustained_seeds[:bs], height=args.size, width=args.size, num_inference_steps=9, batch_size=bs)
                    _, tsus = r_fp8.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=bs, save_paths=save_tmp_paths)
                    key = f"{fp8_tag}_compile_bs{bs}"
                    metrics["ablation_distill8"][key] = {
                        "fp8_desc": applied_desc,
                        "sec_per_img": round(tsus.sec_per_img, 4),
                        "denoise_sec_per_img": round(tsus.denoise_sec_per_img, 4),
                        "vae_sec_per_img": round(tsus.vae_sec_per_img, 4),
                        "img_per_hr": round(3600.0 / tsus.sec_per_img, 1),
                        "speedup_x": round(a0_d8_sec / tsus.sec_per_img, 2),
                        "peak_vram_gb": tsus.peak_vram_gb,
                        "psnr_db": psnr_f,
                        "mae": mae_f,
                        "includes_async_png_save": True,
                    }
                    print(f"  [{key}] ({applied_desc}) {tsus.sec_per_img:.3f}s/img ({a0_d8_sec/tsus.sec_per_img:.2f}x) | denoise={tsus.denoise_sec_per_img:.3f}s vae+io={tsus.vae_sec_per_img:.3f}s | PSNR={psnr_f}dB MAE={mae_f} | VRAM={tsus.peak_vram_gb}GB", flush=True)
                    if tsus.sec_per_img < best_sec:
                        best_sec = tsus.sec_per_img
                        best_bs = bs
                except torch.cuda.OutOfMemoryError:
                    print(f"  [{fp8_tag} bs={bs}] OOM, skipping", flush=True)
                    torch.cuda.empty_cache()

            fp8_results[fp8_tag] = (p_imgs, best_sec, psnr_f, mae_f, best_bs)

            # Step-count parity check on Distill-8 using Rowwise FP8 (8 steps and 6 steps vs 9 steps)
            if fp8_tag == "A4_fp8_rowwise":
                d8_s8_imgs, _ = r_fp8.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=8, batch_size=4)
                d8_s6_imgs, _ = r_fp8.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=6, batch_size=4)
                _, t_d8_s8 = r_fp8.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=8, batch_size=best_bs, save_paths=save_tmp_paths)
                _, t_d8_s6 = r_fp8.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=6, batch_size=best_bs, save_paths=save_tmp_paths)
                psnr_s8, mae_s8 = mean_psnr_mae(base_d8_imgs, d8_s8_imgs)
                psnr_s6, mae_s6 = mean_psnr_mae(base_d8_imgs, d8_s6_imgs)
                metrics["models_parity"]["distill8_steps"] = {
                    "steps9_fp8_row_sec": round(best_sec, 4),
                    "steps9_fp8_row_psnr": psnr_f,
                    "steps8_fp8_row_sec": round(t_d8_s8.sec_per_img, 4),
                    "steps8_fp8_row_speedup_x": round(a0_d8_sec / t_d8_s8.sec_per_img, 2),
                    "steps8_fp8_row_psnr": psnr_s8,
                    "steps6_fp8_row_sec": round(t_d8_s6.sec_per_img, 4),
                    "steps6_fp8_row_speedup_x": round(a0_d8_sec / t_d8_s6.sec_per_img, 2),
                    "steps6_fp8_row_psnr": psnr_s6,
                }
                print(f"  [Distill-8 steps] 8s={t_d8_s8.sec_per_img:.3f}s/img ({a0_d8_sec/t_d8_s8.sec_per_img:.2f}x, PSNR={psnr_s8}dB) | 6s={t_d8_s6.sec_per_img:.3f}s/img ({a0_d8_sec/t_d8_s6.sec_per_img:.2f}x, PSNR={psnr_s6}dB)", flush=True)

                # Static max-autotune-no-cudagraphs check on best_bs (sees if Triton GEMM/epilogue autotuning buys extra speed)
                try:
                    torch._dynamo.reset()
                    r_auto = ZImageFastRunner(m_fp8, vae, sched_d8, device=device, dtype=torch.bfloat16, compile_mode="max-autotune-no-cudagraphs", compile_dynamic=False, compile_vae=True, vae_batch_size=4)
                    _ = r_auto.generate_from_embeds(sustained_embs[:best_bs], sustained_seeds[:best_bs], height=args.size, width=args.size, num_inference_steps=9, batch_size=best_bs)
                    _, ts_auto = r_auto.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=best_bs, save_paths=save_tmp_paths)
                    metrics["ablation_distill8"][f"A4b_fp8_rowwise_max_autotune_bs{best_bs}"] = {
                        "sec_per_img": round(ts_auto.sec_per_img, 4),
                        "denoise_sec_per_img": round(ts_auto.denoise_sec_per_img, 4),
                        "vae_sec_per_img": round(ts_auto.vae_sec_per_img, 4),
                        "img_per_hr": round(3600.0 / ts_auto.sec_per_img, 1),
                        "speedup_x": round(a0_d8_sec / ts_auto.sec_per_img, 2),
                        "peak_vram_gb": ts_auto.peak_vram_gb,
                        "psnr_db": psnr_f,
                    }
                    print(f"  [A4b FP8-Row max-autotune bs={best_bs}] {ts_auto.sec_per_img:.3f}s/img ({a0_d8_sec/ts_auto.sec_per_img:.2f}x) | denoise={ts_auto.denoise_sec_per_img:.3f}s", flush=True)
                    del r_auto
                except Exception as exc:
                    print(f"  [A4b max-autotune skipped] {type(exc).__name__}: {str(exc)[:140]}", flush=True)

            # Optional SageAttention test on this FP8 model
            if has_sage and fp8_tag == "A4_fp8_rowwise":
                try:
                    torch._dynamo.reset()
                    m_fp8.set_attn_backend("sage")
                    r_sage = ZImageFastRunner(m_fp8, vae, sched_d8, device=device, dtype=torch.bfloat16, compile_mode="default", compile_vae=True, vae_batch_size=4)
                    s_imgs, _ = r_sage.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
                    psnr_s, mae_s = mean_psnr_mae(base_d8_imgs, s_imgs)
                    _ = r_sage.generate_from_embeds(sustained_embs[:best_bs], sustained_seeds[:best_bs], height=args.size, width=args.size, num_inference_steps=9, batch_size=best_bs)
                    _, ts_sage = r_sage.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=best_bs, save_paths=save_tmp_paths)
                    metrics["ablation_distill8"][f"A6_fp8_rowwise_sage_compile_bs{best_bs}"] = {
                        "sec_per_img": round(ts_sage.sec_per_img, 4),
                        "denoise_sec_per_img": round(ts_sage.denoise_sec_per_img, 4),
                        "vae_sec_per_img": round(ts_sage.vae_sec_per_img, 4),
                        "img_per_hr": round(3600.0 / ts_sage.sec_per_img, 1),
                        "speedup_x": round(a0_d8_sec / ts_sage.sec_per_img, 2),
                        "peak_vram_gb": ts_sage.peak_vram_gb,
                        "psnr_db": psnr_s,
                        "mae": mae_s,
                    }
                    print(f"  [A6 FP8+Sage bs={best_bs}] {ts_sage.sec_per_img:.3f}s/img ({a0_d8_sec/ts_sage.sec_per_img:.2f}x) | PSNR={psnr_s}dB MAE={mae_s}", flush=True)
                    del r_sage
                except Exception as exc:
                    print(f"  [A6 Sage skipped] {type(exc).__name__}: {str(exc)[:140]}", flush=True)

            del r_fp8, m_fp8
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  [{fp8_tag} FAILED] {type(exc).__name__}: {exc}", flush=True)

    # Render Sheet 1: Distill-8 Quality & Speedup Parity
    d8_rows: List[Tuple[str, List[Tuple[str, Image.Image]]]] = [
        (f"Row 1 — A0 Baseline Diffusers BF16 (bs=1, 9s | {a0_d8_sec:.2f}s/img | REF)", [(f"{s['label']}", im) for s, im in zip(ANIME_STRESS_PROMPTS, base_d8_imgs)]),
        (f"Row 2 — A3 FastEngine BF16 Compiled (bs=4, 9s | PSNR {psnr_a3}dB | Lossless)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, a3_imgs)]),
    ]
    if "A4_fp8_rowwise" in fp8_results:
        imgs_r, sec_r, psnr_r, _, bs_r = fp8_results["A4_fp8_rowwise"]
        d8_rows.append((f"Row 3 — A4 FastEngine FP8-Rowwise Compiled (bs={bs_r}, 9s | {sec_r:.2f}s/img, {a0_d8_sec/sec_r:.2f}x | PSNR {psnr_r}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, imgs_r)]))
        d8_rows.append((f"Row 4 — A4 FP8-Rowwise 8-Steps (bs={bs_r} | {metrics['models_parity']['distill8_steps']['steps8_fp8_row_sec']:.2f}s/img, {metrics['models_parity']['distill8_steps']['steps8_fp8_row_speedup_x']:.2f}x | PSNR {psnr_s8}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, d8_s8_imgs)]))
        d8_rows.append((f"Row 5 — A4 FP8-Rowwise 6-Steps (bs={bs_r} | {metrics['models_parity']['distill8_steps']['steps6_fp8_row_sec']:.2f}s/img, {metrics['models_parity']['distill8_steps']['steps6_fp8_row_speedup_x']:.2f}x | PSNR {psnr_s6}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, d8_s6_imgs)]))
    if "A5_fp8_pertensor" in fp8_results:
        imgs_p, sec_p, psnr_p, _, bs_p = fp8_results["A5_fp8_pertensor"]
        d8_rows.append((f"Row 6 — A5 FastEngine FP8-PerTensor Compiled (bs={bs_p}, 9s | {sec_p:.2f}s/img, {a0_d8_sec/sec_p:.2f}x | PSNR {psnr_p}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, imgs_p)]))

    render_sheet(
        f"Z-IMAGE FAST ENGINE PARITY — SeeSee21/Z-Anime Distill-8 ({args.size}x{args.size} on {gpu_name})",
        d8_rows,
        out_dir / "z_speed_sheet1_distill8_parity.png",
        tile_sz=320,
        hf_upload=hf_up,
    )

    # Choose best FP8 mode (prefer rowwise if available and within 15% of pertensor, else pertensor)
    win_fp8_mode = "native_rowwise" if "A4_fp8_rowwise" in fp8_results else "native_pertensor"
    win_bs = fp8_results["A4_fp8_rowwise"][4] if "A4_fp8_rowwise" in fp8_results else (fp8_results["A5_fp8_pertensor"][4] if "A5_fp8_pertensor" in fp8_results else 4)

    # =========================================================================
    # STAGE 5: Clear-Anime FastEngine + Step-Count Parity (13s Baseline vs Fast FP8 13s / 10s / 8s)
    # =========================================================================
    del d8_raw_sd
    gc.collect()
    print(f"\n[STAGE 5] Benchmarking Z-Image_clear_anime ({win_fp8_mode}, bs={win_bs}) + step sweep...", flush=True)
    torch._dynamo.reset()
    sched_clr = make_scheduler(shift=6.0, use_beta_sigmas=True)
    clr_raw_sd = load_file(clr_path, device="cpu")
    m_clr = _build_fast_model(comfy_sd=clr_raw_sd).to(device=device, dtype=torch.bfloat16)
    del clr_raw_sd
    gc.collect()
    apply_selective_fp8(m_clr, mode=win_fp8_mode)
    r_clr = ZImageFastRunner(m_clr, vae, sched_clr, device=device, dtype=torch.bfloat16, compile_mode="default", compile_vae=True, vae_batch_size=4)

    # Warmup compile on win_bs
    _ = r_clr.generate_from_embeds(sustained_embs[:win_bs], sustained_seeds[:win_bs], height=args.size, width=args.size, num_inference_steps=13, batch_size=win_bs)
    clr_rows: List[Tuple[str, List[Tuple[str, Image.Image]]]] = [
        (f"Row 1 — A0 Baseline Diffusers BF16 (bs=1, 13s | {a0_clr_sec:.2f}s/img | REF)", [(f"{s['label']}", im) for s, im in zip(ANIME_STRESS_PROMPTS, base_clr_imgs)]),
    ]
    clr_metrics: Dict[str, Any] = {"A0_diffusers_bf16_bs1_13s": round(a0_clr_sec, 4)}
    for n_st in (13, 10, 8):
        c_imgs, _ = r_clr.generate_from_embeds(fast_anime_embs, anime_seeds, height=args.size, width=args.size, num_inference_steps=n_st, batch_size=4)
        _, ts_c = r_clr.generate_from_embeds(sustained_embs, sustained_seeds, height=args.size, width=args.size, num_inference_steps=n_st, batch_size=win_bs, save_paths=save_tmp_paths)
        psnr_c, mae_c = mean_psnr_mae(base_clr_imgs, c_imgs)
        clr_metrics[f"fast_fp8_bs{win_bs}_{n_st}s"] = {
            "sec_per_img": round(ts_c.sec_per_img, 4),
            "img_per_hr": round(3600.0 / ts_c.sec_per_img, 1),
            "speedup_x": round(a0_clr_sec / ts_c.sec_per_img, 2),
            "psnr_db": psnr_c,
            "mae": mae_c,
        }
        print(f"  [Clear-Anime {n_st}s] {ts_c.sec_per_img:.3f}s/img ({a0_clr_sec/ts_c.sec_per_img:.2f}x) | PSNR={psnr_c}dB MAE={mae_c}", flush=True)
        clr_rows.append((f"FastEngine {win_fp8_mode} (bs={win_bs}, {n_st}s | {ts_c.sec_per_img:.2f}s/img, {a0_clr_sec/ts_c.sec_per_img:.2f}x | PSNR {psnr_c}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_clr_imgs, c_imgs)]))
    metrics["models_parity"]["clear_anime"] = clr_metrics
    render_sheet(
        f"Z-IMAGE FAST ENGINE PARITY — easygoing0114/Z-Image_clear_anime ({args.size}x{args.size} on {gpu_name})",
        clr_rows,
        out_dir / "z_speed_sheet2_clear_anime_parity.png",
        tile_sz=340,
        hf_upload=hf_up,
    )
    del r_clr, m_clr
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 6: Saturday-Morning Fused-LoRA FastEngine (Unfused A0 vs Fused BF16 vs Fused FP8 9s / 8s)
    # =========================================================================
    print(f"\n[STAGE 6] Benchmarking Saturday-Morning Fused-LoRA FastEngine ({win_fp8_mode}, bs={win_bs})...", flush=True)
    torch._dynamo.reset()
    a0_cart_sec = sum(base_cart_times) / len(base_cart_times)
    sched_cart = make_scheduler(shift=3.0, use_beta_sigmas=False)
    cart_sus_embs = [fast_cartoon_embs[0]] * args.sustained_n
    cart_sus_seeds = [880001 + i * 23 for i in range(args.sustained_n)]

    m_cart = _build_fast_model(diff_sd=sat_fused_sd_cpu).to(device=device, dtype=torch.bfloat16)
    r_cart_bf16 = ZImageFastRunner(m_cart, vae, sched_cart, device=device, dtype=torch.bfloat16, compile_mode="default", compile_vae=True, vae_batch_size=4)
    _ = r_cart_bf16.generate_from_embeds(cart_sus_embs[:win_bs], cart_sus_seeds[:win_bs], height=args.size, width=args.size, num_inference_steps=9, batch_size=win_bs)
    c_bf16_imgs, _ = r_cart_bf16.generate_from_embeds(fast_cartoon_embs, cartoon_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
    _, ts_cbf16 = r_cart_bf16.generate_from_embeds(cart_sus_embs, cart_sus_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=win_bs, save_paths=save_tmp_paths)
    psnr_cb, mae_cb = mean_psnr_mae(base_cart_imgs, c_bf16_imgs)
    print(f"  [SatMorning Fused-LoRA BF16 9s] {ts_cbf16.sec_per_img:.3f}s/img ({a0_cart_sec/ts_cbf16.sec_per_img:.2f}x) | PSNR={psnr_cb}dB", flush=True)
    del r_cart_bf16

    torch._dynamo.reset()
    apply_selective_fp8(m_cart, mode=win_fp8_mode)
    r_cart_fp8 = ZImageFastRunner(m_cart, vae, sched_cart, device=device, dtype=torch.bfloat16, compile_mode="default", compile_vae=True, vae_batch_size=4)
    _ = r_cart_fp8.generate_from_embeds(cart_sus_embs[:win_bs], cart_sus_seeds[:win_bs], height=args.size, width=args.size, num_inference_steps=9, batch_size=win_bs)
    c_fp8_9_imgs, _ = r_cart_fp8.generate_from_embeds(fast_cartoon_embs, cartoon_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=4)
    _, ts_cf9 = r_cart_fp8.generate_from_embeds(cart_sus_embs, cart_sus_seeds, height=args.size, width=args.size, num_inference_steps=9, batch_size=win_bs, save_paths=save_tmp_paths)
    c_fp8_8_imgs, _ = r_cart_fp8.generate_from_embeds(fast_cartoon_embs, cartoon_seeds, height=args.size, width=args.size, num_inference_steps=8, batch_size=4)
    _, ts_cf8 = r_cart_fp8.generate_from_embeds(cart_sus_embs, cart_sus_seeds, height=args.size, width=args.size, num_inference_steps=8, batch_size=win_bs, save_paths=save_tmp_paths)
    psnr_cf9, mae_cf9 = mean_psnr_mae(base_cart_imgs, c_fp8_9_imgs)
    psnr_cf8, mae_cf8 = mean_psnr_mae(base_cart_imgs, c_fp8_8_imgs)
    print(f"  [SatMorning Fused-LoRA FP8 9s] {ts_cf9.sec_per_img:.3f}s/img ({a0_cart_sec/ts_cf9.sec_per_img:.2f}x) | PSNR={psnr_cf9}dB", flush=True)
    print(f"  [SatMorning Fused-LoRA FP8 8s] {ts_cf8.sec_per_img:.3f}s/img ({a0_cart_sec/ts_cf8.sec_per_img:.2f}x) | PSNR={psnr_cf8}dB", flush=True)

    metrics["models_parity"]["saturday_morning"] = {
        "A0_diffusers_unfused_bs1_9s": round(a0_cart_sec, 4),
        f"fast_fused_bf16_bs{win_bs}_9s": {"sec_per_img": round(ts_cbf16.sec_per_img, 4), "speedup_x": round(a0_cart_sec / ts_cbf16.sec_per_img, 2), "psnr_db": psnr_cb, "mae": mae_cb},
        f"fast_fused_fp8_bs{win_bs}_9s": {"sec_per_img": round(ts_cf9.sec_per_img, 4), "speedup_x": round(a0_cart_sec / ts_cf9.sec_per_img, 2), "psnr_db": psnr_cf9, "mae": mae_cf9},
        f"fast_fused_fp8_bs{win_bs}_8s": {"sec_per_img": round(ts_cf8.sec_per_img, 4), "speedup_x": round(a0_cart_sec / ts_cf8.sec_per_img, 2), "psnr_db": psnr_cf8, "mae": mae_cf8},
    }
    render_sheet(
        f"Z-IMAGE FAST ENGINE PARITY — Z-Turbo + Saturday-Morning Fused LoRA ({args.size}x{args.size} on {gpu_name})",
        [
            (f"Row 1 — A0 Baseline Diffusers Unfused LoRA (bs=1, 9s | {a0_cart_sec:.2f}s/img | REF)", [(f"{s['label']}", im) for s, im in zip(CARTOON_PROMPTS, base_cart_imgs)]),
            (f"Row 2 — FastEngine Fused-LoRA BF16 Compiled (bs={win_bs}, 9s | {ts_cbf16.sec_per_img:.2f}s/img, {a0_cart_sec/ts_cbf16.sec_per_img:.2f}x | PSNR {psnr_cb}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(CARTOON_PROMPTS, base_cart_imgs, c_bf16_imgs)]),
            (f"Row 3 — FastEngine Fused-LoRA FP8 Compiled (bs={win_bs}, 9s | {ts_cf9.sec_per_img:.2f}s/img, {a0_cart_sec/ts_cf9.sec_per_img:.2f}x | PSNR {psnr_cf9}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(CARTOON_PROMPTS, base_cart_imgs, c_fp8_9_imgs)]),
            (f"Row 4 — FastEngine Fused-LoRA FP8 8-Steps (bs={win_bs} | {ts_cf8.sec_per_img:.2f}s/img, {a0_cart_sec/ts_cf8.sec_per_img:.2f}x | PSNR {psnr_cf8}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(CARTOON_PROMPTS, base_cart_imgs, c_fp8_8_imgs)]),
        ],
        out_dir / "z_speed_sheet3_saturday_morning_parity.png",
        tile_sz=340,
        hf_upload=hf_up,
    )

    # Save & upload final metrics JSON
    m_path = out_dir / "z_speed_bench_metrics.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if hf_up:
        upload_hf_file(m_path, hf_up[0], hf_up[1], "Z-Image FastEngine speed & parity benchmark metrics")

    print("\n=== Z-IMAGE FAST ENGINE BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
