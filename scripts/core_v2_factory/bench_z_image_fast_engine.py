#!/usr/bin/env python3
"""Controlled GPU Speedup Ablation & Pixel-Parity Benchmark for ZImageFastEngine.

Measures exact sustained 1024x1024 throughput (including async disk PNG write) and
exact pixel parity (PSNR dB + MAE + 3 high-res side-by-side contact sheets) against
unmodified Diffusers ZImagePipeline on the exact same GPU and exact same seeds:

  - Stage 1: Bulk Qwen3-4B Text Encoding (bs=32, padding="longest") vs Diffusers (bs=1, 512-pad)
  - Stage 2: Unmodified Diffusers A0 Baselines for all 3 Apache-2.0 winners
  - Stage 4: Distill-8 Ablation Ladder:
      A0 Diffusers BF16 eager (bs=1)
      A1 FastEngine BF16 per-block compiled + SDPA + compiled contiguous FLUX.1 VAE (bs=4)
      A2 FastEngine FP8-Rowwise + SDPA per-block compiled (bs=4)
      A3 FastEngine FP8-Rowwise + SageAttention per-block compiled (bs=4) [9s, 8s, 6s]
      A4 FastEngine FP8-PerTensor + SageAttention per-block compiled (bs=4) [9s]
  - Stage 5: easygoing0114/Z-Image_clear_anime (A0 13s vs FP8-Row+Sage 13s / 10s / 8s)
  - Stage 6: Z-Turbo + Saturday-Morning LoRA (A0 Unfused 9s vs Fused BF16 9s vs Fused FP8+Sage 9s / 8s)

Uploads every contact sheet and `z_speed_bench_metrics.json` immediately to Hugging Face.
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
from PIL import Image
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="/tmp/z_image_speed_bench")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed-base", type=int, default=202612)
    ap.add_argument("--sustained-n", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-upload-prefix", default="audits/z_image_speed_v1")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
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
    bs = int(args.batch_size)

    print(
        f"[Z-SPEED BENCH] GPU={gpu_name} ({vram_gb:.1f}GB, SM{cc[0]}{cc[1]}) | "
        f"torch={torch.__version__} | fp8_probe={fp8_probe} | sage={has_sage} | bs={bs}",
        flush=True,
    )

    metrics: Dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "sm": f"sm_{cc[0]}{cc[1]}",
        "torch": torch.__version__,
        "size": args.size,
        "batch_size": bs,
        "sustained_n": args.sustained_n,
        "fp8_probe": {"rowwise": fp8_probe[0], "fast_accum": fp8_probe[1]},
        "has_sage": has_sage,
        "text_encode": {},
        "ablation_distill8": {},
        "models_parity": {},
    }

    anime_prompts = [s["booru_plus_plain"] for s in ANIME_STRESS_PROMPTS]
    anime_seeds = [args.seed_base + i * 17 for i in range(len(ANIME_STRESS_PROMPTS))]
    cartoon_prompts = [s["prompt"] for s in CARTOON_PROMPTS]
    cartoon_seeds = [args.seed_base + 500 + i * 17 for i in range(len(CARTOON_PROMPTS))]

    # =========================================================================
    # STAGE 0: Load Base Pipeline + Download ComfyUI Checkpoints
    # =========================================================================
    print("\n[STAGE 0] Loading Tongyi-MAI/Z-Image-Turbo base pipeline (BF16)...", flush=True)
    t0 = time.monotonic()
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    print(f"  Loaded base pipeline in {time.monotonic() - t0:.1f}s", flush=True)

    d8_path = hf_hub_download("SeeSee21/Z-Anime", "diffusion_models/z-anime-distill-8step-bf16.safetensors", repo_type="model")
    clr_path = hf_hub_download("easygoing0114/Z-Image_clear_anime", "Z-Image_clear_anime_BF16.safetensors", repo_type="model")

    # =========================================================================
    # STAGE 1: Bulk Qwen3-4B Text Encoding Benchmark & Cosine Verification
    # =========================================================================
    print("\n[STAGE 1] Benchmarking Qwen3-4B Text Encoding...", flush=True)
    torch.cuda.synchronize()
    t_te0 = time.monotonic()
    ref_anime_embs = []
    with torch.inference_mode():
        for p in anime_prompts:
            ref_anime_embs.append(pipe._encode_prompt(p, device=device, max_sequence_length=512)[0].cpu())
    torch.cuda.synchronize()
    te_diff_sec = time.monotonic() - t_te0

    fast_anime_embs = bulk_encode_prompts_qwen3(pipe.tokenizer, pipe.text_encoder, anime_prompts, device=device, batch_size=12, store_on_cpu=True)
    prompts_64 = (anime_prompts * 11)[:64]
    torch.cuda.synchronize()
    t_te64 = time.monotonic()
    _ = bulk_encode_prompts_qwen3(pipe.tokenizer, pipe.text_encoder, prompts_64, device=device, batch_size=32, store_on_cpu=True)
    torch.cuda.synchronize()
    te_fast_64_sec = time.monotonic() - t_te64
    fast_cartoon_embs = bulk_encode_prompts_qwen3(pipe.tokenizer, pipe.text_encoder, cartoon_prompts, device=device, batch_size=12, store_on_cpu=True)

    te_cos_sims = [
        float(torch.nn.functional.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())
        for a, b in zip(ref_anime_embs, fast_anime_embs)
    ]
    te_ms_diff = 1000.0 * te_diff_sec / len(anime_prompts)
    te_ms_fast = 1000.0 * te_fast_64_sec / 64.0
    metrics["text_encode"] = {
        "diffusers_bs1_512pad_ms": round(te_ms_diff, 2),
        "fast_bulk_bs32_longest_ms": round(te_ms_fast, 2),
        "speedup_x": round(te_ms_diff / te_ms_fast, 2),
        "min_cosine_sim": round(min(te_cos_sims), 6),
    }
    print(f"  [TEXT ENCODE] {json.dumps(metrics['text_encode'])}", flush=True)
    assert min(te_cos_sims) > 0.999

    # =========================================================================
    # STAGE 2: Unmodified Diffusers A0 Baselines (All 3 Models, Warmed Up)
    # =========================================================================
    print("\n[STAGE 2A] Baseline A0: Z-Turbo + Saturday-Morning Unfused LoRA (bs=1, 9s)...", flush=True)
    set_scheduler(pipe, shift=3.0, use_beta_sigmas=False)
    pipe.load_lora_weights("renderartist/Saturday-Morning-Z-Image-Turbo", weight_name="Saturday_Morning_Z_Image_Turbo_v1_renderartist_1500.safetensors")
    with torch.inference_mode():
        _ = pipe(prompt=cartoon_prompts[0], height=args.size, width=args.size, num_inference_steps=2, guidance_scale=0.0).images[0]
    torch.cuda.synchronize()
    base_cart_imgs, base_cart_times = [], []
    for i, (p, s) in enumerate(zip(cartoon_prompts, cartoon_seeds)):
        gen = torch.Generator(device=device).manual_seed(s)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(prompt=p, height=args.size, width=args.size, num_inference_steps=9, guidance_scale=0.0, generator=gen).images[0].convert("RGB")
        torch.cuda.synchronize()
        base_cart_times.append(time.monotonic() - t0)
        base_cart_imgs.append(im)
    a0_cart_sec = sum(base_cart_times) / len(base_cart_times)
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()
    sat_fused_sd_cpu = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    print(f"  [A0 Cart] mean={a0_cart_sec:.3f}s/img ({3600.0/a0_cart_sec:.0f} img/hr)", flush=True)

    print("\n[STAGE 2B] Baseline A0: SeeSee21/Z-Anime Distill-8 (bs=1, 9s)...", flush=True)
    d8_raw = load_file(d8_path, device="cpu")
    pipe.transformer.load_state_dict(convert_comfy_zimage_state_dict(d8_raw), strict=True)
    del d8_raw; gc.collect()
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    set_scheduler(pipe, shift=3.0, use_beta_sigmas=True)
    base_d8_imgs, base_d8_times = [], []
    for p, s in zip(anime_prompts, anime_seeds):
        gen = torch.Generator(device=device).manual_seed(s)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(prompt=p, height=args.size, width=args.size, num_inference_steps=9, guidance_scale=0.0, generator=gen).images[0].convert("RGB")
        torch.cuda.synchronize()
        base_d8_times.append(time.monotonic() - t0)
        base_d8_imgs.append(im)
    a0_d8_sec = sum(base_d8_times) / len(base_d8_times)
    print(f"  [A0 Distill-8] mean={a0_d8_sec:.3f}s/img ({3600.0/a0_d8_sec:.0f} img/hr)", flush=True)

    print("\n[STAGE 2C] Baseline A0: easygoing0114/Z-Image_clear_anime (bs=1, 13s)...", flush=True)
    clr_raw = load_file(clr_path, device="cpu")
    pipe.transformer.load_state_dict(convert_comfy_zimage_state_dict(clr_raw), strict=True)
    del clr_raw; gc.collect()
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    set_scheduler(pipe, shift=6.0, use_beta_sigmas=True)
    base_clr_imgs, base_clr_times = [], []
    for p, s in zip(anime_prompts, anime_seeds):
        gen = torch.Generator(device=device).manual_seed(s)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(prompt=p, height=args.size, width=args.size, num_inference_steps=13, guidance_scale=0.0, generator=gen).images[0].convert("RGB")
        torch.cuda.synchronize()
        base_clr_times.append(time.monotonic() - t0)
        base_clr_imgs.append(im)
    a0_clr_sec = sum(base_clr_times) / len(base_clr_times)
    print(f"  [A0 Clear-Anime] mean={a0_clr_sec:.3f}s/img ({3600.0/a0_clr_sec:.0f} img/hr)", flush=True)

    # =========================================================================
    # STAGE 3: Evict Qwen3-4B & Diffusers Transformer
    # =========================================================================
    vae = pipe.vae
    tr_cfg = copy.deepcopy(pipe.transformer.config)
    del pipe.text_encoder, pipe.transformer, pipe
    gc.collect(); torch.cuda.empty_cache()
    print(f"\n[STAGE 3] Evicted Qwen3-4B + Diffusers DiT -> VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GB", flush=True)

    def _build_fast(comfy_path: Optional[str] = None, diff_sd: Optional[Dict[str, torch.Tensor]] = None, attn: str = "sdpa") -> ZImageFastTransformer:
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
            attn_backend=attn,
        )
        if comfy_path is not None:
            sd = load_file(comfy_path, device="cpu")
            m.load_from_comfy_state_dict(sd)
            del sd; gc.collect()
        elif diff_sd is not None:
            m.load_from_diffusers_state_dict(diff_sd)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    sus_anime_embs = [fast_anime_embs[0]] * args.sustained_n
    sus_seeds = [770001 + i * 19 for i in range(args.sustained_n)]
    save_tmp = [out_dir / f"tmp_io_{i:03d}.png" for i in range(args.sustained_n)]

    # =========================================================================
    # STAGE 4: Distill-8 Ablation Ladder (A0 -> A4 + Step Sweep)
    # =========================================================================
    print("\n[STAGE 4] Distill-8 Speedup Ablation Ladder (Per-Block Compile + FP8 + Sage)...", flush=True)
    sched_d8 = make_scheduler(shift=3.0, use_beta_sigmas=True)
    metrics["ablation_distill8"]["A0_diffusers_bf16_bs1"] = {
        "sec_per_img": round(a0_d8_sec, 4),
        "img_per_hr": round(3600.0 / a0_d8_sec, 1),
        "speedup_x": 1.0,
        "psnr_db": 99.0,
        "mae": 0.0,
    }

    def _run_arm(
        tag: str,
        *,
        comfy_path: Optional[str] = None,
        diff_sd: Optional[Dict[str, torch.Tensor]] = None,
        sched: FlowMatchEulerDiscreteScheduler,
        fp8_mode: Optional[str],
        attn: str,
        ref_imgs: Sequence[Image.Image],
        ref_embs: Sequence[torch.Tensor],
        ref_seeds: Sequence[int],
        sus_embs: Sequence[torch.Tensor],
        a0_sec: float,
        steps_list: Sequence[int],
    ) -> Dict[int, Tuple[List[Image.Image], Dict[str, Any]]]:
        torch._dynamo.reset()
        m = _build_fast(comfy_path=comfy_path, diff_sd=diff_sd, attn=attn)
        fp8_desc = apply_selective_fp8(m, mode=fp8_mode) if fp8_mode else "bf16"
        t_comp0 = time.monotonic()
        runner = ZImageFastRunner(m, vae, sched, device=device, dtype=torch.bfloat16, compile_mode="default", compile_dynamic=False, compile_vae=True, vae_batch_size=bs)
        # Warmup compile on exact bs
        _ = runner.generate_from_embeds(sus_embs[:bs], sus_seeds[:bs], height=args.size, width=args.size, num_inference_steps=steps_list[0], batch_size=bs)
        comp_sec = round(time.monotonic() - t_comp0, 1)

        out_map: Dict[int, Tuple[List[Image.Image], Dict[str, Any]]] = {}
        for n_st in steps_list:
            # Parity images on exact 6 stress prompts & seeds
            p_imgs, _ = runner.generate_from_embeds(ref_embs, ref_seeds, height=args.size, width=args.size, num_inference_steps=n_st, batch_size=bs)
            psnr_v, mae_v = mean_psnr_mae(ref_imgs, p_imgs)
            # Sustained throughput on N homogeneous images + async PNG save!
            _, ts = runner.generate_from_embeds(sus_embs, sus_seeds, height=args.size, width=args.size, num_inference_steps=n_st, batch_size=bs, save_paths=save_tmp)
            # Amortized Phase-1 bulk Qwen3 text encoding time (+5.6ms/img)
            e2e_sec = ts.sec_per_img + (te_ms_fast / 1000.0)
            rec = {
                "fp8": fp8_desc,
                "attn": attn,
                "steps": n_st,
                "compile_sec": comp_sec,
                "denoise_sec_per_img": round(ts.denoise_sec_per_img, 4),
                "vae_io_sec_per_img": round(ts.vae_sec_per_img, 4),
                "sec_per_img": round(e2e_sec, 4),
                "img_per_hr": round(3600.0 / e2e_sec, 1),
                "speedup_vs_a0_x": round(a0_sec / e2e_sec, 2),
                "peak_vram_gb": ts.peak_vram_gb,
                "psnr_db": psnr_v,
                "mae": mae_v,
            }
            print(
                f"  [{tag} | {n_st}s] e2e={e2e_sec:.3f}s/img ({rec['speedup_vs_a0_x']:.2f}x vs A0 | {rec['img_per_hr']:.0f} img/hr) | "
                f"denoise={ts.denoise_sec_per_img:.3f}s vae+io={ts.vae_sec_per_img:.3f}s | PSNR={psnr_v}dB MAE={mae_v} | VRAM={ts.peak_vram_gb}GB (comp={comp_sec}s)",
                flush=True,
            )
            out_map[n_st] = (p_imgs, rec)
        del runner, m
        gc.collect(); torch.cuda.empty_cache()
        return out_map

    # A1: Lossless BF16 compiled + SDPA
    a1 = _run_arm("A1_bf16_sdpa", comfy_path=d8_path, sched=sched_d8, fp8_mode=None, attn="sdpa", ref_imgs=base_d8_imgs, ref_embs=fast_anime_embs, ref_seeds=anime_seeds, sus_embs=sus_anime_embs, a0_sec=a0_d8_sec, steps_list=[9])
    metrics["ablation_distill8"]["A1_fast_bf16_sdpa_9s"] = a1[9][1]

    # A2: Selective FP8 Rowwise + SDPA
    a2 = _run_arm("A2_fp8row_sdpa", comfy_path=d8_path, sched=sched_d8, fp8_mode="native_rowwise", attn="sdpa", ref_imgs=base_d8_imgs, ref_embs=fast_anime_embs, ref_seeds=anime_seeds, sus_embs=sus_anime_embs, a0_sec=a0_d8_sec, steps_list=[9])
    metrics["ablation_distill8"]["A2_fast_fp8row_sdpa_9s"] = a2[9][1]

    # A3: Selective FP8 Rowwise + SageAttention (9s, 8s, 6s)
    win_attn = "sage" if has_sage else "sdpa"
    a3 = _run_arm(f"A3_fp8row_{win_attn}", comfy_path=d8_path, sched=sched_d8, fp8_mode="native_rowwise", attn=win_attn, ref_imgs=base_d8_imgs, ref_embs=fast_anime_embs, ref_seeds=anime_seeds, sus_embs=sus_anime_embs, a0_sec=a0_d8_sec, steps_list=[9, 8, 6])
    metrics["ablation_distill8"][f"A3_fast_fp8row_{win_attn}_9s"] = a3[9][1]
    metrics["ablation_distill8"][f"A3_fast_fp8row_{win_attn}_8s"] = a3[8][1]
    metrics["ablation_distill8"][f"A3_fast_fp8row_{win_attn}_6s"] = a3[6][1]

    # A4: Selective FP8 PerTensor + SageAttention (9s comparison)
    a4 = _run_arm(f"A4_fp8pt_{win_attn}", comfy_path=d8_path, sched=sched_d8, fp8_mode="native_pertensor", attn=win_attn, ref_imgs=base_d8_imgs, ref_embs=fast_anime_embs, ref_seeds=anime_seeds, sus_embs=sus_anime_embs, a0_sec=a0_d8_sec, steps_list=[9])
    metrics["ablation_distill8"][f"A4_fast_fp8pt_{win_attn}_9s"] = a4[9][1]

    render_sheet(
        f"Z-IMAGE FAST ENGINE PARITY — SeeSee21/Z-Anime Distill-8 ({args.size}x{args.size} on {gpu_name})",
        [
            (f"Row 1 — A0 Diffusers BF16 Baseline (bs=1, 9s | {a0_d8_sec:.2f}s/img | REF)", [(s["label"], im) for s, im in zip(ANIME_STRESS_PROMPTS, base_d8_imgs)]),
            (f"Row 2 — A1 FastEngine BF16+SDPA Compiled (bs={bs}, 9s | {a1[9][1]['sec_per_img']:.2f}s/img, {a1[9][1]['speedup_vs_a0_x']:.2f}x | PSNR {a1[9][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, a1[9][0])]),
            (f"Row 3 — A2 FastEngine FP8-Row+SDPA (bs={bs}, 9s | {a2[9][1]['sec_per_img']:.2f}s/img, {a2[9][1]['speedup_vs_a0_x']:.2f}x | PSNR {a2[9][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, a2[9][0])]),
            (f"Row 4 — A3 FastEngine FP8-Row+{win_attn.upper()} (bs={bs}, 9s | {a3[9][1]['sec_per_img']:.2f}s/img, {a3[9][1]['speedup_vs_a0_x']:.2f}x | PSNR {a3[9][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, a3[9][0])]),
            (f"Row 5 — A3 FP8-Row+{win_attn.upper()} 8-Steps (bs={bs} | {a3[8][1]['sec_per_img']:.2f}s/img, {a3[8][1]['speedup_vs_a0_x']:.2f}x | PSNR {a3[8][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, a3[8][0])]),
            (f"Row 6 — A3 FP8-Row+{win_attn.upper()} 6-Steps (bs={bs} | {a3[6][1]['sec_per_img']:.2f}s/img, {a3[6][1]['speedup_vs_a0_x']:.2f}x | PSNR {a3[6][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_d8_imgs, a3[6][0])]),
        ],
        out_dir / "z_speed_sheet1_distill8_parity.png",
        tile_sz=320,
        hf_upload=hf_up,
    )

    # =========================================================================
    # STAGE 5: easygoing0114/Z-Image_clear_anime (13s vs 10s vs 8s)
    # =========================================================================
    print(f"\n[STAGE 5] Clear-Anime FastEngine FP8-Row+{win_attn} (13s, 10s, 8s)...", flush=True)
    sched_clr = make_scheduler(shift=6.0, use_beta_sigmas=True)
    clr_res = _run_arm(f"Clear_fp8row_{win_attn}", comfy_path=clr_path, sched=sched_clr, fp8_mode="native_rowwise", attn=win_attn, ref_imgs=base_clr_imgs, ref_embs=fast_anime_embs, ref_seeds=anime_seeds, sus_embs=sus_anime_embs, a0_sec=a0_clr_sec, steps_list=[13, 10, 8])
    metrics["models_parity"]["clear_anime"] = {
        "A0_diffusers_bf16_bs1_13s": round(a0_clr_sec, 4),
        "fast_fp8row_13s": clr_res[13][1],
        "fast_fp8row_10s": clr_res[10][1],
        "fast_fp8row_8s": clr_res[8][1],
    }
    render_sheet(
        f"Z-IMAGE FAST ENGINE PARITY — easygoing0114/Z-Image_clear_anime ({args.size}x{args.size} on {gpu_name})",
        [
            (f"Row 1 — A0 Diffusers BF16 Baseline (bs=1, 13s | {a0_clr_sec:.2f}s/img | REF)", [(s["label"], im) for s, im in zip(ANIME_STRESS_PROMPTS, base_clr_imgs)]),
            (f"Row 2 — FastEngine FP8-Row+{win_attn.upper()} 13-Steps (bs={bs} | {clr_res[13][1]['sec_per_img']:.2f}s/img, {clr_res[13][1]['speedup_vs_a0_x']:.2f}x | PSNR {clr_res[13][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_clr_imgs, clr_res[13][0])]),
            (f"Row 3 — FastEngine FP8-Row+{win_attn.upper()} 10-Steps (bs={bs} | {clr_res[10][1]['sec_per_img']:.2f}s/img, {clr_res[10][1]['speedup_vs_a0_x']:.2f}x | PSNR {clr_res[10][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_clr_imgs, clr_res[10][0])]),
            (f"Row 4 — FastEngine FP8-Row+{win_attn.upper()} 8-Steps (bs={bs} | {clr_res[8][1]['sec_per_img']:.2f}s/img, {clr_res[8][1]['speedup_vs_a0_x']:.2f}x | PSNR {clr_res[8][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(ANIME_STRESS_PROMPTS, base_clr_imgs, clr_res[8][0])]),
        ],
        out_dir / "z_speed_sheet2_clear_anime_parity.png",
        tile_sz=340,
        hf_upload=hf_up,
    )

    # =========================================================================
    # STAGE 6: Saturday-Morning Fused LoRA (BF16 9s & FP8-Row+Sage 9s / 8s)
    # =========================================================================
    print(f"\n[STAGE 6] Saturday-Morning Fused-LoRA FastEngine (BF16 & FP8-Row+{win_attn})...", flush=True)
    sched_cart = make_scheduler(shift=3.0, use_beta_sigmas=False)
    sus_cart_embs = [fast_cartoon_embs[0]] * args.sustained_n
    c_bf16 = _run_arm("SatMorn_fused_bf16", diff_sd=sat_fused_sd_cpu, sched=sched_cart, fp8_mode=None, attn="sdpa", ref_imgs=base_cart_imgs, ref_embs=fast_cartoon_embs, ref_seeds=cartoon_seeds, sus_embs=sus_cart_embs, a0_sec=a0_cart_sec, steps_list=[9])
    c_fp8 = _run_arm(f"SatMorn_fused_fp8row_{win_attn}", diff_sd=sat_fused_sd_cpu, sched=sched_cart, fp8_mode="native_rowwise", attn=win_attn, ref_imgs=base_cart_imgs, ref_embs=fast_cartoon_embs, ref_seeds=cartoon_seeds, sus_embs=sus_cart_embs, a0_sec=a0_cart_sec, steps_list=[9, 8])
    metrics["models_parity"]["saturday_morning"] = {
        "A0_diffusers_unfused_bs1_9s": round(a0_cart_sec, 4),
        "fast_fused_bf16_9s": c_bf16[9][1],
        "fast_fused_fp8row_9s": c_fp8[9][1],
        "fast_fused_fp8row_8s": c_fp8[8][1],
    }
    render_sheet(
        f"Z-IMAGE FAST ENGINE PARITY — Z-Turbo + Saturday-Morning Fused LoRA ({args.size}x{args.size} on {gpu_name})",
        [
            (f"Row 1 — A0 Diffusers Unfused LoRA (bs=1, 9s | {a0_cart_sec:.2f}s/img | REF)", [(s["label"], im) for s, im in zip(CARTOON_PROMPTS, base_cart_imgs)]),
            (f"Row 2 — FastEngine Fused-LoRA BF16 Compiled (bs={bs}, 9s | {c_bf16[9][1]['sec_per_img']:.2f}s/img, {c_bf16[9][1]['speedup_vs_a0_x']:.2f}x | PSNR {c_bf16[9][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(CARTOON_PROMPTS, base_cart_imgs, c_bf16[9][0])]),
            (f"Row 3 — FastEngine Fused-LoRA FP8-Row+{win_attn.upper()} 9s (bs={bs} | {c_fp8[9][1]['sec_per_img']:.2f}s/img, {c_fp8[9][1]['speedup_vs_a0_x']:.2f}x | PSNR {c_fp8[9][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(CARTOON_PROMPTS, base_cart_imgs, c_fp8[9][0])]),
            (f"Row 4 — FastEngine Fused-LoRA FP8-Row+{win_attn.upper()} 8s (bs={bs} | {c_fp8[8][1]['sec_per_img']:.2f}s/img, {c_fp8[8][1]['speedup_vs_a0_x']:.2f}x | PSNR {c_fp8[8][1]['psnr_db']}dB)", [(f"{s['label']} ({compute_psnr_mae(r, c)[0]:.1f}dB)", c) for s, r, c in zip(CARTOON_PROMPTS, base_cart_imgs, c_fp8[8][0])]),
        ],
        out_dir / "z_speed_sheet3_saturday_morning_parity.png",
        tile_sz=340,
        hf_upload=hf_up,
    )

    m_path = out_dir / "z_speed_bench_metrics.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if hf_up:
        upload_hf_file(m_path, hf_up[0], hf_up[1], "Z-Image FastEngine speed & parity benchmark metrics")

    print("\n=== Z-IMAGE FAST ENGINE BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
