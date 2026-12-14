#!/usr/bin/env python3
"""
Multi-Aspect `mega-liminal` Scene Re-Ignition & Paired `Adam` vs `Muon` LoRA Ablation Trainer
=============================================================================================

Trains non-destructive all-16-layer unpooled tri-stream scene cross-attention (and optional
seeded FP32 DiT LoRA) on top of a frozen pretrained `UnifiedFlowDiT` trunk across the 6 wonky
area-preserving aspect buckets (`384x672 .. 736x352`) with dampened 10-class repeats:

  - Annotations written offline by Big-Girl **Lucia 9B Apache** (`captions_lucia9b.jsonl`)
  - Runtime conditioning encoded by normal-sized **Lucia 2B v1.2** (`2048`-d unpooled token spans)
  - Trainable adapter/LoRA parameters kept strictly in **FP32** (`weight_decay=0.0` default)
  - Paired `--optimizers adam,muon` start from bit-identical seeded weights and identical batches
  - Evaluates all 6 MORE/LESS modes (`Tags Only [LESS]` | `Plain English` | `Scene Only` |
    `Plain+Tags+Scene [MORE]` | `Wrong Scene` | `Real Ref`), WiSE-FT scale sweep (`0.0 / 0.5 / 1.0`),
    trunk fingerprint integrity, and all-16-layer `out_proj` RMS anti-dormancy telemetry.
  - Uploads compact real `.safetensors` bundles directly into:
      `AbstractPhil/lucia-diffusion-flow-loras/<model_slug>/<experiment>/step_<NNNNNN>/`

Examples:
  # Mandatory live GPU smoke gate (~2 min)
  python scripts/train_liminal_lora_ablation.py --smoke --optimizers adam,muon --lora-rank 32

  # Full paired Adam vs Muon scene re-ignition (pure all-16-layer tri-stream)
  python scripts/train_liminal_lora_ablation.py --optimizers adam,muon --lora-rank 0 --steps 4000 \
      --captions-jsonl /workspace/datasets/mega_liminal_lucia9b/captions_lucia9b.jsonl \
      --volume-cache-dir /workspace/datasets/mega_liminal_lucia9b \
      --push-hf-repo AbstractPhil/lucia-diffusion-flow-loras

  # Paired Adam vs Muon with DiT LoRA r=32 + all-16-layer tri-stream
  python scripts/train_liminal_lora_ablation.py --optimizers adam,muon --lora-rank 32 --steps 4000 \
      --captions-jsonl /workspace/datasets/mega_liminal_lucia9b/captions_lucia9b.jsonl \
      --volume-cache-dir /workspace/datasets/mega_liminal_lucia9b \
      --push-hf-repo AbstractPhil/lucia-diffusion-flow-loras
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.lucia_scene import (
    LuciaSceneDocumentEncoderConfig,
    parse_lucia_document,
)
from geofractal.model.unified_flow_dit.real_image_pipeline import (
    Flux2VAEWrapper,
    FrozenTextEncoderWrapper,
    patchify_latents,
    save_labeled_comparison_grid,
)
from geofractal.model.unified_flow_dit.rotary_find import fp32_guard

from lucia_flow_exp.buckets import (
    LIMINAL_BUCKETS_512,
    AspectBucket,
    BucketBatchSampler,
    assign_bucket,
    bucket_crop_resize_pil,
    class_repeat_weight,
    unpatchify_rect_latents,
)
from lucia_flow_exp.caption_9b import load_mega_liminal_clean_rows
from lucia_flow_exp.hub_store import (
    DEFAULT_HF_LORA_REPO,
    format_step_folder,
    load_adapter_bundle,
    save_adapter_bundle,
    upload_adapter_checkpoint,
)
from lucia_flow_exp.lora_and_scene import (
    DEFAULT_DIT_LORA_TARGETS,
    TriStreamBatch,
    UnifiedTriStreamDiTWrapper,
    extract_unpooled_scene_token_spans,
    sample_more_or_less_conditioning_masks,
)
from lucia_flow_exp.optim_ablation import build_scene_optimizer, cosine_lr_scale

BUCKET_BY_NAME: Dict[str, AspectBucket] = {b.name: b for b in LIMINAL_BUCKETS_512}


def _expand_32_to_128(v32: torch.Tensor) -> torch.Tensor:
    return v32.view(32, 1).expand(32, 4).reshape(128).contiguous()


def load_pretrained_base_dit(
    base_repo: str,
    *,
    flow_shift: float,
    fast_sdpa: bool,
    device: torch.device,
) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load frozen pretrained `UnifiedFlowDiT` (with strict=True) and its exact 128-ch latent normalization."""
    from transformers import AutoModel

    print(f"[BASE-DIT] Loading pretrained weights from {base_repo}...", flush=True)
    hf_m = AutoModel.from_pretrained(base_repo, trust_remote_code=True)
    cfg = hf_m.config
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=int(cfg.patch_dim),
        hidden_dim=int(cfg.hidden_dim),
        cond_dim=int(cfg.cond_dim),
        num_layers=int(cfg.num_layers),
        num_heads=int(cfg.num_heads),
        mlp_ratio=float(cfg.mlp_ratio),
        rotary_kind=str(cfg.rotary_kind),
        rotary_theta=float(cfg.rotary_theta),
        layer_modes=tuple(cfg.layer_modes) if cfg.layer_modes is not None else None,
        find_layers=tuple(cfg.find_layers),
        phase_pairs=int(cfg.phase_pairs),
        init_find_gain=float(cfg.init_find_gain),
        time_dim=int(cfg.time_dim) if cfg.time_dim is not None else None,
        fast_sdpa=bool(fast_sdpa),
        flow_shift=float(flow_shift),
    )
    model = UnifiedFlowDiT(dit_cfg)
    if getattr(cfg, "attached_scene_encoder", None):
        se = cfg.attached_scene_encoder
        model.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**se),
            layer_indices=(cfg.attached_scene_conditioner or {}).get("layer_indices"),
        )
    if getattr(cfg, "attached_cond_bridge", None):
        cb = cfg.attached_cond_bridge
        model.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    missing, unexpected = model.load_state_dict(hf_m.model.state_dict(), strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Base DiT load mismatch: missing={missing}, unexpected={unexpected}")

    l_mean = torch.tensor(cfg.latent_mean, dtype=torch.float32)
    l_std = torch.tensor(cfg.latent_std, dtype=torch.float32)
    mean_128 = l_mean if l_mean.numel() == 128 else _expand_32_to_128(l_mean)
    std_128 = l_std if l_std.numel() == 128 else _expand_32_to_128(l_std)

    meta = {
        "base_repo": base_repo,
        "text_encoder_id": getattr(cfg, "text_encoder_id", "Qwen/Qwen3.5-2B"),
        "lora_adapter_id": getattr(cfg, "lora_adapter_id", "AbstractPhil/qwen3.5-2b-think-symbolic-image"),
        "hidden_dim": int(cfg.hidden_dim),
        "num_layers": int(cfg.num_layers),
    }
    del hf_m
    gc.collect()
    return model.to(device), mean_128, std_128, meta


def _load_caption_records(
    captions_jsonl: Optional[Path],
    *,
    mega_repo: str,
    local_raw_dir: Path,
    drop_watermarks: bool,
    max_images: int,
    allow_fallback_captions: bool,
) -> List[Dict[str, Any]]:
    from huggingface_hub import snapshot_download

    local_raw_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=mega_repo, repo_type="dataset", local_dir=str(local_raw_dir))

    records: List[Dict[str, Any]] = []
    if captions_jsonl is not None and captions_jsonl.exists():
        with open(captions_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                rel = str(r["file_name"])
                p = local_raw_dir / "data" / rel
                if not p.exists():
                    p = local_raw_dir / rel
                if not p.exists():
                    continue
                r["image_path"] = str(p)
                records.append(r)
        if max_images > 0:
            records = records[:max_images]
        print(f"[DATA] Loaded {len(records)} Lucia 9B caption records from {captions_jsonl}", flush=True)
        return records

    if not allow_fallback_captions:
        raise FileNotFoundError(
            f"Lucia 9B captions file not found at {captions_jsonl}. "
            f"Run scripts/caption_dataset_lucia9b.py first (or pass --smoke for fallback smoke captions)."
        )

    rows = load_mega_liminal_clean_rows(repo_id=mega_repo, drop_watermarks=drop_watermarks, max_images=max_images)
    for r in rows:
        rel = str(r["file_name"])
        p = local_raw_dir / "data" / rel
        if not p.exists():
            p = local_raw_dir / rel
        if not p.exists():
            continue
        cap = str(r.get("text") or "A quiet liminal space photograph.")
        cls = str(r.get("class") or "mega liminal")
        b = assign_bucket(int(r.get("width") or 512), int(r.get("height") or 512))
        records.append(
            {
                "id": str(r.get("sha256") or rel),
                "file_name": rel,
                "image_path": str(p),
                "class": cls,
                "repeat_weight": class_repeat_weight(cls),
                "width": int(r.get("width") or 512),
                "height": int(r.get("height") or 512),
                "bucket": b.name,
                "plain_english": cap,
                "combined_tags": f"liminal, {cls}, no humans, atmospheric",
                "lucia_raw": f"see: {cap}\nplace: {cls}\nlight: ambient diffused light\nmood: quiet eerie stillness\ncaption: {cap}",
            }
        )
    print(f"[DATA-FALLBACK] Loaded {len(records)} fallback mega-liminal records for smoke gate.", flush=True)
    return records


def build_or_load_tri_cache(
    records: Sequence[Dict[str, Any]],
    *,
    local_cache_path: Path,
    volume_cache_path: Optional[Path],
    mean_128: torch.Tensor,
    std_128: torch.Tensor,
    device: torch.device,
    max_plain_len: int = 128,
    max_tags_len: int = 48,
    max_scene_len: int = 160,
    vae_batch: int = 16,
    text_batch: int = 32,
) -> Dict[str, Any]:
    """Build or restore the multi-aspect FLUX.2 VAE + Lucia 2B unpooled tri-stream conditioning cache."""
    if (not local_cache_path.exists()) and volume_cache_path is not None and volume_cache_path.exists():
        local_cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[CACHE] Staging cache sequentially from Global Volume {volume_cache_path} -> {local_cache_path}", flush=True)
        shutil.copyfile(volume_cache_path, local_cache_path)

    if local_cache_path.exists():
        cache = torch.load(local_cache_path, map_location="cpu", weights_only=False)
        if int(cache.get("num_items", -1)) == len(records) and cache.get("cache_version") == "tri_v1":
            print(f"[CACHE] Reusing local cache ({len(records)} items) from {local_cache_path}", flush=True)
            return cache
        print("[CACHE] Existing cache size/version mismatch; rebuilding fresh cache...", flush=True)

    N = len(records)
    print(f"[CACHE] Building multi-aspect FLUX.2 VAE + Lucia 2B unpooled tri-stream cache for {N} items...", flush=True)
    t0 = time.perf_counter()

    # Group items by aspect bucket so VAE encodes dense rectangular batches cleanly
    buckets_per_item: List[str] = []
    by_bucket_idx: Dict[str, List[int]] = {}
    for i, r in enumerate(records):
        bname = str(r.get("bucket") or "")
        if bname not in BUCKET_BY_NAME:
            with Image.open(r["image_path"]) as im:
                w, h = im.size
            bname = assign_bucket(w, h).name
        buckets_per_item.append(bname)
        by_bucket_idx.setdefault(bname, []).append(i)

    # Encode FLUX.2 VAE latents in strict fp32, patchify, and normalize with base DiT's exact mean/std
    vae = Flux2VAEWrapper(device=device)
    latents_list: List[Optional[torch.Tensor]] = [None] * N
    mean_v = mean_128.view(1, 1, 128).float()
    std_v = std_128.view(1, 1, 128).float().clamp_min(1e-5)

    for bname, idxs in sorted(by_bucket_idx.items()):
        bucket = BUCKET_BY_NAME[bname]
        print(f"  [VAE] Bucket {bname} ({bucket.width}x{bucket.height}, {len(idxs)} images)...", flush=True)
        for s0 in range(0, len(idxs), vae_batch):
            sub_idx = idxs[s0 : s0 + vae_batch]
            pil_batch: List[Image.Image] = []
            for gi in sub_idx:
                with Image.open(records[gi]["image_path"]) as im:
                    cropped, _ = bucket_crop_resize_pil(im, bucket)
                    pil_batch.append(cropped)
            z = vae.encode_pil_batch(pil_batch, batch_size=vae_batch).float()  # [b, 32, H/8, W/8]
            toks = patchify_latents(z, patch_size=2)                           # [b, gh*gw, 128]
            toks_norm = ((toks - mean_v) / std_v).to(torch.float16).cpu()
            for bi, gi in enumerate(sub_idx):
                latents_list[gi] = toks_norm[bi]
    vae.unload()

    # Encode all 3 text streams via normal-sized Lucia 2B v1.2 (2048-d, penultimate hidden states)
    print(f"  [LUCIA-2B] Encoding Plain English ({max_plain_len}), Tags ({max_tags_len}), & Unpooled Scene ({max_scene_len})...", flush=True)
    enc = FrozenTextEncoderWrapper("lucia_2b_v12", device=device, max_len=max_plain_len)
    plain_texts = [str(r.get("plain_english") or r.get("existing_caption") or " ") for r in records]
    tags_texts = [str(r.get("combined_tags") or r.get("helper_tags") or "liminal") for r in records]
    docs = [parse_lucia_document(str(r.get("lucia_raw") or f"see: {pt}")) for r, pt in zip(records, plain_texts)]

    plain_h, plain_m = enc.encode_texts(plain_texts, batch_size=text_batch)
    enc.max_len = max_tags_len
    tags_h, tags_m = enc.encode_texts(tags_texts, batch_size=text_batch)
    enc.max_len = max_plain_len
    null_h, null_m = enc.encode_texts([""], batch_size=1)

    sc_bundle = extract_unpooled_scene_token_spans(
        enc.lm,
        enc.tokenizer,
        docs,
        device=device,
        max_scene_tokens=max_scene_len,
        batch_size=text_batch,
    )
    enc.unload()

    cache = {
        "cache_version": "tri_v1",
        "num_items": N,
        "ids": [str(r["id"]) for r in records],
        "classes": [str(r.get("class") or "mega liminal") for r in records],
        "repeat_weights": [float(r.get("repeat_weight") or class_repeat_weight(r.get("class"))) for r in records],
        "buckets": buckets_per_item,
        "image_paths": [str(r["image_path"]) for r in records],
        "plain_texts": plain_texts,
        "tags_texts": tags_texts,
        "latents": latents_list,  # List[Tensor[gh*gw, 128] fp16]
        "plain_h": plain_h,       # [N, L_en, 2048] bf16
        "plain_m": plain_m,       # [N, L_en] bool
        "tags_h": tags_h,         # [N, L_tag, 2048] bf16
        "tags_m": tags_m,         # [N, L_tag] bool
        "scene_h": sc_bundle["scene_h"],
        "scene_m": sc_bundle["scene_m"],
        "scene_role_ids": sc_bundle["scene_role_ids"],
        "scene_facet_ids": sc_bundle["scene_facet_ids"],
        "null_h": null_h[0],      # [L_en, 2048] bf16
        "null_m": null_m[0],      # [L_en] bool
    }

    local_cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, local_cache_path)
    if volume_cache_path is not None:
        volume_cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_cache_path, volume_cache_path)
        print(f"[CACHE] Mirrored cache to Global Volume -> {volume_cache_path}", flush=True)
    print(f"[CACHE] Built & saved in {time.perf_counter() - t0:.1f}s -> {local_cache_path}", flush=True)
    return cache


def _slice_tri_batch(
    cache: Dict[str, Any],
    idxs: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, TriStreamBatch]:
    idx_t = torch.tensor(list(idxs), dtype=torch.long)
    x0 = torch.stack([cache["latents"][i] for i in idxs], dim=0).to(device=device, dtype=dtype, non_blocking=True)
    ph = cache["plain_h"][idx_t].to(device=device, dtype=dtype, non_blocking=True)
    pm = cache["plain_m"][idx_t].to(device=device, dtype=torch.bool, non_blocking=True)
    tri = TriStreamBatch(
        plain_h=ph,
        plain_m=pm,
        tags_h=cache["tags_h"][idx_t].to(device=device, dtype=dtype, non_blocking=True),
        tags_m=cache["tags_m"][idx_t].to(device=device, dtype=torch.bool, non_blocking=True),
        scene_h=cache["scene_h"][idx_t].to(device=device, dtype=dtype, non_blocking=True),
        scene_m=cache["scene_m"][idx_t].to(device=device, dtype=torch.bool, non_blocking=True),
        scene_role_ids=cache["scene_role_ids"][idx_t].to(device=device, dtype=torch.long, non_blocking=True),
        scene_facet_ids=cache["scene_facet_ids"][idx_t].to(device=device, dtype=torch.long, non_blocking=True),
    )
    return x0, ph, pm, tri


def _make_mode_tri(tri: TriStreamBatch, mode: str) -> Tuple[TriStreamBatch, bool]:
    """Return `(mode_tri_batch, use_null_primary)` for causal 6-mode evaluation."""
    z_p = torch.zeros_like(tri.plain_m)
    z_t = torch.zeros_like(tri.tags_m)
    z_s = torch.zeros_like(tri.scene_m)
    if mode == "tags_only":
        return TriStreamBatch(tri.plain_h, z_p, tri.tags_h, tri.tags_m, tri.scene_h, z_s, tri.scene_role_ids, tri.scene_facet_ids), True
    if mode == "plain_only":
        return TriStreamBatch(tri.plain_h, tri.plain_m, tri.tags_h, z_t, tri.scene_h, z_s, tri.scene_role_ids, tri.scene_facet_ids), False
    if mode == "scene_only":
        return TriStreamBatch(tri.plain_h, z_p, tri.tags_h, z_t, tri.scene_h, tri.scene_m, tri.scene_role_ids, tri.scene_facet_ids), True
    if mode == "more_all":
        return tri, False
    if mode == "wrong_scene":
        # Roll scene stream by 1 row (guaranteed mismatch!) while keeping plain + tags intact
        return (
            TriStreamBatch(
                tri.plain_h,
                tri.plain_m,
                tri.tags_h,
                tri.tags_m,
                torch.roll(tri.scene_h, shifts=1, dims=0),
                torch.roll(tri.scene_m, shifts=1, dims=0),
                torch.roll(tri.scene_role_ids, shifts=1, dims=0),
                torch.roll(tri.scene_facet_ids, shifts=1, dims=0),
            ),
            False,
        )
    if mode == "uncond":
        return TriStreamBatch(tri.plain_h, z_p, tri.tags_h, z_t, tri.scene_h, z_s, tri.scene_role_ids, tri.scene_facet_ids), True
    raise ValueError(f"Unknown eval mode {mode!r}")


def _load_init_adapter_bundle(
    init_dir: str,
    init_hf: str,
    *,
    cache_root: Path,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, Any]], str]:
    """Load an optional Stage-A adapter bundle from local disk or `repo_id::subpath` on Hugging Face."""
    if init_dir:
        state, cfg = load_adapter_bundle(Path(init_dir), verify_sha=True)
        return state, cfg, str(init_dir)
    if init_hf:
        if "::" not in init_hf:
            raise ValueError(f"--init-adapter-hf must be '<repo_id>::<subpath>', got {init_hf!r}")
        repo_id, subpath = init_hf.split("::", 1)
        subpath = subpath.strip().strip("/")
        from huggingface_hub import hf_hub_download

        dst = cache_root / subpath.replace("/", "__")
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ("adapter_config.json", "adapter_weights.safetensors"):
            dl = hf_hub_download(repo_id=repo_id.strip(), filename=f"{subpath}/{fname}", repo_type="model")
            shutil.copyfile(dl, dst / fname)
        state, cfg = load_adapter_bundle(dst, verify_sha=True)
        return state, cfg, f"{repo_id.strip()}/{subpath}"
    return None, None, ""


@torch.no_grad()
def evaluate_wrapper(
    wrapper: UnifiedTriStreamDiTWrapper,
    cache: Dict[str, Any],
    val_indices: Sequence[int],
    *,
    mean_128: torch.Tensor,
    std_128: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    out_samples_dir: Path,
    run_title: str,
    cfg_scale: float = 5.0,
    sample_steps: int = 25,
    render_visuals: bool = True,
    rows_per_bucket: int = 4,
    wise_ft_visual_scales: Sequence[float] = (),
) -> Dict[str, Any]:
    """Evaluate 6-mode causal Val v_MSE, WiSE-FT scale sweeps, and labeled visual sheets across ALL aspect buckets."""
    wrapper.eval()
    dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    null_h_1 = cache["null_h"].to(device=device, dtype=dtype).unsqueeze(0)
    null_m_1 = cache["null_m"].to(device=device, dtype=torch.bool).unsqueeze(0)

    # Group val items by bucket
    by_b: Dict[str, List[int]] = {}
    for gi in val_indices:
        by_b.setdefault(cache["buckets"][gi], []).append(gi)

    modes = ("tags_only", "plain_only", "scene_only", "more_all", "wrong_scene", "uncond")
    mode_losses: Dict[str, List[float]] = {m: [] for m in modes}
    scale_losses: Dict[str, List[float]] = {"0.0": [], "0.5": [], "1.0": []}
    lora_only_scale_losses: Dict[str, List[float]] = {"0.0": [], "0.5": [], "1.0": []}
    has_both = bool(wrapper.enable_tri_stream and wrapper.lora_rank > 0)

    # Fixed deterministic noise & timesteps per bucket so every arm & step is scored identically
    for bname, idxs in sorted(by_b.items()):
        bucket = BUCKET_BY_NAME[bname]
        x0, ph, pm, tri = _slice_tri_batch(cache, idxs, device, dtype)
        B = x0.shape[0]
        bucket_seed = 202612 + (zlib.crc32(bname.encode("utf-8")) % 10000)
        gen = torch.Generator(device="cpu").manual_seed(bucket_seed)
        eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(device)
        t_val = torch.linspace(0.15, 0.85, steps=B, dtype=torch.float32).to(device)
        nh = null_h_1.expand(B, -1, -1)
        nm = null_m_1.expand(B, -1)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            for m in modes:
                m_tri, use_null_p = _make_mode_tri(tri, m)
                c_in = nh if use_null_p else ph
                cm_in = nm if use_null_p else pm
                out = wrapper.rectified_flow_loss(
                    x0, bucket.grid_h, bucket.grid_w,
                    cond=c_in, cond_valid_mask=cm_in,
                    tri_batch=m_tri, tri_scale=1.0, lora_scale=1.0,
                    t=t_val, noise=eps, grad_weight=0.0, x0_weight=0.0,
                )
                mode_losses[m].append(float(out["v_loss"].item()))

            # Joint WiSE-FT scale sweep on `more_all` (also verifies s=0.0 base parity!)
            for sk in ("0.0", "0.5", "1.0"):
                sc = float(sk)
                out_s = wrapper.rectified_flow_loss(
                    x0, bucket.grid_h, bucket.grid_w,
                    cond=ph, cond_valid_mask=pm,
                    tri_batch=tri if sc > 0.0 else None,
                    tri_scale=sc, lora_scale=sc,
                    t=t_val, noise=eps, grad_weight=0.0, x0_weight=0.0,
                )
                scale_losses[sk].append(float(out_s["v_loss"].item()))

            # Stage-B diagnostic: keep tri_scale=1.0 locked and sweep ONLY trunk lora_scale!
            if has_both:
                for sk in ("0.0", "0.5", "1.0"):
                    sc = float(sk)
                    out_ls = wrapper.rectified_flow_loss(
                        x0, bucket.grid_h, bucket.grid_w,
                        cond=ph, cond_valid_mask=pm,
                        tri_batch=tri,
                        tri_scale=1.0, lora_scale=sc,
                        t=t_val, noise=eps, grad_weight=0.0, x0_weight=0.0,
                    )
                    lora_only_scale_losses[sk].append(float(out_ls["v_loss"].item()))

    val_metrics: Dict[str, Any] = {
        "val_v_mse_by_mode": {m: round(float(np.mean(vs)), 5) for m, vs in mode_losses.items() if vs},
        "wise_ft_v_mse_by_scale": {sk: round(float(np.mean(vs)), 5) for sk, vs in scale_losses.items() if vs},
        "weight_telemetry": wrapper.weight_telemetry(),
    }
    if has_both:
        val_metrics["lora_only_wise_ft_v_mse_by_scale"] = {
            sk: round(float(np.mean(vs)), 5) for sk, vs in lora_only_scale_losses.items() if vs
        }
    vm = val_metrics["val_v_mse_by_mode"]
    if "more_all" in vm and "wrong_scene" in vm:
        val_metrics["causal_scene_gap_wrong_minus_more"] = round(vm["wrong_scene"] - vm["more_all"], 5)
    if "scene_only" in vm and "uncond" in vm:
        val_metrics["scene_only_gain_over_uncond"] = round(vm["uncond"] - vm["scene_only"], 5)

    if not render_visuals:
        return val_metrics

    # Render labeled multi-aspect 6-column comparison sheets across EVERY aspect bucket with >= 2 val images
    out_samples_dir.mkdir(parents=True, exist_ok=True)
    vae = Flux2VAEWrapper(device=device)
    mean_v = mean_128.to(device).view(1, 1, 128).float()
    std_v = std_128.to(device).view(1, 1, 128).float()

    vis_modes = ("tags_only", "plain_only", "scene_only", "more_all", "wrong_scene")
    col_labels = (
        "Base (Plain, No Addon)",
        "Tags Only [LESS]",
        "Plain English",
        "Scene Only",
        "Plain+Tags+Scene [MORE]",
        "Wrong Scene",
        "Real Ref",
    )
    l1_more_vs_plain: List[float] = []
    l1_more_vs_wrong: List[float] = []
    l1_scene_vs_plain: List[float] = []
    l1_by_bucket: Dict[str, Dict[str, float]] = {}
    sheet_paths: List[str] = []

    def _render_bucket_sheet(
        bname: str,
        take: List[int],
        *,
        tri_sc: float = 1.0,
        lora_sc: float = 1.0,
        suffix: str = "",
    ) -> Tuple[str, float, float, float]:
        bucket = BUCKET_BY_NAME[bname]
        x0, ph, pm, tri = _slice_tri_batch(cache, take, device, dtype)
        B = x0.shape[0]
        nh = null_h_1.expand(B, -1, -1)
        nm = null_m_1.expand(B, -1)
        sheet_seed = 77700 + (zlib.crc32(bname.encode("utf-8")) % 1000)
        gen = torch.Generator(device="cpu").manual_seed(sheet_seed)
        noise = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)

        cols_u8: List[torch.Tensor] = []
        mode_imgs: Dict[str, torch.Tensor] = {}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            # Untouched base trunk on the exact same noise & plain English prompt (tri_scale=0, lora_scale=0)
            base_tok = wrapper.cfg_sample(
                noise, bucket.grid_h, bucket.grid_w,
                cond=ph, uncond=nh, cond_valid_mask=pm, uncond_valid_mask=nm,
                tri_batch=None, tri_scale=0.0, lora_scale=0.0,
                steps=sample_steps, cfg_scale=cfg_scale,
            )
            base_denorm = base_tok.float() * std_v + mean_v
            base_rect = unpatchify_rect_latents(base_denorm, bucket.grid_h, bucket.grid_w, channels=32, patch_size=2)
            base_u8 = vae.decode_latents_uint8(base_rect.cpu(), batch_size=B)
            cols_u8.append(base_u8)
            mode_imgs["base_plain"] = base_u8

            for m in vis_modes:
                m_tri, use_null_p = _make_mode_tri(tri, m)
                c_in = nh if use_null_p else ph
                cm_in = nm if use_null_p else pm
                tok_out = wrapper.cfg_sample(
                    noise, bucket.grid_h, bucket.grid_w,
                    cond=c_in, uncond=nh, cond_valid_mask=cm_in, uncond_valid_mask=nm,
                    tri_batch=m_tri, tri_scale=tri_sc, lora_scale=lora_sc,
                    steps=sample_steps, cfg_scale=cfg_scale,
                )
                denorm = tok_out.float() * std_v + mean_v
                lat_rect = unpatchify_rect_latents(denorm, bucket.grid_h, bucket.grid_w, channels=32, patch_size=2)
                u8 = vae.decode_latents_uint8(lat_rect.cpu(), batch_size=B)
                cols_u8.append(u8)
                mode_imgs[m] = u8

        ref_denorm = x0.float() * std_v + mean_v
        ref_rect = unpatchify_rect_latents(ref_denorm, bucket.grid_h, bucket.grid_w, channels=32, patch_size=2)
        cols_u8.append(vae.decode_latents_uint8(ref_rect.cpu(), batch_size=B))

        d_mp = float((mode_imgs["more_all"].float() - mode_imgs["plain_only"].float()).abs().mean().item())
        d_mw = float((mode_imgs["more_all"].float() - mode_imgs["wrong_scene"].float()).abs().mean().item())
        d_sp = float((mode_imgs["scene_only"].float() - mode_imgs["plain_only"].float()).abs().mean().item())

        sheet_p = out_samples_dir / f"val_{bname}_{bucket.width}x{bucket.height}{suffix}.png"
        row_lbls = [f"{cache['classes'][i][:12]} #{i}" for i in take]
        sc_note = f" | scale={tri_sc:.2f}/{lora_sc:.2f}" if suffix else ""
        save_labeled_comparison_grid(
            None,
            sheet_p,
            col_labels,
            columns=cols_u8,
            row_labels=row_lbls,
            title=f"{run_title} | {bname} ({bucket.width}x{bucket.height}){sc_note} | CFG={cfg_scale}",
        )
        return str(sheet_p), d_mp, d_mw, d_sp

    for bname, idxs in sorted(by_b.items()):
        take = idxs[: min(len(idxs), max(2, int(rows_per_bucket)))]
        if len(take) < 2:
            continue
        sp, d_mp, d_mw, d_sp = _render_bucket_sheet(bname, take, tri_sc=1.0, lora_sc=1.0)
        sheet_paths.append(sp)
        l1_more_vs_plain.append(d_mp)
        l1_more_vs_wrong.append(d_mw)
        l1_scene_vs_plain.append(d_sp)
        l1_by_bucket[bname] = {
            "n_rows": len(take),
            "more_vs_plain": round(d_mp, 2),
            "more_vs_wrong": round(d_mw, 2),
            "scene_vs_plain": round(d_sp, 2),
        }

        # Optional WiSE-FT visual scale comparison sheets on the primary `landscape` bucket
        if bname == "landscape" and wise_ft_visual_scales:
            for sc in wise_ft_visual_scales:
                sc_f = float(sc)
                if abs(sc_f - 1.0) < 1e-4 or sc_f <= 0.0:
                    continue
                sp_s, _, _, _ = _render_bucket_sheet(
                    bname, take, tri_sc=sc_f, lora_sc=sc_f, suffix=f"_s{sc_f:.2f}"
                )
                sheet_paths.append(sp_s)

    vae.unload()
    val_metrics["pixel_l1_more_vs_plain"] = round(float(np.mean(l1_more_vs_plain)), 2) if l1_more_vs_plain else 0.0
    val_metrics["pixel_l1_more_vs_wrong_scene"] = round(float(np.mean(l1_more_vs_wrong)), 2) if l1_more_vs_wrong else 0.0
    val_metrics["pixel_l1_scene_only_vs_plain"] = round(float(np.mean(l1_scene_vs_plain)), 2) if l1_scene_vs_plain else 0.0
    val_metrics["pixel_l1_by_bucket"] = l1_by_bucket
    val_metrics["sample_sheets"] = sheet_paths
    return val_metrics


def run_one_arm(
    *,
    optimizer_kind: str,
    args: argparse.Namespace,
    cache: Dict[str, Any],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    mean_128: torch.Tensor,
    std_128: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Train & evaluate one complete arm from a bit-identical seeded start (Stage A or Two-Stage Stage B)."""
    mode_tag = f"tristream_all16_lora_r{args.lora_rank}" if args.lora_rank > 0 else "tristream_all16"
    if not args.enable_tri_stream:
        mode_tag = f"lora_r{args.lora_rank}_only"
    if args.init_adapter_dir or args.init_adapter_hf:
        mode_tag = f"stage2_{mode_tag}"
    suffix = f"_{args.experiment_suffix.strip().strip('_')}" if args.experiment_suffix.strip() else ""
    exp_name = f"{args.experiment_prefix}_{mode_tag}_{optimizer_kind}{suffix}"
    if args.smoke:
        exp_name = f"smoke_{exp_name}"
    run_dir = Path(args.out_dir) / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==================================================================", flush=True)
    print(
        f"[ARM] {exp_name} | opt={optimizer_kind} | lora_r={args.lora_rank} | "
        f"lora_alpha={args.lora_alpha or args.lora_rank} | tri={args.enable_tri_stream} | "
        f"freeze_scene={args.freeze_scene_branch}",
        flush=True,
    )
    print(f"==================================================================", flush=True)

    use_bf16 = bool(args.bf16 and device.type == "cuda")
    base_dit, _, _, base_meta = load_pretrained_base_dit(
        args.base_repo, flow_shift=args.flow_shift, fast_sdpa=use_bf16, device=device
    )
    fp_before = UnifiedTriStreamDiTWrapper(base_dit, enable_tri_stream=False, lora_rank=0).trunk_fingerprint()

    # Seed BEFORE constructing adapter & LoRA weights so paired arms start bit-identically!
    wrapper = UnifiedTriStreamDiTWrapper(
        base_dit,
        connector_layers=args.connector_layers,
        mlp_ratio=args.connector_mlp_ratio,
        freeze_base=True,
        enable_tri_stream=args.enable_tri_stream,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha if args.lora_alpha > 0 else None,
        lora_dropout=args.lora_dropout,
        lora_targets=DEFAULT_DIT_LORA_TARGETS,
        lora_include_find_attn=args.lora_include_find_attn,
        seed=args.seed,
    ).to(device)
    wrapper.gradient_checkpointing = bool(args.grad_ckpt)

    # Optional Stage-A warm-start (Two-Stage Scene-First!)
    init_state, init_cfg, init_source = _load_init_adapter_bundle(
        args.init_adapter_dir, args.init_adapter_hf, cache_root=Path(args.out_dir) / "_init_adapters"
    )
    if init_state is not None:
        missing, unexpected = wrapper.load_adapter_state_dict(init_state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected tensors in Stage-A init bundle {init_source}: {unexpected[:5]}")
        # Every non-LoRA missing key is an error if tri-stream is enabled
        bad_missing = [k for k in missing if not k.startswith("dit_lora.")]
        if bad_missing:
            raise RuntimeError(f"Missing non-LoRA keys from Stage-A init bundle {init_source}: {bad_missing[:5]}")
        print(
            f"[STAGE-B INIT] Loaded {len(init_state)} Stage-A tensors from {init_source} "
            f"(fresh zero-born dit_lora keys={len(missing)})",
            flush=True,
        )
    if args.freeze_scene_branch:
        wrapper.set_tri_stream_trainable(False)
        print("[STAGE-B] Frozen tri-stream scene connector & all-16-layer cross-attention (training LoRA only).", flush=True)

    # Keep trainable adapter/LoRA weights strictly in fp32!
    trainable_named = wrapper.adapter_named_parameters(trainable_only=True)
    opt = build_scene_optimizer(
        trainable_named,
        kind=optimizer_kind,
        lr=args.lr,
        muon_lr=args.muon_lr if args.muon_lr > 0 else None,
        weight_decay=args.weight_decay,
        require_fp32=True,
    )
    print(f"[OPT] {json.dumps(opt.summary())}", flush=True)

    # Step-0 parity checks (s=0.0 MUST match bare trunk bit-exact!)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    probe_idx = list(val_indices[:2])
    pb_name = cache["buckets"][probe_idx[0]]
    pb = BUCKET_BY_NAME[pb_name]
    px0, pph, ppm, ptri = _slice_tri_batch(cache, [probe_idx[0]], device, dtype)
    pt_val = torch.tensor([0.5], device=device, dtype=torch.float32)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        wrapper.set_lora_scale(0.0)
        v_bare, _ = wrapper.base_dit(px0, pt_val, pb.grid_h, pb.grid_w, cond=pph, cond_valid_mask=ppm, find_enabled=False, scene_fusion_scale=0.0)
        wrapper.set_lora_scale(1.0)
        v_off = wrapper(px0, pt_val, pb.grid_h, pb.grid_w, cond=pph, cond_valid_mask=ppm, tri_batch=None, tri_scale=0.0, lora_scale=0.0)
        v_stage_a = wrapper(px0, pt_val, pb.grid_h, pb.grid_w, cond=pph, cond_valid_mask=ppm, tri_batch=ptri, tri_scale=1.0, lora_scale=0.0)
        v_on0 = wrapper(px0, pt_val, pb.grid_h, pb.grid_w, cond=pph, cond_valid_mask=ppm, tri_batch=ptri, tri_scale=1.0, lora_scale=1.0)
        bare_delta = float((v_off - v_bare).abs().max().item())
        birth_delta = float((v_stage_a - v_on0).abs().max().item()) if init_state is not None else float((v_off - v_on0).abs().max().item())
    print(f"[PARITY] Step-0 bare_delta={bare_delta:.3e} | birth_delta={birth_delta:.3e}", flush=True)
    if bare_delta > 1e-5 or birth_delta > 1e-6:
        raise RuntimeError(f"Parity violation: bare_delta={bare_delta}, birth_delta={birth_delta}")

    # Multi-aspect weighted BucketBatchSampler over train_indices
    tr_buckets = [cache["buckets"][i] for i in train_indices]
    tr_weights = [cache["repeat_weights"][i] for i in train_indices]
    sampler = BucketBatchSampler(tr_buckets, batch_size=args.batch_size, item_weights=tr_weights, seed=args.seed)
    drop_gen = torch.Generator().manual_seed(args.seed + 31337)

    null_h_1 = cache["null_h"].to(device=device, dtype=dtype).unsqueeze(0)
    null_m_1 = cache["null_m"].to(device=device, dtype=torch.bool).unsqueeze(0)
    wise_vis_scales = [float(x) for x in args.wise_ft_visual_scales.split(",") if x.strip()]

    t0 = time.perf_counter()
    running_v = 0.0
    n_log = 0
    history: List[Dict[str, Any]] = []
    trainable_params = [p for _, p in trainable_named]

    for step in range(1, args.steps + 1):
        wrapper.train()
        lr_mult = cosine_lr_scale(step - 1, args.steps, warmup_steps=args.warmup_steps, min_ratio=0.05)
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)

        bname, local_picks = sampler.sample_batch()
        global_picks = [train_indices[p] for p in local_picks]
        bucket = BUCKET_BY_NAME[bname]

        x0, ph, pm, tri = _slice_tri_batch(cache, global_picks, device, dtype)
        masked_tri, drop_primary = sample_more_or_less_conditioning_masks(tri, generator=drop_gen)

        B = x0.shape[0]
        nh = null_h_1.expand(B, -1, -1)
        nm = null_m_1.expand(B, -1)
        cond_in = torch.where(drop_primary[:, None, None], nh, ph)
        cond_m_in = torch.where(drop_primary[:, None], nm, pm)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            losses = wrapper.rectified_flow_loss(
                x0, bucket.grid_h, bucket.grid_w,
                cond=cond_in, cond_valid_mask=cond_m_in,
                tri_batch=masked_tri, tri_scale=1.0, lora_scale=1.0,
                grad_weight=args.grad_weight, x0_weight=args.x0_weight,
            )
            loss = losses["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()

        running_v += float(losses["v_loss"].item())
        n_log += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            el = time.perf_counter() - t0
            s_per_step = el / step
            eta = (args.steps - step) * s_per_step
            tel = wrapper.weight_telemetry()
            mean_v = running_v / max(n_log, 1)
            running_v = 0.0
            n_log = 0
            peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            print(
                f"  [STEP {step:5d}/{args.steps}] v_loss={mean_v:.4f} | lr_s={lr_mult:.3f} | "
                f"L_rms={tel.get('layer_rms_mean', 0.0):.5f} (min={tel.get('layer_rms_min', 0.0):.5f}) | "
                f"loraB={tel.get('lora_b_rms_mean', 0.0):.5f} | {s_per_step:.2f}s/st | "
                f"eta={eta/60:.1f}m | peak={peak_gb:.1f}GB",
                flush=True,
            )
            history.append({"step": step, "v_loss": round(mean_v, 5), "telemetry": tel, "s_per_step": round(s_per_step, 3)})

        if (args.save_every > 0 and step % args.save_every == 0) or step == args.steps:
            is_final = step == args.steps
            step_dir = run_dir / format_step_folder(step)
            ev = evaluate_wrapper(
                wrapper, cache, val_indices,
                mean_128=mean_128, std_128=std_128, device=device, use_bf16=use_bf16,
                out_samples_dir=step_dir / "samples",
                run_title=f"{exp_name} @ {format_step_folder(step)}",
                cfg_scale=args.cfg_scale,
                sample_steps=args.sample_steps if not args.smoke else 8,
                render_visuals=True,
                rows_per_bucket=2 if args.smoke else int(args.rows_per_bucket),
                wise_ft_visual_scales=wise_vis_scales if is_final and not args.smoke else (),
            )
            fp_after = wrapper.trunk_fingerprint()
            if fp_after != fp_before:
                raise RuntimeError(f"FROZEN TRUNK MUTATED! before={fp_before} after={fp_after}")

            metrics = {
                "experiment": exp_name,
                "model_slug": args.model_slug,
                "optimizer": optimizer_kind,
                "step": step,
                "total_steps": args.steps,
                "seed": args.seed,
                "base_repo": args.base_repo,
                "init_adapter_source": init_source,
                "freeze_scene_branch": bool(args.freeze_scene_branch),
                "trunk_fingerprint_verified": True,
                "birth_delta": birth_delta,
                "optimizer_summary": opt.summary(),
                "eval": ev,
                "history_tail": history[-10:],
            }
            cfg = wrapper.adapter_config(base_model_id=args.base_repo)
            cfg.update(
                {
                    "model_slug": args.model_slug,
                    "experiment": exp_name,
                    "step": step,
                    "optimizer": optimizer_kind,
                    "init_adapter_source": init_source,
                    "freeze_scene_branch": bool(args.freeze_scene_branch),
                }
            )
            bundle_info = save_adapter_bundle(step_dir, wrapper.extract_adapter_state_dict(), cfg, metrics)
            print(
                f"  [SAVED] {step_dir} ({bundle_info['bytes']/(1024**2):.1f} MB) | "
                f"val_more={ev['val_v_mse_by_mode'].get('more_all')} | "
                f"val_scene_only={ev['val_v_mse_by_mode'].get('scene_only')} | "
                f"val_wrong={ev['val_v_mse_by_mode'].get('wrong_scene')} | "
                f"L1(more_vs_wrong)={ev.get('pixel_l1_more_vs_wrong_scene')} | "
                f"sheets={len(ev.get('sample_sheets', []))}",
                flush=True,
            )

            if args.push_hf_repo and (not args.smoke):
                wf = ev.get("wise_ft_v_mse_by_scale", {})
                wf_note = f", WiSE={wf.get('0.5', 0):.5f}/{wf.get('1.0', 0):.5f}" if "0.5" in wf else ""
                url = upload_adapter_checkpoint(
                    step_dir,
                    model_slug=args.model_slug,
                    experiment=exp_name,
                    step=step,
                    repo_id=args.push_hf_repo,
                    index_row={
                        "optimizer": optimizer_kind,
                        "mode": mode_tag,
                        "val_v_mse": ev["val_v_mse_by_mode"].get("more_all"),
                        "layer_rms_mean": ev["weight_telemetry"].get("layer_rms_mean"),
                        "notes": (
                            f"L1_wrong={ev.get('pixel_l1_more_vs_wrong_scene', 0.0):.1f}, "
                            f"L1_scene={ev.get('pixel_l1_scene_only_vs_plain', 0.0):.1f}{wf_note}"
                        ),
                    },
                )
                print(f"  [HF-PUSHED] {url}", flush=True)

            if is_final:
                del wrapper, base_dit, opt
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return metrics

    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-aspect mega-liminal all-16-layer tri-stream + DiT LoRA ablation.")
    ap.add_argument("--base-repo", default="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007")
    ap.add_argument("--model-slug", default="unified-flow-dit-v1-280m")
    ap.add_argument("--experiment-prefix", default="mega_liminal")
    ap.add_argument("--experiment-suffix", default="", help="Optional suffix appended to experiment name (e.g. lr5e4).")
    ap.add_argument("--mega-repo", default="AbstractPhil/mega-liminal")
    ap.add_argument("--captions-jsonl", default="/workspace/datasets/mega_liminal_lucia9b/captions_lucia9b.jsonl")
    ap.add_argument("--local-raw-dir", default="/content/mega_liminal_raw")
    ap.add_argument("--local-cache", default="/content/cache/mega_liminal_tri_lucia2b.pt")
    ap.add_argument("--volume-cache-dir", default="/workspace/datasets/mega_liminal_lucia9b")
    ap.add_argument("--out-dir", default="/content/runs/liminal_ablation")
    ap.add_argument("--push-hf-repo", default="")
    ap.add_argument("--optimizers", default="adam,muon", help="Comma-separated: adam,muon,muon_adam_readout,adamw")
    ap.add_argument("--enable-tri-stream", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--connector-layers", type=int, default=3)
    ap.add_argument("--connector-mlp-ratio", type=float, default=2.0)
    ap.add_argument("--lora-rank", type=int, default=0, help="0 = pure all-16-layer tri-stream; >0 attaches FP32 DiT LoRA.")
    ap.add_argument("--lora-alpha", type=float, default=0.0, help="0 = alpha equal to rank.")
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--lora-include-find-attn", action="store_true")
    ap.add_argument("--init-adapter-dir", default="", help="Local Stage-A bundle dir to warm-start Stage B.")
    ap.add_argument("--init-adapter-hf", default="", help="HF Stage-A bundle '<repo_id>::<subpath>' to warm-start Stage B.")
    ap.add_argument("--freeze-scene-branch", action="store_true", help="Freeze loaded Stage-A scene branch during Stage-B LoRA.")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--muon-lr", type=float, default=0.0, help="0 = auto 3x lr under match_rms_adamw.")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--flow-shift", type=float, default=2.5)
    ap.add_argument("--grad-weight", type=float, default=0.15)
    ap.add_argument("--x0-weight", type=float, default=0.10)
    ap.add_argument("--cfg-scale", type=float, default=5.0)
    ap.add_argument("--sample-steps", type=int, default=25)
    ap.add_argument("--rows-per-bucket", type=int, default=4, help="Rows rendered per aspect bucket (renders ALL buckets >= 2 val items).")
    ap.add_argument("--wise-ft-visual-scales", default="", help="Optional extra WiSE-FT scales to render on landscape (e.g. '0.6').")
    ap.add_argument("--val-count", type=int, default=48)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--smoke", action="store_true", help="Fast live-GPU smoke gate (24 images, 20 steps).")
    args = ap.parse_args()

    if args.smoke:
        args.max_images = 24
        args.val_count = 6
        args.steps = 20
        args.save_every = 20
        args.log_every = 5
        args.batch_size = 4
        args.local_cache = "/content/cache/smoke_mega_liminal_tri_lucia2b.pt"
        args.volume_cache_dir = ""  # Never pollute production Global Volume cache with smoke cache!
        print("[SMOKE] Live GPU gate active: 24 images, 20 steps, isolated smoke cache.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device={device} | torch={torch.__version__} | base={args.base_repo}", flush=True)

    # Read exact latent mean/std from base DiT once before caching
    base_tmp, mean_128, std_128, _ = load_pretrained_base_dit(
        args.base_repo, flow_shift=args.flow_shift, fast_sdpa=False, device=torch.device("cpu")
    )
    del base_tmp
    gc.collect()

    vol_cache = (Path(args.volume_cache_dir) / "mega_liminal_tri_lucia2b.pt") if args.volume_cache_dir else None
    local_cache_p = Path(args.local_cache)
    cache: Optional[Dict[str, Any]] = None
    if (not args.smoke) and (not local_cache_p.exists()) and vol_cache is not None and vol_cache.exists():
        local_cache_p.parent.mkdir(parents=True, exist_ok=True)
        print(f"[CACHE-FAST] Staging existing tri_v1 cache from Global Volume {vol_cache} -> {local_cache_p}", flush=True)
        shutil.copyfile(vol_cache, local_cache_p)
    if (not args.smoke) and local_cache_p.exists():
        cand = torch.load(local_cache_p, map_location="cpu", weights_only=False)
        if cand.get("cache_version") == "tri_v1" and int(cand.get("num_items", 0)) > 0:
            if args.max_images <= 0 or int(cand["num_items"]) == args.max_images:
                cache = cand
                print(f"[CACHE-FAST] Loaded {cache['num_items']} cached items directly from {local_cache_p} (skipped raw image download!)", flush=True)

    if cache is None:
        cap_path = Path(args.captions_jsonl) if args.captions_jsonl else None
        records = _load_caption_records(
            cap_path,
            mega_repo=args.mega_repo,
            local_raw_dir=Path(args.local_raw_dir),
            drop_watermarks=True,
            max_images=args.max_images,
            allow_fallback_captions=args.smoke,
        )
        cache = build_or_load_tri_cache(
            records,
            local_cache_path=local_cache_p,
            volume_cache_path=vol_cache,
            mean_128=mean_128,
            std_128=std_128,
            device=device,
        )

    # Deterministic stratified split guaranteeing EVERY bucket with >= 4 items puts >= 2 items in val
    N = int(cache["num_items"])
    rng = np.random.default_rng(args.seed)
    by_b: Dict[str, List[int]] = {}
    for i, b in enumerate(cache["buckets"]):
        by_b.setdefault(b, []).append(i)
    val_set: set[int] = set()
    for b, idxs in sorted(by_b.items()):
        perm = rng.permutation(idxs).tolist()
        k_val = max(2, int(round(len(perm) * (args.val_count / max(N, 1))))) if len(perm) >= 4 else 0
        for idx in perm[:k_val]:
            val_set.add(idx)
    if len(val_set) < 2 and N >= 4:
        for idx in rng.permutation(N).tolist()[: min(max(2, args.val_count), N // 3)]:
            val_set.add(idx)
    val_indices = sorted(val_set)
    train_indices = [i for i in range(N) if i not in val_set]
    val_bucket_counts = {b: sum(1 for i in val_indices if cache["buckets"][i] == b) for b in sorted(by_b.keys())}
    print(f"[SPLIT] train={len(train_indices)} | val={len(val_indices)} across {len(by_b)} buckets: {val_bucket_counts}", flush=True)

    opt_kinds = [k.strip().lower() for k in args.optimizers.split(",") if k.strip()]
    summary: Dict[str, Any] = {}
    for kind in opt_kinds:
        summary[kind] = run_one_arm(
            optimizer_kind=kind,
            args=args,
            cache=cache,
            train_indices=train_indices,
            val_indices=val_indices,
            mean_128=mean_128,
            std_128=std_128,
            device=device,
        )

    out_sum = Path(args.out_dir) / ("smoke_summary.json" if args.smoke else "ablation_summary.json")
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE] Summary written -> {out_sum}", flush=True)


if __name__ == "__main__":
    main()
