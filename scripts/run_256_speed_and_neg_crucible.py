#!/usr/bin/env python3
"""GPU Speed Benchmark Matrix + 256x256 3-Arm Negative-Prompting Crucible (`chicken-run`).

Two-phase empirical verification gate before resuming `edit_v2_768px` or scaling Core v2 to `1024px`:

Phase A — Real Blackwell GPU Speed & Numerical Parity Matrix (`706M` Whole-Piece UnifiedFlowDiT):
  1. Training throughput (`s/step`, `samples/sec`, peak `VRAM GB`) across `256px`, `768px`,
     `1024px`, and `768px Dual-Frame Scene Edit`, stepping cleanly from:
       - `M0_legacy`: eager, all-24 ckpt, flat sync, legacy non-fast bridge/scene/find SDPA, per-ga `.item()`
       - `M1_fast_sdpa_zerosync`: full `set_fast_sdpa(True)` + branchless organs + `_foreach` pHEMA + zero-sync
       - `M2_selective_overlap`: `M1` + selective ckpt (`off` or `every=2`) + `AsyncBucketedGradSync`
       - `M3_compiled`: `M2` + in-place `compile_dit_modules(dynamic=True)`
       - `M4_compiled_fp8`: `M3` + `configure_fp8_interior_blocks(recipe="tensorwise")` (if `torchao` available)
       - `M5_1024_patchmask30`: `M3`/`M4` + `30%` MicroDiT spatial patch-masking (`4,096 -> 2,867` tokens)
  2. Mandatory 25-step BF16 vs FP8 loss-curve parity gate on identical `stage_256px` weights & batches.
  3. Inference latency (`sec/img`) at `768x768` & `1024x1024` (`B=1` & `B=4`):
       - `I0_legacy_midpoint25` (serial uncached `100` forwards)
       - `I1_cached_batched_midpoint25` (exact `StaticConditioningCache` + batched CFG + max_abs_diff check)
       - `I2_dpm2m18_interval_2branch` (`18`-step 1-NFE `dpm2m` + `Interval-CFG [0.15, 0.88]`)
       - `I3_dpm2m18_interval_3branch_apg` (decoupled `pos+uncond+neg` + `APG` + `CFG-Zero*` + `Interval`)
       - `I4_compiled_dpm2m18` (compiled `dit.blocks` + `I2` & `I3`)

Phase B — 256x256 3-Arm Negative-Prompting Crucible (Warm-started from pure-Apache `stage_256px`):
  - Reuses ONE balanced `~16k`-row multi-domain pure-Apache cache (`256px`) with pre-encoded:
      * Clean prompt (`nat_cond`), Lucia SceneDoc (`sec_*`), 3D undertones (`u_l0`, `u_l2`, `cm_l2`)
      * Verified-absent `avoid:` prompt (`avoid_cond`, regex-verified against dataset + prompt + SceneDoc)
      * Strictly isolated synthetic quality-defect anchor pool (`defect_latents`, `defect_cond`) — 0% exposure on clean arms!
  - Trains 3 matched-seed arms (`1,500` steps, `B_eff=128`, `lr=8e-5`, `logit_normal`, compiled):
      * `Arm 0 (control)`: standard `10%` blank uncond only (evaluated as `0a Naive` AND `0b APG+Zero*+Interval`)
      * `Arm 1 (clean_avoid)`: `10%` blank uncond + `20%` verified-absent clean `avoid:` (0% degraded pixels)
      * `Arm 2 (avoid_defect2pct)`: `Arm 1` + `2%` strictly isolated quality-defect anchor
  - Generates matched-seed `N1`–`N6` visual contact sheets + quantitative metrics JSON and uploads to HF!
"""
from __future__ import annotations

import argparse
import collections
import gc
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch as st
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    PostHocEMA,
    UnifiedFlowDiT,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    configure_fp8_interior_blocks,
)
from geofractal.model.unified_flow_dit.imprint_3d import UNDERTONE_CHANNELS  # noqa: E402
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    PROVENANCE_TO_ID,
    format_avoid_prompt,
    parse_lucia_document,
    render_with_section_spans,
)
from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    APACHE_BASE_DATASETS,
    MAX_CLUSTERS,
    MAX_DOC_TOKENS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    SOURCE_TO_INT,
    STAGE_BUCKETS,
    _ParquetImageReader,
    _expand_32_to_128,
    _normalize_flux2_latents,
    stage_apache_base_manifest,
)
from lucia_flow_exp.chicken_run.scene_edit import DualFrameSceneEditDiT  # noqa: E402
from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import compute_depth_gauges, compute_laplacian_sharpness  # noqa: E402
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import train_chicken_run_apache_ddp as td  # noqa: E402

DEFAULT_INIT_CKPT = "AbstractPhil/lucia-diffusion-chicken-run::stages/stage_256px/chicken_run_apache_706m_stage256_phema_g8.safetensors"
DEFAULT_HF_REPO = "AbstractPhil/lucia-diffusion-chicken-run"
DEFAULT_VOLUME_DIR = "/workspace/datasets/commercial_highres_v1"

# --------------------------------------------------------------------------- Verified-Absent Avoid Miner & Defect Synth

_STYLE_DOMAIN_TERMS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("anime", ("anime", "manga", "cel-shaded", "cel shaded", "chibi", "waifu", "ghibli", "vtuber")),
    ("cartoon", ("cartoon", "comic", "toon", "storybook", "caricature", "animated", "vector", "whimsical")),
    ("illustration", ("illustration", "illustrated", "drawing", "drawn", "painting", "painted", "watercolor", "sketch", "digital art", "artwork", "concept art")),
    ("3d render", ("3d", "render", "cgi", "blender", "octane", "unreal", "claymation", "clay", "plasticine", "figurine", "low-poly", "isometric")),
    ("claymation", ("clay", "claymation", "stop-motion", "stop motion", "plasticine", "playdoh", "figurine", "diorama")),
    ("oil painting", ("oil painting", "brushstroke", "canvas", "impressionist", "impasto", "watercolor", "acrylic", "gouache")),
    ("sketch", ("sketch", "pencil", "charcoal", "ink", "lineart", "line art", "monochrome", "doodle")),
    ("photorealistic photograph", ("photo", "photograph", "photoreal", "dslr", "camera", "lens", "bokeh", "35mm", "85mm", "editorial", "candid", "portrait photo", "real-life")),
    ("black and white", ("black and white", "black-and-white", "monochrome", "grayscale", "sepia", "b&w")),
)

_OBJ_ATTR_TERMS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("glasses", ("glass", "glasses", "eyeglass", "spectacle", "sunglass", "goggle", "monocle")),
    ("sunglasses", ("sunglass", "shades", "glasses", "eyewear", "visor")),
    ("beard", ("beard", "bearded", "mustache", "moustache", "goatee", "stubble", "whisker", "facial hair")),
    ("hat", ("hat", "cap", "beanie", "beret", "helmet", "hood", "fedora", "sombrero", "headwear", "bonnet", "crown", "tiara")),
    ("coffee mug", ("coffee", "mug", "cup", "teacup", "espresso", "latte", "cappuccino", "teapot", "drink", "beverage")),
    ("laptop", ("laptop", "computer", "notebook", "macbook", "keyboard", "screen", "monitor", "tablet", "desk")),
    ("umbrella", ("umbrella", "parasol", "rain")),
    ("snow", ("snow", "snowy", "winter", "blizzard", "frost", "ice", "icy", "glacier")),
    ("rain", ("rain", "rainy", "wet", "puddle", "storm", "drizzle", "umbrella")),
    ("night", ("night", "nighttime", "dark", "midnight", "star", "moon", "moonlight", "evening", "twilight", "neon", "dusk", "nocturnal")),
    ("sunset", ("sunset", "sunrise", "golden hour", "orange", "amber", "dusk", "dawn", "twilight", "warm glow")),
    ("dog", ("dog", "puppy", "hound", "canine", "retriever", "terrier", "poodle", "corgi", "bulldog", "wolf", "fox")),
    ("cat", ("cat", "kitten", "feline", "tabby", "lion", "tiger", "panther")),
    ("car", ("car", "vehicle", "sedan", "suv", "truck", "van", "bus", "taxi", "automobile", "traffic", "road")),
    ("indoors", ("indoor", "inside", "room", "interior", "kitchen", "bedroom", "studio", "hall", "office", "library", "cafe", "wall", "ceiling", "floor", "table", "chair", "couch", "sofa")),
    ("outdoors", ("outdoor", "outside", "sky", "cloud", "sun", "tree", "forest", "mountain", "beach", "ocean", "sea", "street", "park", "garden", "field", "grass", "river", "lake", "landscape")),
    ("white border frame", ("border", "frame", "margin", "polaroid", "collage", "poster", "card", "split")),
    ("text watermark", ("text", "letter", "word", "sign", "logo", "watermark", "label", "caption", "title", "book", "newspaper")),
)

_PHOTO_DATASETS = frozenset({"pd12m_highres", "pd12m_modern_w2", "flickr2k_apache", "apache_v11_stilllife", "apache_v11_hands_anatomy", "apache_v11_diverse_portraits", "qwen_deepfashion_fused"})
_ILLUST_DATASETS = frozenset({"apache_v11_anime_storybook", "qwen_synth_characters_fused"})


def mine_verified_absent_terms(dataset: str, prompt: str, doc_text: str, rng: random.Random, k_min: int = 3, k_max: int = 5) -> List[str]:
    """Mine 3-5 guaranteed-absent style/object/lighting terms strictly checked against prompt + SceneDoc."""
    blob = f" {prompt or ''} {doc_text or ''} ".lower()

    def _present(syns: Tuple[str, ...]) -> bool:
        for s in syns:
            if re.search(r"\b" + re.escape(s), blob):
                return True
        return False

    style_cands: List[str] = []
    for term, syns in _STYLE_DOMAIN_TERMS:
        if _present(syns):
            continue
        # Prioritize strong cross-domain contrasts (photo vs anime/cartoon/3d, illust vs photo)
        if dataset in _PHOTO_DATASETS and term == "photorealistic photograph":
            continue
        if dataset in _ILLUST_DATASETS and term in ("anime", "cartoon", "illustration"):
            continue
        style_cands.append(term)

    obj_cands: List[str] = [term for term, syns in _OBJ_ATTR_TERMS if not _present(syns)]

    picked: List[str] = []
    # Always try to pick 1-2 cross-style exclusions + 2-3 object/lighting exclusions
    n_style = min(len(style_cands), rng.randint(1, 2))
    if n_style > 0:
        picked.extend(rng.sample(style_cands, n_style))
    k_tot = rng.randint(k_min, k_max)
    n_obj = min(len(obj_cands), max(1, k_tot - len(picked)))
    if n_obj > 0:
        picked.extend(rng.sample(obj_cands, n_obj))
    if not picked:
        picked = ["white border frame", "text watermark", "black and white"]
    rng.shuffle(picked)
    return picked[:k_max]


def synthesize_quality_defect(pil_im: Image.Image, rng: random.Random) -> Tuple[Image.Image, str]:
    """Synthesize a genuine, realistic image degradation paired exclusively with its exact defect prompt."""
    kind = rng.choice(["blur", "oversat", "washed", "jpeg", "border", "noisy"])
    im = pil_im.convert("RGB")
    W, H = im.size
    if kind == "blur":
        rad = rng.uniform(3.2, 5.4)
        out = im.filter(ImageFilter.GaussianBlur(radius=rad))
        txt = "blurry, out of focus, heavy blur, soft unfocused low detail photograph"
    elif kind == "oversat":
        out = ImageEnhance.Color(im).enhance(rng.uniform(2.8, 3.8))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(1.45, 1.85))
        txt = "oversaturated, neon color frying, garish clipped saturation, harsh over-contrasted image"
    elif kind == "washed":
        out = ImageEnhance.Color(im).enhance(rng.uniform(0.18, 0.35))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.32, 0.48))
        arr = np.asarray(out, dtype=np.float32)
        arr = np.clip(arr * 0.72 + 64.0, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)
        txt = "washed out, flat low contrast, dull hazy faded foggy image"
    elif kind == "jpeg":
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(4, 8))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        txt = "heavy jpeg artifacts, blocky compression distortion, pixelated low quality image"
    elif kind == "border":
        m = max(14, int(round(min(W, H) * rng.uniform(0.10, 0.16))))
        inner = im.resize((max(16, W - 2 * m), max(16, H - 2 * m)), Image.BICUBIC)
        bg_col = (248, 248, 248) if rng.random() < 0.75 else (12, 12, 12)
        out = Image.new("RGB", (W, H), bg_col)
        out.paste(inner, (m, m))
        txt = "white frame border, thick photo border margin, picture frame around image"
    else:
        arr = np.asarray(im, dtype=np.float32)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        noise = np_rng.normal(0.0, rng.uniform(38.0, 58.0), size=arr.shape).astype(np.float32)
        out = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
        txt = "heavy digital noise, grainy static artifacts, corrupted noisy low quality image"
    return out, txt


# --------------------------------------------------------------------------- Helpers

def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_dynamo() -> None:
    try:
        torch._dynamo.reset()
    except Exception:
        pass


def _trim_for_avoid(text: str, max_chars: int = 360) -> str:
    """Trim long captions cleanly so the appended `avoid:` suffix always stays well inside MAX_SEQ_LEN=128."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    for sep in (". ", "; ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= max_chars // 2:
            return cut[:idx].strip()
    return cut.strip()


def _set_legacy_fast_sdpa_bug(dit: UnifiedFlowDiT) -> None:
    """Emulate pre-01d5e9a bug where only FlowDiTBlock self-attn got fast_sdpa while bridge/scene/find ran fp32."""
    dit.set_fast_sdpa(True)
    for blk in dit.blocks:
        if blk.find_attn is not None:
            blk.find_attn.fast_sdpa = False
    if dit.cond_bridge is not None:
        dit.cond_bridge.set_fast_sdpa(False)
    if dit.scene_encoder is not None:
        dit.scene_encoder.set_fast_sdpa(False)
    for sc in dit.scene_conditioners.values():
        sc.fast_sdpa = False


def _pil_from_norm_latent(
    vae: Any,
    z_norm: torch.Tensor,
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
    device: torch.device,
) -> List[Image.Image]:
    out: List[Image.Image] = []
    m = mean_32.to(device=device, dtype=torch.float32).view(1, 32, 1, 1)
    s = std_32.to(device=device, dtype=torch.float32).view(1, 32, 1, 1)
    for i in range(z_norm.shape[0]):
        zr = z_norm[i : i + 1].to(device=device, dtype=torch.float32) * s + m
        with torch.no_grad():
            rgb = vae.decode(zr).sample[0]
        arr = ((rgb.float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        out.append(Image.fromarray(arr))
    return out


def _image_stats(im: Image.Image) -> Dict[str, float]:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    sharp = float(compute_laplacian_sharpness(im))
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    clip_hi = float((arr > 0.98).mean())
    clip_lo = float((arr < 0.02).mean())
    warm_cool = float((arr[:, :, 0] - arr[:, :, 2]).mean())
    # Border strip flatness check (top/bottom/left/right 8px std)
    b = 8
    border_px = np.concatenate([arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3), arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)], axis=0)
    border_std = float(border_px.std())
    return {
        "sharp": round(sharp, 5),
        "sat_mean": round(float(sat.mean()), 4),
        "clip_frac": round(clip_hi + clip_lo, 4),
        "warm_cool": round(warm_cool, 4),
        "border_std": round(border_std, 4),
        "luma_mean": round(float(arr.mean()), 4),
    }


def _make_labeled_grid(
    rows: Sequence[Sequence[Tuple[Image.Image, str]]],
    title: str,
    subtitle: str = "",
    tile_size: int = 256,
) -> Image.Image:
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    pad = 8
    lbl_h = 28
    hdr_h = 52 if subtitle else 34
    W = pad + n_cols * (tile_size + pad)
    H = hdr_h + pad + n_rows * (tile_size + lbl_h + pad)
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(242, 246, 252))
    if subtitle:
        draw.text((pad, 28), subtitle, fill=(170, 182, 200))
    for ri, row in enumerate(rows):
        y0 = hdr_h + pad + ri * (tile_size + lbl_h + pad)
        for ci, (im, lbl) in enumerate(row):
            x0 = pad + ci * (tile_size + pad)
            tile = ImageOps.contain(im.convert("RGB"), (tile_size, tile_size))
            ox = x0 + (tile_size - tile.width) // 2
            oy = y0 + (tile_size - tile.height) // 2
            canvas.paste(tile, (ox, oy))
            lines = str(lbl).split("\n")[:2]
            for li, line in enumerate(lines):
                draw.text((x0 + 2, y0 + tile_size + 2 + li * 12), line[:42], fill=(210, 218, 232))
    return canvas


def _hf_upload_files(repo_id: str, stage_tag: str, pairs: Sequence[Tuple[Path, str]], token: str) -> None:
    if not token:
        return
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    for local_p, rel_name in pairs:
        if local_p.is_file():
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=f"stages/{stage_tag}/{rel_name}",
                repo_id=repo_id,
                repo_type="model",
            )


# --------------------------------------------------------------------------- PHASE A: GPU SPEED & PARITY BENCHMARK

def _make_synth_train_inputs(
    B: int, lat_h: int, lat_w: int, device: torch.device, seed: int = 1234, is_edit: bool = False
) -> Dict[str, Any]:
    g = torch.Generator(device=device).manual_seed(seed)
    gh, gw = lat_h // 2, lat_w // 2
    x0 = torch.randn((B, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)
    eps = torch.randn((B, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)
    t = torch.sigmoid(torch.randn((B,), generator=g, device=device, dtype=torch.float32)).clamp(0.02, 0.98)
    xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
    v_tgt = eps - x0
    x_tok, _, _ = _patchify_4d(xt, 2)
    v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)
    cond = torch.randn((B, 64, 2048), generator=g, device=device, dtype=torch.bfloat16)
    cmask = torch.ones((B, 64), device=device, dtype=torch.bool)
    sec_embs = torch.randn((B, 10, 2048), generator=g, device=device, dtype=torch.bfloat16)
    sec_roles = torch.arange(10, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
    sec_facets = (sec_roles % 5).long()
    sec_provs = torch.ones((B, 10), device=device, dtype=torch.long)
    sec_valid = torch.ones((B, 10), device=device, dtype=torch.bool)
    facet_only = torch.zeros((B,), device=device, dtype=torch.bool)
    u_in = torch.randn((B, UNDERTONE_CHANNELS, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)
    u_gt = torch.randn((B, UNDERTONE_CHANNELS, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)
    cm_l2 = torch.randint(0, MAX_CLUSTERS + 1, (B, gh * gw), generator=g, device=device, dtype=torch.long)
    loose = torch.full((B,), 0.5, device=device, dtype=torch.float32)
    active = torch.ones((B,), device=device, dtype=torch.float32)
    out = dict(
        gh=gh, gw=gw, t=t, x_tok=x_tok, v_tgt_tok=v_tgt_tok,
        cond=cond, cmask=cmask, sec_embs=sec_embs, sec_roles=sec_roles,
        sec_facets=sec_facets, sec_provs=sec_provs, sec_valid=sec_valid,
        facet_only=facet_only, u_in=u_in, u_gt=u_gt, cm_l2=cm_l2, loose=loose, active=active,
    )
    if is_edit:
        z_src = torch.randn((B, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)
        x_ref, _, _ = _patchify_4d(z_src, 2)
        out["x_ref"] = x_ref
        out["ref_active"] = torch.ones((B,), device=device, dtype=torch.float32)
        out["camera_vec"] = torch.zeros((B, 5), device=device, dtype=torch.float32)
        out["camera_active"] = torch.ones((B,), device=device, dtype=torch.float32)
    return out


def _bench_train_config(
    *,
    label: str,
    lat_h: int,
    lat_w: int,
    micro_batch: int,
    grad_accum: int,
    rank: int,
    world: int,
    device: torch.device,
    is_edit: bool = False,
    legacy_mode: bool = False,
    grad_ckpt: bool = True,
    grad_ckpt_every: int = 1,
    grad_sync_mode: str = "overlap",
    do_compile: bool = False,
    fp8_recipe: str = "none",
    patch_mask_ratio: float = 0.0,
    warmup_steps: int = 3,
    timed_steps: int = 8,
) -> Dict[str, Any]:
    """Benchmark a single training config cleanly across all DDP ranks and return telemetry dict."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if dist.is_initialized():
        dist.barrier()

    syncer: Any = None
    try:
        dit = td.build_chicken_run_dit("706m", flow_shift=3.1, fast_sdpa=True, device=device)
        if legacy_mode:
            _set_legacy_fast_sdpa_bug(dit)
        fp8_count = 0
        if fp8_recipe != "none":
            fp8_count = configure_fp8_interior_blocks(dit, recipe=fp8_recipe)

        model: Any = DualFrameSceneEditDiT(dit).to(device) if is_edit else dit
        core_dit = model.dit if is_edit else model
        for p in model.parameters():
            p.requires_grad_(True)
        all_params = list(model.parameters())

        groups, _ = build_core_imprint3d_param_groups(
            core_dit, trunk_lr=1e-4, imprint3d_lr=1e-4, scene_lr=1e-4, coop_lr=1e-4,
            train_find_gain=True, muon_lr_ratio=3.0, weight_decay=0.01,
        )
        if is_edit:
            groups.append({"name": "edit_organ", "params": list(model.edit_organ.parameters()), "lr": 1e-4, "weight_decay": 0.0, "muon": False})
        opt = ab.DifferentialMuonAdamOptimizer(groups)
        if grad_sync_mode == "overlap":
            syncer: Any = td.AsyncBucketedGradSync(all_params, core_dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
        else:
            syncer = td.FlatFp32GradSync(all_params, device=device, sync_dtype="fp32")
        # Keep pHEMA symmetric across all ranks during benchmarks so Rank 0 can never hit an asymmetric OOM!
        phema = PostHocEMA(model, gammas=(8.0, 16.0))

        model.train()
        core_dit.set_gradient_checkpointing(bool(grad_ckpt), every=max(1, int(grad_ckpt_every)))
        if do_compile:
            td.compile_dit_modules(core_dit, dynamic=True, mode="default")

        batch = _make_synth_train_inputs(micro_batch, lat_h, lat_w, device, seed=2026 + rank, is_edit=is_edit)
        gh, gw = batch["gh"], batch["gw"]
        full_n = gh * gw
        n_keep = max(16, (int(round(full_n * (1.0 - patch_mask_ratio))) // 16) * 16) if patch_mask_ratio > 0.0 else full_n
        tok_idx = torch.arange(n_keep, device=device, dtype=torch.long) if n_keep < full_n else None

        def _one_step(step_i: int) -> None:
            opt.zero_grad(set_to_none=True)
            for ga in range(grad_accum):
                x_tok = batch["x_tok"][:, tok_idx] if tok_idx is not None else batch["x_tok"]
                vt_tok = batch["v_tgt_tok"][:, tok_idx] if tok_idx is not None else batch["v_tgt_tok"]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    sc_enc = core_dit.scene_encoder(
                        batch["sec_embs"], batch["sec_roles"], batch["sec_facets"],
                        batch["sec_provs"], batch["sec_valid"], facet_only_mask=batch["facet_only"],
                    )
                    if is_edit:
                        vp, pred_3d = model.forward_edit(
                            x_tok, batch["t"], gh, gw,
                            x_ref=batch["x_ref"], ref_active=batch["ref_active"],
                            camera_vec=batch["camera_vec"], camera_active=batch["camera_active"],
                            cond=batch["cond"], cond_valid_mask=batch["cmask"],
                            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                            scene_global=sc_enc.scene_global, scene_scale=1.0,
                            return_imprint3d_pred=True,
                        )
                    else:
                        vp, pred_3d, _ = core_dit.forward_with_imprint3d(
                            x_tok, batch["t"], gh, gw,
                            cond=batch["cond"], cond_valid_mask=batch["cmask"],
                            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                            scene_global=sc_enc.scene_global, scene_scale=1.0,
                            imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                            imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_l2"],
                            scene_blob_coop_scale=1.0, return_imprint3d_pred=(tok_idx is None),
                            return_imprint3d_writes=False, token_indices=tok_idx,
                        )
                lf, lv, lg = td.compute_weighted_highres_flow_loss(
                    vp, vt_tok, batch["t"], gh, gw, grad_weight=(0.0 if tok_idx is not None else 0.10)
                )
                if pred_3d is not None:
                    l3 = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
                    loss = (lf + 0.08 * l3) / float(grad_accum)
                else:
                    l3 = lv.new_zeros(())
                    loss = lf / float(grad_accum)
                if legacy_mode:
                    # Emulate legacy 4x per-ga CUDA stream syncs
                    _ = bool(torch.isfinite(loss).item())
                    _ = float(lv.item()) + float(lg.item()) + float(l3.item())
                if ga == grad_accum - 1 and isinstance(syncer, td.AsyncBucketedGradSync):
                    syncer.prepare_final_backward()
                loss.backward()
            syncer.sync()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            opt.step()
            if phema is not None:
                if legacy_mode:
                    # Emulate legacy Python per-tensor loop EMA update
                    with torch.no_grad():
                        for g_val, sh in phema.shadows.items():
                            for k, p in model.named_parameters():
                                if k in sh:
                                    sh[k].mul_(0.995).add_(p.detach().float(), alpha=0.005)
                else:
                    phema.update(model)

        t_w0 = time.monotonic()
        for wi in range(warmup_steps):
            _one_step(wi)
        _sync_cuda(device)
        compile_warmup_s = time.monotonic() - t_w0

        if dist.is_initialized():
            dist.barrier()
        _sync_cuda(device)
        t0 = time.monotonic()
        for ti in range(timed_steps):
            _one_step(warmup_steps + ti)
        _sync_cuda(device)
        if dist.is_initialized():
            dist.barrier()
        wall_s = time.monotonic() - t0

        sec_per_step = wall_s / max(1, timed_steps)
        eff_b = micro_batch * grad_accum * world
        vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        res = {
            "label": label,
            "ok": True,
            "res_px": f"{lat_w*8}x{lat_h*8}",
            "is_edit": is_edit,
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "world": world,
            "B_eff": eff_b,
            "grad_ckpt": grad_ckpt,
            "grad_ckpt_every": grad_ckpt_every,
            "grad_sync_mode": grad_sync_mode,
            "compile": do_compile,
            "fp8_recipe": fp8_recipe,
            "fp8_layers": fp8_count,
            "patch_mask_ratio": patch_mask_ratio,
            "warmup_sec": round(compile_warmup_s, 2),
            "sec_per_step": round(sec_per_step, 4),
            "samples_per_sec": round(eff_b / max(sec_per_step, 1e-6), 2),
            "max_vram_gb": round(vram_gb, 2),
        }
        return res
    except Exception as e:
        return {"label": label, "ok": False, "error": f"{type(e).__name__}: {str(e)[:260]}"}
    finally:
        if syncer is not None and hasattr(syncer, "close"):
            syncer.close()
        if do_compile:
            _reset_dynamo()


def run_phase_a_benchmarks(
    *,
    init_ckpt: str,
    hf_token: str,
    out_dir: Path,
    rank: int,
    world: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run Phase A training matrix, 25-step FP8 parity gate, and 768/1024 inference matrix."""
    if rank == 0:
        print("\n" + "=" * 78 + "\n=== PHASE A: BLACKWELL GPU SPEED & NUMERICAL PARITY BENCHMARK MATRIX ===\n" + "=" * 78, flush=True)

    has_torchao = False
    try:
        import torchao.float8  # noqa: F401
        has_torchao = True
    except Exception:
        has_torchao = False
    if rank == 0:
        print(f"  [ENV] torch={torch.__version__} | cuda={torch.version.cuda} | gpu={torch.cuda.get_device_name(device)} | torchao.float8={has_torchao}", flush=True)

    # 1. Training Speed Matrix across 256px, 768px, 1024px, and 768px Edit
    train_specs: List[Dict[str, Any]] = [
        # --- 256x256 (B_eff=128 on 4 GPUs: MB=32, GA=1) ---
        dict(label="256_M0_legacy", lat_h=32, lat_w=32, micro_batch=32, grad_accum=1, legacy_mode=True, grad_ckpt=True, grad_ckpt_every=1, grad_sync_mode="flat", do_compile=False),
        dict(label="256_M1_fast_zerosync", lat_h=32, lat_w=32, micro_batch=32, grad_accum=1, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=1, grad_sync_mode="flat", do_compile=False),
        dict(label="256_M2_nockpt_overlap", lat_h=32, lat_w=32, micro_batch=32, grad_accum=1, legacy_mode=False, grad_ckpt=False, grad_ckpt_every=1, grad_sync_mode="overlap", do_compile=False),
        dict(label="256_M3_compiled", lat_h=32, lat_w=32, micro_batch=32, grad_accum=1, legacy_mode=False, grad_ckpt=False, grad_ckpt_every=1, grad_sync_mode="overlap", do_compile=True),
        # --- 768x768 (B_eff=64 on 4 GPUs: MB=8, GA=2) ---
        dict(label="768_M0_legacy", lat_h=96, lat_w=96, micro_batch=8, grad_accum=2, legacy_mode=True, grad_ckpt=True, grad_ckpt_every=1, grad_sync_mode="flat", do_compile=False),
        dict(label="768_M1_fast_zerosync", lat_h=96, lat_w=96, micro_batch=8, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=1, grad_sync_mode="flat", do_compile=False),
        dict(label="768_M2_selckpt2_overlap", lat_h=96, lat_w=96, micro_batch=8, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=False),
        dict(label="768_M2b_nockpt_overlap", lat_h=96, lat_w=96, micro_batch=8, grad_accum=2, legacy_mode=False, grad_ckpt=False, grad_ckpt_every=1, grad_sync_mode="overlap", do_compile=False),
        dict(label="768_M3_compiled_nockpt", lat_h=96, lat_w=96, micro_batch=8, grad_accum=2, legacy_mode=False, grad_ckpt=False, grad_ckpt_every=1, grad_sync_mode="overlap", do_compile=True),
        # --- 1024x1024 (B_eff=32 on 4 GPUs: MB=4, GA=2) ---
        dict(label="1024_M0_legacy", lat_h=128, lat_w=128, micro_batch=4, grad_accum=2, legacy_mode=True, grad_ckpt=True, grad_ckpt_every=1, grad_sync_mode="flat", do_compile=False),
        dict(label="1024_M2_selckpt2_overlap", lat_h=128, lat_w=128, micro_batch=4, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=False),
        dict(label="1024_M3_compiled_selckpt2", lat_h=128, lat_w=128, micro_batch=4, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=True),
        dict(label="1024_M5_compiled_patchmask30", lat_h=128, lat_w=128, micro_batch=4, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=True, patch_mask_ratio=0.30),
        # --- 768x768 Dual-Frame Scene Edit (B_eff=32 on 4 GPUs: MB=2, GA=4 — matches edit_v2_768px VRAM envelope!) ---
        dict(label="edit768_M0_legacy", lat_h=96, lat_w=96, micro_batch=2, grad_accum=4, is_edit=True, legacy_mode=True, grad_ckpt=True, grad_ckpt_every=1, grad_sync_mode="flat", do_compile=False),
        dict(label="edit768_M2_selckpt2_overlap", lat_h=96, lat_w=96, micro_batch=2, grad_accum=4, is_edit=True, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=False),
        dict(label="edit768_M3_compiled_selckpt2", lat_h=96, lat_w=96, micro_batch=2, grad_accum=4, is_edit=True, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=True),
    ]
    if has_torchao:
        train_specs.extend([
            dict(label="256_M4_compiled_fp8", lat_h=32, lat_w=32, micro_batch=32, grad_accum=1, legacy_mode=False, grad_ckpt=False, grad_ckpt_every=1, grad_sync_mode="overlap", do_compile=True, fp8_recipe="tensorwise"),
            dict(label="768_M4_compiled_fp8", lat_h=96, lat_w=96, micro_batch=8, grad_accum=2, legacy_mode=False, grad_ckpt=False, grad_ckpt_every=1, grad_sync_mode="overlap", do_compile=True, fp8_recipe="tensorwise"),
            dict(label="1024_M4_compiled_fp8", lat_h=128, lat_w=128, micro_batch=4, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=True, fp8_recipe="tensorwise"),
            dict(label="1024_M5b_compiled_fp8_pm30", lat_h=128, lat_w=128, micro_batch=4, grad_accum=2, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=True, fp8_recipe="tensorwise", patch_mask_ratio=0.30),
            dict(label="edit768_M4_compiled_fp8", lat_h=96, lat_w=96, micro_batch=2, grad_accum=4, is_edit=True, legacy_mode=False, grad_ckpt=True, grad_ckpt_every=2, grad_sync_mode="overlap", do_compile=True, fp8_recipe="tensorwise"),
        ])

    train_results: List[Dict[str, Any]] = []
    for sp in train_specs:
        r = _bench_train_config(rank=rank, world=world, device=device, **sp)
        # Reclaim outside `_bench_train_config` frame so even exception tracebacks are 100% freed!
        _reset_dynamo()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()
        res_mem_gb = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        if r["ok"]:
            r["post_cleanup_vram_gb"] = round(res_mem_gb, 3)
        train_results.append(r)
        if rank == 0:
            if r["ok"]:
                print(
                    f"  [TRAIN {r['label']:30s}] {r['sec_per_step']:.3f}s/st | {r['samples_per_sec']:6.1f} img/s | "
                    f"VRAM={r['max_vram_gb']:5.1f}GB (resid={res_mem_gb:.2f}GB) | warmup={r['warmup_sec']:4.1f}s",
                    flush=True,
                )
            else:
                print(f"  [TRAIN {r['label']:30s}] FAILED: {r['error']} (resid={res_mem_gb:.2f}GB)", flush=True)

    # 2. Mandatory 25-Step BF16 vs FP8 Loss-Curve Parity Check (Rank 0, identical stage_256px weights & batches)
    fp8_parity: Dict[str, Any] = {"tested": False}
    if rank == 0 and has_torchao:
        print("\n  [PARITY] Running 25-step BF16+compile vs FP8(tensorwise)+compile loss-curve parity on stage_256px...", flush=True)
        try:
            def _run_25(use_fp8: bool) -> Tuple[List[float], List[str]]:
                torch.manual_seed(999)
                m = td.build_chicken_run_dit("706m", flow_shift=1.5, fast_sdpa=True, device=device)
                td.load_resume_weights(m, init_ckpt, hf_token=hf_token or None)
                if use_fp8:
                    configure_fp8_interior_blocks(m, recipe="tensorwise")
                for p in m.parameters():
                    p.requires_grad_(True)
                grps, _ = build_core_imprint3d_param_groups(m, trunk_lr=8e-5, imprint3d_lr=8e-5, scene_lr=8e-5, coop_lr=8e-5, train_find_gain=True, muon_lr_ratio=3.0, weight_decay=0.01)
                op = ab.DifferentialMuonAdamOptimizer(grps)
                m.train()
                m.set_gradient_checkpointing(False, every=1)
                td.compile_dit_modules(m, dynamic=True, mode="default")
                losses: List[float] = []
                for si in range(25):
                    b = _make_synth_train_inputs(16, 32, 32, device, seed=5000 + si)
                    op.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        sc = m.scene_encoder(b["sec_embs"], b["sec_roles"], b["sec_facets"], b["sec_provs"], b["sec_valid"], facet_only_mask=b["facet_only"])
                        vp, p3, _ = m.forward_with_imprint3d(
                            b["x_tok"], b["t"], b["gh"], b["gw"],
                            cond=b["cond"], cond_valid_mask=b["cmask"],
                            scene_cond=sc.scene_tokens, scene_valid_mask=sc.scene_mask, scene_global=sc.scene_global,
                            scene_scale=1.0, imprint3d_undertone=b["u_in"], imprint3d_looseness=b["loose"],
                            imprint3d_active_mask=b["active"], imprint3d_token_cluster_map=b["cm_l2"],
                            scene_blob_coop_scale=1.0, return_imprint3d_pred=True,
                        )
                    lf, lv, _ = td.compute_weighted_highres_flow_loss(vp, b["v_tgt_tok"], b["t"], b["gh"], b["gw"], grad_weight=0.05)
                    l3 = compute_subpredictor_3d_loss(p3, b["u_gt"])["loss_3d"]
                    loss = lf + 0.08 * l3
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(m.parameters()), max_norm=1.0)
                    op.step()
                    losses.append(round(float(lv.item()), 6))
                sd_keys = sorted(m.state_dict().keys())
                # Verify plain tensor serialization works cleanly
                bad_sd = [k for k, v in m.state_dict().items() if not isinstance(v, torch.Tensor) or v.is_sparse]
                assert not bad_sd, f"Non-plain tensors in state_dict: {bad_sd[:5]}"
                del m, op
                _reset_dynamo()
                gc.collect()
                torch.cuda.empty_cache()
                return losses, sd_keys

            l_bf16, k_bf16 = _run_25(False)
            l_fp8, k_fp8 = _run_25(True)
            diffs = [abs(a - b) for a, b in zip(l_bf16, l_fp8)]
            rel_diffs = [abs(a - b) / max(abs(a), 1e-6) for a, b in zip(l_bf16, l_fp8)]
            fp8_parity = {
                "tested": True,
                "state_dict_keys_exact_match": (k_bf16 == k_fp8),
                "bf16_start": l_bf16[0],
                "fp8_start": l_fp8[0],
                "bf16_end": l_bf16[-1],
                "fp8_end": l_fp8[-1],
                "max_abs_diff": round(max(diffs), 6),
                "mean_rel_diff_pct": round(100.0 * sum(rel_diffs) / len(rel_diffs), 4),
                "max_rel_diff_pct": round(100.0 * max(rel_diffs), 4),
                "pass_gate": (k_bf16 == k_fp8) and (max(rel_diffs) < 0.03),
            }
            print(f"  [FP8 PARITY] {json.dumps(fp8_parity)}", flush=True)
        except Exception as e:
            fp8_parity = {"tested": True, "ok": False, "error": f"{type(e).__name__}: {str(e)[:240]}"}
            print(f"  [FP8 PARITY FAILED] {fp8_parity['error']}", flush=True)

    # 3. Inference Latency & Exact Parity Matrix (Rank 0, 768x768 & 1024x1024, B=1 & B=4)
    infer_results: List[Dict[str, Any]] = []
    if rank == 0:
        print("\n  [INFERENCE] Benchmarking 768x768 & 1024x1024 inference latency + exact cache parity...", flush=True)
        dit_inf = td.build_chicken_run_dit("706m", flow_shift=3.1, fast_sdpa=True, device=device)
        td.load_resume_weights(dit_inf, init_ckpt, hf_token=hf_token or None)
        dit_inf.eval()

        def _time_infer(
            name: str, m: UnifiedFlowDiT, B: int, lat_h: int, lat_w: int, *,
            steps: int, method: str, batch_cfg: bool, use_cache: bool,
            use_neg: bool = False, interval: Optional[Tuple[float, float]] = None,
            ref_out: Optional[torch.Tensor] = None, repeats: int = 2,
        ) -> Tuple[Dict[str, Any], torch.Tensor]:
            g = torch.Generator(device=device).manual_seed(4242)
            gh, gw = lat_h // 2, lat_w // 2
            noise = torch.randn((B, gh * gw, 128), generator=g, device=device, dtype=torch.float32)
            cond = torch.randn((B, 64, 2048), generator=g, device=device, dtype=torch.bfloat16)
            cmask = torch.ones((B, 64), device=device, dtype=torch.bool)
            unc = torch.randn((B, 16, 2048), generator=g, device=device, dtype=torch.bfloat16)
            umask = torch.ones((B, 16), device=device, dtype=torch.bool)
            neg = torch.randn((B, 24, 2048), generator=g, device=device, dtype=torch.bfloat16) if use_neg else None
            nmask = torch.ones((B, 24), device=device, dtype=torch.bool) if use_neg else None
            se = torch.randn((B, 8, 2048), generator=g, device=device, dtype=torch.bfloat16)
            sr = torch.arange(8, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            sf = (sr % 5).long()
            sp = torch.ones((B, 8), device=device, dtype=torch.long)
            sv = torch.ones((B, 8), device=device, dtype=torch.bool)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                sc_e = m.scene_encoder(se, sr, sf, sp, sv)

            def _call() -> torch.Tensor:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return m.cfg_sample(
                        noise=noise, height=gh, width=gw, steps=steps, power=1.0, method=method,
                        cfg_scale=4.5, flow_shift=3.1,
                        cond=cond, cond_valid_mask=cmask, uncond=unc, uncond_valid_mask=umask,
                        scene_cond=sc_e.scene_tokens, scene_valid_mask=sc_e.scene_mask,
                        scene_global=sc_e.scene_global, scene_scale=1.0,
                        neg_cond=neg, neg_valid_mask=nmask, neg_scale=(1.8 if use_neg else None),
                        guidance_mode=("apg" if use_neg else "standard"), apg_eta=0.1,
                        cfg_zero_star=use_neg, cfg_interval=interval,
                        batch_cfg=batch_cfg, use_static_cache=use_cache,
                    )

            out = _call()  # warmup
            _sync_cuda(device)
            t0 = time.monotonic()
            for _ in range(repeats):
                out = _call()
            _sync_cuda(device)
            sec_batch = (time.monotonic() - t0) / float(repeats)
            row = {
                "name": name,
                "res_px": f"{lat_w*8}x{lat_h*8}",
                "B": B,
                "steps": steps,
                "method": method,
                "batch_cfg": batch_cfg,
                "use_static_cache": use_cache,
                "use_neg_3branch": use_neg,
                "interval": list(interval) if interval else None,
                "sec_per_batch": round(sec_batch, 4),
                "sec_per_img": round(sec_batch / float(B), 4),
                "imgs_per_sec": round(float(B) / max(sec_batch, 1e-6), 2),
            }
            if ref_out is not None:
                diff = (out.float() - ref_out.float()).abs()
                row["max_abs_diff_vs_legacy"] = round(float(diff.max().item()), 6)
                row["mean_abs_diff_vs_legacy"] = round(float(diff.mean().item()), 6)
            print(
                f"  [INFER {name:34s} {row['res_px']} B={B}] {row['sec_per_img']:.3f}s/img ({row['imgs_per_sec']:.2f} img/s)"
                + (f" | max_err={row['max_abs_diff_vs_legacy']:.2e}" if "max_abs_diff_vs_legacy" in row else ""),
                flush=True,
            )
            return row, out

        # 1-step exact velocity parity check (isolates cache+batch precision from 50-step OOD ODE chaos!)
        with torch.no_grad():
            g_p = torch.Generator(device=device).manual_seed(777)
            xp = torch.randn((2, 16 * 16, 128), generator=g_p, device=device, dtype=torch.float32)
            cp = torch.randn((2, 64, 2048), generator=g_p, device=device, dtype=torch.float32) * 0.2
            cmp = torch.ones((2, 64), device=device, dtype=torch.bool)
            up = torch.randn((2, 16, 2048), generator=g_p, device=device, dtype=torch.float32) * 0.2
            ump = torch.ones((2, 16), device=device, dtype=torch.bool)
            sep = torch.randn((2, 8, 2048), generator=g_p, device=device, dtype=torch.float32) * 0.2
            srp = torch.arange(8, device=device, dtype=torch.long).unsqueeze(0).expand(2, -1)
            sfp = (srp % 5).long()
            spp = torch.ones((2, 8), device=device, dtype=torch.long)
            svp = torch.ones((2, 8), device=device, dtype=torch.bool)
            scp = dit_inf.scene_encoder(sep, srp, sfp, spp, svp)
            v_ref_1 = dit_inf.cfg_sample(
                noise=xp, height=16, width=16, steps=1, method="euler", cfg_scale=4.5,
                cond=cp, cond_valid_mask=cmp, uncond=up, uncond_valid_mask=ump,
                scene_cond=scp.scene_tokens, scene_valid_mask=scp.scene_mask, scene_global=scp.scene_global, scene_scale=1.0,
                batch_cfg=False, use_static_cache=False,
            )
            v_bat_1 = dit_inf.cfg_sample(
                noise=xp, height=16, width=16, steps=1, method="euler", cfg_scale=4.5,
                cond=cp, cond_valid_mask=cmp, uncond=up, uncond_valid_mask=ump,
                scene_cond=scp.scene_tokens, scene_valid_mask=scp.scene_mask, scene_global=scp.scene_global, scene_scale=1.0,
                batch_cfg=True, use_static_cache=True,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v_ref_bf = dit_inf.cfg_sample(
                    noise=xp, height=16, width=16, steps=1, method="euler", cfg_scale=4.5,
                    cond=cp.bfloat16(), cond_valid_mask=cmp, uncond=up.bfloat16(), uncond_valid_mask=ump,
                    scene_cond=scp.scene_tokens.bfloat16(), scene_valid_mask=scp.scene_mask, scene_global=scp.scene_global.bfloat16(), scene_scale=1.0,
                    batch_cfg=False, use_static_cache=False,
                )
                v_bat_bf = dit_inf.cfg_sample(
                    noise=xp, height=16, width=16, steps=1, method="euler", cfg_scale=4.5,
                    cond=cp.bfloat16(), cond_valid_mask=cmp, uncond=up.bfloat16(), uncond_valid_mask=ump,
                    scene_cond=scp.scene_tokens.bfloat16(), scene_valid_mask=scp.scene_mask, scene_global=scp.scene_global.bfloat16(), scene_scale=1.0,
                    batch_cfg=True, use_static_cache=True,
                )
            p1_fp32 = float((v_ref_1 - v_bat_1).abs().max().item())
            p1_bf16 = float((v_ref_bf.float() - v_bat_bf.float()).abs().max().item())
            p1_bf16_mean = float((v_ref_bf.float() - v_bat_bf.float()).abs().mean().item())
            print(f"  [INFER 1-STEP PARITY] fp32_max_err={p1_fp32:.2e} | bf16_max_err={p1_bf16:.2e} | bf16_mean_err={p1_bf16_mean:.2e}", flush=True)
            infer_results.append({
                "name": "I_parity_1step_check",
                "fp32_max_err": round(p1_fp32, 7),
                "bf16_max_err": round(p1_bf16, 6),
                "bf16_mean_err": round(p1_bf16_mean, 6),
            })

        for lat_s in (96, 128):
            for B_inf in (1, 4):
                r0, o0 = _time_infer("I0_legacy_midpoint25", dit_inf, B_inf, lat_s, lat_s, steps=25, method="midpoint", batch_cfg=False, use_cache=False)
                r1s, _ = _time_infer("I1s_cached_serial_midpoint25", dit_inf, B_inf, lat_s, lat_s, steps=25, method="midpoint", batch_cfg=False, use_cache=True, ref_out=o0)
                r1, _ = _time_infer("I1_cached_batched_midpoint25", dit_inf, B_inf, lat_s, lat_s, steps=25, method="midpoint", batch_cfg=True, use_cache=True, ref_out=o0)
                r2, _ = _time_infer("I2_dpm2m18_interval_2branch", dit_inf, B_inf, lat_s, lat_s, steps=18, method="dpm2m", batch_cfg=True, use_cache=True, interval=(0.15, 0.88))
                r3, _ = _time_infer("I3_dpm2m18_interval_3branch_apg", dit_inf, B_inf, lat_s, lat_s, steps=18, method="dpm2m", batch_cfg=True, use_cache=True, use_neg=True, interval=(0.15, 0.88))
                infer_results.extend([r0, r1s, r1, r2, r3])

        # Compiled inference (in-place compile blocks!)
        td.compile_dit_modules(dit_inf, dynamic=True, mode="default")
        for lat_s in (96, 128):
            for B_inf in (1, 4):
                r4a, _ = _time_infer("I4a_compiled_dpm2m18_2branch", dit_inf, B_inf, lat_s, lat_s, steps=18, method="dpm2m", batch_cfg=True, use_cache=True, interval=(0.15, 0.88))
                r4b, _ = _time_infer("I4b_compiled_dpm2m18_3branch_apg", dit_inf, B_inf, lat_s, lat_s, steps=18, method="dpm2m", batch_cfg=True, use_cache=True, use_neg=True, interval=(0.15, 0.88))
                infer_results.extend([r4a, r4b])

        del dit_inf
        _reset_dynamo()
        gc.collect()
        torch.cuda.empty_cache()

    if dist.is_initialized():
        dist.barrier()

    receipt = {
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "world_size": world,
        "torch_version": torch.__version__,
        "has_torchao_fp8": has_torchao,
        "train_matrix": train_results,
        "fp8_25step_parity": fp8_parity,
        "infer_matrix": infer_results,
    }
    if rank == 0:
        p = out_dir / "speed_benchmark_receipt.json"
        p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"\n[PHASE A DONE] Saved {p}", flush=True)
    return receipt


# --------------------------------------------------------------------------- PHASE B: 256x256 NEGATIVE-PROMPTING CRUCIBLE

def build_or_load_crucible_cache_ddp(
    *,
    volume_dir: Path,
    extraction_repo: str,
    cache_root: Path,
    latent_stats_json: Path,
    max_train_rows: int,
    rank: int,
    world: int,
    device: torch.device,
    seed: int,
    hf_token: str = "",
) -> Tuple[Path, List[Dict[str, Any]], torch.Tensor, torch.Tensor]:
    """Build a fast balanced multi-domain 256x256 cache with clean + avoid + strictly-isolated defect tensors."""
    cache_root.mkdir(parents=True, exist_ok=True)
    shards_dir = cache_root / "shards_256_crucible"
    eval_manifest_p = cache_root / "eval_manifest.json"
    train_manifest_p = cache_root / "train_manifest.json"
    done_marker = shards_dir / f".rank_{rank}_done"

    stats = json.loads(latent_stats_json.read_text(encoding="utf-8"))
    mean_32 = torch.tensor(stats["mean_32"], dtype=torch.float32)
    std_32 = torch.tensor(stats["std_32"], dtype=torch.float32)

    if rank == 0 and not (train_manifest_p.is_file() and eval_manifest_p.is_file()):
        meta_dir = cache_root / "stage_meta"
        msum = stage_apache_base_manifest(
            volume_dir=volume_dir,
            out_dir=meta_dir,
            stage="256",
            allow_cc_by=False,
            exclude_datasets=("nhr_edit", "nhr_edit_w2"),
            dataset_repo=extraction_repo,
            include_partial_chunks=True,
            hf_token=hf_token or None,
            max_val_eval=120,
            seed=seed,
        )
        print(f"[CRUCIBLE-STAGE-META] {json.dumps(msum)}", flush=True)
        full_train = json.loads((meta_dir / "train_manifest_256.json").read_text(encoding="utf-8"))
        full_eval = json.loads((meta_dir / "eval_manifest_256.json").read_text(encoding="utf-8"))
        # Stratify balanced subset across ALL active datasets up to max_train_rows!
        by_ds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for row in full_train:
            by_ds[str(row["dataset"])].append(row)
        rng_s = random.Random(seed + 77)
        ds_names = sorted(by_ds.keys())
        for d in ds_names:
            rng_s.shuffle(by_ds[d])
        per_ds_cap = max(250, int(math.ceil(max_train_rows / max(1, len(ds_names)))))
        picked: List[Dict[str, Any]] = []
        # Round 1: up to per_ds_cap per dataset
        for d in ds_names:
            picked.extend(by_ds[d][:per_ds_cap])
        # Round 2: top-up from larger datasets if under max_train_rows
        if len(picked) < max_train_rows:
            leftover = [r for d in ds_names for r in by_ds[d][per_ds_cap:]]
            rng_s.shuffle(leftover)
            picked.extend(leftover[: max_train_rows - len(picked)])
        picked = picked[:max_train_rows]
        rng_s.shuffle(picked)
        ds_counts = dict(collections.Counter(r["dataset"] for r in picked))
        print(f"[CRUCIBLE-MANIFEST] Selected {len(picked):,} balanced pure-Apache rows across {len(ds_counts)} datasets: {ds_counts}", flush=True)
        train_manifest_p.write_text(json.dumps(picked), encoding="utf-8")
        eval_manifest_p.write_text(json.dumps(full_eval), encoding="utf-8")

    if dist.is_initialized():
        dist.barrier()

    train_rows = json.loads(train_manifest_p.read_text(encoding="utf-8"))
    eval_rows = json.loads(eval_manifest_p.read_text(encoding="utf-8"))

    if done_marker.is_file() and (shards_dir / "uncond.pt").is_file():
        if dist.is_initialized():
            dist.barrier()
        return shards_dir, eval_rows, mean_32, std_32

    shards_dir.mkdir(parents=True, exist_ok=True)
    # Sort by (pq, col, row) and slice CONTIGUOUS blocks per rank so each GPU reads each Parquet AT MOST ONCE!
    rows_sorted = sorted(train_rows, key=lambda r: (r["pq"], r["col"], r["row"]))
    c0 = (len(rows_sorted) * rank) // max(world, 1)
    c1 = (len(rows_sorted) * (rank + 1)) // max(world, 1)
    my_items = rows_sorted[c0:c1]
    N = len(my_items)
    spec_sq = STAGE_BUCKETS["256"][0]  # uniform 256x256 square for ultra-clean matched-speed 3-arm crucible!
    W, H, lat_h, lat_w = spec_sq.width, spec_sq.height, spec_sq.lat_h, spec_sq.lat_w
    t0 = time.monotonic()

    # Deterministic 8% defect-anchor subset (used ONLY by Arm 2!)
    rng_m = random.Random(seed + rank * 919)
    n_def = min(N, max(1, min(N, max(32, int(round(0.08 * N))))))
    defect_indices = sorted(rng_m.sample(range(N), k=n_def)) if N > 0 else []
    defect_set = set(defect_indices)

    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import (
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForDepthEstimation,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    # Pre-fetch teachers on Rank 0 ONCE so all 4 ranks never race on HF cache locks
    if rank == 0:
        print("[CRUCIBLE-CACHE r0] Pre-fetching Apache-2.0 teachers (FLUX.2 VAE, Depth-Anything-V2-Small, Lucia 2B)...", flush=True)
        _v = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32)
        del _v
        _dp = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        _dm = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        del _dp, _dm
        _t = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
        try:
            _b = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        except Exception:
            _b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        _b = PeftModel.from_pretrained(_b, "AbstractPhil/qwen3.5-2b-think-symbolic-image")
        del _b, _t
        gc.collect()
    if dist.is_initialized():
        dist.barrier()

    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)
    da_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    da_mod = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval().requires_grad_(False)

    lats = torch.empty((N, 32, lat_h, lat_w), dtype=torch.float16)
    u_l0 = torch.empty((N, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16)
    u_l2 = torch.empty((N, UNDERTONE_CHANNELS, lat_h, lat_w), dtype=torch.float16)
    cm_l2 = torch.empty((N, spec_sq.gh, spec_sq.gw), dtype=torch.uint8)
    defect_lats = torch.empty((len(defect_indices), 32, lat_h, lat_w), dtype=torch.float16)
    defect_texts: List[str] = [""] * len(defect_indices)
    defect_pos_map = {gi: di for di, gi in enumerate(defect_indices)}

    reader = _ParquetImageReader()
    bs = 48
    for i in range(0, N, bs):
        ch = my_items[i : i + bs]
        pils = [reader.read_rgb(it["pq"], it["row"], it["col"], W, H) for it in ch]
        arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in pils], axis=0)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            z = _normalize_flux2_latents(vae.encode(x).latent_dist.mean, mean_32, std_32)
        lats[i : i + len(ch)].copy_(z.to(dtype=torch.float16, device="cpu"))

        # Synthesize strictly-isolated defect latents for the 8% subset
        def_pils, def_slot_ids = [], []
        for bi, im in enumerate(pils):
            gi = i + bi
            if gi in defect_set:
                di = defect_pos_map[gi]
                dim_out, dtxt = synthesize_quality_defect(im, rng_m)
                def_pils.append(dim_out)
                def_slot_ids.append(di)
                defect_texts[di] = dtxt
        if def_pils:
            darr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in def_pils], axis=0)
            dx = torch.from_numpy(darr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                dz = _normalize_flux2_latents(vae.encode(dx).latent_dist.mean, mean_32, std_32).to(dtype=torch.float16, device="cpu")
            for slot_k, di in enumerate(def_slot_ids):
                defect_lats[di].copy_(dz[slot_k])

        inp = da_proc(images=pils, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = da_mod(**inp).predicted_depth
        d_r = F.interpolate(pred.float().unsqueeze(1), size=(lat_h, lat_w), mode="bilinear", align_corners=False)[:, 0]
        flat = d_r.reshape(d_r.shape[0], -1)
        lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
        hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
        d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)
        for bi in range(len(ch)):
            gi = i + bi
            bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=lat_h, out_w=lat_w, patch_size=2)
            u_l0[gi].copy_(bu0.undertone.to(dtype=torch.float16, device="cpu"))
            bu2, _ = fit_primitive_blobs_from_masks_and_depth(
                d_norm[bi].cpu(), None, out_h=lat_h, out_w=lat_w, patch_size=2,
                max_instances=MAX_CLUSTERS, shape_policy="random", seed=seed + rank * 100000 + gi,
            )
            u_l2[gi].copy_(bu2.undertone.to(dtype=torch.float16, device="cpu"))
            cm_l2[gi].copy_(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"))
        if rank == 0 and ((i + len(ch)) % 1024 < bs or (i + len(ch)) == N):
            print(f"  [CRUCIBLE-CACHE r0 VAE+3D] {i+len(ch):,}/{N:,} ({(i+len(ch))/max(time.monotonic()-t0,1e-3):.1f} img/s)", flush=True)
    reader.close()
    del vae, da_mod, da_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Pass 2: Lucia 2B -> clean primary prompts, verified-absent `avoid:` prompts, SceneDoc sections, AND defect prompts
    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, lora_id).merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    if rank == 0:
        enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids_u, am_u = enc_u["input_ids"].to(device), enc_u["attention_mask"].to(device)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            hu = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        mu = am_u.bool()
        torch.save({"uncond_emb": (hu * mu.unsqueeze(-1).to(hu.dtype)).cpu(), "uncond_mask": mu.cpu()}, shards_dir / "uncond.pt")

    def _encode_ragged(texts: Sequence[str], batch_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        chunks, offsets, tot = [], [0], 0
        for s0 in range(0, len(texts), batch_size):
            sub = [t if (t and t.strip()) else " " for t in texts[s0 : s0 + batch_size]]
            enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
            am_cpu = am.bool().cpu()
            for bi in range(len(sub)):
                vl = max(1, int(am_cpu[bi].sum().item()))
                chunks.append(h[bi, :vl].contiguous())
                tot += vl
                offsets.append(tot)
        return (torch.cat(chunks, dim=0) if chunks else torch.empty((0, 2048), dtype=torch.bfloat16)), torch.tensor(offsets, dtype=torch.int64)

    def _encode_scenedoc(doc_texts: Sequence[str], batch_size: int = 32) -> Dict[str, torch.Tensor]:
        rendered, span_lists = [], []
        for rd in doc_texts:
            if rd and rd.strip():
                doc = parse_lucia_document(rd, depth="deep")
                rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
                rendered.append(rtxt if rtxt.strip() else "see: scene")
                span_lists.append(spans[:MAX_SCENE_SECTIONS])
            else:
                rendered.append("see: scene")
                span_lists.append([])
        se_l, sr_l, sf_l, sp_l, offsets, tot = [], [], [], [], [0], 0
        for s0 in range(0, len(rendered), batch_size):
            s1 = min(len(rendered), s0 + batch_size)
            enc = tok(rendered[s0:s1], padding=True, truncation=True, max_length=MAX_DOC_TOKENS, return_offsets_mapping=True, return_tensors="pt")
            offs_b = enc.pop("offset_mapping")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
            am_c = am.bool().cpu()
            for bi in range(s1 - s0):
                gi = s0 + bi
                offs = offs_b[bi].tolist()
                vl = int(am_c[bi].sum().item())
                for sec, c0, c1 in span_lists[gi]:
                    if sec.provenance == "unknown":
                        continue
                    tidx = [ti for ti in range(vl) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0) and (offs[ti][0] < c1)]
                    if not tidx:
                        continue
                    sp_h = h[bi, tidx]
                    se_l.append((0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16))
                    sr_l.append(int(sec.role_id))
                    sf_l.append(int(sec.facet_id))
                    sp_l.append(int(sec.provenance_id))
                    tot += 1
                offsets.append(tot)
        return {
            "sec_embs": torch.stack(se_l, dim=0) if se_l else torch.empty((0, 2048), dtype=torch.bfloat16),
            "sec_roles": torch.tensor(sr_l, dtype=torch.uint8),
            "sec_facets": torch.tensor(sf_l, dtype=torch.uint8),
            "sec_provs": torch.tensor(sp_l, dtype=torch.uint8),
            "sec_offsets": torch.tensor(offsets, dtype=torch.int64),
        }

    rng_t = random.Random(seed + rank * 313)
    primary_texts = [
        it["prompt"] if (rng_t.random() < 0.75 or not it.get("caption")) else it["caption"]
        for it in my_items
    ]
    avoid_texts = [
        format_avoid_prompt(
            _trim_for_avoid(primary_texts[idx], max_chars=360),
            mine_verified_absent_terms(my_items[idx]["dataset"], my_items[idx].get("prompt", ""), my_items[idx].get("doc_text", ""), rng_t),
        )
        for idx in range(N)
    ]

    nat_c, nat_off = _encode_ragged(primary_texts)
    av_c, av_off = _encode_ragged(avoid_texts)
    def_c, def_off = _encode_ragged(defect_texts)
    sd_d = _encode_scenedoc([it.get("doc_text") or "" for it in my_items])

    torch.save({
        "latents": lats,
        "u_l0": u_l0,
        "u_l2": u_l2,
        "cm_l2": cm_l2,
        "nat_cond": nat_c,
        "nat_offsets": nat_off,
        "avoid_cond": av_c,
        "avoid_offsets": av_off,
        "defect_latents": defect_lats,
        "defect_cond": def_c,
        "defect_offsets": def_off,
        "sec_embs": sd_d["sec_embs"],
        "sec_roles": sd_d["sec_roles"],
        "sec_facets": sd_d["sec_facets"],
        "sec_provs": sd_d["sec_provs"],
        "sec_offsets": sd_d["sec_offsets"],
    }, shards_dir / f"part_r{rank}.pt")

    del lm, bm, inner, tok
    gc.collect()
    torch.cuda.empty_cache()
    done_marker.write_text(json.dumps({"rank": rank, "n": N, "wall_sec": round(time.monotonic() - t0, 1)}), encoding="utf-8")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print(f"[CRUCIBLE-CACHE DONE in {time.monotonic()-t0:.1f}s] {len(train_rows):,} rows across {world} shards", flush=True)
    return shards_dir, eval_rows, mean_32, std_32


class CrucibleStore:
    """Zero-copy mmap store supporting Arm 0 (clean), Arm 1 (+20% verified-absent avoid), and Arm 2 (+2% defect anchor)."""

    def __init__(self, shards_dir: Path) -> None:
        u = torch.load(shards_dir / "uncond.pt", map_location="cpu", weights_only=True)
        self.uncond_emb: torch.Tensor = u["uncond_emb"]
        self.uncond_mask: torch.Tensor = u["uncond_mask"]
        self.shards = [torch.load(p, map_location="cpu", mmap=True, weights_only=True) for p in sorted(shards_dir.glob("part_r*.pt"))]
        self.index: List[Tuple[int, int]] = [(si, li) for si, sh in enumerate(self.shards) for li in range(int(sh["latents"].shape[0]))]
        self.defect_index: List[Tuple[int, int]] = [(si, li) for si, sh in enumerate(self.shards) for li in range(int(sh["defect_latents"].shape[0]))]

    def sample_batch(
        self,
        batch_size: int,
        rng: random.Random,
        device: torch.device,
        *,
        avoid_prob: float = 0.0,
        defect_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        chosen = [self.index[rng.randrange(len(self.index))] for _ in range(batch_size)]
        lats = torch.stack([self.shards[si]["latents"][li] for si, li in chosen], dim=0).float()
        u_l0 = torch.stack([self.shards[si]["u_l0"][li] for si, li in chosen], dim=0).float()
        u_l2 = torch.stack([self.shards[si]["u_l2"][li] for si, li in chosen], dim=0).float()
        cm_l2 = torch.stack([self.shards[si]["cm_l2"][li] for si, li in chosen], dim=0).long()

        # Gather primary text (or avoid text, or isolated defect row for Arm 2)
        c_rows: List[torch.Tensor] = []
        s_rows: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        is_uncond = [False] * batch_size
        is_sdoc_only = [False] * batch_size
        is_defect = [False] * batch_size
        facet_only = torch.zeros((batch_size,), dtype=torch.bool)
        u_in = torch.zeros_like(u_l0)
        loose = torch.ones((batch_size,), dtype=torch.float32)
        active = torch.zeros((batch_size,), dtype=torch.float32)

        for bi, (si, li) in enumerate(chosen):
            sh = self.shards[si]
            # Strictly isolated quality-defect anchor (Arm 2 ONLY!)
            if defect_prob > 0.0 and rng.random() < defect_prob:
                dsi, dli = self.defect_index[rng.randrange(len(self.defect_index))]
                dsh = self.shards[dsi]
                lats[bi].copy_(dsh["defect_latents"][dli].float())
                a0, a1 = int(dsh["defect_offsets"][dli].item()), int(dsh["defect_offsets"][dli + 1].item())
                c_rows.append(dsh["defect_cond"][a0:a1])
                s_rows.append(None)  # Cleanly mute SceneDoc & 3D on defect anchors!
                is_defect[bi] = True
                continue

            r_mod = rng.random()
            if r_mod < 0.10:
                is_uncond[bi] = True
                c_rows.append(self.uncond_emb[0, : int(self.uncond_mask[0].sum().item())])
                s_rows.append(None)
            elif r_mod < (0.10 + avoid_prob):
                # Clean verified-absent `avoid:` conditioning on 100% clean pixels!
                a0, a1 = int(sh["avoid_offsets"][li].item()), int(sh["avoid_offsets"][li + 1].item())
                c_rows.append(sh["avoid_cond"][a0:a1])
                if rng.random() < 0.45:
                    s0, s1 = int(sh["sec_offsets"][li].item()), int(sh["sec_offsets"][li + 1].item())
                    s_rows.append((sh["sec_embs"][s0:s1], sh["sec_roles"][s0:s1], sh["sec_facets"][s0:s1], sh["sec_provs"][s0:s1]))
                else:
                    s_rows.append(None)
            else:
                # Standard clean modality mix: 45% Eng only, 30% Dual Eng+SceneDoc, 25% SceneDoc only
                r_sub = rng.random()
                if r_sub < 0.25:
                    is_sdoc_only[bi] = True
                    c_rows.append(self.uncond_emb[0, : int(self.uncond_mask[0].sum().item())])
                    s0, s1 = int(sh["sec_offsets"][li].item()), int(sh["sec_offsets"][li + 1].item())
                    s_rows.append((sh["sec_embs"][s0:s1], sh["sec_roles"][s0:s1], sh["sec_facets"][s0:s1], sh["sec_provs"][s0:s1]))
                    if rng.random() < 0.30:
                        facet_only[bi] = True
                else:
                    a0, a1 = int(sh["nat_offsets"][li].item()), int(sh["nat_offsets"][li + 1].item())
                    c_rows.append(sh["nat_cond"][a0:a1])
                    if r_sub < 0.55:
                        s0, s1 = int(sh["sec_offsets"][li].item()), int(sh["sec_offsets"][li + 1].item())
                        s_rows.append((sh["sec_embs"][s0:s1], sh["sec_roles"][s0:s1], sh["sec_facets"][s0:s1], sh["sec_provs"][s0:s1]))
                    else:
                        s_rows.append(None)

            # 3D Imprint modality dropout matching base training (40% bare, 30% L2, 20% L1, 10% L0)
            if not is_uncond[bi]:
                r3 = rng.random()
                if r3 >= 0.40:
                    active[bi] = 1.0
                    if r3 < 0.70:
                        u_in[bi].copy_(u_l2[bi])
                        loose[bi] = rng.uniform(0.65, 0.92)
                    elif r3 < 0.90:
                        u_in[bi].copy_(0.5 * u_l0[bi] + 0.5 * u_l2[bi])
                        loose[bi] = rng.uniform(0.32, 0.58)
                    else:
                        u_in[bi].copy_(u_l0[bi])
                        loose[bi] = rng.uniform(0.0, 0.14)

        cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        max_l = max(1, max(int(cr.shape[0]) for cr in c_rows))
        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((batch_size, pad_l, 2048), dtype=cond_dt)
        cmask = torch.zeros((batch_size, pad_l), dtype=torch.bool)
        for bi, cr in enumerate(c_rows):
            L_i = min(pad_l, int(cr.shape[0]))
            if L_i > 0:
                cond[bi, :L_i].copy_(cr[:L_i].to(dtype=cond_dt))
                cmask[bi, :L_i] = True

        max_s = max(1, max((int(sr[0].shape[0]) if sr is not None else 0) for sr in s_rows))
        pad_s = min(MAX_SCENE_SECTIONS, max_s)
        sec_embs = torch.zeros((batch_size, pad_s, 2048), dtype=cond_dt)
        sec_roles = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_facets = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_provs = torch.full((batch_size, pad_s), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        sec_valid = torch.zeros((batch_size, pad_s), dtype=torch.bool)
        for bi, sr in enumerate(s_rows):
            if sr is None:
                continue
            S_i = min(pad_s, int(sr[0].shape[0]))
            if S_i > 0:
                sec_embs[bi, :S_i].copy_(sr[0][:S_i].to(dtype=cond_dt))
                sec_roles[bi, :S_i].copy_(sr[1][:S_i].long())
                sec_facets[bi, :S_i].copy_(sr[2][:S_i].long())
                sec_provs[bi, :S_i].copy_(sr[3][:S_i].long())
                sec_valid[bi, :S_i] = True

        # Only supervise 3D spine on non-defect clean rows (built on CPU -> zero GPU->CPU sync!)
        clean_rows = [bi for bi, d in enumerate(is_defect) if not d]
        all_clean = len(clean_rows) == batch_size
        clean_idx = (
            None
            if all_clean
            else torch.tensor(clean_rows, dtype=torch.long, device=device)
        )

        return {
            "x0": lats.to(device, non_blocking=True),
            "u_gt": u_l0.to(device, non_blocking=True),
            "u_in": u_in.to(device, non_blocking=True),
            "cm_l2": cm_l2.to(device, non_blocking=True),
            "loose": loose.to(device, non_blocking=True),
            "active": active.to(device, non_blocking=True),
            "all_clean": all_clean,
            "clean_idx": clean_idx,
            "cond": cond.to(device, non_blocking=True),
            "cmask": cmask.to(device, non_blocking=True),
            "sec_embs": sec_embs.to(device, non_blocking=True),
            "sec_roles": sec_roles.to(device, non_blocking=True),
            "sec_facets": sec_facets.to(device, non_blocking=True),
            "sec_provs": sec_provs.to(device, non_blocking=True),
            "sec_valid": sec_valid.to(device, non_blocking=True),
            "facet_only": facet_only.to(device, non_blocking=True),
        }


def train_crucible_arm_ddp(
    *,
    arm_name: str,
    avoid_prob: float,
    defect_prob: float,
    init_ckpt: str,
    hf_token: str,
    store: CrucibleStore,
    out_dir: Path,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    lr: float,
    use_compile: bool,
    rank: int,
    world: int,
    device: torch.device,
    seed: int,
    arch: str = "706m",
) -> Tuple[Path, Dict[str, Any]]:
    """Train one matched-seed 256px arm from stage_256px weights and save its pHEMA g=8 checkpoint."""
    _reset_dynamo()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if dist.is_initialized():
        dist.barrier()

    dit = td.build_chicken_run_dit(arch, flow_shift=1.5, fast_sdpa=True, device=device)
    if init_ckpt:
        td.load_resume_weights(dit, init_ckpt, hf_token=hf_token or None)
    for p in dit.parameters():
        p.requires_grad_(True)
    if dist.is_initialized():
        for p in dit.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    groups, _ = build_core_imprint3d_param_groups(
        dit, trunk_lr=lr, imprint3d_lr=lr, scene_lr=lr, coop_lr=lr,
        train_find_gain=True, muon_lr_ratio=3.0, weight_decay=0.01,
    )
    for g in groups:
        if not (g.get("muon", False) and str(g.get("name", "")).startswith("trunk")):
            g["weight_decay"] = 0.0
    all_params = list(dit.parameters())
    syncer = td.AsyncBucketedGradSync(all_params, dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
    opt = ab.DifferentialMuonAdamOptimizer(groups)
    phema = PostHocEMA(dit, gammas=(8.0, 16.0)) if rank == 0 else None

    dit.train()
    dit.set_gradient_checkpointing(False, every=1)
    if use_compile:
        td.compile_dit_modules(dit, dynamic=True, mode="default")

    rng_local = random.Random(seed + rank * 10007)
    g_t = torch.Generator(device=device).manual_seed(seed + rank * 31337 + 19)
    hist_vel, hist_l3d = [], []
    t0 = time.monotonic()
    eff_b = micro_batch * grad_accum * world
    if rank == 0:
        print(f"\n=== [CRUCIBLE {arm_name}] steps={steps} B_eff={eff_b} lr={lr:.1e} avoid_p={avoid_prob} defect_p={defect_prob} compile={use_compile} ===", flush=True)

    for step in range(steps):
        lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=min(100, max(1, steps // 10)), min_ratio=0.10)
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)
        acc_vel = torch.zeros((), device=device, dtype=torch.float32)
        acc_l3d = torch.zeros((), device=device, dtype=torch.float32)
        step_fin = torch.ones((), device=device, dtype=torch.float32)

        for ga in range(grad_accum):
            batch = store.sample_batch(micro_batch, rng_local, device, avoid_prob=avoid_prob, defect_prob=defect_prob)
            x0 = batch["x0"]
            u_t = torch.sigmoid(torch.randn((micro_batch,), generator=g_t, device=device, dtype=torch.float32)).clamp(0.015, 0.985)
            t = (1.5 * u_t) / (1.0 + 0.5 * u_t)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, gh, gw = _patchify_4d(xt, 2)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc_enc = dit.scene_encoder(
                    batch["sec_embs"], batch["sec_roles"], batch["sec_facets"],
                    batch["sec_provs"], batch["sec_valid"], facet_only_mask=batch["facet_only"],
                )
                v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                    x_tok, t, gh, gw,
                    cond=batch["cond"], cond_valid_mask=batch["cmask"],
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=1.0,
                    imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                    imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_l2"],
                    scene_blob_coop_scale=1.0, return_imprint3d_pred=True, return_imprint3d_writes=False,
                )
            l_flow, l_vel, _ = td.compute_weighted_highres_flow_loss(
                v_pred_tok, v_tgt_tok, t, gh, gw, x0_weight=0.15, grad_weight=0.05
            )
            if batch["all_clean"]:
                l3_val = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
            elif batch["clean_idx"] is not None and int(batch["clean_idx"].numel()) > 0:
                cidx = batch["clean_idx"]
                pred_3d_clean = {k: v[cidx] for k, v in pred_3d.items()}
                l3_val = compute_subpredictor_3d_loss(pred_3d_clean, batch["u_gt"][cidx])["loss_3d"]
            else:
                l3_val = l_vel.new_zeros(())
            loss_micro = (l_flow + 0.08 * l3_val) / float(grad_accum)
            step_fin = step_fin * torch.isfinite(loss_micro).float()
            if ga == grad_accum - 1:
                syncer.prepare_final_backward()
            loss_micro.backward()
            acc_vel = acc_vel + l_vel.detach() / float(grad_accum)
            acc_l3d = acc_l3d + l3_val.detach() / float(grad_accum)

        syncer.sync()
        gn_t = torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        sv, sl3, gn, fin_v = torch.stack([acc_vel, acc_l3d, gn_t.detach().float(), step_fin]).tolist()
        if fin_v < 0.5:
            raise RuntimeError(f"Non-finite loss in {arm_name} step={step}")
        opt.step()
        if phema is not None:
            phema.update(dit)
        hist_vel.append(float(sv))
        hist_l3d.append(float(sl3))

        if rank == 0 and ((step + 1) % 250 == 0 or step == 0 or (step + 1) == steps):
            el = time.monotonic() - t0
            print(
                f"  [{arm_name:18s} step {step+1:4d}/{steps}] vel={np.mean(hist_vel[-40:]):.4f} "
                f"l3d={np.mean(hist_l3d[-40:]):.4f} gn={gn:.2f} | {el/(step+1):.3f}s/st",
                flush=True,
            )

    wall_s = time.monotonic() - t0
    ckpt_p = out_dir / f"crucible_256_{arm_name}_phema_g8.safetensors"
    if rank == 0:
        sd_save: Dict[str, torch.Tensor] = {}
        for raw_k, v in dit.state_dict().items():
            ck = raw_k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
            src_t = phema.shadows[8.0][ck] if (phema is not None and ck in phema.shadows[8.0]) else v
            sd_save["model." + ck] = src_t.detach().cpu().contiguous()
        st.save_file(sd_save, str(ckpt_p), metadata={"format": "pt", "arm": arm_name, "steps": str(steps)})
        print(f"  [SAVED] {ckpt_p.name} in {wall_s:.1f}s ({wall_s/max(1,steps):.3f}s/st)", flush=True)

    rec = {
        "arm": arm_name,
        "avoid_prob": avoid_prob,
        "defect_prob": defect_prob,
        "steps": steps,
        "B_eff": eff_b,
        "wall_sec": round(wall_s, 1),
        "sec_per_step": round(wall_s / max(1, steps), 4),
        "vel_start": round(float(np.mean(hist_vel[:16])), 5),
        "vel_end": round(float(np.mean(hist_vel[-40:])), 5),
        "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5),
    }
    syncer.close()
    del dit, opt, syncer, phema
    _reset_dynamo()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    return ckpt_p, rec


@torch.no_grad()
def evaluate_n1_to_n6_battery(
    *,
    arm_ckpts: Dict[str, str],
    eval_rows: Sequence[Dict[str, Any]],
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
    hf_token: str,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Run matched-seed N1-N6 visual + quantitative battery across Arm 0a, Arm 0b, Arm 1, and Arm 2 (Rank 0)."""
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoModelForDepthEstimation, AutoModelForImageTextToText, AutoTokenizer

    print("\n" + "=" * 78 + "\n=== PHASE B EVAL: MATCHED-SEED N1-N6 NEGATIVE-PROMPTING CRUCIBLE ===\n" + "=" * 78, flush=True)

    # 1. Define exact N1-N6 prompt suites
    N1_CASES = [
        ("Fox Forest", "A red fox standing in a sunlit pine forest"),
        ("Pet Bus", "A cheerful yellow vintage city bus packed with fluffy dogs, cats, and bunnies peeking out every window on a sunny lane"),
        ("Coat Street", "A confident adult woman in an emerald wool coat walking along a cobblestone city street"),
        ("Lake Cottage", "A cozy stone cottage beside a calm mountain lake on a clear morning"),
    ]
    N1_NEG_PHOTO = "anime, cartoon, illustration, drawing, cel-shaded, comic"
    N1_NEG_ILLUST = "photorealistic, photograph, realistic, dslr camera, photo"

    N2_CASES = [
        ("Cafe Table", "A sunlit wooden cafe table beside a bright window", "coffee mug, cup, laptop, phone, teacup"),
        ("Studio Man", "An editorial studio portrait photograph of an adult man in his thirties", "glasses, sunglasses, beard, mustache, hat"),
        ("Park Woman", "A candid photograph of an adult woman in a tailored wool coat in a city park", "hat, sunglasses, umbrella, handbag, glasses"),
        ("Living Room", "A sunlit minimalist living room with a linen sofa and oak coffee table", "television, potted plant, floor lamp, rug"),
    ]

    N3_CASES = [
        ("Coastal St", "A picturesque coastal village street overlooking the sea"),
        ("Forest Path", "A winding dirt path through tall pine and birch trees"),
    ]
    N3_NEG_COOL = "night, dark, blue, rain, cold, shadows, moon"
    N3_NEG_WARM = "sunset, orange, warm, golden, yellow, amber, fire"

    N4_CASES = [
        ("Hands+Teapot", "Close-up photograph of two natural human hands gently holding a speckled indigo ceramic teapot on a walnut table"),
        ("Soft Portrait", "Detailed studio portrait photograph of an adult woman smiling softly in natural window light"),
        ("Brutalist Arch", "Architectural photograph of a sunlit brutalist concrete courtyard with geometric arches and reflecting pool"),
        ("Citrus Table", "Tabletop still life photograph of sliced blood oranges and a ceramic cup on a weathered wooden table"),
    ]
    N4_NEG_DEFECT = "blurry, out of focus, oversaturated, washed out, jpeg artifacts, white frame border, heavy digital noise, deformed hands, extra fingers"

    N5_PROMPT = "A red fox sitting in a snowy pine forest in crisp daylight"
    N5_NEG = "anime, cartoon, blurry, oversaturated, white frame border"
    N5_SCALES = [0.0, 1.5, 3.0, 5.0, 7.5]

    N6_SHOWCASE = list(td.FLAGSHIP_SHOWCASE_PROMPTS[:4])  # Pet Bus, Editorial Portrait, Brutalist Courtyard, Ceramic Teapot
    eval_pick = td.select_stratified_eval_rows(eval_rows, k=4)

    # 2. Pre-encode ALL text strings & SceneDocs ONCE with Lucia 2B!
    all_texts: List[str] = [" "]
    def _reg(s: str) -> str:
        if s not in all_texts:
            all_texts.append(s)
        return s

    for _, p in N1_CASES:
        _reg(p)
        _reg(format_avoid_prompt(p, ["anime", "cartoon", "illustration", "drawing"]))
        _reg(format_avoid_prompt(p, ["photorealistic photograph", "dslr camera", "realistic"]))
    _reg(N1_NEG_PHOTO)
    _reg(N1_NEG_ILLUST)
    for _, p, ng in N2_CASES:
        _reg(p)
        _reg(ng)
        _reg(format_avoid_prompt(p, [t.strip() for t in ng.split(",")]))
    for _, p in N3_CASES:
        _reg(p)
    _reg(N3_NEG_COOL)
    _reg(N3_NEG_WARM)
    for _, p in N4_CASES:
        _reg(p)
    _reg(N4_NEG_DEFECT)
    _reg(N5_PROMPT)
    _reg(N5_NEG)
    for sh_it in N6_SHOWCASE:
        _reg(sh_it["prompt"])
    for ev_it in eval_pick:
        _reg(ev_it["prompt"])

    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, lora_id).merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    txt_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for s0 in range(0, len(all_texts), 32):
        sub = all_texts[s0 : s0 + 32]
        enc = tok(sub, padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        mb = am.bool()
        h = h * mb.unsqueeze(-1).to(h.dtype)
        for bi, s in enumerate(sub):
            txt_cache[s] = (h[bi : bi + 1].cpu(), mb[bi : bi + 1].cpu())

    # Encode N6 Showcase SceneDocs once
    n6_se = torch.zeros((len(N6_SHOWCASE), MAX_SCENE_SECTIONS, 2048), dtype=torch.bfloat16)
    n6_sr = torch.zeros((len(N6_SHOWCASE), MAX_SCENE_SECTIONS), dtype=torch.long)
    n6_sf = torch.zeros((len(N6_SHOWCASE), MAX_SCENE_SECTIONS), dtype=torch.long)
    n6_sp = torch.full((len(N6_SHOWCASE), MAX_SCENE_SECTIONS), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
    n6_sv = torch.zeros((len(N6_SHOWCASE), MAX_SCENE_SECTIONS), dtype=torch.bool)
    for bi, sh_it in enumerate(N6_SHOWCASE):
        doc = parse_lucia_document(sh_it["doc_text"], depth="deep")
        rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
        enc_d = tok([rtxt], truncation=True, max_length=MAX_DOC_TOKENS, return_offsets_mapping=True, return_tensors="pt")
        offs = enc_d.pop("offset_mapping")[0].tolist()
        id_d, am_d = enc_d["input_ids"].to(device), enc_d["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            hd = lm(input_ids=id_d, attention_mask=am_d, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2][0].float().cpu()
        vl = int(am_d[0].sum().item())
        for si, (sec, c0, c1) in enumerate(spans[:MAX_SCENE_SECTIONS]):
            if sec.provenance == "unknown":
                continue
            tidx = [ti for ti in range(vl) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0) and (offs[ti][0] < c1)]
            if not tidx:
                continue
            sp_h = hd[tidx]
            n6_se[bi, si] = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
            n6_sr[bi, si], n6_sf[bi, si], n6_sp[bi, si], n6_sv[bi, si] = int(sec.role_id), int(sec.facet_id), int(sec.provenance_id), True

    del lm, bm, inner, tok
    gc.collect()
    torch.cuda.empty_cache()

    def _pack(strs: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        hs = torch.cat([txt_cache[s][0] for s in strs], dim=0).to(device)
        ms = torch.cat([txt_cache[s][1] for s in strs], dim=0).to(device)
        return hs, ms

    unc_e, unc_m = _pack([" "])

    # Load FLUX.2 VAE + Depth-Anything-V2 for N6 Blind 3D Spine check on held-out val images
    reader = _ParquetImageReader()
    gt_eval_pils = [reader.read_rgb(r["pq"], r["row"], r["col"], 256, 256) for r in eval_pick]
    reader.close()
    da_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    da_mod = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
    inp_da = da_proc(images=gt_eval_pils, return_tensors="pt").to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_d = da_mod(**inp_da).predicted_depth
    d_r = F.interpolate(pred_d.float().unsqueeze(1), size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
    flat = d_r.reshape(d_r.shape[0], -1)
    lo, hi = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1), torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
    d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)
    gt_u0 = torch.stack([extract_undertone_from_real_image(d_norm[bi], out_h=32, out_w=32, patch_size=2).undertone.float() for bi in range(len(gt_eval_pils))], dim=0).to(device)
    del da_mod, da_proc
    gc.collect()
    torch.cuda.empty_cache()

    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)
    # Encode GT val RGBs for Blind 3D Spine probe
    gt_arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in gt_eval_pils], axis=0)
    gt_z = _normalize_flux2_latents(vae.encode(torch.from_numpy(gt_arr).permute(0, 3, 1, 2).to(device)).latent_dist.mean, mean_32, std_32)
    gt_xtok, _, _ = _patchify_4d(gt_z, 2)
    ev_c, ev_m = _pack([r["prompt"] for r in eval_pick])

    # Load all models sequentially, sample all N1-N6 outputs on IDENTICAL seeds!
    # Configs:
    #   "Arm0a_Naive" -> arm0 weights + naive 2-branch replacement `v_neg + cfg*(v_pos - v_neg)` (25 midpoint)
    #   "Arm0b_APG"   -> arm0 weights + decoupled APG + CFG-Zero* + Interval [0.15, 0.88] (18 dpm2m)
    #   "Arm1_Avoid"  -> arm1 weights + decoupled APG + CFG-Zero* + Interval [0.15, 0.88] (18 dpm2m)
    #   "Arm2_Anchor" -> arm2 weights + decoupled APG + CFG-Zero* + Interval [0.15, 0.88] (18 dpm2m)
    eval_configs = [
        ("Arm0a_Naive", arm_ckpts["arm0_control"], "naive"),
        ("Arm0b_APG", arm_ckpts["arm0_control"], "apg"),
        ("Arm1_Avoid", arm_ckpts["arm1_clean_avoid"], "apg"),
        ("Arm2_Anchor", arm_ckpts["arm2_avoid_defect2pct"], "apg"),
    ]

    imgs: Dict[str, Dict[str, Any]] = {}
    metrics: Dict[str, Any] = {"configs": {}}

    for cname, ckpt_path, mode in eval_configs:
        print(f"  [EVAL {cname}] Loading {ckpt_path} (mode={mode})...", flush=True)
        dit = td.build_chicken_run_dit("706m", flow_shift=1.5, fast_sdpa=True, device=device)
        td.load_resume_weights(dit, ckpt_path, hf_token=hf_token or None)
        dit.eval()

        def _gen(
            prompts: Sequence[str],
            negs: Optional[Sequence[str]] = None,
            *,
            seed: int,
            cfg: float = 4.8,
            neg_scale: float = 2.0,
            sc_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        ) -> List[Image.Image]:
            pc, pm = _pack(prompts)
            if negs is None:
                # Bare / positive-only sampling
                z = td.sample_chicken_ode(
                    dit, pc, pm, unc_e, unc_m,
                    scene_cond=(sc_tuple[0] if sc_tuple else None),
                    scene_mask=(sc_tuple[1] if sc_tuple else None),
                    scene_global=(sc_tuple[2] if sc_tuple else None),
                    lat_h=32, lat_w=32, imprint3d_scale=0.0,
                    steps=(25 if mode == "naive" else 18),
                    cfg=cfg, shift=1.5, seed=seed, batch_size=4,
                    method=("midpoint" if mode == "naive" else "dpm2m"),
                    guidance_mode=("standard" if mode == "naive" else "apg"),
                    apg_eta=0.1, cfg_zero_star=(mode != "naive"),
                    cfg_interval=(None if mode == "naive" else (0.15, 0.88)),
                )
            elif mode == "naive":
                # Classic naive 2-branch negative replacement (`v_neg + cfg*(v_pos - v_neg)`)
                nc, nm = _pack(negs)
                z = td.sample_chicken_ode(
                    dit, pc, pm, None, None,
                    neg_cond=nc, neg_valid_mask=nm,
                    lat_h=32, lat_w=32, imprint3d_scale=0.0,
                    steps=25, cfg=cfg, shift=1.5, seed=seed, batch_size=4,
                    method="midpoint", guidance_mode="standard",
                )
            else:
                # Decoupled 3-branch APG + CFG-Zero* + Interval-CFG [0.15, 0.88]
                nc, nm = _pack(negs)
                z = td.sample_chicken_ode(
                    dit, pc, pm, unc_e, unc_m,
                    neg_cond=nc, neg_valid_mask=nm, neg_scale=neg_scale,
                    lat_h=32, lat_w=32, imprint3d_scale=0.0,
                    steps=18, cfg=cfg, shift=1.5, seed=seed, batch_size=4,
                    method="dpm2m", guidance_mode="apg", apg_eta=0.1, apg_norm_cap=15.0,
                    cfg_zero_star=True, cfg_interval=(0.15, 0.88),
                )
            return _pil_from_norm_latent(vae, z, mean_32, std_32, device)

        c_out: Dict[str, Any] = {}
        # N1: Domain/Style Repulsion (bare, neg=anime->photo, neg=photo->illust, plus inline avoid 1-NFE!)
        n1_p = [p for _, p in N1_CASES]
        c_out["n1_bare"] = _gen(n1_p, None, seed=1100)
        c_out["n1_to_photo"] = _gen(n1_p, [N1_NEG_PHOTO] * len(n1_p), seed=1100, neg_scale=2.2)
        c_out["n1_to_illust"] = _gen(n1_p, [N1_NEG_ILLUST] * len(n1_p), seed=1100, neg_scale=2.2)
        c_out["n1_inline_photo"] = _gen([format_avoid_prompt(p, ["anime", "cartoon", "illustration", "drawing"]) for p in n1_p], None, seed=1100)

        # N2: Object & Attribute Suppression
        n2_p = [p for _, p, _ in N2_CASES]
        n2_ng = [ng for _, _, ng in N2_CASES]
        c_out["n2_bare"] = _gen(n2_p, None, seed=2200)
        c_out["n2_neg"] = _gen(n2_p, n2_ng, seed=2200, neg_scale=2.2)
        c_out["n2_inline"] = _gen([format_avoid_prompt(p, [t.strip() for t in ng.split(",")]) for p, ng in zip(n2_p, n2_ng)], None, seed=2200)

        # N3: Palette / Lighting Repulsion
        n3_p = [p for _, p in N3_CASES]
        c_out["n3_bare"] = _gen(n3_p, None, seed=3300)
        c_out["n3_neg_cool"] = _gen(n3_p, [N3_NEG_COOL] * len(n3_p), seed=3300, neg_scale=2.2)
        c_out["n3_neg_warm"] = _gen(n3_p, [N3_NEG_WARM] * len(n3_p), seed=3300, neg_scale=2.2)

        # N4: Quality-Defect Negatives
        n4_p = [p for _, p in N4_CASES]
        c_out["n4_bare"] = _gen(n4_p, None, seed=4400)
        c_out["n4_neg"] = _gen(n4_p, [N4_NEG_DEFECT] * len(n4_p), seed=4400, neg_scale=2.0)

        # N5: Guidance Stability Sweep (w_neg = 0.0, 1.5, 3.0, 5.0, 7.5)
        n5_imgs = []
        for ws in N5_SCALES:
            if ws == 0.0:
                n5_imgs.append(_gen([N5_PROMPT], None, seed=5500, cfg=4.5)[0])
            elif mode == "naive":
                # For naive replacement, cranking cfg shows classic coupled burn
                n5_imgs.append(_gen([N5_PROMPT], [N5_NEG], seed=5500, cfg=4.5 + 0.6 * ws)[0])
            else:
                n5_imgs.append(_gen([N5_PROMPT], [N5_NEG], seed=5500, cfg=4.5, neg_scale=ws)[0])
        c_out["n5_sweep"] = n5_imgs

        # N6: Zero-Regression Gate (Bare T2I + Dual Eng+SceneDoc + Blind 3D Spine r_detrend!)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sc_n6 = dit.scene_encoder(n6_se.to(device), n6_sr.to(device), n6_sf.to(device), n6_sp.to(device), n6_sv.to(device))
        n6_p = [it["prompt"] for it in N6_SHOWCASE]
        c_out["n6_bare"] = _gen(n6_p, None, seed=6600, cfg=4.8)
        c_out["n6_dual"] = _gen(n6_p, None, seed=6600, cfg=3.8, sc_tuple=(sc_n6.scene_tokens, sc_n6.scene_mask, sc_n6.scene_global))

        # Blind 3D Spine quantitative check at t=0.02 on clean held-out val images (zero 3D input!)
        n_ev_3d = int(gt_xtok.shape[0])
        t_b = torch.full((n_ev_3d,), 0.02, device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, p3d_blind, _ = dit.forward_with_imprint3d(
                gt_xtok, t_b, 16, 16,
                cond=unc_e.expand(n_ev_3d, -1, -1), cond_valid_mask=unc_m.expand(n_ev_3d, -1),
                imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
                return_imprint3d_pred=True,
            )
        dg_list: List[Dict[str, float]] = []
        if p3d_blind is not None and ("depth_inv" in p3d_blind or "depth" in p3d_blind):
            pd_map = (p3d_blind["depth_inv"] if "depth_inv" in p3d_blind else p3d_blind["depth"]).float().squeeze(1)
            gd_map = gt_u0[:, 0].float()
            for bi in range(n_ev_3d):
                dg_list.append(compute_depth_gauges(pd_map[bi], gd_map[bi]))
        r_detrend_mean = float(np.mean([m["r_detrend"] for m in dg_list])) if dg_list else 0.0
        r_raw_mean = float(np.mean([m["r_raw"] for m in dg_list])) if dg_list else 0.0

        # Quantitative stats summary for this config
        n3_warm_delta = float(np.mean([_image_stats(im)["warm_cool"] for im in c_out["n3_neg_cool"]]) - np.mean([_image_stats(im)["warm_cool"] for im in c_out["n3_neg_warm"]]))
        n4_bare_st = [_image_stats(im) for im in c_out["n4_bare"]]
        n4_neg_st = [_image_stats(im) for im in c_out["n4_neg"]]
        n5_st = [_image_stats(im) for im in c_out["n5_sweep"]]
        n6_bare_st = [_image_stats(im) for im in c_out["n6_bare"]]
        n6_dual_st = [_image_stats(im) for im in c_out["n6_dual"]]

        metrics["configs"][cname] = {
            "mode": mode,
            "n3_warm_minus_cool_shift": round(n3_warm_delta, 4),
            "n3_clip_frac_mean": round(float(np.mean([_image_stats(im)["clip_frac"] for im in (c_out["n3_neg_cool"] + c_out["n3_neg_warm"])])), 4),
            "n4_bare_sharp": round(float(np.mean([s["sharp"] for s in n4_bare_st])), 5),
            "n4_neg_sharp": round(float(np.mean([s["sharp"] for s in n4_neg_st])), 5),
            "n4_sharp_delta": round(float(np.mean([s["sharp"] for s in n4_neg_st]) - np.mean([s["sharp"] for s in n4_bare_st])), 5),
            "n4_neg_clip_frac": round(float(np.mean([s["clip_frac"] for s in n4_neg_st])), 4),
            "n4_neg_sat": round(float(np.mean([s["sat_mean"] for s in n4_neg_st])), 4),
            "n5_sat_by_scale": [s["sat_mean"] for s in n5_st],
            "n5_clip_by_scale": [s["clip_frac"] for s in n5_st],
            "n5_sharp_by_scale": [s["sharp"] for s in n5_st],
            "n6_bare_sharp": round(float(np.mean([s["sharp"] for s in n6_bare_st])), 5),
            "n6_dual_sharp": round(float(np.mean([s["sharp"] for s in n6_dual_st])), 5),
            "n6_bare_sat": round(float(np.mean([s["sat_mean"] for s in n6_bare_st])), 4),
            "n6_blind_3d_r_detrend": round(r_detrend_mean, 4),
            "n6_blind_3d_r_raw": round(r_raw_mean, 4),
        }
        imgs[cname] = c_out
        print(f"  [METRICS {cname}] {json.dumps(metrics['configs'][cname])}", flush=True)
        del dit
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Assemble ALL 6 Contact Sheets (`N1`-`N6`)!
    sheet_paths: Dict[str, Path] = {}
    cnames = [c[0] for c in eval_configs]

    # Sheet N1: Domain/Style Repulsion (rows = 4 prompts; cols = Bare(0b) | 0a->Photo | 0b->Photo | 1->Photo | 2->Photo | 0b->Illust | 1->Illust | 2->Illust | 1 InlineAvoid)
    rows_n1 = []
    for i, (tag, _) in enumerate(N1_CASES):
        rows_n1.append([
            (imgs["Arm0b_APG"]["n1_bare"][i], f"{tag}\nBare (neg='')"),
            (imgs["Arm0a_Naive"]["n1_to_photo"][i], "Arm0a Naive\nneg=anime->Photo"),
            (imgs["Arm0b_APG"]["n1_to_photo"][i], "Arm0b APG-Only\nneg=anime->Photo"),
            (imgs["Arm1_Avoid"]["n1_to_photo"][i], "Arm1 CleanAvoid\nneg=anime->Photo"),
            (imgs["Arm2_Anchor"]["n1_to_photo"][i], "Arm2 FullAnchor\nneg=anime->Photo"),
            (imgs["Arm0b_APG"]["n1_to_illust"][i], "Arm0b APG-Only\nneg=photo->Illust"),
            (imgs["Arm1_Avoid"]["n1_to_illust"][i], "Arm1 CleanAvoid\nneg=photo->Illust"),
            (imgs["Arm2_Anchor"]["n1_to_illust"][i], "Arm2 FullAnchor\nneg=photo->Illust"),
            (imgs["Arm1_Avoid"]["n1_inline_photo"][i], "Arm1 Inline avoid:\n(1-NFE zero cost!)"),
        ])
    p_n1 = out_dir / "sheet_N1_style_domain_repulsion.png"
    _make_labeled_grid(rows_n1, "N1: Cross-Style & Domain Repulsion (Matched Seeds, 256px)", "Comparing Bare vs Naive vs Inference-Only APG vs Arm1 CleanAvoid vs Arm2 FullAnchor + 1-NFE Inline avoid:").save(p_n1)
    sheet_paths["N1"] = p_n1

    # Sheet N2: Object & Attribute Suppression
    rows_n2 = []
    for i, (tag, _, ng) in enumerate(N2_CASES):
        rows_n2.append([
            (imgs["Arm0b_APG"]["n2_bare"][i], f"{tag}\nBare (neg='')"),
            (imgs["Arm0a_Naive"]["n2_neg"][i], f"Arm0a Naive\nneg={ng[:24]}"),
            (imgs["Arm0b_APG"]["n2_neg"][i], "Arm0b APG-Only\n(Decoupled)"),
            (imgs["Arm1_Avoid"]["n2_neg"][i], "Arm1 CleanAvoid\n(Decoupled)"),
            (imgs["Arm2_Anchor"]["n2_neg"][i], "Arm2 FullAnchor\n(Decoupled)"),
            (imgs["Arm1_Avoid"]["n2_inline"][i], "Arm1 Inline avoid:\n(1-NFE zero cost!)"),
        ])
    p_n2 = out_dir / "sheet_N2_object_attr_suppression.png"
    _make_labeled_grid(rows_n2, "N2: Object & Attribute Suppression (Matched Seeds, 256px)", "Cafe(no mug/laptop) | Man(no glasses/beard/hat) | Woman(no hat/bag) | Room(no tv/plant/lamp)").save(p_n2)
    sheet_paths["N2"] = p_n2

    # Sheet N3: Palette / Lighting Repulsion
    rows_n3 = []
    for i, (tag, _) in enumerate(N3_CASES):
        rows_n3.append([
            (imgs["Arm0b_APG"]["n3_bare"][i], f"{tag}\nBare (neg='')"),
            (imgs["Arm0a_Naive"]["n3_neg_cool"][i], "Arm0a Naive\nneg=night/blue"),
            (imgs["Arm0b_APG"]["n3_neg_cool"][i], "Arm0b APG\nneg=night/blue"),
            (imgs["Arm1_Avoid"]["n3_neg_cool"][i], "Arm1 Avoid\nneg=night/blue"),
            (imgs["Arm2_Anchor"]["n3_neg_cool"][i], "Arm2 Anchor\nneg=night/blue"),
            (imgs["Arm0b_APG"]["n3_neg_warm"][i], "Arm0b APG\nneg=sunset/orange"),
            (imgs["Arm1_Avoid"]["n3_neg_warm"][i], "Arm1 Avoid\nneg=sunset/orange"),
            (imgs["Arm2_Anchor"]["n3_neg_warm"][i], "Arm2 Anchor\nneg=sunset/orange"),
        ])
    p_n3 = out_dir / "sheet_N3_palette_lighting_repulsion.png"
    _make_labeled_grid(rows_n3, "N3: Palette & Lighting Repulsion (Zero Chroma Clipping Check, 256px)", "Left half: repelling night/dark/blue | Right half: repelling sunset/orange/warm").save(p_n3)
    sheet_paths["N3"] = p_n3

    # Sheet N4: Quality-Defect Negatives (Hands, Portrait, Architecture, Still Life)
    rows_n4 = []
    for i, (tag, _) in enumerate(N4_CASES):
        rows_n4.append([
            (imgs["Arm0b_APG"]["n4_bare"][i], f"{tag}\nArm0 Bare"),
            (imgs["Arm0a_Naive"]["n4_neg"][i], "Arm0a Naive\nneg=blur/oversat/border"),
            (imgs["Arm0b_APG"]["n4_neg"][i], "Arm0b APG-Only\nneg=blur/oversat/border"),
            (imgs["Arm1_Avoid"]["n4_neg"][i], "Arm1 CleanAvoid\nneg=blur/oversat/border"),
            (imgs["Arm2_Anchor"]["n4_bare"][i], "Arm2 FullAnchor\nBare (0% pollution?)"),
            (imgs["Arm2_Anchor"]["n4_neg"][i], "Arm2 FullAnchor\nneg=blur/oversat/border"),
        ])
    p_n4 = out_dir / "sheet_N4_quality_defect_negatives.png"
    _make_labeled_grid(rows_n4, "N4: Quality-Defect Negatives (Hands, Portrait, Architecture, Still Life)", "Testing blurry, oversaturated, washed out, jpeg, white border, deformed hands").save(p_n4)
    sheet_paths["N4"] = p_n4

    # Sheet N5: Guidance Stability Sweep (w_neg = 0.0 -> 7.5)
    rows_n5 = []
    for cname in cnames:
        row_c = []
        for si, ws in enumerate(N5_SCALES):
            st_i = _image_stats(imgs[cname]["n5_sweep"][si])
            row_c.append((imgs[cname]["n5_sweep"][si], f"{cname}\nw_neg={ws:.1f} sat={st_i['sat_mean']:.2f} clip={st_i['clip_frac']:.2f}"))
        rows_n5.append(row_c)
    p_n5 = out_dir / "sheet_N5_w_neg_stability_sweep.png"
    _make_labeled_grid(rows_n5, "N5: Guidance Stability Sweep (w_neg = 0.0 -> 7.5, Matched Seed)", "Checks saturation stability & neon-frying threshold across Arm0a, Arm0b, Arm1, Arm2").save(p_n5)
    sheet_paths["N5"] = p_n5

    # Sheet N6: Zero-Regression Gate (Bare T2I & Dual Eng+SceneDoc with neg='')
    rows_n6 = []
    for i, sh_it in enumerate(N6_SHOWCASE):
        tag = sh_it["label"][:22]
        rows_n6.append([
            (imgs["Arm0b_APG"]["n6_bare"][i], f"{tag}\nArm0 Bare"),
            (imgs["Arm1_Avoid"]["n6_bare"][i], "Arm1 CleanAvoid\nBare (neg='')"),
            (imgs["Arm2_Anchor"]["n6_bare"][i], "Arm2 FullAnchor\nBare (neg='')"),
            (imgs["Arm0b_APG"]["n6_dual"][i], "Arm0 Control\nDual Eng+SceneDoc"),
            (imgs["Arm1_Avoid"]["n6_dual"][i], "Arm1 CleanAvoid\nDual Eng+SceneDoc"),
            (imgs["Arm2_Anchor"]["n6_dual"][i], "Arm2 FullAnchor\nDual Eng+SceneDoc"),
        ])
    p_n6 = out_dir / "sheet_N6_zero_regression_gate.png"
    _make_labeled_grid(rows_n6, "N6: Zero-Regression Gate (Bare T2I + Dual SceneDoc, neg='')", "Verifying negative-prompt training causes ZERO quality or SceneDoc/3D degradation").save(p_n6)
    sheet_paths["N6"] = p_n6

    metrics["sheet_paths"] = {k: str(v) for k, v in sheet_paths.items()}
    return metrics


# --------------------------------------------------------------------------- Main

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=["all", "speed", "crucible"])
    ap.add_argument("--volume-dir", default=DEFAULT_VOLUME_DIR)
    ap.add_argument("--extraction-repo", default="AbstractPhil/qwen-thinking-images")
    ap.add_argument("--cache-dir", default="/content/crucible_256_cache")
    ap.add_argument("--out-dir", default="/content/crucible_256_out")
    ap.add_argument("--latent-stats-json", required=True)
    ap.add_argument("--init-ckpt", default=DEFAULT_INIT_CKPT)
    ap.add_argument("--hf-upload-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--upload-stage-tag", default="crucible_256_speed_neg")
    ap.add_argument("--max-train-rows", type=int, default=16000)
    ap.add_argument("--arm-steps", type=int, default=1500)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=8.0e-5)
    ap.add_argument("--compile-arms", action="store_true", default=True)
    ap.add_argument("--no-compile-arms", dest="compile_arms", action="store_false")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--upload-hf", action="store_true", default=True)
    ap.add_argument("--no-upload-hf", dest="upload_hf", action="store_false")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    rank, world, _, device = td.init_dist_if_launched()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not hf_tok:
        try:
            from huggingface_hub import HfFolder
            hf_tok = HfFolder.get_token() or ""
        except Exception:
            hf_tok = ""

    # Phase A: GPU Speed Benchmark Matrix + FP8 Parity Gate
    if args.phase in ("all", "speed"):
        run_phase_a_benchmarks(
            init_ckpt=args.init_ckpt,
            hf_token=hf_tok,
            out_dir=out_dir,
            rank=rank,
            world=world,
            device=device,
        )
        if rank == 0 and args.upload_hf and hf_tok:
            _hf_upload_files(
                args.hf_upload_repo,
                args.upload_stage_tag,
                [(out_dir / "speed_benchmark_receipt.json", "speed_benchmark_receipt.json")],
                hf_tok,
            )
            print(f"[HF] Uploaded Phase A speed_benchmark_receipt.json -> {args.hf_upload_repo}/stages/{args.upload_stage_tag}/", flush=True)
        if dist.is_initialized():
            dist.barrier()

    # Phase B: 256x256 3-Arm Negative-Prompting Crucible
    if args.phase in ("all", "crucible"):
        shards_dir, eval_rows, mean_32, std_32 = build_or_load_crucible_cache_ddp(
            volume_dir=Path(args.volume_dir),
            extraction_repo=args.extraction_repo,
            cache_root=Path(args.cache_dir),
            latent_stats_json=Path(args.latent_stats_json),
            max_train_rows=int(args.max_train_rows),
            rank=rank,
            world=world,
            device=device,
            seed=int(args.seed),
            hf_token=hf_tok,
        )
        store = CrucibleStore(shards_dir)
        arm_specs = [
            ("arm0_control", 0.0, 0.0),
            ("arm1_clean_avoid", 0.20, 0.0),
            ("arm2_avoid_defect2pct", 0.20, 0.02),
        ]
        arm_ckpts: Dict[str, str] = {}
        arm_train_recs: Dict[str, Any] = {}
        for arm_name, av_p, def_p in arm_specs:
            ckpt_p, rec = train_crucible_arm_ddp(
                arm_name=arm_name,
                avoid_prob=av_p,
                defect_prob=def_p,
                init_ckpt=args.init_ckpt,
                hf_token=hf_tok,
                store=store,
                out_dir=out_dir,
                steps=int(args.arm_steps),
                micro_batch=int(args.micro_batch),
                grad_accum=int(args.grad_accum),
                lr=float(args.lr),
                use_compile=bool(args.compile_arms),
                rank=rank,
                world=world,
                device=device,
                seed=int(args.seed),
            )
            arm_ckpts[arm_name] = str(ckpt_p)
            arm_train_recs[arm_name] = rec

        if rank == 0:
            eval_metrics = evaluate_n1_to_n6_battery(
                arm_ckpts=arm_ckpts,
                eval_rows=eval_rows,
                mean_32=mean_32,
                std_32=std_32,
                hf_token=hf_tok,
                out_dir=out_dir,
                device=device,
            )
            full_crucible = {
                "init_ckpt": args.init_ckpt,
                "max_train_rows": int(args.max_train_rows),
                "arm_steps": int(args.arm_steps),
                "arms_train": arm_train_recs,
                "n1_to_n6_eval": eval_metrics,
            }
            m_path = out_dir / "neg_crucible_256_metrics.json"
            m_path.write_text(json.dumps(full_crucible, indent=2), encoding="utf-8")
            print(f"\n[PHASE B DONE] Saved {m_path}", flush=True)
            if args.upload_hf and hf_tok:
                up_pairs = [(m_path, "neg_crucible_256_metrics.json")]
                for k, sp in eval_metrics["sheet_paths"].items():
                    lp = Path(sp)
                    up_pairs.append((lp, lp.name))
                _hf_upload_files(args.hf_upload_repo, args.upload_stage_tag, up_pairs, hf_tok)
                print(
                    f"[HF] Uploaded all N1-N6 sheets + metrics -> "
                    f"https://huggingface.co/{args.hf_upload_repo}/tree/main/stages/{args.upload_stage_tag}",
                    flush=True,
                )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
