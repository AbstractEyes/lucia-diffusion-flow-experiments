#!/usr/bin/env python3
"""Interactive Local Gradio Playground for UnifiedFlowDiT (289M) 512 -> 768 Multi-Aspect + 3D Blob Control.

Supports hot-swapping checkpoints from:
  - 768px Upscale periodic pHEMA g=8 checkpoints (3k, 6k, 9k) on Hugging Face
  - 768px Upscale Final V1 AutoModel repo (`AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1`)
  - 512px Baseline Scene-Blob Coop V2 (`AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2`)
  - Any custom local `.safetensors` file, local HF bundle directory, HF repo ID, or `repo_id::path_in_repo`

Features:
  1. Low-VRAM CPU offload (`--no-low-vram` to keep everything resident on GPU) + Lucia 2B prompt embedding cache.
  2. Tab 1: Text-to-Image across all 8 native trained buckets (5x 768px + 3x 512px) & custom WxH, with
     Midpoint / Euler ODE, CFG toggle, resolution-aware auto-shift (`3.1` >= 500k px, `2.5` otherwise), and batching.
  3. Tab 2: Interactive 3D Primitive Blob Designer (up to 3 blobs) with live 3D clay + cluster preview,
     CoreImprint3D + ZeroBornSceneBlobBridge + Simplex Rotary FIND controls, and one-click bit-identical-text
     Causal Swap (`A|B` vs `B|A`) verification.
  4. Tab 3: Photo -> 3D Undertone / Blob Morph Reskinning via Depth-Anything-V2 (Level 0 exact 3D, Level 1 soft
     Gaussian envelope, Level 2 analytical fitted primitive blobs).
  5. Tab 4: Blind RGB 3D Spine Inspector (inverse depth, camera-space normals, foreground probability mask).

Strict Engineering Guarantees:
  - Master `UnifiedFlowDiT` weights and `patch_out` velocity readout remain strictly `fp32` (never quantized).
  - Zero showcase censoring or redaction (`GENERATION_SAFETY_DOCKET.md` Rule #4).
  - Clean cross-version compatibility across Gradio 4.x, 5.x, and 6.x.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import inspect
import json
import math
import os
import random
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

# Ensure local `src/` and sibling `geofractal/src/` are importable when launched directly
_APP_ROOT = Path(__file__).resolve().parents[1]
_SIBLING_GEOFRACTAL_SRC = _APP_ROOT.parent / "geofractal" / "src"
for _p in (str(_APP_ROOT / "src"), str(_SIBLING_GEOFRACTAL_SRC)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    PhaseKeyBank,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
)
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    LuciaSceneDocumentEncoderConfig,
)
from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    BlobUndertoneBundle,
    extract_undertone_from_real_image,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    coarsen_undertone_to_soft_blob,
    compute_laplacian_sharpness,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (  # noqa: E402
    PRIMITIVE_SHAPES,
    FittedPrimitive3D,
    build_custom_primitives_undertone,
    fit_primitive_blobs_from_masks_and_depth,
)
from lucia_flow_exp.imprint_3d.scene3d import ID_FIRST_BLOB  # noqa: E402

try:
    from lucia_flow_exp.upscale_768.corpus import (  # noqa: E402
        ALL_BUCKETS,
        BUCKETS_512,
        BUCKETS_768,
        MAX_CLUSTERS,
        MAX_SEQ_LEN,
        BucketSpec,
        _expand_32_to_128,
        build_structured_blob_prompt,
    )
except ImportError:
    # Exact bit-identical fallback if optional training-only `pyarrow` is not installed locally
    @dataclass(frozen=True)
    class BucketSpec:  # type: ignore[no-redef]
        name: str
        width: int
        height: int
        tier: str
        flow_shift: float

        @property
        def lat_h(self) -> int:
            return self.height // 8

        @property
        def lat_w(self) -> int:
            return self.width // 8

        @property
        def gh(self) -> int:
            return self.height // 16

        @property
        def gw(self) -> int:
            return self.width // 16

        @property
        def aspect(self) -> float:
            return float(self.width) / float(self.height)

    BUCKETS_768: Tuple[BucketSpec, ...] = (  # type: ignore[no-redef]
        BucketSpec("768x768", 768, 768, "768", 3.1),
        BucketSpec("896x640", 896, 640, "768", 3.1),
        BucketSpec("640x896", 640, 896, "768", 3.1),
        BucketSpec("960x576", 960, 576, "768", 3.1),
        BucketSpec("576x960", 576, 960, "768", 3.1),
    )
    BUCKETS_512: Tuple[BucketSpec, ...] = (  # type: ignore[no-redef]
        BucketSpec("512x512", 512, 512, "512", 2.5),
        BucketSpec("640x448", 640, 448, "512", 2.5),
        BucketSpec("448x640", 448, 640, "512", 2.5),
    )
    ALL_BUCKETS: Dict[str, BucketSpec] = {b.name: b for b in (*BUCKETS_768, *BUCKETS_512)}  # type: ignore[no-redef]
    MAX_CLUSTERS = 6  # type: ignore[no-redef]
    MAX_SEQ_LEN = 128  # type: ignore[no-redef]

    def _expand_32_to_128(v: torch.Tensor) -> torch.Tensor:  # type: ignore[no-redef]
        v = v.detach().float().reshape(-1)
        if v.numel() == 128:
            return v
        if v.numel() == 32:
            return v.view(32, 1).expand(32, 4).reshape(128)
        raise ValueError(f"Expected 32 or 128 latent stats, got {v.numel()}")

    def build_structured_blob_prompt(  # type: ignore[no-redef]
        blob_labels: Sequence[Tuple[int, str]],
        *,
        optics_text: str,
        caption_text: Optional[str] = None,
        shuffle_order: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Tuple[str, List[Tuple[int, int, int]]]:
        items = list(blob_labels[:MAX_CLUSTERS])
        if shuffle_order and len(items) > 1:
            (rng or random).shuffle(items)
        parts: List[str] = []
        spans: List[Tuple[int, int, int]] = []
        cursor = 0
        if items:
            prefix = "Scene subjects: "
            parts.append(prefix)
            cursor += len(prefix)
            for idx, (cid, label) in enumerate(items):
                if idx > 0:
                    sep = ", "
                    parts.append(sep)
                    cursor += len(sep)
                low_l = label.lower()
                if low_l.startswith(("a ", "an ", "the ")):
                    seg = label
                else:
                    art = "an" if (low_l and low_l[0] in "aeiou") else "a"
                    seg = f"{art} {label}"
                c0, c1 = cursor, cursor + len(seg)
                parts.append(seg)
                spans.append((int(cid), c0, c1))
                cursor = c1
            tail = f". Lighting: {optics_text}."
            parts.append(tail)
            cursor += len(tail)
        else:
            head = f"Lighting: {optics_text}."
            parts.append(head)
            cursor += len(head)
        if caption_text and caption_text.strip():
            parts.append(f" {caption_text.strip()}")
        return "".join(parts), spans


try:
    import gradio as gr
except ImportError:
    gr = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- Constants & Presets

DEFAULT_BASE_V2_REPO = "AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2"
DEFAULT_OUT_MODEL_REPO = "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"
DEFAULT_UPLOAD_REPO = "AbstractPhil/lucia-diffusion-flow-loras"
DEFAULT_UPLOAD_PREFIX = "upscale_768_scene_blob_v1"

DEFAULT_VAE_ID = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_TEXT_ENCODER_ID = "Qwen/Qwen3.5-2B"
DEFAULT_LORA_ADAPTER_ID = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

CUSTOM_PRESET_LABEL = "Custom Local / HF Path"

CHECKPOINT_PRESETS: Dict[str, str] = {
    "768px Upscale — Step 3,000 (pHEMA g=8)": (
        f"{DEFAULT_UPLOAD_REPO}::{DEFAULT_UPLOAD_PREFIX}/checkpoints/ckpt_step003000_phema_g8.safetensors"
    ),
    "768px Upscale — Step 6,000 (pHEMA g=8)": (
        f"{DEFAULT_UPLOAD_REPO}::{DEFAULT_UPLOAD_PREFIX}/checkpoints/ckpt_step006000_phema_g8.safetensors"
    ),
    "768px Upscale — Step 9,000 (pHEMA g=8)": (
        f"{DEFAULT_UPLOAD_REPO}::{DEFAULT_UPLOAD_PREFIX}/checkpoints/ckpt_step009000_phema_g8.safetensors"
    ),
    "768px Upscale — Final V1 (AutoModel Repo)": DEFAULT_OUT_MODEL_REPO,
    "512px Baseline — Scene-Blob Coop V2": DEFAULT_BASE_V2_REPO,
    CUSTOM_PRESET_LABEL: "",
}

RESOLUTION_PRESETS: Dict[str, Optional[Tuple[int, int]]] = {
    "768x768 (1:1)": (768, 768),
    "896x640 (7:5)": (896, 640),
    "640x896 (5:7)": (640, 896),
    "960x576 (5:3)": (960, 576),
    "576x960 (3:5)": (576, 960),
    "512x512 (1:1)": (512, 512),
    "640x448 (10:7)": (640, 448),
    "448x640 (7:10)": (448, 640),
    "Custom": None,
}

DEFAULT_RESOLUTION_PRESET = "768x768 (1:1)"

PROMPT_PRESETS: Dict[str, str] = {
    "Adult Portrait": (
        "close-up natural portrait of a smiling woman in her thirties with wavy chestnut hair and freckles, "
        "wearing a knitted olive sweater, soft window daylight, shallow depth of field, warm wooden studio background"
    ),
    "Still Life": (
        "crisp studio photograph of a glossy red apple beside an ornate vintage brass teapot and a white "
        "ceramic cup on a weathered oak table, warm golden afternoon side light, natural shadows"
    ),
    "Coastal Landscape": (
        "wide landscape photograph of rugged basalt sea cliffs overlooking turquoise ocean waves crashing on "
        "white sand at golden hour, warm glowing clouds across a pastel sky"
    ),
    "Architecture": (
        "architectural photograph of a minimalist sunlit courtyard with warm travertine stone walls, arched "
        "concrete colonnade, still reflecting pool, crisp geometric afternoon shadows"
    ),
    "Liminal Mall": (
        "wide atmospheric photograph of an empty vintage shopping mall atrium at dusk, checkered terrazzo floor "
        "reflecting soft teal fluorescent skylights, potted palms in geometric planters"
    ),
    "Neon Alleyway": (
        "vertical street photograph of a rain-slicked Tokyo alleyway at night, glowing warm amber paper lanterns "
        "and blue neon signs reflecting in puddles on dark cobblestone"
    ),
}

OPTICS_PRESETS: Dict[str, str] = {
    "Warm Golden Sun": "bright golden afternoon window sunlight, warm amber glow, vivid rich colors",
    "Cool Moody Moon": "dim moody cool blue moonlight, dark dramatic shadows, low-key twilight tone",
    "Crisp Studio Daylight": "balanced neutral natural daylight, clean realistic photographic tone",
    "Neon Dusk": "cinematic twilight dusk with vibrant magenta and cyan neon reflections, dramatic moody contrast",
}

DEFAULT_OPTICS_TEXT = "warm natural daylight, crisp photographic detail, wooden table surface"

PHOTO_3D_MODES: Tuple[str, ...] = (
    "Level 0: Exact 16-ch Real-Photo 3D Geometry",
    "Level 1: Soft Gaussian Blob Envelope",
    "Level 2: Analytical Fitted Primitive Blobs",
)

# Distinct readable colors for up to 6 surviving 3D blob clusters (RGB 0..255)
CLUSTER_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (239, 83, 80),   # #1 coral red
    (38, 198, 218),  # #2 cyan teal
    (255, 202, 40),  # #3 amber gold
    (171, 71, 188),  # #4 violet
    (102, 187, 106), # #5 emerald
    (255, 112, 67),  # #6 orange
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


# --------------------------------------------------------------------------- Dataclasses & Spec Parsing

@dataclass(frozen=True)
class CheckpointSpec:
    """Normalized specification for loading a UnifiedFlowDiT checkpoint."""
    kind: str  # "hf_subpath" | "hf_repo" | "local_safetensors" | "local_dir"
    config_source: str
    weights_source: str
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    raw_spec: str = ""


@dataclass(frozen=True)
class BlobSpec:
    """User-editable 3D primitive blob specification from Tab 2."""
    enabled: bool
    description: str
    shape: str = "ellipsoid"
    center_x: float = 0.0
    center_y: float = 0.0
    radius_x: float = 0.25
    radius_y: float = 0.25
    depth: float = 0.65
    thickness: float = 0.14
    angle_deg: float = 0.0


def parse_checkpoint_spec(
    spec: str,
    *,
    base_repo: str = DEFAULT_BASE_V2_REPO,
) -> CheckpointSpec:
    """Parse any local `.safetensors`, local HF dir, HF repo ID, or `repo_id::path_in_repo` specifier."""
    raw = (spec or "").strip()
    base = (base_repo or DEFAULT_BASE_V2_REPO).strip()
    if not raw:
        raw = base

    # 1. Explicit HF subpath syntax: `owner/repo::path/to/file.safetensors`
    if "::" in raw:
        repo_part, file_part = raw.split("::", 1)
        repo_part = repo_part.strip()
        file_part = file_part.strip().lstrip("/")
        if not repo_part or not file_part:
            raise ValueError(f"Invalid `repo_id::path_in_repo` checkpoint spec: {spec!r}")
        return CheckpointSpec(
            kind="hf_subpath",
            config_source=base,
            weights_source=f"{repo_part}::{file_part}",
            repo_id=repo_part,
            filename=file_part,
            raw_spec=raw,
        )

    p = Path(raw).expanduser()
    looks_local = (
        p.exists()
        or raw.startswith(("/", "./", "../", "~", "\\"))
        or bool(_WINDOWS_DRIVE_RE.match(raw))
        or raw.lower().endswith(".safetensors")
    )

    # 2. Local safetensors file
    if p.is_file() or raw.lower().endswith(".safetensors"):
        sibling_cfg = p.parent / "config.json"
        cfg_src = str(p.parent) if sibling_cfg.is_file() else base
        fname = raw.replace("\\", "/").rsplit("/", 1)[-1]
        return CheckpointSpec(
            kind="local_safetensors",
            config_source=cfg_src,
            weights_source=str(p),
            repo_id=None,
            filename=fname,
            raw_spec=raw,
        )

    # 3. Local HF bundle directory
    if p.is_dir() or looks_local:
        return CheckpointSpec(
            kind="local_dir",
            config_source=str(p),
            weights_source=str(p / "model.safetensors"),
            repo_id=None,
            filename="model.safetensors",
            raw_spec=raw,
        )

    # 4. Hugging Face AutoModel repo ID (e.g. `AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1`)
    return CheckpointSpec(
        kind="hf_repo",
        config_source=raw,
        weights_source=raw,
        repo_id=raw,
        filename="model.safetensors",
        raw_spec=raw,
    )


def snap_resolution(
    width: int,
    height: int,
    *,
    min_size: int = 256,
    max_size: int = 1024,
    step: int = 16,
) -> Tuple[int, int]:
    """Clamp and round `(width, height)` to valid multiples of `step` (16px for patch=2 over 8x VAE)."""
    w = max(int(min_size), min(int(max_size), int(round(float(width) / step)) * step))
    h = max(int(min_size), min(int(max_size), int(round(float(height) / step)) * step))
    return w, h


def resolve_flow_shift(
    width: int,
    height: int,
    shift: float,
    auto_shift: bool = True,
) -> float:
    """Resolve effective Rectified Flow time shift (`3.1` for W*H >= 500_000, `2.5` otherwise when auto)."""
    if auto_shift:
        return 3.1 if (int(width) * int(height) >= 500_000) else 2.5
    return float(shift)


def resolve_resolution_from_preset(
    preset: str,
    custom_w: int,
    custom_h: int,
) -> Tuple[int, int]:
    """Resolve `(width, height)` from a resolution preset label or custom sliders."""
    pair = RESOLUTION_PRESETS.get(preset)
    if pair is not None:
        return snap_resolution(pair[0], pair[1])
    return snap_resolution(custom_w, custom_h)


def resolve_seed(seed_val: int | float | None, randomize: bool) -> int:
    """Resolve explicit seed or generate a fresh positive 31-bit random seed."""
    if randomize or seed_val is None or int(seed_val) < 0:
        return random.randint(0, (1 << 31) - 1)
    return int(seed_val)


# --------------------------------------------------------------------------- Latent Normalization & Spans

def norm_latents(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    """Normalize 32-channel FLUX.2 VAE latents using exact 128-d packed training stats."""
    ch = int(z.shape[1])
    m = mean_128.view(-1, 4)[:ch, 0].to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    s = std_128.view(-1, 4)[:ch, 0].clamp_min(1e-5).to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    return (z - m) / s


def denorm_latents(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    """Denormalize 32-channel FLUX.2 VAE latents back to VAE decode space."""
    ch = int(z.shape[1])
    m = mean_128.view(-1, 4)[:ch, 0].to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    s = std_128.view(-1, 4)[:ch, 0].clamp_min(1e-5).to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    return z * s + m


def align_spans_to_offsets(
    offsets: Sequence[Tuple[int, int]],
    valid_mask: Sequence[bool],
    spans: Sequence[Tuple[int, int, int]],
) -> torch.Tensor:
    """Map character spans `(cluster_id, c0, c1)` to per-token `owner_id [L]` matching `run_scene_blob_coop_v2.py`."""
    L = len(offsets)
    own = torch.zeros((L,), dtype=torch.long)
    if not spans:
        return own
    for ti, (s0, s1) in enumerate(offsets):
        if s1 <= s0 or (ti < len(valid_mask) and not bool(valid_mask[ti])):
            continue
        for cid, c0, c1 in spans:
            if s1 > c0 and s0 < c1:
                own[ti] = int(cid)
                break
    return own


def swap_token_owners(
    tok_owner: torch.Tensor,
    cluster_a: int = 1,
    cluster_b: int = 2,
) -> torch.Tensor:
    """Swap `tok_owner` IDs between `cluster_a` and `cluster_b` while keeping embeddings BIT-IDENTICAL."""
    ca = int(cluster_a)
    cb = int(cluster_b)
    return torch.where(
        tok_owner == ca,
        torch.full_like(tok_owner, cb),
        torch.where(tok_owner == cb, torch.full_like(tok_owner, ca), tok_owner),
    )


def build_assign_and_find_phases(
    cluster_map: torch.Tensor,
    tok_owner: torch.Tensor,
    cmask: torch.Tensor,
    phase_bank: PhaseKeyBank,
    *,
    active_mask: Optional[torch.Tensor] = None,
    max_clusters: int = MAX_CLUSTERS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact `[B, K+1, L]` bridge assignment mask AND simplex Rotary FIND `(q_ph, k_ph, q_bm, k_bm)`.

    Matches `run_scene_blob_coop_v2._build_assign_and_find_phases` bit-for-bit:
      - Slot `0` (background) attends ONLY to global tokens (`tok_owner == 0`).
      - Slot `k` (`1..K`) attends to Blob `k`'s exact entity span (`tok_owner == k`) + global tokens (`tok_owner == 0`).
      - Rotary FIND phase-locks spatial patches inside Blob `k` (`cm == k`) directly to `tok_owner == k`.
    """
    B = int(cluster_map.shape[0])
    L = int(tok_owner.shape[1])
    dev = cluster_map.device
    K = int(max_clusters)

    is_global = (tok_owner == 0) & cmask
    assign = torch.zeros((B, K + 1, L), device=dev, dtype=torch.bool)
    assign[:, 0, :] = is_global
    for k in range(1, K + 1):
        assign[:, k, :] = ((tok_owner == k) & cmask) | is_global

    cm_flat = cluster_map.reshape(B, -1).clamp(0, K)
    q_ids = cm_flat - 1  # -1 for background, 0..K-1 for blobs 1..K
    k_ids = tok_owner.clamp(0, K) - 1  # -1 for global/pad, 0..K-1 for blob entity tokens
    q_bm = cm_flat > 0
    k_bm = (tok_owner > 0) & cmask

    if active_mask is not None:
        act_b = active_mask.reshape(B, 1) > 0.5
        q_bm = q_bm & act_b
        k_bm = k_bm & act_b

    q_ph = phase_bank.lookup(q_ids)
    k_ph = phase_bank.lookup(k_ids)
    return assign, q_ph, k_ph, q_bm, k_bm


def build_blob_scene_bundle(
    blobs: Sequence[BlobSpec],
    *,
    width: int,
    height: int,
    optics_text: str = DEFAULT_OPTICS_TEXT,
    caption_text: str = "",
) -> Tuple[BlobUndertoneBundle, str, List[Tuple[int, int, int]], List[Tuple[int, str]]]:
    """Render user-designed 3D primitive blobs into a 16-ch undertone + exact depth-aligned structured prompt.

    Crucially aligns each surviving cluster's depth-sorted `rank_id` back to its originating user blob via
    `source_object_id`, so dragging Blob 2 closer than Blob 1 NEVER silently swaps its text binding!
    """
    w, h = snap_resolution(width, height)
    lat_h, lat_w = h // 8, w // 8

    primitives: List[FittedPrimitive3D] = []
    oid_to_label: Dict[int, str] = {}
    for idx, b in enumerate(blobs, start=1):
        if not b.enabled:
            continue
        shp = b.shape if b.shape in PRIMITIVE_SHAPES else "ellipsoid"
        desc = (b.description or "").strip() or f"object {idx}"
        rx = float(max(0.06, min(0.90, b.radius_x)))
        ry = float(max(0.05, min(0.90, b.radius_y)))
        pr = FittedPrimitive3D(
            shape=shp,
            rank_id=idx,
            center_xy=(float(b.center_x), float(b.center_y)),
            angle_rad=math.radians(float(b.angle_deg)),
            radii_xy=(rx, ry),
            depth_base=float(max(0.10, min(0.95, b.depth))),
            depth_thickness=float(max(0.05, min(0.35, b.thickness))),
            area_frac=float(min(0.85, math.pi * rx * ry * 0.25)),
            source_idx=idx - 1,
        )
        primitives.append(pr)
        oid_to_label[ID_FIRST_BLOB + (idx - 1)] = desc

    bundle = build_custom_primitives_undertone(primitives, out_h=lat_h, out_w=lat_w, patch_size=2)

    # Map surviving depth-sorted cluster rank IDs back to exact user descriptions
    blob_labels: List[Tuple[int, str]] = []
    for cl in bundle.surviving_clusters:
        lbl = oid_to_label.get(int(cl.source_object_id))
        if lbl is not None:
            blob_labels.append((int(cl.rank_id), lbl))

    opt_clean = (optics_text or "").strip() or DEFAULT_OPTICS_TEXT
    cap_clean = (caption_text or "").strip() or None
    prompt, spans = build_structured_blob_prompt(
        blob_labels,
        optics_text=opt_clean,
        caption_text=cap_clean,
        shuffle_order=False,
    )
    return bundle, prompt, spans, blob_labels


# --------------------------------------------------------------------------- Visualization Helpers (Zero-Matplotlib)

# 9-stop Turbo-style perceptual depth LUT in [0, 1] -> RGB [0, 255]
_TURBO_STOPS_X = np.linspace(0.0, 1.0, 9, dtype=np.float32)
_TURBO_STOPS_RGB = np.array(
    [
        [48, 18, 59],    # 0.000 far: deep indigo
        [68, 84, 196],   # 0.125 royal blue
        [40, 156, 234],  # 0.250 sky cyan
        [28, 211, 178],  # 0.375 turquoise
        [114, 240, 102], # 0.500 lime green
        [204, 236, 52],  # 0.625 yellow-green
        [253, 181, 46],  # 0.750 warm amber
        [239, 91, 35],   # 0.875 bright orange-red
        [122, 4, 3],     # 1.000 near: deep crimson
    ],
    dtype=np.float32,
)


def _squeeze_2d(t: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0]
    return arr.astype(np.float32, copy=False)


def depth_to_pil(
    depth_2d: torch.Tensor | np.ndarray,
    *,
    target_size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Convert `[H, W]` inverse depth in `[0, 1]` to a crisp perceptual Turbo-style RGB PIL image."""
    d = np.clip(_squeeze_2d(depth_2d), 0.0, 1.0)
    r = np.interp(d, _TURBO_STOPS_X, _TURBO_STOPS_RGB[:, 0])
    g = np.interp(d, _TURBO_STOPS_X, _TURBO_STOPS_RGB[:, 1])
    b = np.interp(d, _TURBO_STOPS_X, _TURBO_STOPS_RGB[:, 2])
    rgb = np.stack([r, g, b], axis=-1).round().clip(0, 255).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.BICUBIC)
    return im


def normals_to_pil(
    normals: torch.Tensor | np.ndarray,
    *,
    target_size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Convert `[3, H, W]` or `[H, W, 3]` camera-space normals in `[-1, 1]` to `0.5 * (n + 1)` RGB PIL."""
    arr = normals.detach().float().cpu().numpy() if isinstance(normals, torch.Tensor) else np.asarray(normals, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    rgb = (np.clip(0.5 * (arr + 1.0), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.BICUBIC)
    return im


def mask_to_pil(
    mask_2d: torch.Tensor | np.ndarray,
    *,
    target_size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Convert `[H, W]` foreground mask probability in `[0, 1]` to clean grayscale RGB PIL."""
    m = (np.clip(_squeeze_2d(mask_2d), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    im = Image.fromarray(m, mode="L").convert("RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.BICUBIC)
    return im


def clay_and_clusters_to_pil(
    bundle: BlobUndertoneBundle,
    *,
    blob_labels: Optional[Sequence[Tuple[int, str]]] = None,
    max_side: int = 448,
) -> Image.Image:
    """Render 16-ch `clay_luma` + colored surviving cluster overlay + centroid labels into a crisp PIL preview."""
    u = bundle.undertone.detach().float().cpu()
    # Channel 15 is `clay_luma * 2 - 1` (or 0 when blurred in Level 1 -> fall back to depth/normal shading)
    clay_raw = u[15]
    if float(clay_raw.abs().max().item()) < 1e-4:
        # Level-1 soft Gaussian envelope zeroes clay_luma; synthesize smooth shading from blurred normals+depth
        clay = (0.35 + 0.45 * ((u[0] + 1.0) * 0.5) + 0.20 * (0.5 + 0.5 * u[2])).clamp(0.0, 1.0).numpy()
    else:
        clay = ((clay_raw + 1.0) * 0.5).clamp(0.0, 1.0).numpy()

    H, W = clay.shape
    base = np.stack([clay, clay, clay], axis=-1) * 255.0  # [H, W, 3]
    cm = bundle.cluster_map.detach().long().cpu().numpy()

    # Tint each surviving cluster and highlight its boundary contour
    for rank_id in range(1, int(cm.max()) + 1):
        mask = cm == rank_id
        if not bool(mask.any()):
            continue
        col = np.array(CLUSTER_PALETTE_RGB[(rank_id - 1) % len(CLUSTER_PALETTE_RGB)], dtype=np.float32)
        base[mask] = 0.62 * base[mask] + 0.38 * col
        # 4-neighbor contour edge
        pad = np.pad(mask, 1, mode="constant", constant_values=False)
        interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        edge = mask & (~interior)
        base[edge] = 0.20 * base[edge] + 0.80 * col

    im = Image.fromarray(base.round().clip(0, 255).astype(np.uint8), mode="RGB")
    scale = float(max_side) / float(max(H, W, 1))
    out_w = max(64, int(round(W * scale)))
    out_h = max(64, int(round(H * scale)))
    im = im.resize((out_w, out_h), Image.BILINEAR)

    # Annotate surviving cluster centroids with `#rank: label` badges
    lbl_map = {int(cid): str(txt) for cid, txt in (blob_labels or ())}
    draw = ImageDraw.Draw(im)
    for cl in bundle.surviving_clusters:
        rid = int(cl.rank_id)
        mask = cm == rid
        if not bool(mask.any()):
            continue
        ys, xs = np.nonzero(mask)
        cx = int(round(float(xs.mean()) * scale))
        cy = int(round(float(ys.mean()) * scale))
        col = CLUSTER_PALETTE_RGB[(rid - 1) % len(CLUSTER_PALETTE_RGB)]
        short_lbl = lbl_map.get(rid, f"blob {rid}")
        if len(short_lbl) > 22:
            short_lbl = short_lbl[:20] + ".."
        tag = f"#{rid}: {short_lbl}"
        tw = max(48, len(tag) * 6 + 10)
        th = 16
        bx0 = max(4, min(out_w - tw - 4, cx - tw // 2))
        by0 = max(4, min(out_h - th - 4, cy - th // 2))
        draw.rectangle([bx0, by0, bx0 + tw, by0 + th], fill=(18, 20, 26), outline=col, width=2)
        draw.text((bx0 + 5, by0 + 2), tag, fill=(245, 247, 250))
    return im


# --------------------------------------------------------------------------- UnifiedFlowDiT Loader & ODE Sampler

def _resolve_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    tok = (explicit_token or os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN") or "").strip()
    return tok or None


def load_dit_from_spec(
    spec: CheckpointSpec | str,
    device: torch.device,
    *,
    base_repo: str = DEFAULT_BASE_V2_REPO,
    hf_token: Optional[str] = None,
) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load `UnifiedFlowDiT` bundle or raw `.safetensors` checkpoint in strict `fp32` master precision."""
    parsed = spec if isinstance(spec, CheckpointSpec) else parse_checkpoint_spec(spec, base_repo=base_repo)
    tok = _resolve_hf_token(hf_token)

    # 1. Resolve config.json
    cfg_dir = Path(parsed.config_source)
    if cfg_dir.is_dir():
        cfg_path = cfg_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in local directory: {cfg_dir}")
    else:
        from huggingface_hub import hf_hub_download

        cfg_path = Path(hf_hub_download(parsed.config_source, "config.json", token=tok))

    # 2. Resolve weights `.safetensors`
    if parsed.kind in ("local_safetensors", "local_dir"):
        w_path = Path(parsed.weights_source)
        if not w_path.is_file():
            raise FileNotFoundError(f"Checkpoint weights not found: {w_path}")
    elif parsed.kind in ("hf_subpath", "hf_repo"):
        from huggingface_hub import hf_hub_download

        assert parsed.repo_id and parsed.filename
        w_path = Path(hf_hub_download(parsed.repo_id, parsed.filename, token=tok))
    else:
        raise ValueError(f"Unsupported checkpoint spec kind: {parsed.kind!r}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=int(cfg["patch_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        cond_dim=int(cfg["cond_dim"]),
        num_layers=int(cfg["num_layers"]),
        num_heads=int(cfg["num_heads"]),
        mlp_ratio=float(cfg["mlp_ratio"]),
        rotary_kind=str(cfg["rotary_kind"]),
        rotary_theta=float(cfg["rotary_theta"]),
        layer_modes=tuple(cfg["layer_modes"]) if cfg.get("layer_modes") is not None else None,
        find_layers=tuple(cfg["find_layers"]),
        phase_pairs=int(cfg["phase_pairs"]),
        init_find_gain=float(cfg.get("init_find_gain", 4.0)),
        time_dim=int(cfg["time_dim"]) if cfg.get("time_dim") is not None else None,
        fast_sdpa=True,
        flow_shift=float(cfg.get("flow_shift", 3.1)),
    )
    dit = UnifiedFlowDiT(dit_cfg)

    if cfg.get("attached_scene_encoder"):
        se = cfg["attached_scene_encoder"]
        se_fields = set(LuciaSceneDocumentEncoderConfig.__dataclass_fields__.keys())
        dit.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**{k: v for k, v in se.items() if k in se_fields}),
            layer_indices=(cfg.get("attached_scene_conditioner") or {}).get("layer_indices"),
        )
    if cfg.get("attached_cond_bridge"):
        cb = cfg["attached_cond_bridge"]
        dit.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    if cfg.get("attached_imprint3d"):
        i3d = cfg["attached_imprint3d"]
        i3d_fields = set(CoreImprint3DConfig.__dataclass_fields__.keys())
        dit.attach_imprint3d(
            CoreImprint3DConfig(**{k: v for k, v in i3d.items() if k in i3d_fields}),
            dtype=torch.float32,
        )
    if cfg.get("attached_scene_blob_bridge"):
        sbb = cfg["attached_scene_blob_bridge"]
        sbb_fields = set(SceneBlobBridgeConfig.__dataclass_fields__.keys())
        dit.attach_scene_blob_bridge(
            SceneBlobBridgeConfig(**{k: v for k, v in sbb.items() if k in sbb_fields}),
            dtype=torch.float32,
        )

    raw_sd = st.load_file(str(w_path), device="cpu")
    cleaned = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
    missing, unexpected = dit.load_state_dict(cleaned, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Strict state_dict load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")

    l_mean = _expand_32_to_128(torch.tensor(cfg["latent_mean"], dtype=torch.float32))
    l_std = _expand_32_to_128(torch.tensor(cfg["latent_std"], dtype=torch.float32))
    patch_size = int(cfg.get("latent_patch_size", 2))
    latent_channels = int(cfg.get("latent_channels", int(cfg["patch_dim"]) // (patch_size * patch_size)))
    meta = {
        "vae_id": cfg.get("vae_id") or DEFAULT_VAE_ID,
        "text_encoder_id": cfg.get("text_encoder_id") or DEFAULT_TEXT_ENCODER_ID,
        "lora_adapter_id": cfg.get("lora_adapter_id") or DEFAULT_LORA_ADAPTER_ID,
        "latent_channels": latent_channels,
        "latent_patch_size": patch_size,
        "config_path": str(cfg_path),
        "weights_path": str(w_path),
        "spec": parsed.raw_spec,
    }
    dit = dit.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    return dit, l_mean, l_std, meta


@contextlib.contextmanager
def _temporary_find_gain(dit: UnifiedFlowDiT, override: float):
    """Temporarily override `find_gain` on all FIND attention blocks when `override >= 0`, restoring exact native values."""
    if float(override) < 0.0:
        yield
        return
    saved: List[Tuple[nn.Parameter, torch.Tensor]] = []
    with torch.no_grad():
        for blk in dit.blocks:
            fa = getattr(blk, "find_attn", None)
            if fa is not None and hasattr(fa, "find_gain"):
                saved.append((fa.find_gain, fa.find_gain.detach().clone()))
                fa.find_gain.fill_(float(override))
    try:
        yield
    finally:
        with torch.no_grad():
            for param, orig in saved:
                param.copy_(orig)


def _resolve_autocast(device: torch.device, autocast_dtype: str) -> Tuple[bool, torch.dtype]:
    key = (autocast_dtype or "bf16").strip().lower()
    if device.type != "cuda" or key == "fp32":
        return False, torch.float32
    if key == "fp16":
        return True, torch.float16
    if key == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        return True, torch.float16
    raise ValueError(f"Unsupported autocast_dtype: {autocast_dtype!r}")


@torch.no_grad()
def sample_unified_flow_dit(
    dit: UnifiedFlowDiT,
    phase_bank: PhaseKeyBank,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    tok_owner: Optional[torch.Tensor],
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    lat_h: int = 96,
    lat_w: int = 96,
    undertone: Optional[torch.Tensor] = None,
    cluster_map: Optional[torch.Tensor] = None,
    looseness: float = 0.72,
    imprint3d_scale: float = 1.0,
    coop_scale: float = 1.0,
    find_enabled: bool = True,
    find_gain_override: float = -1.0,
    steps: int = 28,
    sampler: str = "midpoint",
    enable_cfg: bool = True,
    cfg_scale: float = 5.0,
    shift: float = 3.1,
    seeds: Optional[Sequence[int]] = None,
    seed: int = 7700,
    batch_size: Optional[int] = None,
    autocast_dtype: str = "bf16",
    patch_size: int = 2,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Resolution-agnostic Midpoint / Euler Rectified Flow ODE sampler for UnifiedFlowDiT.

    Keeps master weights and `patch_out` readout strictly `fp32` while optionally running transformer
    matmuls under CUDA `bf16` / `fp16` autocast. Works on both 32-channel FLUX.2 models and tiny synthetic
    CPU models for unit tests.
    """
    device = next(dit.parameters()).device
    N, L_c = int(cond.shape[0]), int(cond.shape[1])
    channels = int(dit.config.patch_dim) // (int(patch_size) * int(patch_size))
    sampler_key = "euler" if str(sampler).strip().lower().startswith("euler") else "midpoint"
    use_ac, ac_dtype = _resolve_autocast(device, autocast_dtype)
    cond_dtype = ac_dtype if use_ac else torch.float32

    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - u_lin
    ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    uc_trim = uncond[:, :L_c]
    um_trim = uncond_mask[:, :L_c]
    if uc_trim.shape[1] < L_c:
        pad = L_c - uc_trim.shape[1]
        uc_trim = F.pad(uc_trim, (0, 0, 0, pad))
        um_trim = F.pad(um_trim, (0, pad), value=False)
    uc_base = uc_trim.to(device=device, dtype=cond_dtype)
    um_base = um_trim.to(device=device, dtype=torch.bool)

    u_all: Optional[torch.Tensor] = None
    cl_all: Optional[torch.Tensor] = None
    if undertone is not None and float(imprint3d_scale) != 0.0:
        u_all = undertone.to(device=device, dtype=torch.float32)
        if u_all.ndim == 3:
            u_all = u_all.unsqueeze(0)
        if u_all.shape[0] == 1 and N > 1:
            u_all = u_all.expand(N, -1, -1, -1)
        if cluster_map is not None:
            cl_all = cluster_map.to(device=device, dtype=torch.long)
            if cl_all.ndim == 2:
                cl_all = cl_all.unsqueeze(0)
            if cl_all.shape[0] == 1 and N > 1:
                cl_all = cl_all.expand(N, -1, -1)

    eff_seeds = list(seeds) if seeds is not None else [int(seed) + i for i in range(N)]
    if len(eff_seeds) != N:
        raise ValueError(f"Expected {N} seeds, got {len(eff_seeds)}")

    pb = phase_bank.to(device)
    do_cfg = bool(enable_cfg) and abs(float(cfg_scale) - 1.0) > 1e-6
    bs = max(1, int(batch_size)) if batch_size is not None else N
    n_steps = int(steps)
    n_chunks = (N + bs - 1) // bs
    total_ticks = n_steps * n_chunks
    tick = 0

    outs: List[torch.Tensor] = []
    with _temporary_find_gain(dit, find_gain_override):
        for start in range(0, N, bs):
            end = min(N, start + bs)
            B = end - start
            cb = cond[start:end].to(device=device, dtype=cond_dtype)
            cm = cond_mask[start:end].to(device=device, dtype=torch.bool)
            ow = (
                tok_owner[start:end].to(device=device, dtype=torch.long)
                if tok_owner is not None
                else torch.zeros_like(cm, dtype=torch.long)
            )
            uc = uc_base.expand(B, -1, -1)
            um = um_base.expand(B, -1)
            ub = u_all[start:end] if u_all is not None else None
            clb = cl_all[start:end] if cl_all is not None else None

            assign_b = q_ph = k_ph = q_bm = k_bm = None
            if clb is not None:
                assign_b, q_ph, k_ph, q_bm, k_bm = build_assign_and_find_phases(clb, ow, cm, pb)

            has_find = bool(
                find_enabled
                and (clb is not None)
                and (q_bm is not None)
                and (k_bm is not None)
                and bool(q_bm.any().item())
                and bool(k_bm.any().item())
            )
            eff_coop = float(coop_scale) if (ub is not None and clb is not None) else 0.0

            x_list = []
            for s_i in eff_seeds[start:end]:
                g = torch.Generator(device=device).manual_seed(int(s_i))
                x_list.append(torch.randn((1, channels, int(lat_h), int(lat_w)), generator=g, device=device, dtype=torch.float32))
            x = torch.cat(x_list, dim=0)

            def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
                tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
                x_tok, gh, gw = _patchify_4d(x_in, patch_size)
                ac_ctx = torch.autocast("cuda", dtype=ac_dtype, enabled=use_ac) if device.type == "cuda" else contextlib.nullcontext()
                with ac_ctx:
                    vc_tok, _ = dit(
                        x_tok,
                        tb,
                        gh,
                        gw,
                        cond=cb,
                        cond_valid_mask=cm,
                        query_phases=(q_ph if has_find else None),
                        key_phases=(k_ph if has_find else None),
                        query_bound_mask=(q_bm if has_find else None),
                        key_bound_mask=(k_bm if has_find else None),
                        find_enabled=has_find,
                        imprint3d_undertone=ub,
                        imprint3d_looseness=float(looseness),
                        imprint3d_scale=(float(imprint3d_scale) if ub is not None else 0.0),
                        imprint3d_token_cluster_map=clb,
                        scene_blob_assign_mask=(assign_b if eff_coop != 0.0 else None),
                        scene_blob_coop_scale=eff_coop,
                    )
                    vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=channels, patch_size=patch_size)
                    if not do_cfg:
                        return vc
                    vu_tok, _ = dit(
                        x_tok,
                        tb,
                        gh,
                        gw,
                        cond=uc,
                        cond_valid_mask=um,
                        find_enabled=False,
                        imprint3d_undertone=None,
                        imprint3d_scale=0.0,
                        scene_blob_coop_scale=0.0,
                    )
                    vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=channels, patch_size=patch_size)
                return vu + float(cfg_scale) * (vc - vu)

            for k in range(n_steps):
                t0, t1 = float(ts[k]), float(ts[k + 1])
                dt = t1 - t0
                v0 = _vel(x, t0)
                if sampler_key == "euler":
                    x = x + dt * v0
                else:
                    x_mid = x + (0.5 * dt) * v0
                    v_mid = _vel(x_mid, t0 + 0.5 * dt)
                    x = x + dt * v_mid
                tick += 1
                if progress_cb is not None:
                    progress_cb(tick, total_ticks)
            outs.append(x.cpu())

    return torch.cat(outs, dim=0)


@torch.no_grad()
def predict_blind_3d_spine(
    dit: UnifiedFlowDiT,
    z_norm: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    t_probe: float = 0.10,
    autocast_dtype: str = "bf16",
    patch_size: int = 2,
) -> Dict[str, torch.Tensor]:
    """Run UnifiedFlowDiT's Blind RGB 3D SubPredictor Head (`imprint3d_scale=0.0`, unconditional, `t=0.10`)."""
    if dit.imprint3d_subpredictor is None:
        raise RuntimeError("Loaded checkpoint does not have `CoreImprint3D` / `imprint3d_subpredictor` attached.")
    device = next(dit.parameters()).device
    use_ac, ac_dtype = _resolve_autocast(device, autocast_dtype)
    cond_dtype = ac_dtype if use_ac else torch.float32

    B = int(z_norm.shape[0])
    x_tok, gh, gw = _patchify_4d(z_norm.to(device=device, dtype=torch.float32), patch_size)
    tb = torch.full((B,), float(t_probe), device=device, dtype=torch.float32)
    uc = uncond.to(device=device, dtype=cond_dtype).expand(B, -1, -1)
    um = uncond_mask.to(device=device, dtype=torch.bool).expand(B, -1)

    ac_ctx = torch.autocast("cuda", dtype=ac_dtype, enabled=use_ac) if device.type == "cuda" else contextlib.nullcontext()
    with ac_ctx:
        _, pred_3d, _ = dit.forward_with_imprint3d(
            x_tok,
            tb,
            gh,
            gw,
            cond=uc,
            cond_valid_mask=um,
            find_enabled=False,
            imprint3d_undertone=None,
            imprint3d_scale=0.0,
            scene_blob_coop_scale=0.0,
            return_imprint3d_pred=True,
        )
    if pred_3d is None:
        raise RuntimeError("SubPredictor3DHead returned None.")
    return {k: v.detach().float().cpu() for k, v in pred_3d.items()}


# --------------------------------------------------------------------------- ModelManager (Low-VRAM + Cache)

class ModelManager:
    """Thread-safe model & checkpoint manager with low-VRAM CPU offload and Lucia 2B embedding cache."""

    def __init__(
        self,
        *,
        device: Optional[torch.device] = None,
        low_vram: bool = True,
        autocast_dtype: Optional[str] = None,
        base_repo: str = DEFAULT_BASE_V2_REPO,
        default_spec: str = CHECKPOINT_PRESETS["768px Upscale — Step 3,000 (pHEMA g=8)"],
        max_cache_entries: int = 64,
    ) -> None:
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.low_vram = bool(low_vram)
        if autocast_dtype is None:
            self.autocast_dtype = "bf16" if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
        else:
            self.autocast_dtype = str(autocast_dtype)
        self.base_repo = base_repo
        self.pending_spec = default_spec
        self.max_cache_entries = int(max_cache_entries)
        self._lock = threading.RLock()

        # Loaded DiT state
        self.dit: Optional[UnifiedFlowDiT] = None
        self.phase_bank: Optional[PhaseKeyBank] = None
        self.mean_128: Optional[torch.Tensor] = None
        self.std_128: Optional[torch.Tensor] = None
        self.meta: Dict[str, Any] = {}
        self.loaded_spec: Optional[str] = None
        self.loaded_label: Optional[str] = None

        # Auxiliary models (lazy loaded & CPU-offloaded when `low_vram=True`)
        self._text_tok: Any = None
        self._text_lm: Optional[nn.Module] = None
        self._text_ids: Optional[Tuple[str, str]] = None

        self._vae: Optional[nn.Module] = None
        self._vae_id: Optional[str] = None

        self._da_proc: Any = None
        self._da_model: Optional[nn.Module] = None

        # LRU prompt caches (stored compactly on CPU!)
        self._text_cache: "collections.OrderedDict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]" = collections.OrderedDict()
        self._uncond_cache: "collections.OrderedDict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]]" = collections.OrderedDict()
        self.last_cache_hit: bool = False

    def _empty_cuda_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def set_low_vram(self, enabled: bool) -> None:
        with self._lock:
            self.low_vram = bool(enabled)
            if self.low_vram and self.device.type == "cuda":
                for mod in (self.dit, self._text_lm, self._vae, self._da_model):
                    if mod is not None:
                        mod.to("cpu")
                self._empty_cuda_cache()

    def set_autocast_dtype(self, dtype_name: str) -> None:
        with self._lock:
            self.autocast_dtype = str(dtype_name).strip().lower()

    def clear_prompt_cache(self) -> str:
        with self._lock:
            n_c = len(self._text_cache)
            n_u = len(self._uncond_cache)
            self._text_cache.clear()
            self._uncond_cache.clear()
            return f"Cleared {n_c} prompt + {n_u} uncond cached embeddings."

    def load_checkpoint(
        self,
        spec: str,
        *,
        base_repo: Optional[str] = None,
        label: Optional[str] = None,
    ) -> str:
        """Load or hot-swap a UnifiedFlowDiT checkpoint in strict `fp32`."""
        with self._lock:
            use_base = (base_repo or self.base_repo or DEFAULT_BASE_V2_REPO).strip()
            self.base_repo = use_base
            self.pending_spec = spec

            if self.dit is not None:
                del self.dit
                self.dit = None
                gc.collect()
                self._empty_cuda_cache()

            load_dev = torch.device("cpu") if self.low_vram else self.device
            dit, mean_128, std_128, meta = load_dit_from_spec(
                spec,
                device=load_dev,
                base_repo=use_base,
            )
            self.dit = dit
            self.phase_bank = PhaseKeyBank(
                num_keys=MAX_CLUSTERS + 2,
                pairs=int(dit.config.phase_pairs),
                mode="simplex",
            )
            self.mean_128 = mean_128
            self.std_128 = std_128
            self.meta = meta
            self.loaded_spec = meta.get("spec") or spec
            self.loaded_label = label or self.loaded_spec
            gc.collect()
            self._empty_cuda_cache()
            return self.status_markdown()

    def ensure_dit_loaded(self) -> UnifiedFlowDiT:
        with self._lock:
            if self.dit is None:
                self.load_checkpoint(self.pending_spec, base_repo=self.base_repo)
            assert self.dit is not None
            return self.dit

    @contextlib.contextmanager
    def _use_module(self, mod: nn.Module):
        if self.low_vram and self.device.type == "cuda":
            # Ensure sibling heavy modules are on CPU first
            for other in (self.dit, self._text_lm, self._vae, self._da_model):
                if other is not None and other is not mod:
                    other.to("cpu")
            self._empty_cuda_cache()
            mod.to(self.device)
            try:
                yield mod
            finally:
                mod.to("cpu")
                self._empty_cuda_cache()
        else:
            if next(mod.parameters()).device != self.device:
                mod.to(self.device)
            yield mod

    def _ensure_text_encoder(self) -> Tuple[Any, nn.Module]:
        base_id = self.meta.get("text_encoder_id") or DEFAULT_TEXT_ENCODER_ID
        lora_id = self.meta.get("lora_adapter_id") or DEFAULT_LORA_ADAPTER_ID
        if self._text_lm is not None and self._text_ids == (base_id, lora_id):
            return self._text_tok, self._text_lm

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(base_id)
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        lm_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        try:
            from transformers import AutoModelForImageTextToText

            base = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=lm_dtype)
        except Exception:
            base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=lm_dtype)
        merged = PeftModel.from_pretrained(base, lora_id).merge_and_unload()
        inner = getattr(merged, "model", merged)
        lm = getattr(inner, "language_model", inner).eval().requires_grad_(False)
        if self.low_vram:
            lm = lm.to("cpu")
        else:
            lm = lm.to(self.device)
        self._text_tok = tok
        self._text_lm = lm
        self._text_ids = (base_id, lora_id)
        return tok, lm

    def _ensure_vae(self) -> nn.Module:
        vae_id = self.meta.get("vae_id") or DEFAULT_VAE_ID
        if self._vae is not None and self._vae_id == vae_id:
            return self._vae
        from diffusers import AutoencoderKLFlux2

        vae = AutoencoderKLFlux2.from_pretrained(vae_id, subfolder="vae", torch_dtype=torch.float32).eval()
        vae.requires_grad_(False)
        vae = vae.to("cpu" if self.low_vram else self.device)
        self._vae = vae
        self._vae_id = vae_id
        return vae

    def _ensure_depth_anything(self) -> Tuple[Any, nn.Module]:
        if self._da_model is not None and self._da_proc is not None:
            return self._da_proc, self._da_model
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        proc = AutoImageProcessor.from_pretrained(DEFAULT_DEPTH_MODEL_ID)
        mod = AutoModelForDepthEstimation.from_pretrained(DEFAULT_DEPTH_MODEL_ID).eval().requires_grad_(False)
        mod = mod.to("cpu" if self.low_vram else self.device)
        self._da_proc = proc
        self._da_model = mod
        return proc, mod

    @torch.no_grad()
    def encode_prompt(
        self,
        prompt: str,
        spans: Sequence[Tuple[int, int, int]] = (),
        *,
        max_length: int = MAX_SEQ_LEN,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Encode `(prompt, spans)` with Lucia 2B v1.2 penultimate hidden states + LRU text cache."""
        with self._lock:
            norm_txt = prompt if (prompt and prompt.strip()) else " "
            span_key = tuple((int(c), int(a), int(b)) for c, a, b in spans)
            key = (norm_txt, int(max_length))
            if key in self._text_cache:
                self._text_cache.move_to_end(key)
                h_cpu, m_cpu, offsets = self._text_cache[key]
                own_cpu = align_spans_to_offsets(offsets, m_cpu[0].tolist(), span_key).unsqueeze(0)
                self.last_cache_hit = True
                return h_cpu, m_cpu, own_cpu, True

            tok, lm = self._ensure_text_encoder()
            with self._use_module(lm):
                enc = tok(
                    [norm_txt],
                    padding="max_length",
                    truncation=True,
                    max_length=int(max_length),
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                dev = next(lm.parameters()).device
                ids = enc["input_ids"].to(dev)
                am = enc["attention_mask"].to(dev)
                if int(am.sum().item()) == 0:
                    am[:, 0] = 1
                no_ac = torch.autocast("cuda", enabled=False) if dev.type == "cuda" else contextlib.nullcontext()
                with no_ac:
                    out = lm(
                        input_ids=ids,
                        attention_mask=am,
                        output_hidden_states=True,
                        use_cache=False,
                        return_dict=True,
                    )
                    h = out.hidden_states[-2].to(torch.bfloat16)
                    mb = am.to(torch.bool)
                    h = h * mb.unsqueeze(-1).to(h.dtype)

                h_cpu = h.cpu()
                m_cpu = mb.cpu()
                offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
                own_cpu = align_spans_to_offsets(offsets, m_cpu[0].tolist(), span_key).unsqueeze(0)

            self._text_cache[key] = (h_cpu, m_cpu, offsets)
            while len(self._text_cache) > self.max_cache_entries:
                self._text_cache.popitem(last=False)
            self.last_cache_hit = False
            return h_cpu, m_cpu, own_cpu, False

    @torch.no_grad()
    def encode_uncond(
        self,
        neg_prompt: str = " ",
        *,
        max_length: int = MAX_SEQ_LEN,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode unconditional / negative prompt (default `" "` matching training) with LRU cache."""
        with self._lock:
            norm_txt = neg_prompt if (neg_prompt and neg_prompt.strip()) else " "
            key = (norm_txt, int(max_length))
            if key in self._uncond_cache:
                self._uncond_cache.move_to_end(key)
                return self._uncond_cache[key]
            c, m, _, _ = self.encode_prompt(norm_txt, (), max_length=max_length)
            self._uncond_cache[key] = (c, m)
            while len(self._uncond_cache) > self.max_cache_entries:
                self._uncond_cache.popitem(last=False)
            return c, m

    @torch.no_grad()
    def vae_encode_pil(self, pil_img: Image.Image) -> torch.Tensor:
        """Encode a single RGB PIL image into normalized `[1, 32, H/8, W/8]` fp32 latents."""
        with self._lock:
            self.ensure_dit_loaded()
            assert self.mean_128 is not None and self.std_128 is not None
            vae = self._ensure_vae()
            arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with self._use_module(vae):
                dev = next(vae.parameters()).device
                z = vae.encode(x.to(device=dev, dtype=torch.float32)).latent_dist.mean
                z_norm = norm_latents(z, self.mean_128, self.std_128).cpu()
            return z_norm

    @torch.no_grad()
    def vae_decode_latents(self, z_norm: torch.Tensor) -> List[Image.Image]:
        """Decode normalized `[B, 32, H/8, W/8]` latents into RGB PIL images via fp32 FLUX.2 VAE."""
        with self._lock:
            self.ensure_dit_loaded()
            assert self.mean_128 is not None and self.std_128 is not None
            vae = self._ensure_vae()
            pils: List[Image.Image] = []
            with self._use_module(vae):
                dev = next(vae.parameters()).device
                for i in range(int(z_norm.shape[0])):
                    zb = denorm_latents(z_norm[i : i + 1].to(device=dev, dtype=torch.float32), self.mean_128, self.std_128)
                    rgb = vae.decode(zb).sample.clamp(-1.0, 1.0)
                    rgb_u8 = ((rgb + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
                    pils.append(Image.fromarray(rgb_u8, mode="RGB"))
            return pils

    @torch.no_grad()
    def estimate_depth(self, pil_img: Image.Image, out_h: int, out_w: int) -> torch.Tensor:
        """Run Depth-Anything-V2-Small with exact training `[2%, 98%]` robust normalization -> `[out_h, out_w]`."""
        with self._lock:
            proc, mod = self._ensure_depth_anything()
            with self._use_module(mod):
                dev = next(mod.parameters()).device
                inp = proc(images=[pil_img.convert("RGB")], return_tensors="pt").to(dev)
                ac = torch.autocast("cuda", dtype=torch.bfloat16) if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else contextlib.nullcontext()
                with ac:
                    pred = mod(**inp).predicted_depth
                d_r = F.interpolate(pred.float().unsqueeze(1), size=(int(out_h), int(out_w)), mode="bilinear", align_corners=False)[0, 0]
                flat = d_r.reshape(-1)
                lo = torch.quantile(flat, 0.02)
                hi = torch.quantile(flat, 0.98)
                d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0).cpu()
            return d_norm

    @torch.no_grad()
    def sample_latents(
        self,
        cond: torch.Tensor,
        cond_mask: torch.Tensor,
        tok_owner: Optional[torch.Tensor],
        uncond: torch.Tensor,
        uncond_mask: torch.Tensor,
        **sample_kwargs: Any,
    ) -> torch.Tensor:
        """Run `sample_unified_flow_dit` with automatic low-VRAM GPU staging and cleanup."""
        with self._lock:
            dit = self.ensure_dit_loaded()
            assert self.phase_bank is not None
            patch_size = int(self.meta.get("latent_patch_size", 2))
            if "batch_size" not in sample_kwargs and self.low_vram:
                sample_kwargs["batch_size"] = 1
            with self._use_module(dit):
                return sample_unified_flow_dit(
                    dit,
                    self.phase_bank,
                    cond,
                    cond_mask,
                    tok_owner,
                    uncond,
                    uncond_mask,
                    autocast_dtype=self.autocast_dtype,
                    patch_size=patch_size,
                    **sample_kwargs,
                )

    @torch.no_grad()
    def run_blind_3d(self, pil_img: Image.Image, width: int, height: int, t_probe: float = 0.10) -> Tuple[Image.Image, Dict[str, torch.Tensor]]:
        """Fit image -> VAE encode -> run Blind RGB 3D SubPredictor Head with low-VRAM staging."""
        with self._lock:
            w, h = snap_resolution(width, height)
            fitted = ImageOps.fit(pil_img.convert("RGB"), (w, h), method=Image.LANCZOS)
            z_norm = self.vae_encode_pil(fitted)
            uncond, uncond_mask = self.encode_uncond(" ")
            dit = self.ensure_dit_loaded()
            patch_size = int(self.meta.get("latent_patch_size", 2))
            with self._use_module(dit):
                pred = predict_blind_3d_spine(
                    dit,
                    z_norm,
                    uncond,
                    uncond_mask,
                    t_probe=float(t_probe),
                    autocast_dtype=self.autocast_dtype,
                    patch_size=patch_size,
                )
            return fitted, pred

    def status_markdown(self) -> str:
        """Human-readable status summary for the Gradio header readout."""
        dev_str = str(self.device)
        vram_str = "CPU"
        if self.device.type == "cuda":
            try:
                name = torch.cuda.get_device_name(self.device)
                cur_gb = torch.cuda.memory_allocated(self.device) / 1e9
                peak_gb = torch.cuda.max_memory_allocated(self.device) / 1e9
                tot_gb = torch.cuda.get_device_properties(self.device).total_memory / 1e9
                dev_str = f"{self.device} ({name})"
                vram_str = f"{cur_gb:.2f} / {tot_gb:.1f} GB (peak {peak_gb:.2f} GB)"
            except Exception:
                pass

        if self.dit is None:
            return (
                f"**Status:** Not loaded yet (lazy-loads on first generate or **Load / Switch Checkpoint**) | "
                f"**Pending:** `{self.pending_spec}` | **Device:** `{dev_str}` | "
                f"**Offload:** `{'ON' if self.low_vram else 'OFF'}` | **Autocast:** `{self.autocast_dtype}`"
            )

        n_params = sum(p.numel() for p in self.dit.parameters())
        organs = []
        if self.dit.imprint3d_encoder is not None:
            organs.append("CoreImprint3D")
        if self.dit.scene_blob_bridge is not None:
            organs.append("SceneBlobBridge")
        fg_vals = [
            float(b.find_attn.find_gain.detach().float().mean().item())
            for b in self.dit.blocks
            if getattr(b, "find_attn", None) is not None
        ]
        if fg_vals:
            organs.append(f"FIND(gain={np.mean(fg_vals):.2f})")

        aux = []
        if self._text_lm is not None:
            aux.append("Lucia-2B")
        if self._vae is not None:
            aux.append("FLUX.2-VAE")
        if self._da_model is not None:
            aux.append("Depth-Anything-V2")
        aux_str = ", ".join(aux) if aux else "none yet (lazy)"

        return (
            f"**Loaded:** `{self.loaded_label}` (`{n_params / 1e6:.1f}M` fp32 params) | "
            f"**Organs:** `{', '.join(organs) or 'base trunk'}` | "
            f"**Device:** `{dev_str}` | **VRAM:** `{vram_str}` | "
            f"**Offload:** `{'ON' if self.low_vram else 'OFF'}` | **Autocast:** `{self.autocast_dtype}` (readout `fp32`) | "
            f"**Aux:** `{aux_str}` | **Prompt Cache:** `{len(self._text_cache)}`"
        )


# --------------------------------------------------------------------------- Gradio 4.x / 5.x / 6.x Compatibility

def _gradio_major_version() -> int:
    if gr is None:
        return 0
    try:
        return int(str(getattr(gr, "__version__", "4.0")).split(".")[0])
    except Exception:
        return 4


def _safe_kwargs(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter keyword arguments cleanly against a callable's signature for Gradio 4.x/5.x/6.x compatibility."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _make_theme() -> Any:
    if gr is None:
        return None
    try:
        return gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
    except Exception:
        return None


_APP_CSS = """
.meta-box { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.90em; }
.status-bar { border: 1px solid rgba(120, 130, 160, 0.28); border-radius: 10px; padding: 10px 14px; }
"""


def _create_blocks(title: str) -> Any:
    """Create `gr.Blocks` safely across Gradio 4.x/5.x (theme/css on Blocks) and 6.x (theme/css on launch)."""
    assert gr is not None, "Gradio is not installed. Install with: pip install gradio"
    theme = _make_theme()
    major = _gradio_major_version()
    b_kwargs: Dict[str, Any] = {"title": title}
    if major < 6:
        if theme is not None:
            b_kwargs["theme"] = theme
        b_kwargs["css"] = _APP_CSS
    b_kwargs = _safe_kwargs(gr.Blocks.__init__, b_kwargs)
    blocks = gr.Blocks(**b_kwargs)
    # Stash for Gradio 6.x launch()
    setattr(blocks, "_playground_theme", theme)
    setattr(blocks, "_playground_css", _APP_CSS)
    return blocks


def _launch_blocks(blocks: Any, *, host: str, port: int, share: bool) -> None:
    major = _gradio_major_version()
    l_kwargs: Dict[str, Any] = {
        "server_name": host,
        "server_port": int(port),
        "share": bool(share),
    }
    if major >= 6:
        theme = getattr(blocks, "_playground_theme", None)
        css = getattr(blocks, "_playground_css", None)
        if theme is not None:
            l_kwargs["theme"] = theme
        if css is not None:
            l_kwargs["css"] = css
    l_kwargs = _safe_kwargs(blocks.launch, l_kwargs)
    blocks.launch(**l_kwargs)


# --------------------------------------------------------------------------- Gradio App Builder

def build_app(
    manager: Optional[ModelManager] = None,
    *,
    initial_preset: Optional[str] = None,
    initial_custom_path: str = "",
    initial_base_repo: str = DEFAULT_BASE_V2_REPO,
) -> Any:
    """Construct the full 4-tab Gradio Blocks playground application."""
    if gr is None:
        raise ImportError("`gradio` is required to build the UI. Install it with `pip install gradio`.")

    mgr = manager or ModelManager(base_repo=initial_base_repo)
    preset_names = list(CHECKPOINT_PRESETS.keys())
    default_preset = initial_preset if (initial_preset in CHECKPOINT_PRESETS) else preset_names[0]
    default_custom = initial_custom_path or CHECKPOINT_PRESETS.get(default_preset, "")
    res_choices = list(RESOLUTION_PRESETS.keys())
    sampler_choices = [
        ("Midpoint (2nd-order, recommended)", "midpoint"),
        ("Euler (1st-order, fast)", "euler"),
    ]

    def _resolve_active_spec(preset_name: str, custom_path: str) -> Tuple[str, str]:
        if preset_name == CUSTOM_PRESET_LABEL:
            spec_s = (custom_path or "").strip() or mgr.base_repo
            return spec_s, spec_s
        return CHECKPOINT_PRESETS[preset_name], preset_name

    # ---- Shared Callbacks ----

    def on_preset_change(preset_name: str, cur_custom: str):
        val = cur_custom if preset_name == CUSTOM_PRESET_LABEL else CHECKPOINT_PRESETS[preset_name]
        if mgr.dit is None and val.strip():
            mgr.pending_spec = val.strip()
        return val, mgr.status_markdown()

    def on_custom_path_change(custom_path: str):
        if mgr.dit is None and (custom_path or "").strip():
            mgr.pending_spec = custom_path.strip()
        return mgr.status_markdown()

    def on_base_repo_change(base_repo: str):
        if (base_repo or "").strip():
            mgr.base_repo = base_repo.strip()

    def on_load_checkpoint(preset_name: str, custom_path: str, base_repo: str, low_vram: bool, ac_dtype: str):
        mgr.set_low_vram(low_vram)
        mgr.set_autocast_dtype(ac_dtype)
        spec_s, label_s = _resolve_active_spec(preset_name, custom_path)
        t0 = time.monotonic()
        status = mgr.load_checkpoint(spec_s, base_repo=base_repo, label=label_s)
        return f"{status}  \n*Loaded in {time.monotonic() - t0:.1f}s*"

    def on_toggle_low_vram(low_vram: bool):
        mgr.set_low_vram(low_vram)
        return mgr.status_markdown()

    def on_change_autocast(ac_dtype: str):
        mgr.set_autocast_dtype(ac_dtype)
        return mgr.status_markdown()

    def on_clear_cache():
        msg = mgr.clear_prompt_cache()
        return f"{mgr.status_markdown()}  \n*{msg}*"

    def on_res_preset_change(preset_name: str, cur_w: int, cur_h: int, cur_shift: float, auto_shift: bool):
        w, h = resolve_resolution_from_preset(preset_name, cur_w, cur_h)
        sh = resolve_flow_shift(w, h, cur_shift, auto_shift)
        return w, h, sh

    def on_wh_or_autoshift_change(w: int, h: int, cur_shift: float, auto_shift: bool):
        w_s, h_s = snap_resolution(w, h)
        return resolve_flow_shift(w_s, h_s, cur_shift, auto_shift)

    # ---- Tab 1 Callback: Text-to-Image ----

    def run_t2i(
        prompt: str,
        use_custom_neg: bool,
        neg_prompt: str,
        res_preset: str,
        width: int,
        height: int,
        steps: int,
        sampler: str,
        enable_cfg: bool,
        cfg_scale: float,
        flow_shift: float,
        auto_shift: bool,
        seed: int,
        randomize_seed: bool,
        batch_count: int,
        progress=gr.Progress(track_tqdm=False),
    ):
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        eff_shift = resolve_flow_shift(w, h, flow_shift, auto_shift)
        eff_neg = neg_prompt if use_custom_neg else " "
        n_batch = max(1, min(4, int(batch_count)))
        base_seed = resolve_seed(seed, randomize_seed)
        seeds = [base_seed + i for i in range(n_batch)]

        if progress is not None:
            progress(0.05, desc="Encoding prompt (Lucia 2B)...")
        cond, cmask, owner, cache_hit = mgr.encode_prompt(prompt, ())
        uncond, umask = mgr.encode_uncond(eff_neg)

        cond_b = cond.expand(n_batch, -1, -1)
        cmask_b = cmask.expand(n_batch, -1)
        owner_b = owner.expand(n_batch, -1)

        def _prog(k: int, tot: int):
            if progress is not None:
                progress(0.15 + 0.75 * (k / max(1, tot)), desc=f"Sampling step {k}/{tot}...")

        z = mgr.sample_latents(
            cond_b,
            cmask_b,
            owner_b,
            uncond,
            umask,
            lat_h=h // 8,
            lat_w=w // 8,
            undertone=None,
            cluster_map=None,
            imprint3d_scale=0.0,
            coop_scale=0.0,
            find_enabled=False,
            steps=int(steps),
            sampler=sampler,
            enable_cfg=bool(enable_cfg),
            cfg_scale=float(cfg_scale),
            shift=eff_shift,
            seeds=seeds,
            progress_cb=_prog,
        )
        if progress is not None:
            progress(0.92, desc="Decoding latents (FLUX.2 VAE fp32)...")
        pils = mgr.vae_decode_latents(z)
        wall = time.monotonic() - t0
        sharps = [compute_laplacian_sharpness(im) for im in pils]
        gallery_items = [(im, f"seed={s} | {w}x{h} | sharp={sh:.5f}") for im, s, sh in zip(pils, seeds, sharps)]
        cfg_txt = f"{float(cfg_scale):.2f}" if enable_cfg else "OFF (1.0)"
        meta = (
            f"**Seeds:** `{seeds}` | **Resolution:** `{w}x{h}` (latent `{h//8}x{w//8}`) | "
            f"**Shift:** `{eff_shift:.2f}` (`{'auto' if auto_shift else 'manual'}`) | "
            f"**Sampler:** `{sampler}` (`{int(steps)}` steps) | **CFG:** `{cfg_txt}`  \n"
            f"**Wall Time:** `{wall:.2f}s` | **Laplacian Sharpness:** `{np.mean(sharps):.6f}` "
            f"(`{[round(x, 6) for x in sharps]}`) | **Lucia Prompt Cache:** `{'HIT' if cache_hit else 'MISS'}`"
        )
        return gallery_items, meta, mgr.status_markdown()

    # ---- Tab 2 Callbacks: Interactive 3D Blob Designer & Causal Swap ----

    def _collect_blobs(*args) -> List[BlobSpec]:
        # 3 blobs x 10 fields = 30 args
        blobs: List[BlobSpec] = []
        for bi in range(3):
            off = bi * 10
            blobs.append(
                BlobSpec(
                    enabled=bool(args[off + 0]),
                    description=str(args[off + 1] or ""),
                    shape=str(args[off + 2] or "ellipsoid"),
                    center_x=float(args[off + 3]),
                    center_y=float(args[off + 4]),
                    radius_x=float(args[off + 5]),
                    radius_y=float(args[off + 6]),
                    depth=float(args[off + 7]),
                    thickness=float(args[off + 8]),
                    angle_deg=float(args[off + 9]),
                )
            )
        return blobs

    def preview_3d_blobs(
        res_preset: str,
        width: int,
        height: int,
        optics_text: str,
        caption_text: str,
        *blob_args,
    ):
        w, h = snap_resolution(width, height)
        blobs = _collect_blobs(*blob_args)
        bundle, prompt, spans, blob_labels = build_blob_scene_bundle(
            blobs, width=w, height=h, optics_text=optics_text, caption_text=caption_text
        )
        preview = clay_and_clusters_to_pil(bundle, blob_labels=blob_labels, max_side=448)
        span_desc = ", ".join(f"cluster#{cid}='{prompt[a:b]}'" for cid, a, b in spans) or "(none)"
        info = f"**Prompt:** `{prompt}`  \n**Bound Spans:** `{span_desc}` | **Canvas:** `{w}x{h}` (`{h//8}x{w//8}` latent)"
        return preview, info

    def _run_3d_scene_impl(
        do_swap: bool,
        res_preset: str,
        width: int,
        height: int,
        optics_text: str,
        caption_text: str,
        enable_i3d: bool,
        i3d_scale: float,
        looseness: float,
        enable_bridge: bool,
        coop_scale: float,
        enable_find: bool,
        find_gain_override: float,
        steps: int,
        sampler: str,
        enable_cfg: bool,
        cfg_scale: float,
        flow_shift: float,
        auto_shift: bool,
        seed: int,
        randomize_seed: bool,
        *blob_args,
        progress=None,
    ):
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        eff_shift = resolve_flow_shift(w, h, flow_shift, auto_shift)
        eff_seed = resolve_seed(seed, randomize_seed)
        blobs = _collect_blobs(*blob_args)
        bundle, prompt, spans, blob_labels = build_blob_scene_bundle(
            blobs, width=w, height=h, optics_text=optics_text, caption_text=caption_text
        )
        preview = clay_and_clusters_to_pil(bundle, blob_labels=blob_labels, max_side=448)

        if do_swap and len(blob_labels) < 2:
            raise gr.Error("Causal Swap A|B vs B|A requires at least 2 enabled visible 3D blobs!")

        if progress is not None:
            progress(0.05, desc="Encoding structured 3D scene prompt (Lucia 2B)...")
        cond_ab, cmask_ab, own_ab, cache_hit = mgr.encode_prompt(prompt, spans)
        uncond, umask = mgr.encode_uncond(" ")

        eff_i3d = float(i3d_scale) if enable_i3d else 0.0
        eff_coop = float(coop_scale) if (enable_bridge and enable_i3d) else 0.0
        eff_find = bool(enable_find and enable_i3d)

        u_in = bundle.undertone.unsqueeze(0)
        cm_in = bundle.token_cluster_map.unsqueeze(0)

        if do_swap:
            c_a, lbl_a = blob_labels[0]
            c_b, lbl_b = blob_labels[1]
            # BIT-IDENTICAL text embeddings; literally ONLY `tok_owner` swaps (c_a <-> c_b)!
            cond_ba = cond_ab.clone()
            cmask_ba = cmask_ab.clone()
            own_ba = swap_token_owners(own_ab, c_a, c_b)
            bit_diff = float((cond_ab.float() - cond_ba.float()).abs().max().item())

            cond_pair = torch.cat([cond_ab, cond_ba], dim=0)
            cmask_pair = torch.cat([cmask_ab, cmask_ba], dim=0)
            own_pair = torch.cat([own_ab, own_ba], dim=0)

            def _prog(k: int, tot: int):
                if progress is not None:
                    progress(0.15 + 0.75 * (k / max(1, tot)), desc=f"Sampling Causal Swap A|B & B|A step {k}/{tot}...")

            z = mgr.sample_latents(
                cond_pair,
                cmask_pair,
                own_pair,
                uncond,
                umask,
                lat_h=h // 8,
                lat_w=w // 8,
                undertone=u_in,
                cluster_map=cm_in,
                looseness=float(looseness),
                imprint3d_scale=eff_i3d,
                coop_scale=eff_coop,
                find_enabled=eff_find,
                find_gain_override=float(find_gain_override),
                steps=int(steps),
                sampler=sampler,
                enable_cfg=bool(enable_cfg),
                cfg_scale=float(cfg_scale),
                shift=eff_shift,
                seeds=[eff_seed, eff_seed],  # EXACT SAME NOISE SEED for both A|B and B|A!
                progress_cb=_prog,
            )
            if progress is not None:
                progress(0.92, desc="Decoding A|B & B|A (FLUX.2 VAE fp32)...")
            pils = mgr.vae_decode_latents(z)
            wall = time.monotonic() - t0
            s_ab = compute_laplacian_sharpness(pils[0])
            s_ba = compute_laplacian_sharpness(pils[1])
            n_tok_a = int((own_ab == c_a).sum().item())
            n_tok_b = int((own_ab == c_b).sum().item())
            gallery = [
                (pils[0], f"A|B: #{c_a}={lbl_a} / #{c_b}={lbl_b} (seed={eff_seed})"),
                (pils[1], f"B|A: #{c_a}={lbl_b} / #{c_b}={lbl_a} (BIT-IDENTICAL text & seed={eff_seed})"),
                (preview, "3D Clay + Surviving Clusters"),
            ]
            meta = (
                f"**Causal Swap Mode:** `BIT-IDENTICAL TEXT` (`max|cond_AB - cond_BA| = {bit_diff:.1e}`, "
                f"bound tokens: slot#{c_a}={n_tok_a}, slot#{c_b}={n_tok_b})  \n"
                f"**Prompt:** `{prompt}`  \n"
                f"**Seed:** `{eff_seed}` (identical for A|B & B|A) | **Res:** `{w}x{h}` | **Shift:** `{eff_shift:.2f}` | "
                f"**Looseness:** `{looseness:.2f}` | **Imprint3D:** `{eff_i3d:.2f}` | **Bridge:** `{eff_coop:.2f}` | "
                f"**FIND:** `{'ON' if eff_find else 'OFF'}` (`gain={'native' if find_gain_override < 0 else f'{find_gain_override:.2f}'}`)  \n"
                f"**Wall Time:** `{wall:.2f}s` | **Sharpness:** A|B=`{s_ab:.6f}`, B|A=`{s_ba:.6f}` | "
                f"**Prompt Cache:** `{'HIT' if cache_hit else 'MISS'}`"
            )
            return preview, gallery, meta, mgr.status_markdown()

        def _prog_single(k: int, tot: int):
            if progress is not None:
                progress(0.15 + 0.75 * (k / max(1, tot)), desc=f"Sampling 3D Scene step {k}/{tot}...")

        z = mgr.sample_latents(
            cond_ab,
            cmask_ab,
            own_ab,
            uncond,
            umask,
            lat_h=h // 8,
            lat_w=w // 8,
            undertone=u_in,
            cluster_map=cm_in,
            looseness=float(looseness),
            imprint3d_scale=eff_i3d,
            coop_scale=eff_coop,
            find_enabled=eff_find,
            find_gain_override=float(find_gain_override),
            steps=int(steps),
            sampler=sampler,
            enable_cfg=bool(enable_cfg),
            cfg_scale=float(cfg_scale),
            shift=eff_shift,
            seeds=[eff_seed],
            progress_cb=_prog_single,
        )
        if progress is not None:
            progress(0.92, desc="Decoding latents (FLUX.2 VAE fp32)...")
        pils = mgr.vae_decode_latents(z)
        wall = time.monotonic() - t0
        sh_val = compute_laplacian_sharpness(pils[0])
        gallery = [
            (pils[0], f"3D Scene | seed={eff_seed} | looseness={looseness:.2f}"),
            (preview, "3D Clay + Surviving Clusters"),
        ]
        meta = (
            f"**Prompt:** `{prompt}`  \n"
            f"**Seed:** `{eff_seed}` | **Res:** `{w}x{h}` | **Shift:** `{eff_shift:.2f}` | "
            f"**Looseness:** `{looseness:.2f}` | **Imprint3D:** `{eff_i3d:.2f}` | **Bridge:** `{eff_coop:.2f}` | "
            f"**FIND:** `{'ON' if eff_find else 'OFF'}` (`gain={'native' if find_gain_override < 0 else f'{find_gain_override:.2f}'}`)  \n"
            f"**Wall Time:** `{wall:.2f}s` | **Sharpness:** `{sh_val:.6f}` | "
            f"**Prompt Cache:** `{'HIT' if cache_hit else 'MISS'}`"
        )
        return preview, gallery, meta, mgr.status_markdown()

    def run_3d_generate(*args, progress=gr.Progress(track_tqdm=False)):
        return _run_3d_scene_impl(False, *args, progress=progress)

    def run_3d_causal_swap(*args, progress=gr.Progress(track_tqdm=False)):
        return _run_3d_scene_impl(True, *args, progress=progress)

    # ---- Tab 3 Callbacks: Photo -> 3D Undertone / Blob Morph Reskinning ----

    def _extract_photo_3d_bundle(
        pil_img: Image.Image,
        mode: str,
        gauss_sigma: float,
        shape_policy: str,
        max_blobs: int,
        width: int,
        height: int,
        seed: int,
    ) -> Tuple[Image.Image, torch.Tensor, BlobUndertoneBundle, torch.Tensor]:
        w, h = snap_resolution(width, height)
        fitted = ImageOps.fit(pil_img.convert("RGB"), (w, h), method=Image.LANCZOS)
        lat_h, lat_w = h // 8, w // 8
        depth_inv = mgr.estimate_depth(fitted, out_h=lat_h, out_w=lat_w)
        if mode.startswith("Level 0"):
            bundle = extract_undertone_from_real_image(depth_inv, out_h=lat_h, out_w=lat_w, patch_size=2)
            u_in = bundle.undertone
        elif mode.startswith("Level 1"):
            bundle = extract_undertone_from_real_image(depth_inv, out_h=lat_h, out_w=lat_w, patch_size=2)
            u_in = coarsen_undertone_to_soft_blob(bundle.undertone, sigma=float(gauss_sigma))
        else:
            bundle, _ = fit_primitive_blobs_from_masks_and_depth(
                depth_inv,
                None,
                out_h=lat_h,
                out_w=lat_w,
                patch_size=2,
                max_instances=int(max_blobs),
                shape_policy=str(shape_policy),
                seed=int(seed),
            )
            u_in = bundle.undertone
        return fitted, depth_inv, bundle, u_in

    def on_photo_mode_change(mode: str):
        if mode.startswith("Level 0"):
            return 0.0
        if mode.startswith("Level 1"):
            return 0.45
        return 0.72

    def run_photo_preview(
        img: Optional[Image.Image],
        mode: str,
        gauss_sigma: float,
        shape_policy: str,
        max_blobs: int,
        res_preset: str,
        width: int,
        height: int,
        seed: int,
    ):
        if img is None:
            raise gr.Error("Please upload a source image first.")
        w, h = snap_resolution(width, height)
        eff_seed = resolve_seed(seed, False)
        fitted, depth_inv, bundle, u_in = _extract_photo_3d_bundle(
            img, mode, gauss_sigma, shape_policy, max_blobs, w, h, eff_seed
        )
        vis_bundle = BlobUndertoneBundle(
            undertone=u_in,
            cluster_map=bundle.cluster_map,
            token_cluster_map=bundle.token_cluster_map,
            surviving_clusters=bundle.surviving_clusters,
            pruned_object_ids=bundle.pruned_object_ids,
        )
        clay_im = clay_and_clusters_to_pil(vis_bundle, max_side=448)
        depth_im = depth_to_pil(depth_inv, target_size=clay_im.size)
        return (
            [(depth_im, "Depth-Anything-V2 Depth"), (clay_im, f"{mode} ({len(bundle.surviving_clusters)} clusters)")],
            f"**Extracted:** `{mode}` | **Res:** `{w}x{h}` (`{h//8}x{w//8}` latent) | **Surviving Clusters:** `{len(bundle.surviving_clusters)}`",
            mgr.status_markdown(),
        )

    def run_photo_reskin(
        img: Optional[Image.Image],
        mode: str,
        gauss_sigma: float,
        shape_policy: str,
        max_blobs: int,
        prompt: str,
        use_custom_neg: bool,
        neg_prompt: str,
        looseness: float,
        i3d_scale: float,
        enable_bridge: bool,
        coop_scale: float,
        res_preset: str,
        width: int,
        height: int,
        steps: int,
        sampler: str,
        enable_cfg: bool,
        cfg_scale: float,
        flow_shift: float,
        auto_shift: bool,
        seed: int,
        randomize_seed: bool,
        progress=gr.Progress(track_tqdm=False),
    ):
        if img is None:
            raise gr.Error("Please upload a source image first.")
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        eff_shift = resolve_flow_shift(w, h, flow_shift, auto_shift)
        eff_seed = resolve_seed(seed, randomize_seed)
        eff_neg = neg_prompt if use_custom_neg else " "

        if progress is not None:
            progress(0.05, desc="Extracting 3D depth & undertone (Depth-Anything-V2)...")
        fitted, depth_inv, bundle, u_in = _extract_photo_3d_bundle(
            img, mode, gauss_sigma, shape_policy, max_blobs, w, h, eff_seed
        )
        vis_bundle = BlobUndertoneBundle(
            undertone=u_in,
            cluster_map=bundle.cluster_map,
            token_cluster_map=bundle.token_cluster_map,
            surviving_clusters=bundle.surviving_clusters,
            pruned_object_ids=bundle.pruned_object_ids,
        )
        clay_im = clay_and_clusters_to_pil(vis_bundle, max_side=448)
        depth_im = depth_to_pil(depth_inv, target_size=clay_im.size)

        if progress is not None:
            progress(0.15, desc="Encoding reskin prompt (Lucia 2B)...")
        cond, cmask, owner, cache_hit = mgr.encode_prompt(prompt, ())
        uncond, umask = mgr.encode_uncond(eff_neg)

        def _prog(k: int, tot: int):
            if progress is not None:
                progress(0.20 + 0.72 * (k / max(1, tot)), desc=f"Reskinning step {k}/{tot}...")

        z = mgr.sample_latents(
            cond,
            cmask,
            owner,
            uncond,
            umask,
            lat_h=h // 8,
            lat_w=w // 8,
            undertone=u_in.unsqueeze(0),
            cluster_map=bundle.token_cluster_map.unsqueeze(0),
            looseness=float(looseness),
            imprint3d_scale=float(i3d_scale),
            coop_scale=(float(coop_scale) if enable_bridge else 0.0),
            find_enabled=False,
            steps=int(steps),
            sampler=sampler,
            enable_cfg=bool(enable_cfg),
            cfg_scale=float(cfg_scale),
            shift=eff_shift,
            seeds=[eff_seed],
            progress_cb=_prog,
        )
        if progress is not None:
            progress(0.94, desc="Decoding latents (FLUX.2 VAE fp32)...")
        out_im = mgr.vae_decode_latents(z)[0]
        wall = time.monotonic() - t0
        sh_val = compute_laplacian_sharpness(out_im)

        preview_gal = [
            (depth_im, "Depth-Anything-V2 Depth"),
            (clay_im, f"{mode} ({len(bundle.surviving_clusters)} clusters)"),
        ]
        reskin_gal = [
            (out_im, f"Reskinned ({w}x{h} | seed={eff_seed})"),
            (fitted, f"Source Photo (fitted {w}x{h})"),
        ]
        meta = (
            f"**Mode:** `{mode}` | **Clusters:** `{len(bundle.surviving_clusters)}` | "
            f"**Looseness:** `{looseness:.2f}` | **Imprint3D:** `{i3d_scale:.2f}` | "
            f"**Bridge:** `{coop_scale if enable_bridge else 0.0:.2f}`  \n"
            f"**Seed:** `{eff_seed}` | **Res:** `{w}x{h}` | **Shift:** `{eff_shift:.2f}` | "
            f"**Wall Time:** `{wall:.2f}s` | **Sharpness:** `{sh_val:.6f}` | "
            f"**Prompt Cache:** `{'HIT' if cache_hit else 'MISS'}`"
        )
        return preview_gal, reskin_gal, meta, mgr.status_markdown()

    # ---- Tab 4 Callback: Blind RGB 3D Spine Inspector ----

    def run_blind_3d_inspector(
        img: Optional[Image.Image],
        res_preset: str,
        width: int,
        height: int,
        t_probe: float,
        progress=gr.Progress(track_tqdm=False),
    ):
        if img is None:
            raise gr.Error("Please upload or drag an image into the inspector first.")
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        if progress is not None:
            progress(0.25, desc="Encoding image & probing Blind RGB 3D Spine...")
        fitted, pred = mgr.run_blind_3d(img, width=w, height=h, t_probe=float(t_probe))
        depth_t = pred["depth_inv"][0, 0]
        norm_t = pred["normals_cam"][0]
        fg_t = pred["fg_mask_prob"][0, 0]

        depth_im = depth_to_pil(depth_t, target_size=(w, h))
        norm_im = normals_to_pil(norm_t, target_size=(w, h))
        fg_im = mask_to_pil(fg_t, target_size=(w, h))
        wall = time.monotonic() - t0
        meta = (
            f"**Blind RGB 3D Spine** (`imprint3d_scale=0.0`, unconditional, `t={float(t_probe):.2f}`)  \n"
            f"**Bucket:** `{w}x{h}` (latent `{h//8}x{w//8}`) | "
            f"**Depth min/mean/max:** `{float(depth_t.min()):.3f}` / `{float(depth_t.mean()):.3f}` / `{float(depth_t.max()):.3f}` | "
            f"**FG Coverage (>0.5):** `{100.0 * float((fg_t > 0.5).float().mean()):.1f}%` | **Wall Time:** `{wall:.2f}s`"
        )
        return fitted, depth_im, norm_im, fg_im, meta, mgr.status_markdown()

    # ----------------------------------------------------------------------- Build Gradio Blocks Layout

    blocks = _create_blocks("UnifiedFlowDiT 289M — 512 -> 768 Multi-Aspect & 3D Blob Playground")
    with blocks:
        gr.Markdown(
            "# UnifiedFlowDiT (289M) — 512 -> 768 Multi-Aspect & 3D Blob Playground\n"
            "Interactive local sampler for `UnifiedFlowDiT` (`CoreImprint3D` + `ZeroBornSceneBlobBridge` + "
            "Simplex Rotary `FIND`) with fp32 master weights & readout, low-VRAM CPU offload, and cached Lucia 2B embeddings."
        )

        # ---- Top Checkpoint & Runtime Control Bar ----
        with gr.Group():
            with gr.Row():
                ckpt_preset = gr.Dropdown(
                    label="Checkpoint Preset",
                    choices=preset_names,
                    value=default_preset,
                    scale=3,
                )
                ckpt_custom = gr.Textbox(
                    label="Checkpoint Path / HF Spec (`repo::subpath`, local `.safetensors`, local dir, or HF repo)",
                    value=default_custom,
                    placeholder="AbstractPhil/lucia-diffusion-flow-loras::upscale_768_scene_blob_v1/checkpoints/ckpt_step003000_phema_g8.safetensors",
                    scale=4,
                )
                load_btn = gr.Button("Load / Switch Checkpoint", variant="primary", scale=1)

            with gr.Row():
                base_repo_box = gr.Textbox(
                    label="Base Config Repo (for raw `.safetensors` without sibling `config.json`)",
                    value=initial_base_repo,
                    scale=3,
                )
                ac_dtype_dd = gr.Dropdown(
                    label="Autocast Dtype (trunk & readout stay fp32)",
                    choices=["bf16", "fp16", "fp32"],
                    value=mgr.autocast_dtype,
                    scale=1,
                )
                low_vram_cb = gr.Checkbox(
                    label="Low-VRAM CPU Offload",
                    value=mgr.low_vram,
                    scale=1,
                )
                clear_cache_btn = gr.Button("Clear Prompt Cache", variant="secondary", scale=1)

            status_md = gr.Markdown(value=mgr.status_markdown(), elem_classes=["status-bar"])

        ckpt_preset.change(fn=on_preset_change, inputs=[ckpt_preset, ckpt_custom], outputs=[ckpt_custom, status_md])
        ckpt_custom.change(fn=on_custom_path_change, inputs=[ckpt_custom], outputs=[status_md])
        base_repo_box.change(fn=on_base_repo_change, inputs=[base_repo_box], outputs=[])
        load_btn.click(
            fn=on_load_checkpoint,
            inputs=[ckpt_preset, ckpt_custom, base_repo_box, low_vram_cb, ac_dtype_dd],
            outputs=[status_md],
        )
        low_vram_cb.change(fn=on_toggle_low_vram, inputs=[low_vram_cb], outputs=[status_md])
        ac_dtype_dd.change(fn=on_change_autocast, inputs=[ac_dtype_dd], outputs=[status_md])
        clear_cache_btn.click(fn=on_clear_cache, inputs=[], outputs=[status_md])

        with gr.Tabs():
            # ===================================================================== TAB 1: Text-to-Image
            with gr.Tab("1. Text-to-Image (768px & 512px Multi-Aspect)"):
                with gr.Row():
                    with gr.Column(scale=5):
                        t1_prompt = gr.Textbox(
                            label="Prompt",
                            lines=4,
                            value=PROMPT_PRESETS["Still Life"],
                            placeholder="Describe the scene in rich natural Lucia photographic language...",
                        )
                        def _make_const_fn(val: str) -> Callable[[], str]:
                            def _fn() -> str:
                                return val
                            return _fn

                        with gr.Row():
                            for pname, ptext in PROMPT_PRESETS.items():
                                pbtn = gr.Button(pname, variant="secondary")
                                pbtn.click(fn=_make_const_fn(ptext), inputs=[], outputs=[t1_prompt])

                        with gr.Row():
                            t1_use_neg = gr.Checkbox(
                                label="Use custom negative prompt (unchecked = exact training uncond ' ')",
                                value=False,
                            )
                        t1_neg = gr.Textbox(
                            label="Negative / Uncond Prompt",
                            value=" ",
                            lines=1,
                            placeholder="Optional negative prompt when enabled above",
                        )

                        with gr.Row():
                            t1_res = gr.Dropdown(label="Resolution Preset", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t1_w = gr.Slider(label="Width", minimum=256, maximum=1024, step=16, value=768, scale=1)
                            t1_h = gr.Slider(label="Height", minimum=256, maximum=1024, step=16, value=768, scale=1)

                        with gr.Row():
                            t1_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t1_sampler = gr.Radio(label="ODE Sampler", choices=sampler_choices, value="midpoint")

                        with gr.Row():
                            t1_cfg_on = gr.Checkbox(label="Enable CFG", value=True, scale=1)
                            t1_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0, scale=2)
                            t1_auto_shift = gr.Checkbox(label="Auto-Shift (3.1 >= 500k px, 2.5 < 500k)", value=True, scale=1)
                            t1_shift = gr.Slider(label="Flow Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1, scale=2)

                        with gr.Row():
                            t1_seed = gr.Number(label="Seed (-1 = random)", value=7700, precision=0)
                            t1_rand = gr.Checkbox(label="Randomize Seed", value=False)
                            t1_batch = gr.Slider(label="Batch Count", minimum=1, maximum=4, step=1, value=1)

                        t1_btn = gr.Button("Generate Image(s)", variant="primary")

                    with gr.Column(scale=6):
                        t1_gallery = gr.Gallery(label="Generated Images", columns=2, height=560)
                        t1_meta = gr.Markdown(value="*Ready to generate.*", elem_classes=["meta-box"])

                t1_res.change(fn=on_res_preset_change, inputs=[t1_res, t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_w, t1_h, t1_shift])
                t1_w.change(fn=on_wh_or_autoshift_change, inputs=[t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_shift])
                t1_h.change(fn=on_wh_or_autoshift_change, inputs=[t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_shift])
                t1_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_shift])

                t1_btn.click(
                    fn=run_t2i,
                    inputs=[
                        t1_prompt, t1_use_neg, t1_neg, t1_res, t1_w, t1_h,
                        t1_steps, t1_sampler, t1_cfg_on, t1_cfg, t1_shift, t1_auto_shift,
                        t1_seed, t1_rand, t1_batch,
                    ],
                    outputs=[t1_gallery, t1_meta, status_md],
                )

            # ===================================================================== TAB 2: 3D Blob Designer & Swap
            with gr.Tab("2. Interactive 3D Blob Designer & Causal Swap"):
                with gr.Row():
                    with gr.Column(scale=6):
                        blob_defaults = [
                            (True, "glossy red apple", "ellipsoid", -0.44, 0.08, 0.28, 0.30, 0.68, 0.14, 0.0),
                            (True, "ornate vintage brass teapot", "box", 0.44, 0.08, 0.28, 0.30, 0.66, 0.14, 0.0),
                            (False, "white porcelain coffee mug", "capsule", 0.00, -0.22, 0.20, 0.26, 0.56, 0.12, 0.0),
                        ]
                        blob_components: List[Any] = []
                        for bi, (en, desc, shp, cx, cy, rx, ry, dep, thk, ang) in enumerate(blob_defaults, start=1):
                            with gr.Accordion(f"Blob {bi}" + (" (Enabled)" if en else " (Optional)"), open=(bi <= 2)):
                                with gr.Row():
                                    b_en = gr.Checkbox(label="Enabled", value=en, scale=1)
                                    b_desc = gr.Textbox(label="Object Description", value=desc, scale=3)
                                    b_shp = gr.Dropdown(label="Shape", choices=list(PRIMITIVE_SHAPES), value=shp, scale=1)
                                with gr.Row():
                                    b_cx = gr.Slider(label="Center X", minimum=-0.80, maximum=0.80, step=0.02, value=cx)
                                    b_cy = gr.Slider(label="Center Y", minimum=-0.80, maximum=0.80, step=0.02, value=cy)
                                    b_rx = gr.Slider(label="Radius X", minimum=0.08, maximum=0.55, step=0.01, value=rx)
                                    b_ry = gr.Slider(label="Radius Y", minimum=0.08, maximum=0.55, step=0.01, value=ry)
                                with gr.Row():
                                    b_dep = gr.Slider(label="Depth (near=high)", minimum=0.20, maximum=0.92, step=0.01, value=dep)
                                    b_thk = gr.Slider(label="Thickness", minimum=0.05, maximum=0.30, step=0.01, value=thk)
                                    b_ang = gr.Slider(label="Angle deg", minimum=-90.0, maximum=90.0, step=1.0, value=ang)
                                blob_components.extend([b_en, b_desc, b_shp, b_cx, b_cy, b_rx, b_ry, b_dep, b_thk, b_ang])

                        t2_optics = gr.Textbox(label="Optics / Lighting", value=DEFAULT_OPTICS_TEXT, lines=2)
                        with gr.Row():
                            for oname, otext in OPTICS_PRESETS.items():
                                obtn = gr.Button(oname, variant="secondary")
                                obtn.click(fn=_make_const_fn(otext), inputs=[], outputs=[t2_optics])

                        t2_caption = gr.Textbox(
                            label="Extra Scene Context / Caption (Optional)",
                            value="",
                            placeholder="Leave blank for pure zero-leak structured blob-span prompt",
                        )

                        with gr.Group():
                            gr.Markdown("**3D Imprint, Scene-Blob Bridge & Simplex Rotary FIND Controls**")
                            with gr.Row():
                                t2_i3d_on = gr.Checkbox(label="Enable CoreImprint3D", value=True, scale=1)
                                t2_i3d_scale = gr.Slider(label="Imprint3D Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0, scale=2)
                                t2_loose = gr.Slider(
                                    label="Looseness (0.0=exact 3D lock, 0.72=creative morph)",
                                    minimum=0.0, maximum=1.0, step=0.02, value=0.72, scale=2,
                                )
                            with gr.Row():
                                t2_bridge_on = gr.Checkbox(label="Enable Scene-Blob Bridge", value=True, scale=1)
                                t2_coop_scale = gr.Slider(label="Coop Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0, scale=2)
                                t2_find_on = gr.Checkbox(label="Enable Simplex Rotary FIND", value=True, scale=1)
                                t2_find_gain = gr.Slider(
                                    label="FIND Gain Override (-1.0 = checkpoint native)",
                                    minimum=-1.0, maximum=8.0, step=0.25, value=-1.0, scale=2,
                                )

                        with gr.Row():
                            t2_res = gr.Dropdown(label="Resolution Preset", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t2_w = gr.Slider(label="Width", minimum=256, maximum=1024, step=16, value=768, scale=1)
                            t2_h = gr.Slider(label="Height", minimum=256, maximum=1024, step=16, value=768, scale=1)
                        with gr.Row():
                            t2_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t2_sampler = gr.Radio(label="ODE Sampler", choices=sampler_choices, value="midpoint")
                        with gr.Row():
                            t2_cfg_on = gr.Checkbox(label="Enable CFG", value=True, scale=1)
                            t2_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0, scale=2)
                            t2_auto_shift = gr.Checkbox(label="Auto-Shift", value=True, scale=1)
                            t2_shift = gr.Slider(label="Flow Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1, scale=2)
                        with gr.Row():
                            t2_seed = gr.Number(label="Seed (-1 = random)", value=7700, precision=0)
                            t2_rand = gr.Checkbox(label="Randomize Seed", value=False)

                        with gr.Row():
                            t2_prev_btn = gr.Button("Live 3D Clay Preview", variant="secondary")
                            t2_gen_btn = gr.Button("Generate 3D Scene", variant="primary")
                            t2_swap_btn = gr.Button("Generate + Causal Swap A|B vs B|A (Bit-Identical Text!)", variant="primary")

                    with gr.Column(scale=5):
                        init_blobs = [BlobSpec(*row) for row in blob_defaults]
                        init_bu, init_p, init_sp, init_lbls = build_blob_scene_bundle(
                            init_blobs, width=768, height=768, optics_text=DEFAULT_OPTICS_TEXT
                        )
                        init_prev_im = clay_and_clusters_to_pil(init_bu, blob_labels=init_lbls, max_side=448)
                        t2_preview = gr.Image(label="Live 3D Clay + Surviving Cluster Preview", value=init_prev_im, type="pil", height=320)
                        t2_gallery = gr.Gallery(label="Generated 3D Output / Causal Swap Side-by-Side", columns=2, height=440)
                        t2_meta = gr.Markdown(
                            value=f"**Prompt:** `{init_p}`  \n*Edit any blob slider to update clay preview live.*",
                            elem_classes=["meta-box"],
                        )

                t2_res.change(fn=on_res_preset_change, inputs=[t2_res, t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_w, t2_h, t2_shift])
                t2_w.change(fn=on_wh_or_autoshift_change, inputs=[t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_shift])
                t2_h.change(fn=on_wh_or_autoshift_change, inputs=[t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_shift])
                t2_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_shift])

                preview_inputs = [t2_res, t2_w, t2_h, t2_optics, t2_caption, *blob_components]
                t2_prev_btn.click(fn=preview_3d_blobs, inputs=preview_inputs, outputs=[t2_preview, t2_meta])
                for comp in (t2_res, t2_w, t2_h, *blob_components):
                    comp.change(fn=preview_3d_blobs, inputs=preview_inputs, outputs=[t2_preview, t2_meta])

                t2_run_inputs = [
                    t2_res, t2_w, t2_h, t2_optics, t2_caption,
                    t2_i3d_on, t2_i3d_scale, t2_loose,
                    t2_bridge_on, t2_coop_scale, t2_find_on, t2_find_gain,
                    t2_steps, t2_sampler, t2_cfg_on, t2_cfg, t2_shift, t2_auto_shift,
                    t2_seed, t2_rand,
                    *blob_components,
                ]
                t2_gen_btn.click(fn=run_3d_generate, inputs=t2_run_inputs, outputs=[t2_preview, t2_gallery, t2_meta, status_md])
                t2_swap_btn.click(fn=run_3d_causal_swap, inputs=t2_run_inputs, outputs=[t2_preview, t2_gallery, t2_meta, status_md])

            # ===================================================================== TAB 3: Photo -> 3D Reskin
            with gr.Tab("3. Photo -> 3D Undertone / Blob Morph Reskinning"):
                with gr.Row():
                    with gr.Column(scale=5):
                        t3_img = gr.Image(label="Source Photo", type="pil", height=320)
                        t3_mode = gr.Radio(
                            label="3D Extraction Mode (Depth-Anything-V2)",
                            choices=list(PHOTO_3D_MODES),
                            value=PHOTO_3D_MODES[2],
                        )
                        with gr.Row():
                            t3_sigma = gr.Slider(
                                label="Gaussian Sigma (Level 1)",
                                minimum=1.0, maximum=6.0, step=0.25, value=3.0,
                            )
                            t3_policy = gr.Dropdown(
                                label="Shape Policy (Level 2)",
                                choices=["aspect_heuristic", "random", "ellipsoid", "capsule", "box"],
                                value="aspect_heuristic",
                            )
                            t3_max_blobs = gr.Slider(
                                label="Max Blobs (Level 2)",
                                minimum=1, maximum=6, step=1, value=4,
                            )

                        t3_prompt = gr.Textbox(
                            label="New Reskin Prompt",
                            lines=3,
                            value="cinematic sunlit photograph of sculpted ceramic objects in a warm modernist gallery, crisp shadows, natural daylight",
                        )
                        with gr.Row():
                            t3_use_neg = gr.Checkbox(label="Use custom negative prompt", value=False, scale=1)
                            t3_neg = gr.Textbox(label="Negative Prompt", value=" ", scale=2)

                        with gr.Row():
                            t3_loose = gr.Slider(label="Looseness", minimum=0.0, maximum=1.0, step=0.02, value=0.72)
                            t3_i3d_scale = gr.Slider(label="Imprint3D Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            t3_bridge_on = gr.Checkbox(label="Scene-Blob Bridge", value=True)
                            t3_coop_scale = gr.Slider(label="Coop Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)

                        with gr.Row():
                            t3_res = gr.Dropdown(label="Resolution Preset", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t3_w = gr.Slider(label="Width", minimum=256, maximum=1024, step=16, value=768, scale=1)
                            t3_h = gr.Slider(label="Height", minimum=256, maximum=1024, step=16, value=768, scale=1)
                        with gr.Row():
                            t3_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t3_sampler = gr.Radio(label="ODE Sampler", choices=sampler_choices, value="midpoint")
                        with gr.Row():
                            t3_cfg_on = gr.Checkbox(label="Enable CFG", value=True, scale=1)
                            t3_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0, scale=2)
                            t3_auto_shift = gr.Checkbox(label="Auto-Shift", value=True, scale=1)
                            t3_shift = gr.Slider(label="Flow Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1, scale=2)
                        with gr.Row():
                            t3_seed = gr.Number(label="Seed (-1 = random)", value=7700, precision=0)
                            t3_rand = gr.Checkbox(label="Randomize Seed", value=False)

                        with gr.Row():
                            t3_prev_btn = gr.Button("Extract 3D Undertone Preview", variant="secondary")
                            t3_run_btn = gr.Button("Extract & Reskin Image", variant="primary")

                    with gr.Column(scale=6):
                        t3_prev_gal = gr.Gallery(label="Extracted 3D Depth & Clay/Blob Undertone", columns=2, height=300)
                        t3_out_gal = gr.Gallery(label="Reskinned Generation vs Source", columns=2, height=420)
                        t3_meta = gr.Markdown(value="*Upload a photo and click Extract or Reskin.*", elem_classes=["meta-box"])

                t3_mode.change(fn=on_photo_mode_change, inputs=[t3_mode], outputs=[t3_loose])
                t3_res.change(fn=on_res_preset_change, inputs=[t3_res, t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_w, t3_h, t3_shift])
                t3_w.change(fn=on_wh_or_autoshift_change, inputs=[t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_shift])
                t3_h.change(fn=on_wh_or_autoshift_change, inputs=[t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_shift])
                t3_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_shift])

                t3_prev_btn.click(
                    fn=run_photo_preview,
                    inputs=[t3_img, t3_mode, t3_sigma, t3_policy, t3_max_blobs, t3_res, t3_w, t3_h, t3_seed],
                    outputs=[t3_prev_gal, t3_meta, status_md],
                )
                t3_run_btn.click(
                    fn=run_photo_reskin,
                    inputs=[
                        t3_img, t3_mode, t3_sigma, t3_policy, t3_max_blobs,
                        t3_prompt, t3_use_neg, t3_neg,
                        t3_loose, t3_i3d_scale, t3_bridge_on, t3_coop_scale,
                        t3_res, t3_w, t3_h, t3_steps, t3_sampler,
                        t3_cfg_on, t3_cfg, t3_shift, t3_auto_shift, t3_seed, t3_rand,
                    ],
                    outputs=[t3_prev_gal, t3_out_gal, t3_meta, status_md],
                )

            # ===================================================================== TAB 4: Blind RGB 3D Spine Inspector
            with gr.Tab("4. Blind RGB 3D Spine Inspector"):
                gr.Markdown(
                    "Probes `UnifiedFlowDiT`'s internal **Blind RGB 3D SubPredictor Head** (`imprint3d_scale = 0.0`, "
                    "unconditional, zero depth input) to inspect what 3D depth, camera-space normals, and foreground "
                    "silhouette the diffusion trunk perceives directly from an RGB image!"
                )
                with gr.Row():
                    with gr.Column(scale=4):
                        t4_img = gr.Image(label="Input RGB Image (upload or drag any generated image here)", type="pil", height=340)
                        with gr.Row():
                            t4_res = gr.Dropdown(label="Bucket Resolution", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t4_w = gr.Slider(label="Width", minimum=256, maximum=1024, step=16, value=768, scale=1)
                            t4_h = gr.Slider(label="Height", minimum=256, maximum=1024, step=16, value=768, scale=1)
                        t4_t = gr.Slider(label="Probe Timestep t (0.10 = eval default)", minimum=0.01, maximum=0.50, step=0.01, value=0.10)
                        t4_btn = gr.Button("Run Blind RGB 3D Spine", variant="primary")
                        t4_meta = gr.Markdown(value="*Upload an image and click Run Blind RGB 3D Spine.*", elem_classes=["meta-box"])

                    with gr.Column(scale=7):
                        with gr.Row():
                            t4_fitted = gr.Image(label="Input (Fitted to Bucket)", type="pil")
                            t4_depth = gr.Image(label="Predicted Inverse Depth (Turbo)", type="pil")
                        with gr.Row():
                            t4_normals = gr.Image(label="Predicted Camera-Space Normals (0.5*(n+1))", type="pil")
                            t4_fg = gr.Image(label="Predicted Foreground Mask Probability", type="pil")

                t4_res.change(
                    fn=lambda p, cw, ch: resolve_resolution_from_preset(p, cw, ch),
                    inputs=[t4_res, t4_w, t4_h],
                    outputs=[t4_w, t4_h],
                )
                t4_btn.click(
                    fn=run_blind_3d_inspector,
                    inputs=[t4_img, t4_res, t4_w, t4_h, t4_t],
                    outputs=[t4_fitted, t4_depth, t4_normals, t4_fg, t4_meta, status_md],
                )

    return blocks


# --------------------------------------------------------------------------- CLI Entrypoint

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Local Gradio Playground for UnifiedFlowDiT (289M) 512 -> 768 Multi-Aspect + 3D Blob Control"
    )
    ap.add_argument(
        "--ckpt",
        default="",
        help=(
            "Checkpoint to pre-select/load: local `.safetensors`, local HF dir, HF repo ID, or `repo_id::path_in_repo`. "
            "Defaults to the 768px Step 3,000 pHEMA g=8 preset."
        ),
    )
    ap.add_argument(
        "--base-repo",
        default=DEFAULT_BASE_V2_REPO,
        help="Base HF repo ID or local dir providing `config.json` when loading raw `.safetensors` checkpoints.",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Server bind host (default: 127.0.0.1).")
    ap.add_argument("--port", type=int, default=7860, help="Server bind port (default: 7860).")
    ap.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    ap.add_argument(
        "--no-low-vram",
        action="store_true",
        help="Keep Lucia 2B, FLUX.2 VAE, Depth-Anything-V2, and UnifiedFlowDiT resident on GPU (needs ~16+ GB VRAM).",
    )
    ap.add_argument(
        "--preload",
        action="store_true",
        help="Eagerly load the selected checkpoint on startup (default: lazy load on first click).",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    default_preset = next(iter(CHECKPOINT_PRESETS.keys()))
    initial_preset = default_preset
    initial_custom = CHECKPOINT_PRESETS[default_preset]
    if args.ckpt:
        matched = next((k for k, v in CHECKPOINT_PRESETS.items() if v == args.ckpt), None)
        if matched is not None:
            initial_preset = matched
            initial_custom = CHECKPOINT_PRESETS[matched]
        else:
            initial_preset = CUSTOM_PRESET_LABEL
            initial_custom = args.ckpt

    mgr = ModelManager(
        low_vram=(not args.no_low_vram),
        base_repo=args.base_repo,
        default_spec=initial_custom,
    )
    if args.preload:
        print(f"[PRELOAD] Loading checkpoint: {initial_custom} (base_repo={args.base_repo}) ...", flush=True)
        print(mgr.load_checkpoint(initial_custom, base_repo=args.base_repo, label=initial_preset), flush=True)

    app = build_app(
        mgr,
        initial_preset=initial_preset,
        initial_custom_path=initial_custom,
        initial_base_repo=args.base_repo,
    )
    _launch_blocks(app, host=args.host, port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
