#!/usr/bin/env python3
"""Interactive Local Gradio Playground for `chicken-run-apache` (706M Option C) & UnifiedFlowDiT Full-Organ Studio.

Upgraded for our clean-room Apache-2.0 `chicken-run-apache` `706M` (`24L x 1024d`, `16h`, `imp_dim=512`)
native multi-aspect `768px` (+ `1024px` headroom) foundation model from `AbstractPhil/lucia-diffusion-chicken-run`,
with dynamic HF checkpoint discovery (auto-picking final Stage 768 when published) and optional legacy `C007` (290M)
side-by-side comparison. Kept 100% inference-aligned with `scripts/train_chicken_run_apache_ddp.py` and the live
ZeroGPU Space `AbstractPhil/lucia-diffusion-playground`:
  - UnifiedFlowDiT trunk (`24L x 1024d`, strict fp32 master weights, `bf16` autocast + fp32 `patch_out` & 3D spine)
  - Live `LuciaSceneDocumentEncoder` + `ZeroBornSceneConditioningBlock` (all 12 even layers) + `AnimaCondBridge.scene_fusers`
    supporting `Plain English Bare`, `SceneDoc ONLY`, and `Dual: English + SceneDoc`
  - `CoreImprint3D` + Native Blind RGB 3D SubPredictor Head (`CoreSubPredictor3DHead`) + `SceneBlobBridge` (`1024d <-> 512d`)
  - Unified 6-layer 3D Undertone Composer (per-layer Use/Ignore checkboxes + seeded Noise Capacity)
  - Simplex Rotary `FIND` (`12` odd layers, causal `A|B` vs `B|A` swapping with bit-identical text)
  - 3-Stage `introspect` Pipeline (Single-copy `Qwen/Qwen3.5-2B` VLM with O(1) bit-exact Lucia LoRA toggle ->
    `animetimm` / public `WD-EVA02-Large-v3` tagger fusion -> `Lucia 2B v1.2` Helped Look SceneDoc + Prompt)

Strict Engineering Guarantees:
  - Master `UnifiedFlowDiT` weights, `patch_out` velocity readout, and `CoreSubPredictor3DHead` stay strictly `fp32`.
  - Exact `latent_stats_apache.json` / `config.json` normalization, shifted RF sigma schedule, and Midpoint/Heun/Euler ODEs.
  - Zero showcase censoring or redaction (`GENERATION_SAFETY_DOCKET.md` Rule #4).
  - Clean cross-version compatibility across Gradio 4.x, 5.x, and 6.x.
"""

from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import csv
import gc
import hashlib
import inspect
import io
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    PROVENANCE_TO_ID,
    LuciaSceneDocument,
    LuciaSceneDocumentEncoderConfig,
    format_lucia_image_prompt,
    format_lucia_spec_prompt,
    parse_lucia_document,
    render_with_section_spans,
)
from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    BlobUndertoneBundle,
    build_deterministic_3d_undertone,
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
        build_structured_blob_prompt,
    )
except ImportError:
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


# --------------------------------------------------------------------------- Multi-Stage Bucket Specs (Self-Contained)

@dataclass(frozen=True)
class BucketSpec:
    name: str
    width: int
    height: int
    stage: str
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


BUCKETS_256: Tuple[BucketSpec, ...] = (
    BucketSpec("256x256", 256, 256, "256", 1.5),
    BucketSpec("320x224", 320, 224, "256", 1.5),
    BucketSpec("224x320", 224, 320, "256", 1.5),
    BucketSpec("320x192", 320, 192, "256", 1.5),
    BucketSpec("192x320", 192, 320, "256", 1.5),
)

BUCKETS_512: Tuple[BucketSpec, ...] = (
    BucketSpec("512x512", 512, 512, "512", 2.5),
    BucketSpec("640x448", 640, 448, "512", 2.5),
    BucketSpec("448x640", 448, 640, "512", 2.5),
    BucketSpec("640x384", 640, 384, "512", 2.5),
    BucketSpec("384x640", 384, 640, "512", 2.5),
)

BUCKETS_768: Tuple[BucketSpec, ...] = (
    BucketSpec("768x768", 768, 768, "768", 3.1),
    BucketSpec("896x640", 896, 640, "768", 3.1),
    BucketSpec("640x896", 640, 896, "768", 3.1),
    BucketSpec("960x576", 960, 576, "768", 3.1),
    BucketSpec("576x960", 576, 960, "768", 3.1),
)

BUCKETS_1024: Tuple[BucketSpec, ...] = (
    BucketSpec("1024x1024", 1024, 1024, "1024", 3.5),
    BucketSpec("1152x896", 1152, 896, "1024", 3.5),
    BucketSpec("896x1152", 896, 1152, "1024", 3.5),
    BucketSpec("1280x768", 1280, 768, "1024", 3.5),
    BucketSpec("768x1280", 768, 1280, "1024", 3.5),
)

ALL_BUCKETS: Dict[str, BucketSpec] = {
    b.name: b for pool in (BUCKETS_768, BUCKETS_1024, BUCKETS_512, BUCKETS_256) for b in pool
}

MAX_CLUSTERS = 6
MAX_SEQ_LEN = 128
MAX_SCENE_SECTIONS = 24
MAX_DOC_TOKENS = 640


def _expand_32_to_128(v: torch.Tensor) -> torch.Tensor:
    v = v.detach().float().reshape(-1)
    if v.numel() == 128:
        return v.contiguous()
    if v.numel() == 32:
        return v.view(32, 1).expand(32, 4).reshape(128).contiguous()
    raise ValueError(f"Expected 32 or 128 latent stats, got {v.numel()}")


# --------------------------------------------------------------------------- Constants, Dynamic Checkpoints & Presets

DEFAULT_CHICKEN_RUN_REPO = "AbstractPhil/lucia-diffusion-chicken-run"
DEFAULT_OUT_MODEL_REPO = DEFAULT_CHICKEN_RUN_REPO
LEGACY_C007_768_REPO = "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"
LEGACY_C007_512_REPO = "AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2"
DEFAULT_BASE_V2_REPO = LEGACY_C007_512_REPO
DEFAULT_UPLOAD_REPO = DEFAULT_CHICKEN_RUN_REPO
DEFAULT_UPLOAD_PREFIX = ""

DEFAULT_VAE_ID = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_TEXT_ENCODER_ID = "Qwen/Qwen3.5-2B"
DEFAULT_LORA_ADAPTER_ID = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

CUSTOM_PRESET_LABEL = "Custom Local / HF Path"

_STAGE_FINAL_RE = re.compile(
    r"^stages/stage_(\d+)px(?:_(v\d+))?/chicken_run_apache_([A-Za-z0-9]+)_stage_?\d+(?:px)?(?:_(v\d+))?_phema_g(\d+)\.safetensors$"
)
_STAGE_STEP_RE = re.compile(
    r"^stages/stage_(\d+)px(?:_(v\d+))?/stage_?\d+(?:px)?(?:_(v\d+))?_step(\d+)_phema_g(\d+)\.safetensors$"
)


def _parse_stage_rev(rev_tag: Optional[str]) -> Tuple[int, str]:
    """Parse optional revision tag (`None` -> `(10, '')`, `'v11'` -> `(11, ' v1.1')`, `'v2'` -> `(20, ' v2')`)."""
    if not rev_tag:
        return 10, ""
    digits = rev_tag.lstrip("vV")
    if not digits.isdigit():
        return 10, f" {rev_tag}"
    val = int(digits)
    if len(digits) == 2:
        return val, f" v{digits[0]}.{digits[1]}"
    if len(digits) == 1:
        return val * 10, f" v{val}"
    return val, f" {rev_tag}"


FALLBACK_CHICKEN_RUN_FILES: Tuple[str, ...] = (
    "model.safetensors",
    "stages/stage_768px_v11/chicken_run_apache_706m_stage_768px_v11_phema_g8.safetensors",
    "stages/stage_768px_v11/stage_768px_v11_step005250_phema_g8.safetensors",
    "stages/stage_768px/chicken_run_apache_706m_stage768_phema_g8.safetensors",
    "stages/stage_512px/chicken_run_apache_706m_stage512_phema_g8.safetensors",
    "stages/stage_256px/chicken_run_apache_706m_stage256_phema_g8.safetensors",
)

LEGACY_CHECKPOINT_PRESETS: Dict[str, str] = {
    "Legacy C007 (290M) — 768px Upscale Step 9,000 (pHEMA g=8)": (
        f"{LEGACY_C007_768_REPO}::checkpoints/ckpt_step009000_phema_g8.safetensors"
    ),
    "Legacy C007 (290M) — 512px Scene-Blob Coop V2": LEGACY_C007_512_REPO,
}


def discover_chicken_run_checkpoints(
    repo_id: str = DEFAULT_CHICKEN_RUN_REPO,
    *,
    repo_files: Optional[Sequence[str]] = None,
    hf_token: Optional[str] = None,
    include_legacy: bool = True,
    include_custom: bool = True,
    include_intermediate_older_stages: bool = False,
) -> Dict[str, str]:
    """Discover & rank checkpoints in `AbstractPhil/lucia-diffusion-chicken-run`.

    Priority order (highest first):
      1. Highest Stage resolution & revision (e.g. Stage 1024px -> Stage 768px v1.1 -> Stage 768px v1.0)
         with FINAL ranked above descending step checkpoints
      2. Stage 512px  (FINAL -> optional descending steps)
      3. Stage 256px  (FINAL -> optional descending steps)
      4. Root AutoModel `model.safetensors`
      5. Optional Legacy C007 (290M) checkpoints for side-by-side comparison
      6. Custom Local / HF Path
    """
    files: List[str]
    if repo_files is not None:
        files = [str(f) for f in repo_files]
    else:
        try:
            from huggingface_hub import HfApi

            tok = _resolve_hf_token(hf_token)
            files = list(HfApi(token=tok).list_repo_files(repo_id, repo_type="model"))
        except Exception:
            files = list(FALLBACK_CHICKEN_RUN_FILES)

    staged: List[Tuple[Tuple[int, int, int, int, int], str, str]] = []
    has_root_model = False
    for path in files:
        if path == "model.safetensors":
            has_root_model = True
            continue
        m_fin = _STAGE_FINAL_RE.match(path)
        if m_fin:
            res = int(m_fin.group(1))
            rev_num, rev_lbl = _parse_stage_rev(m_fin.group(2) or m_fin.group(4))
            arch = m_fin.group(3).upper()
            gamma = int(m_fin.group(5))
            label = f"chicken-run-apache {arch} — Stage {res}px{rev_lbl} FINAL (pHEMA g={gamma})"
            staged.append(((res, rev_num, 1, 10**9, gamma), label, f"{repo_id}::{path}"))
            continue
        m_step = _STAGE_STEP_RE.match(path)
        if m_step:
            res = int(m_step.group(1))
            rev_num, rev_lbl = _parse_stage_rev(m_step.group(2) or m_step.group(3))
            step = int(m_step.group(4))
            gamma = int(m_step.group(5))
            label = f"chicken-run-apache 706M — Stage {res}px{rev_lbl} Step {step:,} (pHEMA g={gamma})"
            staged.append(((res, rev_num, 0, step, gamma), label, f"{repo_id}::{path}"))

    staged.sort(key=lambda item: item[0], reverse=True)
    max_stage_rev = max(((item[0][0], item[0][1]) for item in staged), default=(0, 0))

    presets: Dict[str, str] = {}
    for (res, rev_num, is_final, _step, _g), label, spec in staged:
        if not include_intermediate_older_stages and (not is_final) and (res, rev_num) < max_stage_rev:
            continue
        presets[label] = spec

    if has_root_model:
        presets["chicken-run-apache 706M — Published Root AutoModel (model.safetensors)"] = repo_id

    if not presets:
        presets["chicken-run-apache 706M — Stage 768px v1.1 FINAL (pHEMA g=8)"] = (
            f"{repo_id}::stages/stage_768px_v11/chicken_run_apache_706m_stage_768px_v11_phema_g8.safetensors"
        )

    if include_legacy:
        presets.update(LEGACY_CHECKPOINT_PRESETS)
    if include_custom:
        presets[CUSTOM_PRESET_LABEL] = ""
    return presets


# Default offline-safe static presets (auto-refreshed live at runtime via `discover_chicken_run_checkpoints`)
CHECKPOINT_PRESETS: Dict[str, str] = discover_chicken_run_checkpoints(
    DEFAULT_CHICKEN_RUN_REPO,
    repo_files=FALLBACK_CHICKEN_RUN_FILES,
    include_legacy=True,
    include_custom=True,
)
DEFAULT_PRESET_NAME = next(iter(CHECKPOINT_PRESETS.keys()))
DEFAULT_CHECKPOINT_SPEC = CHECKPOINT_PRESETS[DEFAULT_PRESET_NAME]

RESOLUTION_PRESETS: Dict[str, Optional[Tuple[int, int]]] = {
    "768x768 (1:1 — Stage 768)": (768, 768),
    "896x640 (7:5 — Stage 768)": (896, 640),
    "640x896 (5:7 — Stage 768)": (640, 896),
    "960x576 (5:3 — Stage 768)": (960, 576),
    "576x960 (3:5 — Stage 768)": (576, 960),
    "1024x1024 (1:1 — Exp 1024px)": (1024, 1024),
    "1152x896 (9:7 — Exp 1024px)": (1152, 896),
    "896x1152 (7:9 — Exp 1024px)": (896, 1152),
    "512x512 (1:1 — Stage 512)": (512, 512),
    "640x448 (10:7 — Stage 512)": (640, 448),
    "448x640 (7:10 — Stage 512)": (448, 640),
    "256x256 (1:1 — Stage 256)": (256, 256),
    "Custom": None,
}

DEFAULT_RESOLUTION_PRESET = "768x768 (1:1 — Stage 768)"
DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 768

COND_MODES: Tuple[str, ...] = (
    "Dual: English + SceneDoc",
    "Plain English Bare",
    "SceneDoc ONLY",
)
DEFAULT_COND_MODE = COND_MODES[0]

# Exact 1-click Flagship Showcase Presets matching `FLAGSHIP_SHOWCASE_PROMPTS` in `train_chicken_run_apache_ddp.py`!
FLAGSHIP_SHOWCASE_PROMPTS: Tuple[Dict[str, str], ...] = (
    {
        "tag": "pet_bus",
        "label": "The Pet Bus (Storybook)",
        "prompt": (
            "A whimsical storybook illustration of a cheerful bright yellow and coral-red vintage city bus "
            "packed happily with adorable fluffy dogs, smiling cats, little teddy bears, and floppy-eared bunnies "
            "peeking and waving out every window, parked along a sunlit flower-lined lane under crisp blue skies."
        ),
        "doc_text": (
            "see: cheerful yellow and coral-red vintage city bus filled with dogs, cats, teddy bears, and bunnies peeking from windows\n"
            "form: glossy rounded bus bodywork with bright open windows, expressive fluffy animal faces and paws waving\n"
            "place: three-quarter front view centered on a flower-lined cobblestone lane with soft green trees behind\n"
            "light: bright cheerful morning sunlight casting crisp clean shadows across the pavement\n"
            "colour: vibrant golden yellow, warm coral red, lush emerald foliage, clear cerulean sky\n"
            "mood: joyful, charming, heartwarming storybook adventure\n"
            "check: distinct adorable dogs, cats, bears, and bunnies visible across multiple bus windows"
        ),
    },
    {
        "tag": "editorial_portrait",
        "label": "Editorial Adult Portrait",
        "prompt": (
            "An editorial studio portrait photograph of a confident adult woman in her thirties wearing a tailored "
            "emerald wool coat over a cream turtleneck, relaxed natural hands resting on a wooden chair back, "
            "warm sunlit loft studio with crisp skin texture and catchlights in her eyes."
        ),
        "doc_text": (
            "see: adult woman in her thirties wearing a tailored emerald wool coat over a cream knit turtleneck\n"
            "form: natural anatomical proportions, crisp facial features, relaxed five-fingered hands resting on a walnut chair back\n"
            "place: medium portrait slightly off-center in a sunlit loft studio with textured plaster wall behind\n"
            "light: soft golden key light from tall side window, gentle fill, shallow 85mm f/2.0 depth of field\n"
            "colour: deep emerald wool, warm ivory knit, natural skin tones, soft honey sunlight\n"
            "mood: poised, authentic, quiet editorial confidence\n"
            "check: two natural arms and clean five-fingered hands with sharp eye catchlights"
        ),
    },
    {
        "tag": "brutalist_courtyard",
        "label": "Brutalist Courtyard",
        "prompt": (
            "Architectural photography of a sunlit brutalist concrete museum courtyard with crisp geometric arches, "
            "a still dark reflecting pool mirroring the sky, and a single olive tree casting sharp diagonal shadows."
        ),
        "doc_text": (
            "see: raw board-formed concrete museum courtyard with bold geometric arches, dark reflecting pool, and single olive tree\n"
            "form: razor-straight architectural verticals, repeating semi-circular arches, glassy rectangular water basin\n"
            "place: symmetrical wide-angle architectural view framing the central pool leading toward the colonnade\n"
            "light: late afternoon raking sunlight creating sharp diagonal shadows and luminous warm highlights\n"
            "colour: warm pale limestone grey, slate water reflection, silver-green olive foliage, cobalt sky\n"
            "mood: serene, monumental, quiet architectural contemplation\n"
            "check: crisp straight perspectives, clean mirror reflection in the pool, single olive tree"
        ),
    },
    {
        "tag": "ceramic_still_life",
        "label": "Ceramic Teapot Still Life",
        "prompt": (
            "A fine-art tabletop still life photograph of a handmade speckled indigo ceramic teapot, two matching cups, "
            "and sliced blood oranges arranged on a weathered walnut table beside a sunlit linen curtain."
        ),
        "doc_text": (
            "see: handmade speckled indigo ceramic teapot, two matching cups, and sliced blood oranges on a dark walnut table\n"
            "form: rounded hand-thrown stoneware curves, glistening segmented citrus slices, soft woven linen curtain folds\n"
            "place: tabletop rule-of-thirds arrangement centered on weathered wood planks with airy window curtain on the left\n"
            "light: warm diffused window light grazing across the glaze with crisp specular highlights\n"
            "colour: deep speckled indigo blue, ruby blood-orange flesh, rich dark walnut brown, ivory linen\n"
            "mood: cozy, tactile, peaceful afternoon calm\n"
            "check: intact teapot spout and handle, two matching teacups, vibrant cut blood oranges"
        ),
    },
    {
        "tag": "anime_library",
        "label": "Anime Lantern Library",
        "prompt": (
            "A high-detail anime illustration of a young adult mage scholar with silver braided hair and amber glasses "
            "reading an open glowing brass-bound grimoire inside a towering wooden library lit by floating warm lanterns."
        ),
        "doc_text": (
            "see: silver-haired adult anime scholar wearing amber round glasses and navy cloak reading an open glowing grimoire\n"
            "form: crisp anime linework, long silver braid, ornate brass-bound pages, towering arched bookshelves\n"
            "place: medium three-quarter shot seated at a carved mahogany desk with spiraling library balconies behind\n"
            "light: warm golden lantern glow illuminating her face against cool twilight indigo shadows\n"
            "colour: luminous amber gold, silver hair, deep navy velvet, rich mahogany wood\n"
            "mood: wondrous, studious, enchanting fantasy warmth\n"
            "check: clean expressive anime eyes behind round glasses, floating warm lanterns, crisp open book"
        ),
    },
    {
        "tag": "coastal_lighthouse",
        "label": "Golden-Hour Lighthouse",
        "prompt": (
            "A dramatic landscape photograph of a whitewashed stone coastal lighthouse perched on rugged basalt cliffs "
            "above turquoise crashing ocean waves during golden sunset with glowing cumulus clouds."
        ),
        "doc_text": (
            "see: whitewashed stone lighthouse with crimson lantern dome standing on dark basalt sea cliffs above crashing waves\n"
            "form: cylindrical masonry tower, jagged dark volcanic cliffs, swirling white ocean foam below\n"
            "place: dramatic wide coastal panorama with the lighthouse anchored on the right headland overlooking the sea\n"
            "light: glowing amber sunset grazing the cliff edges and clouds with deep cool shadows in the wave troughs\n"
            "colour: warm sunset gold, whitewashed stone, crimson dome, turquoise and deep teal ocean surf\n"
            "mood: majestic, windswept, cinematic coastal awe\n"
            "check: upright crisp lighthouse tower on rugged cliff edge above natural breaking surf"
        ),
    },
)

PROMPT_PRESETS: Dict[str, str] = {item["label"]: item["prompt"] for item in FLAGSHIP_SHOWCASE_PROMPTS}
SCENEDOC_PRESETS: Dict[str, str] = {item["label"]: item["doc_text"] for item in FLAGSHIP_SHOWCASE_PROMPTS}
DEFAULT_SHOWCASE_LABEL = FLAGSHIP_SHOWCASE_PROMPTS[0]["label"]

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

DEPTH_SOURCES: Tuple[str, ...] = (
    "Native Blind 3D Spine (UnifiedFlowDiT)",
    "Depth-Anything-V2",
)

SAMPLER_CHOICES: List[Tuple[str, str]] = [
    ("Midpoint (2nd-order, training parity)", "midpoint"),
    ("Heun (2nd-order trapezoidal)", "heun"),
    ("Euler (1st-order, fast)", "euler"),
]

WD_FALLBACK_TAGGER_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"
TAGGER_CHOICES: Tuple[str, ...] = (
    "animetimm/eva02_large_patch14_448.dbv4-full",
    "animetimm/eva_giant_patch14_560.dbv4-full",
    "animetimm/caformer_b36.dbv4-full",
    WD_FALLBACK_TAGGER_REPO,
)
DEFAULT_TAGGER_REPO = TAGGER_CHOICES[0]
LUCIA_DEPTH_CHOICES: Tuple[str, ...] = ("simple", "medium", "deep")

CLUSTER_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (239, 83, 80),
    (38, 198, 218),
    (255, 202, 40),
    (171, 71, 188),
    (102, 187, 106),
    (255, 112, 67),
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_BOORU_FILES = ("config.json", "model.safetensors", "selected_tags.csv", "thresholds.csv", "preprocess.json")
_WD_THRESHOLDS: Dict[int, float] = {0: 0.35, 4: 0.75}
_BOORU_KEEP_CATS: Tuple[int, ...] = (0, 4)
MAX_HELPER_TAGS = 40
_CLOTHES_RE = re.compile(
    r"\b(shirt|t-shirt|top|blouse|sweater|hoodie|cardigan|jacket|coat|blazer|vest|dress|skirt|shorts|pants|jeans|"
    r"leggings|trousers|footwear|shoes|sneakers|boots|sandals|heels|loafers|slippers|socks|hat|cap|beanie|scarf|"
    r"gloves|belt|bag|jumpsuit|overalls|swimsuit|uniform|kimono|robe|gown|apron|necklace|bracelet|ring|earrings)\b"
)
_US_MAP = {"grey": "gray", "colour": "color", "coloured": "colored", "colourful": "colorful", "centre": "center", "jewellery": "jewelry"}
_NUMBER_PAT = r"(?:\d+\+?|no|one|two|three|four|five|six|multiple|many)"
_PEOPLE_PAT = r"(?:girl|boy|other|woman|man|women|men|female|male|person|people|human)s?"
_GENDER_COUNT_RE = re.compile(
    rf"^(?:{_NUMBER_PAT}\s*)?{_PEOPLE_PAT}$"
    r"|^solo(?: focus)?$|^(?:fe)?male focus$"
    r"|^(?:[\w-]+\s){1,2}(?:female|male|girl|boy)s?$",
    re.I,
)
_SPLIT_TAGS_RE = re.compile(r"[,\n·]+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)
_THINK_TAG_RE = re.compile(r"</?think>")
BASE_CAPTION_ASK_DETAILED = (
    "Describe this picture in a short paragraph: the subject, each garment and object with "
    "its color, the pose, the light and the setting. Answer with the description only without mentioning missing "
    "information."
)
DESCRIBING_STEPS: Tuple[str, ...] = ("see", "name", "count", "place", "relate", "colour", "light", "form", "say")


# --------------------------------------------------------------------------- Dataclasses & Spec Parsing

@dataclass(frozen=True)
class CheckpointSpec:
    kind: str
    config_source: str
    weights_source: str
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    raw_spec: str = ""


@dataclass(frozen=True)
class BlobSpec:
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


@dataclass(frozen=True)
class Layer3DConfig:
    use_depth: bool = True
    noise_depth: float = 0.0
    use_normals: bool = True
    noise_normals: float = 0.0
    use_masks: bool = True
    noise_masks: float = 0.0
    use_edges: bool = True
    noise_edges: float = 0.0
    use_clusters: bool = True
    noise_clusters: float = 0.0
    use_clay: bool = True
    noise_clay: float = 0.0

    def any_active(self) -> bool:
        return bool(self.use_depth or self.use_normals or self.use_masks or self.use_edges or self.use_clusters or self.use_clay)

    def summary(self) -> str:
        items = [
            ("Depth", self.use_depth, self.noise_depth),
            ("Normals", self.use_normals, self.noise_normals),
            ("Masks", self.use_masks, self.noise_masks),
            ("Edges", self.use_edges, self.noise_edges),
            ("Clusters/3D", self.use_clusters, self.noise_clusters),
            ("Clay", self.use_clay, self.noise_clay),
        ]
        return ", ".join(
            f"{n}=OFF" if not on else (f"{n}(noise={float(nz):.2f})" if float(nz) > 1e-4 else f"{n}=ON")
            for n, on, nz in items
        )


def parse_layer_3d_args(args_12: Sequence[Any]) -> Layer3DConfig:
    if len(args_12) != 12:
        raise ValueError(f"Expected 12 layered 3D inputs, got {len(args_12)}")
    return Layer3DConfig(
        use_depth=bool(args_12[0]),
        noise_depth=float(max(0.0, min(1.0, float(args_12[1])))),
        use_normals=bool(args_12[2]),
        noise_normals=float(max(0.0, min(1.0, float(args_12[3])))),
        use_masks=bool(args_12[4]),
        noise_masks=float(max(0.0, min(1.0, float(args_12[5])))),
        use_edges=bool(args_12[6]),
        noise_edges=float(max(0.0, min(1.0, float(args_12[7])))),
        use_clusters=bool(args_12[8]),
        noise_clusters=float(max(0.0, min(1.0, float(args_12[9])))),
        use_clay=bool(args_12[10]),
        noise_clay=float(max(0.0, min(1.0, float(args_12[11])))),
    )


def parse_checkpoint_spec(spec: str, *, base_repo: str = DEFAULT_OUT_MODEL_REPO) -> CheckpointSpec:
    raw = (spec or "").strip()
    base = (base_repo or DEFAULT_OUT_MODEL_REPO).strip()
    if not raw:
        raw = base

    if "::" in raw:
        repo_part, file_part = raw.split("::", 1)
        repo_part = repo_part.strip()
        file_part = file_part.strip().lstrip("/")
        if not repo_part or not file_part:
            raise ValueError(f"Invalid `repo_id::path_in_repo` checkpoint spec: {spec!r}")
        # Prefer `repo_part`'s own config.json (so switching between 706M chicken-run and 290M C007 is seamless!),
        # with automatic fallback to `base_repo` inside `load_dit_from_spec` if `repo_part` has no config.json.
        return CheckpointSpec(
            kind="hf_subpath",
            config_source=repo_part,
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
    if p.is_dir() or looks_local:
        return CheckpointSpec(
            kind="local_dir",
            config_source=str(p),
            weights_source=str(p / "model.safetensors"),
            repo_id=None,
            filename="model.safetensors",
            raw_spec=raw,
        )
    return CheckpointSpec(
        kind="hf_repo",
        config_source=raw,
        weights_source=raw,
        repo_id=raw,
        filename="model.safetensors",
        raw_spec=raw,
    )


def _safe_dim(val: Any, fallback: int) -> float:
    if val is None or val == "":
        return float(fallback)
    try:
        f = float(val)
        return float(fallback) if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return float(fallback)


def snap_resolution(width: Any, height: Any, *, min_size: int = 256, max_size: int = 1280, step: int = 16) -> Tuple[int, int]:
    w = max(int(min_size), min(int(max_size), int(round(_safe_dim(width, DEFAULT_WIDTH) / step)) * step))
    h = max(int(min_size), min(int(max_size), int(round(_safe_dim(height, DEFAULT_HEIGHT) / step)) * step))
    return w, h


def resolve_flow_shift(width: Any, height: Any, shift: float, auto_shift: bool = True) -> float:
    """Exact 4-stage resolution-aware flow shift matching `chicken_run/corpus.py`:
    1.5 @ 256px | 2.5 @ 512px | 3.1 @ 768px | 3.5 @ 1024px.
    """
    if not auto_shift:
        return float(shift)
    w, h = snap_resolution(width, height)
    area = int(w) * int(h)
    if area >= 900_000:
        return 3.5
    if area >= 480_000:
        return 3.1
    if area >= 150_000:
        return 2.5
    return 1.5


def resolve_resolution_from_preset(preset: str, custom_w: Any, custom_h: Any) -> Tuple[int, int]:
    pair = RESOLUTION_PRESETS.get(preset)
    return snap_resolution(pair[0], pair[1]) if pair is not None else snap_resolution(custom_w, custom_h)


def resolve_seed(seed_val: int | float | None, randomize: bool) -> int:
    if randomize or seed_val is None or int(seed_val) < 0:
        return random.randint(0, (1 << 31) - 1)
    return int(seed_val)


# --------------------------------------------------------------------------- Layered 3D Undertone Composer & Spine State

@torch.no_grad()
def undertone_from_blind_3d_spine(
    depth_inv: torch.Tensor,
    normals_cam: torch.Tensor,
    fg_mask_prob: torch.Tensor,
    *,
    out_h: int,
    out_w: int,
    patch_size: int = 2,
    fov_deg: float = 50.0,
    depth_bins: int = 4,
    max_clusters: int = MAX_CLUSTERS,
) -> BlobUndertoneBundle:
    d = depth_inv.detach().float().cpu().clamp(0.0, 1.0)
    while d.ndim > 2:
        d = d[0]
    H, W = int(d.shape[0]), int(d.shape[1])

    n = normals_cam.detach().float().cpu()
    if n.ndim == 4:
        n = n[0]
    if n.ndim == 3 and n.shape[0] == 3 and n.shape[-1] != 3:
        n = n.permute(1, 2, 0).contiguous()
    if n.shape[:2] != (H, W):
        n = F.interpolate(n.permute(2, 0, 1).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    n_norm = n.norm(dim=-1, keepdim=True)
    fallback_n = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32).view(1, 1, 3).expand_as(n)
    n = torch.where(n_norm > 1e-6, n / n_norm.clamp_min(1e-6), fallback_n)

    fg = fg_mask_prob.detach().float().cpu().clamp(0.0, 1.0)
    while fg.ndim > 2:
        fg = fg[0]
    if fg.shape != (H, W):
        fg = F.interpolate(fg.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0, 0].clamp(0.0, 1.0)

    aspect = float(W) / float(max(1, H))
    tan_half = math.tan(math.radians(float(fov_deg) * 0.5))
    u = (torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, dtype=torch.float32) * 2.0 - 1.0) * aspect * tan_half
    v = (1.0 - torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, dtype=torch.float32) * 2.0) * tan_half
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    z = 1.0 / d.clamp_min(0.06)
    pos = torch.stack([uu * z, vv * z, z], dim=-1)

    y_grid = torch.linspace(0.0, 1.0, H, dtype=torch.float32).unsqueeze(1).expand(H, W)
    surf_m = ((n[..., 1] > 0.55) & (y_grid > 0.40)).float()

    fg_bool = fg > 0.5
    if int(fg_bool.sum().item()) < 4:
        med = float(d.quantile(0.55).item())
        fg_bool = (d >= max(0.20, med)) & (surf_m < 0.5)
    obj_id = torch.zeros((H, W), dtype=torch.int64)
    if bool(fg_bool.any()):
        fg_vals = d[fg_bool]
        d_min = float(fg_vals.min().item())
        d_max = float(fg_vals.max().item())
        d_bin = (((d - d_min) / max(1e-5, d_max - d_min)) * float(depth_bins)).long().clamp(0, depth_bins - 1)
        x_bin = torch.linspace(0.0, 2.999, W, dtype=torch.float32).long().unsqueeze(0).expand(H, W)
        obj_id = torch.where(fg_bool, ID_FIRST_BLOB + d_bin * 3 + x_bin, obj_id)

    return build_deterministic_3d_undertone(
        depth_inv=d,
        normals_cam=n,
        world_pos=pos,
        object_id=obj_id,
        fg_mask=fg,
        surface_mask=surf_m,
        clay_luma=None,
        out_h=int(out_h),
        out_w=int(out_w),
        patch_size=int(patch_size),
        min_tokens=2,
        max_clusters=int(max_clusters),
    )


@torch.no_grad()
def compose_layered_undertone(undertone: torch.Tensor, layer_cfg: Layer3DConfig, *, seed: int = 0) -> torch.Tensor:
    single = undertone.ndim == 3
    u = undertone.detach().float().clone()
    if single:
        u = u.unsqueeze(0)
    if u.ndim != 4 or u.shape[1] != 16:
        raise ValueError(f"Expected undertone [16, H, W] or [B, 16, H, W], got {tuple(undertone.shape)}")

    dev = u.device
    g = torch.Generator(device="cpu").manual_seed((int(seed) ^ 0x5F3759DF) & 0x7FFFFFFF)

    def _randn(shape: Tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=g, dtype=torch.float32).to(device=dev)

    if not layer_cfg.use_depth:
        u[:, 0:1].zero_()
    elif layer_cfg.noise_depth > 0.0:
        s = float(layer_cfg.noise_depth)
        u[:, 0:1] = ((1.0 - s) * u[:, 0:1] + s * (_randn(tuple(u[:, 0:1].shape)) * 0.60)).clamp(-1.0, 1.0)

    if not layer_cfg.use_normals:
        u[:, 1:4].zero_()
    elif layer_cfg.noise_normals > 0.0:
        s = float(layer_cfg.noise_normals)
        eps = _randn(tuple(u[:, 1:4].shape))
        eps = eps / eps.norm(dim=1, keepdim=True).clamp_min(1e-6)
        mixed = (1.0 - s) * u[:, 1:4] + s * eps
        u[:, 1:4] = mixed / mixed.norm(dim=1, keepdim=True).clamp_min(1e-6)

    if not layer_cfg.use_edges:
        u[:, 4:6].zero_()
    elif layer_cfg.noise_edges > 0.0:
        s = float(layer_cfg.noise_edges)
        u[:, 4:6] = ((1.0 - s) * u[:, 4:6] + s * (_randn(tuple(u[:, 4:6].shape)) * 0.45)).clamp(-1.0, 1.0)

    if not layer_cfg.use_masks:
        u[:, 6:8].zero_()
    elif layer_cfg.noise_masks > 0.0:
        s = float(layer_cfg.noise_masks)
        eps = (0.5 + 0.35 * _randn(tuple(u[:, 6:8].shape))).clamp(0.0, 1.0)
        u[:, 6:8] = ((1.0 - s) * u[:, 6:8] + s * eps).clamp(0.0, 1.0)

    if not layer_cfg.use_clusters:
        u[:, 8:15].zero_()
    elif layer_cfg.noise_clusters > 0.0:
        s = float(layer_cfg.noise_clusters)
        sx = (1.0 - s) * u[:, 8:12] + s * (_randn(tuple(u[:, 8:12].shape)) * 0.50)
        u[:, 8:12] = sx / sx.norm(dim=1, keepdim=True).clamp_min(1.0)
        u[:, 12:15] = ((1.0 - s) * u[:, 12:15] + s * (_randn(tuple(u[:, 12:15].shape)) * 0.60)).clamp(-1.0, 1.0)

    if not layer_cfg.use_clay:
        u[:, 15:16].zero_()
    elif layer_cfg.noise_clay > 0.0:
        s = float(layer_cfg.noise_clay)
        u[:, 15:16] = ((1.0 - s) * u[:, 15:16] + s * (_randn(tuple(u[:, 15:16].shape)) * 0.55)).clamp(-1.0, 1.0)

    return u[0] if single else u


def _image_digest(pil_img: Image.Image) -> str:
    return hashlib.sha256(pil_img.convert("RGB").resize((64, 64), Image.BILINEAR).tobytes()).hexdigest()[:16]


def pack_spine_state(
    depth_inv: torch.Tensor,
    normals_cam: torch.Tensor,
    fg_mask_prob: torch.Tensor,
    *,
    width: int,
    height: int,
    t_probe: float,
    img_digest: str,
    ckpt_spec: str,
) -> Dict[str, Any]:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        depth_inv=depth_inv.detach().float().cpu().numpy().astype(np.float16),
        normals_cam=normals_cam.detach().float().cpu().numpy().astype(np.float16),
        fg_mask_prob=fg_mask_prob.detach().float().cpu().numpy().astype(np.float16),
    )
    return {
        "npz_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "width": int(width),
        "height": int(height),
        "t_probe": round(float(t_probe), 4),
        "img_digest": str(img_digest),
        "ckpt_spec": str(ckpt_spec),
    }


def unpack_spine_state(state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = base64.b64decode(state["npz_b64"].encode("ascii"))
    with np.load(io.BytesIO(raw)) as z:
        return (
            torch.from_numpy(z["depth_inv"].astype(np.float32)),
            torch.from_numpy(z["normals_cam"].astype(np.float32)),
            torch.from_numpy(z["fg_mask_prob"].astype(np.float32)),
        )


# --------------------------------------------------------------------------- Booru Tagger & Text Hygiene Helpers

def white_rgb(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA") if "transparency" in image.info else image.convert("RGB")
    if image.mode == "RGBA":
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image)
        image = canvas.convert("RGB")
    return image


def _tagger_kind_of(repo: str) -> str:
    return "wd" if (repo or "").startswith("SmilingWolf/") else "animetimm"


def tag_name(name: str) -> str:
    return name.replace("_", " ") if any(ch.isalpha() for ch in name) and len(name) > 3 else name


def _us_spelling(text: str) -> str:
    return re.sub(r"\b(" + "|".join(_US_MAP) + r")\b", lambda m: _US_MAP[m.group(1)], text)


def booru_keep(name: str, precision: Optional[float], omit: Sequence[str] = (), floor: float = 0.4, keep_clothes: bool = True) -> bool:
    t = _us_spelling(tag_name(name).lower())
    if omit and t in {_us_spelling(str(x).strip().lower()) for x in omit}:
        return False
    if not floor or precision is None or (keep_clothes and _CLOTHES_RE.search(t)):
        return True
    return float(precision) >= float(floor)


def is_gender_or_count(tag: str) -> bool:
    return bool(_GENDER_COUNT_RE.match((tag or "").strip()))


def split_tags(text: str) -> List[str]:
    return [t.strip().strip(".").strip() for t in _SPLIT_TAGS_RE.split(text or "") if t.strip().strip(".").strip()]


def merge_helper_tags(own: str, model_tags: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for tag in split_tags(own) + [tag_name(t) for t in model_tags]:
        key = tag.lower().replace("_", " ")
        if not key or key in seen or is_gender_or_count(key):
            continue
        seen.add(key)
        out.append(tag)
    return out


def clean_one_line(text: str) -> str:
    t = _THINK_TAG_RE.sub("", _THINK_BLOCK_RE.sub("", text or ""))
    t = " ".join(t.split())
    t = re.sub(r"^(?:caption|description)\s*:\s*", "", t, flags=re.I)
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return t


def extract_diffusion_prompt_from_doc(doc: LuciaSceneDocument, fallback: str = "") -> str:
    cap = clean_one_line(doc.wordings.get("caption", ""))
    prm = clean_one_line(doc.wordings.get("prompt", ""))
    parts: List[str] = []
    if cap:
        parts.append(cap)
    if prm and prm.lower() != cap.lower():
        parts.append(prm)
    if parts:
        return " ".join(parts)
    allowed = set(DESCRIBING_STEPS)
    desc = [clean_one_line(t.text) for t in doc.thoughts if (t.step or "").lower() in allowed and clean_one_line(t.text)]
    return " ".join(desc) if desc else clean_one_line(fallback)


def format_fused_context(stage1_caption: str, stage2_tags: str) -> str:
    lines: List[str] = []
    if (stage1_caption or "").strip():
        lines.append(f"Helper caption: {stage1_caption.strip()}")
    if (stage2_tags or "").strip():
        lines.append(f"Helper tags: {stage2_tags.strip()}")
    return "\n".join(lines)


def parse_fused_context(fused_text: str, fallback_caption: str = "", fallback_tags: str = "") -> Tuple[str, str]:
    cap = (fallback_caption or "").strip()
    tags = (fallback_tags or "").strip()
    raw = (fused_text or "").strip()
    if not raw:
        return cap, tags
    found_cap = found_tags = None
    for line in raw.splitlines():
        s = line.strip()
        if s.lower().startswith("helper caption:"):
            found_cap = s.split(":", 1)[1].strip()
        elif s.lower().startswith("helper tags:"):
            found_tags = s.split(":", 1)[1].strip()
    if found_cap is not None:
        cap = found_cap
    if found_tags is not None:
        tags = found_tags
    if found_cap is None and found_tags is None:
        cap = raw
    return cap, tags


def _pad_to_size(image: Image.Image, size: Tuple[int, int], background: Any, interpolation: int) -> Image.Image:
    tw, th = int(size[0]), int(size[1])
    ratio = min(tw / max(1, image.width), th / max(1, image.height))
    nw, nh = max(1, round(image.width * ratio)), max(1, round(image.height * ratio))
    canvas = Image.new("RGB", (tw, th), background)
    canvas.paste(image.resize((nw, nh), interpolation), ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _animetimm_transform(steps: Sequence[Dict[str, Any]]):
    from torchvision import transforms as T

    pil_i = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "nearest": Image.NEAREST, "lanczos": Image.LANCZOS}
    tv_i = {"bilinear": T.InterpolationMode.BILINEAR, "bicubic": T.InterpolationMode.BICUBIC, "nearest": T.InterpolationMode.NEAREST}
    ops: List[Any] = []
    for s in steps:
        kind = s["type"]
        if kind == "pad_to_size":
            sz = tuple(s["size"]) if isinstance(s["size"], (list, tuple)) else (s["size"], s["size"])
            bg, ip = s.get("background_color", "white"), pil_i[s.get("interpolation", "bilinear")]
            ops.append(lambda im, sz=sz, bg=bg, ip=ip: _pad_to_size(im, sz, bg, ip))
        elif kind == "resize":
            sz = s["size"]
            ops.append(T.Resize(tuple(sz) if isinstance(sz, (list, tuple)) else sz, interpolation=tv_i[s.get("interpolation", "bilinear")], max_size=s.get("max_size"), antialias=s.get("antialias", True)))
        elif kind == "center_crop":
            sz = s["size"]
            ops.append(T.CenterCrop(tuple(sz) if isinstance(sz, (list, tuple)) else sz))
        elif kind in ("maybe_to_tensor", "to_tensor"):
            ops.append(T.ToTensor())
        elif kind == "normalize":
            ops.append(T.Normalize(mean=s["mean"], std=s["std"]))
        else:
            raise ValueError(f"Unknown animetimm preprocess step: {kind!r}")
    return T.Compose(ops)


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _bound_image_for_vlm(pil_img: Image.Image, max_side: int = 768) -> Image.Image:
    im = pil_img.convert("RGB").copy()
    if max(im.size) > int(max_side):
        im.thumbnail((int(max_side), int(max_side)), Image.LANCZOS)
    return im


def _extract_first_gallery_pil(gallery: Any) -> Optional[Image.Image]:
    if not gallery:
        return None
    first = gallery[0]
    if isinstance(first, (tuple, list)) and first:
        first = first[0]
    if isinstance(first, dict):
        first = first.get("image") or first.get("path") or first.get("url")
    if isinstance(first, Image.Image):
        return first.convert("RGB")
    if isinstance(first, str) and os.path.isfile(first):
        with Image.open(first) as im:
            return im.convert("RGB")
    return None


# --------------------------------------------------------------------------- Pure-PyTorch Bit-Exact Toggleable LoRA

def attach_toggleable_lora_hooks(
    model: nn.Module,
    lora_sd: Dict[str, torch.Tensor],
    *,
    scale: float,
    fan_in_fan_out: bool = False,
    state_dict_flag: Dict[str, bool],
) -> Tuple[int, int]:
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A.weight"):
            pairs.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v
        elif k.endswith(".lora_B.weight"):
            pairs.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v

    named_mods = dict(model.named_modules())
    attached = 0
    s_f = float(scale)
    for raw_prefix, ab in pairs.items():
        A, B = ab.get("A"), ab.get("B")
        if A is None or B is None:
            continue
        mod_name = raw_prefix[len("base_model.model.") :] if raw_prefix.startswith("base_model.model.") else raw_prefix
        mod = named_mods.get(mod_name)
        if mod is None and mod_name.startswith("model."):
            mod = named_mods.get(mod_name[len("model.") :])
        if mod is None or not hasattr(mod, "weight"):
            continue
        target_dtype = mod.weight.dtype
        a_buf = A.detach().to(device=mod.weight.device, dtype=target_dtype).contiguous()
        b_buf = B.detach().to(device=mod.weight.device, dtype=target_dtype).contiguous()
        if fan_in_fan_out:
            a_buf = a_buf.T.contiguous()
            b_buf = b_buf.T.contiguous()
        mod.register_buffer("_lucia_lora_A", a_buf, persistent=False)
        mod.register_buffer("_lucia_lora_B", b_buf, persistent=False)

        def _make_hook(scale_val: float, flag: Dict[str, bool]):
            def _hook(module: nn.Module, inputs: Tuple[Any, ...], output: torch.Tensor):
                if not flag["enabled"]:
                    return output
                x = inputs[0]
                a = module._lucia_lora_A
                b = module._lucia_lora_B
                if a.dtype != x.dtype:
                    a = a.to(dtype=x.dtype)
                    b = b.to(dtype=x.dtype)
                delta = F.linear(F.linear(x, a), b) * scale_val
                if delta.dtype != output.dtype:
                    delta = delta.to(dtype=output.dtype)
                return output + delta

            return _hook

        mod.register_forward_hook(_make_hook(s_f, state_dict_flag))
        attached += 1
    return attached, len(pairs)


# --------------------------------------------------------------------------- Latent Normalization, Spans & 3D Scene

def norm_latents(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    ch = int(z.shape[1])
    m = mean_128.view(-1, 4)[:ch, 0].to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    s = std_128.view(-1, 4)[:ch, 0].clamp_min(1e-4).to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    return (z - m) / s


def denorm_latents(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    ch = int(z.shape[1])
    m = mean_128.view(-1, 4)[:ch, 0].to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    s = std_128.view(-1, 4)[:ch, 0].clamp_min(1e-4).to(device=z.device, dtype=z.dtype).view(1, ch, 1, 1)
    return z * s + m


def align_spans_to_offsets(offsets: Sequence[Tuple[int, int]], valid_mask: Sequence[bool], spans: Sequence[Tuple[int, int, int]]) -> torch.Tensor:
    own = torch.zeros((len(offsets),), dtype=torch.long)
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


def swap_token_owners(tok_owner: torch.Tensor, cluster_a: int = 1, cluster_b: int = 2) -> torch.Tensor:
    ca, cb = int(cluster_a), int(cluster_b)
    return torch.where(tok_owner == ca, torch.full_like(tok_owner, cb), torch.where(tok_owner == cb, torch.full_like(tok_owner, ca), tok_owner))


def build_assign_and_find_phases(
    cluster_map: torch.Tensor,
    tok_owner: torch.Tensor,
    cmask: torch.Tensor,
    phase_bank: PhaseKeyBank,
    *,
    active_mask: Optional[torch.Tensor] = None,
    max_clusters: int = MAX_CLUSTERS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L = int(cluster_map.shape[0]), int(tok_owner.shape[1])
    dev, K = cluster_map.device, int(max_clusters)
    is_global = (tok_owner == 0) & cmask
    assign = torch.zeros((B, K + 1, L), device=dev, dtype=torch.bool)
    assign[:, 0, :] = is_global
    for k in range(1, K + 1):
        assign[:, k, :] = ((tok_owner == k) & cmask) | is_global
    cm_flat = cluster_map.reshape(B, -1).clamp(0, K)
    q_ids, k_ids = cm_flat - 1, tok_owner.clamp(0, K) - 1
    q_bm, k_bm = (cm_flat > 0), ((tok_owner > 0) & cmask)
    if active_mask is not None:
        act_b = active_mask.reshape(B, 1) > 0.5
        q_bm, k_bm = q_bm & act_b, k_bm & act_b
    return assign, phase_bank.lookup(q_ids), phase_bank.lookup(k_ids), q_bm, k_bm


def build_blob_scene_bundle(
    blobs: Sequence[BlobSpec],
    *,
    width: int,
    height: int,
    optics_text: str = DEFAULT_OPTICS_TEXT,
    caption_text: str = "",
) -> Tuple[BlobUndertoneBundle, str, List[Tuple[int, int, int]], List[Tuple[int, str]]]:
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
        primitives.append(
            FittedPrimitive3D(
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
        )
        oid_to_label[ID_FIRST_BLOB + (idx - 1)] = desc

    bundle = build_custom_primitives_undertone(primitives, out_h=lat_h, out_w=lat_w, patch_size=2)
    blob_labels = [(int(cl.rank_id), oid_to_label[int(cl.source_object_id)]) for cl in bundle.surviving_clusters if int(cl.source_object_id) in oid_to_label]
    prompt, spans = build_structured_blob_prompt(
        blob_labels,
        optics_text=(optics_text or "").strip() or DEFAULT_OPTICS_TEXT,
        caption_text=(caption_text or "").strip() or None,
        shuffle_order=False,
    )
    return bundle, prompt, spans, blob_labels


# --------------------------------------------------------------------------- Visualization Helpers

_TURBO_STOPS_X = np.linspace(0.0, 1.0, 9, dtype=np.float32)
_TURBO_STOPS_RGB = np.array(
    [[48, 18, 59], [68, 84, 196], [40, 156, 234], [28, 211, 178], [114, 240, 102], [204, 236, 52], [253, 181, 46], [239, 91, 35], [122, 4, 3]],
    dtype=np.float32,
)


def _squeeze_2d(t: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0]
    return arr.astype(np.float32, copy=False)


def depth_to_pil(depth_2d: torch.Tensor | np.ndarray, *, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
    d = np.clip(_squeeze_2d(depth_2d), 0.0, 1.0)
    rgb = np.stack([np.interp(d, _TURBO_STOPS_X, _TURBO_STOPS_RGB[:, i]) for i in range(3)], axis=-1).round().clip(0, 255).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB")
    return im.resize(target_size, Image.BICUBIC) if (target_size is not None and im.size != target_size) else im


def normals_to_pil(normals: torch.Tensor | np.ndarray, *, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
    arr = normals.detach().float().cpu().numpy() if isinstance(normals, torch.Tensor) else np.asarray(normals, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    im = Image.fromarray((np.clip(0.5 * (arr + 1.0), 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    return im.resize(target_size, Image.BICUBIC) if (target_size is not None and im.size != target_size) else im


def mask_to_pil(mask_2d: torch.Tensor | np.ndarray, *, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
    im = Image.fromarray((np.clip(_squeeze_2d(mask_2d), 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L").convert("RGB")
    return im.resize(target_size, Image.BICUBIC) if (target_size is not None and im.size != target_size) else im


def clay_and_clusters_to_pil(bundle: BlobUndertoneBundle, *, blob_labels: Optional[Sequence[Tuple[int, str]]] = None, max_side: int = 448) -> Image.Image:
    u = bundle.undertone.detach().float().cpu()
    clay = (0.35 + 0.45 * ((u[0] + 1.0) * 0.5) + 0.20 * (0.5 + 0.5 * u[2])).clamp(0.0, 1.0).numpy() if float(u[15].abs().max().item()) < 1e-4 else ((u[15] + 1.0) * 0.5).clamp(0.0, 1.0).numpy()
    H, W = clay.shape
    base = np.stack([clay, clay, clay], axis=-1) * 255.0
    cm = bundle.cluster_map.detach().long().cpu().numpy()
    for rank_id in range(1, int(cm.max()) + 1):
        mask = cm == rank_id
        if not bool(mask.any()):
            continue
        col = np.array(CLUSTER_PALETTE_RGB[(rank_id - 1) % len(CLUSTER_PALETTE_RGB)], dtype=np.float32)
        base[mask] = 0.62 * base[mask] + 0.38 * col
        pad = np.pad(mask, 1, mode="constant", constant_values=False)
        edge = mask & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
        base[edge] = 0.20 * base[edge] + 0.80 * col
    im = Image.fromarray(base.round().clip(0, 255).astype(np.uint8), mode="RGB")
    scale = float(max_side) / float(max(H, W, 1))
    out_w, out_h = max(64, int(round(W * scale))), max(64, int(round(H * scale)))
    im = im.resize((out_w, out_h), Image.BILINEAR)
    lbl_map = {int(cid): str(txt) for cid, txt in (blob_labels or ())}
    draw = ImageDraw.Draw(im)
    for cl in bundle.surviving_clusters:
        rid = int(cl.rank_id)
        mask = cm == rid
        if not bool(mask.any()):
            continue
        ys, xs = np.nonzero(mask)
        cx, cy = int(round(float(xs.mean()) * scale)), int(round(float(ys.mean()) * scale))
        col = CLUSTER_PALETTE_RGB[(rid - 1) % len(CLUSTER_PALETTE_RGB)]
        short_lbl = lbl_map.get(rid, f"blob {rid}")
        if len(short_lbl) > 22:
            short_lbl = short_lbl[:20] + ".."
        tag = f"#{rid}: {short_lbl}"
        tw, th = max(48, len(tag) * 6 + 10), 16
        bx0, by0 = max(4, min(out_w - tw - 4, cx - tw // 2)), max(4, min(out_h - th - 4, cy - th // 2))
        draw.rectangle([bx0, by0, bx0 + tw, by0 + th], fill=(18, 20, 26), outline=col, width=2)
        draw.text((bx0 + 5, by0 + 2), tag, fill=(245, 247, 250))
    return im


# --------------------------------------------------------------------------- UnifiedFlowDiT Loader & Sampler

def _resolve_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    tok = (explicit_token or os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN") or "").strip()
    return tok or None


def build_dit_from_config_dict(cfg: Dict[str, Any]) -> UnifiedFlowDiT:
    """Instantiate `UnifiedFlowDiT` + all permanent organs directly from a HF `config.json` dict."""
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

    if cfg.get("attached_scene_conditioner"):
        sc = cfg["attached_scene_conditioner"]
        dit.attach_scene_conditioner(
            scene_dim=int(sc["scene_dim"]),
            layer_indices=sc.get("layer_indices"),
            num_heads=sc.get("num_heads"),
        )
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
    return dit


def _resolve_latent_stats(
    cfg: Dict[str, Any],
    *,
    config_source: str,
    hf_token: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if cfg.get("latent_mean") is not None and cfg.get("latent_std") is not None:
        return (
            _expand_32_to_128(torch.tensor(cfg["latent_mean"], dtype=torch.float32)),
            _expand_32_to_128(torch.tensor(cfg["latent_std"], dtype=torch.float32)),
        )
    cfg_dir = Path(config_source)
    if cfg_dir.is_dir() and (cfg_dir / "latent_stats_apache.json").is_file():
        st_j = json.loads((cfg_dir / "latent_stats_apache.json").read_text(encoding="utf-8"))
        return (
            _expand_32_to_128(torch.tensor(st_j["mean_32"], dtype=torch.float32)),
            _expand_32_to_128(torch.tensor(st_j["std_32"], dtype=torch.float32)),
        )
    from huggingface_hub import hf_hub_download

    stats_p = Path(hf_hub_download(config_source, "latent_stats_apache.json", token=hf_token))
    st_j = json.loads(stats_p.read_text(encoding="utf-8"))
    return (
        _expand_32_to_128(torch.tensor(st_j["mean_32"], dtype=torch.float32)),
        _expand_32_to_128(torch.tensor(st_j["std_32"], dtype=torch.float32)),
    )


def load_dit_from_spec(
    spec: CheckpointSpec | str,
    device: torch.device,
    *,
    base_repo: str = DEFAULT_OUT_MODEL_REPO,
    hf_token: Optional[str] = None,
) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load `UnifiedFlowDiT` in strict `fp32` master precision from any local/HF specifier."""
    parsed = spec if isinstance(spec, CheckpointSpec) else parse_checkpoint_spec(spec, base_repo=base_repo)
    tok = _resolve_hf_token(hf_token)

    cfg_source_used = parsed.config_source
    cfg_dir = Path(parsed.config_source)
    if cfg_dir.is_dir():
        cfg_path = cfg_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in local directory: {cfg_dir}")
    else:
        from huggingface_hub import hf_hub_download

        try:
            cfg_path = Path(hf_hub_download(parsed.config_source, "config.json", token=tok))
        except Exception:
            if base_repo and base_repo != parsed.config_source:
                cfg_source_used = base_repo
                if Path(base_repo).is_dir():
                    cfg_path = Path(base_repo) / "config.json"
                else:
                    cfg_path = Path(hf_hub_download(base_repo, "config.json", token=tok))
            else:
                raise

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
    dit = build_dit_from_config_dict(cfg)

    raw_sd = st.load_file(str(w_path), device="cpu")
    has_edit_organ = any(k.startswith("edit_organ.") for k in raw_sd.keys())
    cleaned = {}
    for k, v in raw_sd.items():
        if k.startswith("edit_organ."):
            continue
        ck = k[6:] if k.startswith("model.") else (k[4:] if k.startswith("dit.") else k)
        cleaned[ck] = v
    missing, unexpected = dit.load_state_dict(cleaned, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Strict state_dict load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")

    l_mean, l_std = _resolve_latent_stats(cfg, config_source=cfg_source_used, hf_token=tok)
    patch_size = int(cfg.get("latent_patch_size", 2))
    latent_channels = int(cfg.get("latent_channels", int(cfg["patch_dim"]) // (patch_size * patch_size)))
    has_live_scenedoc = bool(
        dit.scene_encoder is not None
        and len(dit.scene_conditioners) > 0
        and (
            dit.scene_blob_bridge is None
            or int(dit.scene_blob_bridge.scene_dim) == int(dit.scene_encoder.config.scene_dim)
        )
    )
    meta = {
        "vae_id": cfg.get("vae_id") or DEFAULT_VAE_ID,
        "text_encoder_id": cfg.get("text_encoder_id") or DEFAULT_TEXT_ENCODER_ID,
        "lora_adapter_id": cfg.get("lora_adapter_id") or DEFAULT_LORA_ADAPTER_ID,
        "latent_channels": latent_channels,
        "latent_patch_size": patch_size,
        "hidden_dim": int(cfg["hidden_dim"]),
        "num_layers": int(cfg["num_layers"]),
        "num_heads": int(cfg["num_heads"]),
        "track_name": str(cfg.get("track_name") or ""),
        "has_live_scenedoc": has_live_scenedoc,
        "has_edit_organ": has_edit_organ,
        "config_path": str(cfg_path),
        "weights_path": str(w_path),
        "spec": parsed.raw_spec,
        "base_repo": cfg_source_used,
    }
    dit = dit.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    return dit, l_mean, l_std, meta


@contextlib.contextmanager
def _temporary_find_gain(dit: UnifiedFlowDiT, override: float):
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
        return True, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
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
    scene_bundle: Optional[Dict[str, torch.Tensor]] = None,
    scene_scale: float = 0.0,
    cond_bridge_scale: float = 1.0,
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
    device = next(dit.parameters()).device
    N, L_c = int(cond.shape[0]), int(cond.shape[1])
    channels = int(dit.config.patch_dim) // (int(patch_size) * int(patch_size))
    s_raw = str(sampler).strip().lower()
    sampler_key = "euler" if s_raw.startswith("euler") else ("heun" if s_raw.startswith("heun") else "midpoint")
    use_ac, ac_dtype = _resolve_autocast(device, autocast_dtype)
    cond_dtype = ac_dtype if use_ac else torch.float32

    # Exact shifted RF timestep schedule matching `sample_chicken_ode` in `train_chicken_run_apache_ddp.py`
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

    sc_base = sm_base = sg_base = None
    eff_scene_scale = 0.0
    if (
        scene_bundle is not None
        and float(scene_scale) != 0.0
        and dit.scene_encoder is not None
        and bool(scene_bundle["valid_mask"].any().item())
    ):
        se_dtype = next(dit.scene_encoder.parameters()).dtype
        sc_enc = dit.encode_scene_bundle(
            section_embs=scene_bundle["section_embs"].to(device=device, dtype=se_dtype),
            role_ids=scene_bundle["role_ids"].to(device=device, dtype=torch.long),
            facet_ids=scene_bundle["facet_ids"].to(device=device, dtype=torch.long),
            prov_ids=scene_bundle["prov_ids"].to(device=device, dtype=torch.long),
            valid_mask=scene_bundle["valid_mask"].to(device=device, dtype=torch.bool),
        )
        sc_base = sc_enc.scene_tokens.to(device=device, dtype=cond_dtype)
        sm_base = sc_enc.scene_mask.to(device=device, dtype=torch.bool)
        sg_base = sc_enc.scene_global.to(device=device, dtype=cond_dtype)
        eff_scene_scale = float(scene_scale)

    u_all = cl_all = None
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
    total_ticks = n_steps * ((N + bs - 1) // bs)
    tick = 0
    eff_cb_scale = float(cond_bridge_scale)

    outs: List[torch.Tensor] = []
    with _temporary_find_gain(dit, find_gain_override):
        for start in range(0, N, bs):
            end = min(N, start + bs)
            B = end - start
            cb = cond[start:end].to(device=device, dtype=cond_dtype)
            cm = cond_mask[start:end].to(device=device, dtype=torch.bool)
            ow = tok_owner[start:end].to(device=device, dtype=torch.long) if tok_owner is not None else torch.zeros_like(cm, dtype=torch.long)
            uc, um = uc_base.expand(B, -1, -1), um_base.expand(B, -1)
            ub = u_all[start:end] if u_all is not None else None
            clb = cl_all[start:end] if cl_all is not None else None
            sc_b = sc_base.expand(B, -1, -1) if sc_base is not None else None
            sm_b = sm_base.expand(B, -1) if sm_base is not None else None
            sg_b = sg_base.expand(B, -1) if sg_base is not None else None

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
            # Guard 1: Bypass SceneBlobBridge ONLY when active SceneDoc dim != bridge.scene_dim (e.g. legacy C007 768 != 2048).
            # For chicken-run-apache 706M, both are 1024d -> SceneBlobBridge runs LIVE on (feat_3d, scene_cond)!
            if (
                eff_coop != 0.0
                and sc_b is not None
                and eff_scene_scale != 0.0
                and dit.scene_blob_bridge is not None
                and int(dit.scene_blob_bridge.scene_dim) != int(sc_b.shape[-1])
            ):
                eff_coop = 0.0
            # Guard 2: `assign_b` has token axis L_c (primary `cond`), NOT M (SceneDoc tokens).
            # Only pass `scene_blob_assign_mask` when bridge operates on `cond` (`sc_b is None`);
            # when `sc_b is not None`, pass `None` for learned SceneDoc <-> Blob attention (matches training 100%!).
            eff_assign = assign_b if (eff_coop != 0.0 and sc_b is None) else None

            x = torch.cat(
                [torch.randn((1, channels, int(lat_h), int(lat_w)), generator=torch.Generator(device=device).manual_seed(int(s_i)), device=device, dtype=torch.float32) for s_i in eff_seeds[start:end]],
                dim=0,
            )

            def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
                tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
                x_tok, gh, gw = _patchify_4d(x_in, patch_size)
                ac_ctx = torch.autocast("cuda", dtype=ac_dtype, enabled=use_ac) if device.type == "cuda" else contextlib.nullcontext()
                with ac_ctx:
                    vc_tok, _ = dit(
                        x_tok, tb, gh, gw,
                        cond=cb, cond_valid_mask=cm,
                        query_phases=(q_ph if has_find else None),
                        key_phases=(k_ph if has_find else None),
                        query_bound_mask=(q_bm if has_find else None),
                        key_bound_mask=(k_bm if has_find else None),
                        find_enabled=has_find,
                        scene_cond=sc_b, scene_valid_mask=sm_b, scene_global=sg_b,
                        scene_scale=eff_scene_scale, cond_bridge_scale=eff_cb_scale, scene_fusion_scale=eff_scene_scale,
                        imprint3d_undertone=ub, imprint3d_looseness=float(looseness),
                        imprint3d_scale=(float(imprint3d_scale) if ub is not None else 0.0),
                        imprint3d_token_cluster_map=clb,
                        scene_blob_assign_mask=eff_assign,
                        scene_blob_coop_scale=eff_coop,
                    )
                    vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=channels, patch_size=patch_size)
                    if not do_cfg:
                        return vc
                    vu_tok, _ = dit(
                        x_tok, tb, gh, gw,
                        cond=uc, cond_valid_mask=um, find_enabled=False,
                        scene_cond=None, scene_valid_mask=None, scene_global=None,
                        scene_scale=0.0, cond_bridge_scale=eff_cb_scale, scene_fusion_scale=0.0,
                        imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
                    )
                    vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=channels, patch_size=patch_size)
                return vu + float(cfg_scale) * (vc - vu)

            for k in range(n_steps):
                t0, t1 = float(ts[k]), float(ts[k + 1])
                dt = t1 - t0
                v0 = _vel(x, t0)
                if sampler_key == "euler":
                    x = x + dt * v0
                elif sampler_key == "heun":
                    x_eu = x + dt * v0
                    if k < n_steps - 1 and t1 > 1e-5:
                        v1 = _vel(x_eu, t1)
                        x = x + (0.5 * dt) * (v0 + v1)
                    else:
                        x = x_eu
                else:
                    v_mid = _vel(x + (0.5 * dt) * v0, t0 + 0.5 * dt)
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
    t_probe: float = 0.02,
    autocast_dtype: str = "bf16",
    patch_size: int = 2,
) -> Dict[str, torch.Tensor]:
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
            x_tok, tb, gh, gw, cond=uc, cond_valid_mask=um, find_enabled=False,
            imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0, return_imprint3d_pred=True,
        )
    if pred_3d is None:
        raise RuntimeError("SubPredictor3DHead returned None.")
    return {k: v.detach().float().cpu() for k, v in pred_3d.items()}


# --------------------------------------------------------------------------- ModelManager (Local GPU / Low-VRAM)

class ModelManager:
    """Thread-safe local model & checkpoint manager with low-VRAM offload, single-copy Qwen/Lucia LoRA toggle, and caches."""

    def __init__(
        self,
        *,
        device: Optional[torch.device] = None,
        low_vram: bool = True,
        autocast_dtype: Optional[str] = None,
        base_repo: str = DEFAULT_OUT_MODEL_REPO,
        default_spec: str = DEFAULT_CHECKPOINT_SPEC,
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

        self.dit: Optional[UnifiedFlowDiT] = None
        self.phase_bank: Optional[PhaseKeyBank] = None
        self.mean_128: Optional[torch.Tensor] = None
        self.std_128: Optional[torch.Tensor] = None
        self.meta: Dict[str, Any] = {}
        self.loaded_spec: Optional[str] = None
        self.loaded_label: Optional[str] = None

        self._vlm: Optional[nn.Module] = None
        self._vlm_proc: Any = None
        self._text_tok: Any = None
        self._text_lm: Optional[nn.Module] = None
        self._text_ids: Optional[Tuple[str, str]] = None
        self._lora_flag: Dict[str, bool] = {"enabled": True}
        self._lora_pairs_attached: int = 0

        self._vae: Optional[nn.Module] = None
        self._vae_id: Optional[str] = None
        self._da_proc: Any = None
        self._da_model: Optional[nn.Module] = None
        self._tagger_bundle: Optional[Dict[str, Any]] = None
        self._tagger_repo: Optional[str] = None

        self._text_cache: "collections.OrderedDict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]" = collections.OrderedDict()
        self._uncond_cache: "collections.OrderedDict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]]" = collections.OrderedDict()
        self._scenedoc_cache: "collections.OrderedDict[str, Tuple[Dict[str, torch.Tensor], int]]" = collections.OrderedDict()
        self.last_cache_hit: bool = False

    def _empty_cuda_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def enable_lucia_lora(self) -> None:
        self._lora_flag["enabled"] = True

    def disable_lucia_lora(self) -> None:
        self._lora_flag["enabled"] = False

    @contextlib.contextmanager
    def lucia_lora_disabled(self):
        prev = bool(self._lora_flag["enabled"])
        self._lora_flag["enabled"] = False
        try:
            yield
        finally:
            self._lora_flag["enabled"] = prev

    @contextlib.contextmanager
    def _use_module(self, mod: nn.Module):
        if self.device.type == "cuda":
            if self.low_vram:
                tmod = self._tagger_bundle["model"] if self._tagger_bundle is not None else None
                others: List[Optional[nn.Module]] = [self.dit, self._vae, self._da_model, tmod]
                if mod is not self._vlm and mod is not self._text_lm:
                    others.append(self._vlm)
                for other in others:
                    if other is not None and other is not mod:
                        other.to("cpu")
                self._empty_cuda_cache()
            mod.to(self.device)
            try:
                yield mod
            finally:
                if self.low_vram:
                    mod.to("cpu")
                    self._empty_cuda_cache()
        else:
            mod.to("cpu")
            yield mod

    def set_low_vram(self, enabled: bool) -> None:
        with self._lock:
            self.low_vram = bool(enabled)
            if self.low_vram and self.device.type == "cuda":
                tmod = self._tagger_bundle["model"] if self._tagger_bundle is not None else None
                for mod in (self.dit, self._vlm, self._vae, self._da_model, tmod):
                    if mod is not None:
                        mod.to("cpu")
                self._empty_cuda_cache()

    def set_autocast_dtype(self, dtype_name: str) -> None:
        with self._lock:
            self.autocast_dtype = str(dtype_name).strip().lower()

    def clear_prompt_cache(self) -> str:
        with self._lock:
            n_c, n_u, n_s = len(self._text_cache), len(self._uncond_cache), len(self._scenedoc_cache)
            self._text_cache.clear()
            self._uncond_cache.clear()
            self._scenedoc_cache.clear()
            return f"Cleared {n_c} prompt + {n_u} uncond + {n_s} SceneDoc cached embeddings."

    def has_live_scenedoc(self) -> bool:
        if self.dit is None:
            return DEFAULT_CHICKEN_RUN_REPO in (self.pending_spec or "")
        return bool(self.meta.get("has_live_scenedoc", True))

    def load_checkpoint(self, spec: str, *, base_repo: Optional[str] = None, label: Optional[str] = None) -> str:
        with self._lock:
            use_base = (base_repo or self.base_repo or DEFAULT_OUT_MODEL_REPO).strip()
            self.base_repo = use_base
            self.pending_spec = spec
            if self.dit is not None:
                del self.dit
                self.dit = None
                gc.collect()
                self._empty_cuda_cache()
            load_dev = torch.device("cpu") if self.low_vram else self.device
            dit, mean_128, std_128, meta = load_dit_from_spec(spec, load_dev, base_repo=use_base)
            sbb_max = int(dit.scene_blob_bridge.max_clusters) if dit.scene_blob_bridge is not None else MAX_CLUSTERS
            pairs = int(dit.config.phase_pairs)
            self.dit = dit
            self.phase_bank = PhaseKeyBank(num_keys=min(max(MAX_CLUSTERS, sbb_max) + 2, 2 * pairs + 1), pairs=pairs, mode="simplex")
            self.mean_128, self.std_128, self.meta = mean_128, std_128, meta
            self.loaded_spec = spec
            self.loaded_label = label or spec
            return self.status_markdown()

    def ensure_dit_loaded(self) -> UnifiedFlowDiT:
        if self.dit is None:
            self.load_checkpoint(self.pending_spec, base_repo=self.base_repo)
        assert self.dit is not None
        return self.dit

    def _ensure_vlm(self) -> Tuple[Any, Any, nn.Module, nn.Module]:
        base_id = self.meta.get("text_encoder_id") or DEFAULT_TEXT_ENCODER_ID
        lora_id = self.meta.get("lora_adapter_id") or DEFAULT_LORA_ADAPTER_ID
        if self._vlm is not None and self._text_lm is not None and self._text_ids == (base_id, lora_id):
            return self._vlm_proc, self._text_tok, self._vlm, self._text_lm

        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        tok_hf = _resolve_hf_token()
        proc = None
        for src in (lora_id, base_id):
            if not src:
                continue
            try:
                proc = AutoProcessor.from_pretrained(src, token=tok_hf)
                break
            except Exception:
                continue
        tok = proc.tokenizer if (proc is not None and hasattr(proc, "tokenizer")) else AutoTokenizer.from_pretrained(base_id, token=tok_hf)
        if proc is None:
            proc = tok
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        vlm_dt = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if self.device.type == "cuda" else torch.float32)

        def _load_base() -> nn.Module:
            try:
                from transformers import AutoModelForImageTextToText

                try:
                    return AutoModelForImageTextToText.from_pretrained(base_id, dtype=vlm_dt, token=tok_hf)
                except TypeError:
                    return AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=vlm_dt, token=tok_hf)
            except Exception:
                try:
                    return AutoModelForCausalLM.from_pretrained(base_id, dtype=vlm_dt, token=tok_hf)
                except TypeError:
                    return AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=vlm_dt, token=tok_hf)

        vlm = _load_base().to("cpu").eval().requires_grad_(False)
        self._lora_flag["enabled"] = True
        attached = 0
        if lora_id:
            cfg_p = hf_hub_download(lora_id, "adapter_config.json", token=tok_hf)
            w_p = hf_hub_download(lora_id, "adapter_model.safetensors", token=tok_hf)
            acfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
            r = float(acfg["r"])
            alpha = float(acfg.get("lora_alpha", r))
            scale = (alpha / math.sqrt(r)) if acfg.get("use_rslora", False) else (alpha / r)
            sd = st.load_file(w_p, device="cpu")
            attached, expected = attach_toggleable_lora_hooks(
                vlm, sd, scale=scale, fan_in_fan_out=bool(acfg.get("fan_in_fan_out", False)), state_dict_flag=self._lora_flag
            )
            del sd
            if attached == 0 or attached != expected:
                raise RuntimeError(f"LoRA hook attach mismatch: {attached}/{expected} from {lora_id}")

        inner = getattr(vlm, "model", vlm)
        lm = getattr(inner, "language_model", inner).eval().requires_grad_(False)
        self._vlm, self._vlm_proc, self._text_tok, self._text_lm = vlm, proc, tok, lm
        self._text_ids = (base_id, lora_id)
        self._lora_pairs_attached = attached
        return proc, tok, vlm, lm

    def _ensure_vae(self) -> nn.Module:
        vae_id = self.meta.get("vae_id") or DEFAULT_VAE_ID
        if self._vae is not None and self._vae_id == vae_id:
            return self._vae
        from diffusers import AutoencoderKLFlux2

        self._vae = AutoencoderKLFlux2.from_pretrained(vae_id, subfolder="vae", torch_dtype=torch.float32).to("cpu").eval().requires_grad_(False)
        self._vae_id = vae_id
        return self._vae

    def _ensure_depth_anything(self) -> Tuple[Any, nn.Module]:
        if self._da_model is not None and self._da_proc is not None:
            return self._da_proc, self._da_model
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._da_proc = AutoImageProcessor.from_pretrained(DEFAULT_DEPTH_MODEL_ID)
        self._da_model = AutoModelForDepthEstimation.from_pretrained(DEFAULT_DEPTH_MODEL_ID).to("cpu").eval().requires_grad_(False)
        return self._da_proc, self._da_model

    def _load_tagger_repo_cpu(self, repo_id: str, token: Optional[str]) -> Dict[str, Any]:
        import timm
        from huggingface_hub import hf_hub_download

        kind = _tagger_kind_of(repo_id)
        needed = _BOORU_FILES if kind == "animetimm" else _BOORU_FILES[:3]
        paths = {f: hf_hub_download(repo_id, f, token=token) for f in needed}
        cfg = json.loads(Path(paths["config.json"]).read_text(encoding="utf-8"))
        model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=cfg["num_classes"], **(cfg.get("model_args") or {}))
        model.load_state_dict(st.load_file(paths["model.safetensors"], device="cpu"))
        model = model.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
        rows = _read_csv_rows(paths["selected_tags.csv"])
        names, cats = [r["name"] for r in rows], [int(r["category"]) for r in rows]
        if kind == "animetimm":
            transform = _animetimm_transform(json.loads(Path(paths["preprocess.json"]).read_text(encoding="utf-8"))["test"])
            cat_thr = {int(r["category"]): float(r["threshold"]) for r in _read_csv_rows(paths["thresholds.csv"])}
            thresholds = [float(r["best_threshold"]) if r.get("best_threshold") not in (None, "") else cat_thr.get(c, 0.4) for r, c in zip(rows, cats)]
        else:
            from timm.data import create_transform, resolve_data_config

            transform = create_transform(**resolve_data_config(pretrained_cfg=cfg["pretrained_cfg"]))
            thresholds = [_WD_THRESHOLDS.get(c, 1.0) for c in cats]
        precision = {r["name"]: float(r["best_precision"]) for r in rows if r.get("best_precision") not in (None, "")}
        return {"repo_id": repo_id, "kind": kind, "model": model, "transform": transform, "names": names, "cats": cats, "thresholds": thresholds, "precision": precision}

    def _ensure_tagger(self, repo_id: str, hf_token: Optional[str] = None) -> Tuple[Dict[str, Any], str, Optional[str]]:
        target = (repo_id or DEFAULT_TAGGER_REPO).strip() or DEFAULT_TAGGER_REPO
        tok = _resolve_hf_token(hf_token)
        if self._tagger_bundle is not None and self._tagger_repo == target:
            return self._tagger_bundle, target, None
        fallback_note = None
        try:
            bundle, used_repo = self._load_tagger_repo_cpu(target, token=tok), target
        except Exception as exc:
            err_s = f"{type(exc).__name__}: {exc}".lower()
            if not (target.startswith("animetimm/") and any(k in err_s for k in ("401", "403", "gated", "unauthorized", "forbidden", "access", "token"))):
                raise
            fallback_note = f"`{target}` is gated (401/403) — set `HF_TOKEN` or paste a token to unlock `animetimm`; used public `{WD_FALLBACK_TAGGER_REPO}` fallback."
            if self._tagger_bundle is not None and self._tagger_repo == WD_FALLBACK_TAGGER_REPO:
                return self._tagger_bundle, WD_FALLBACK_TAGGER_REPO, fallback_note
            bundle, used_repo = self._load_tagger_repo_cpu(WD_FALLBACK_TAGGER_REPO, token=None), WD_FALLBACK_TAGGER_REPO
        self._tagger_bundle, self._tagger_repo = bundle, used_repo
        return bundle, used_repo, fallback_note

    @torch.no_grad()
    def encode_prompt(self, prompt: str, spans: Sequence[Tuple[int, int, int]] = (), max_length: int = MAX_SEQ_LEN) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._lock:
            norm_txt = prompt if (prompt and prompt.strip()) else " "
            span_key = tuple((int(c), int(a), int(b)) for c, a, b in spans)
            key = (norm_txt, int(max_length))
            if key in self._text_cache:
                self._text_cache.move_to_end(key)
                h_cpu, m_cpu, offsets = self._text_cache[key]
                self.last_cache_hit = True
                return h_cpu, m_cpu, align_spans_to_offsets(offsets, m_cpu[0].tolist(), span_key).unsqueeze(0)

            self.last_cache_hit = False
            _, tok, _, lm = self._ensure_vlm()
            self.enable_lucia_lora()
            orig_side = getattr(tok, "padding_side", "right")
            tok.padding_side = "right"
            try:
                with self._use_module(lm):
                    enc = tok([norm_txt], padding="max_length", truncation=True, max_length=int(max_length), return_offsets_mapping=True, return_tensors="pt")
                    ids, am = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
                    if int(am.sum().item()) == 0:
                        am[:, 0] = 1
                    no_ac = torch.autocast("cuda", enabled=False) if self.device.type == "cuda" else contextlib.nullcontext()
                    with no_ac:
                        h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
                        mb = am.to(torch.bool)
                        h = h * mb.unsqueeze(-1).to(h.dtype)
                    h_cpu, m_cpu = h.cpu(), mb.cpu()
                    offsets = [tuple(x) for x in enc["offset_mapping"][0].tolist()]
            finally:
                tok.padding_side = orig_side
            self._text_cache[key] = (h_cpu, m_cpu, offsets)
            while len(self._text_cache) > self.max_cache_entries:
                self._text_cache.popitem(last=False)
            return h_cpu, m_cpu, align_spans_to_offsets(offsets, m_cpu[0].tolist(), span_key).unsqueeze(0)

    @torch.no_grad()
    def encode_uncond(self, neg_prompt: str = " ", max_length: int = MAX_SEQ_LEN) -> Tuple[torch.Tensor, torch.Tensor]:
        with self._lock:
            norm_txt = neg_prompt if (neg_prompt and neg_prompt.strip()) else " "
            key = (norm_txt, int(max_length))
            if key in self._uncond_cache:
                self._uncond_cache.move_to_end(key)
                return self._uncond_cache[key]
            c, m, _ = self.encode_prompt(norm_txt, (), max_length=max_length)
            self._uncond_cache[key] = (c, m)
            while len(self._uncond_cache) > self.max_cache_entries:
                self._uncond_cache.popitem(last=False)
            return c, m

    @torch.no_grad()
    def encode_scenedoc_bundle(
        self,
        scenedoc_text: str,
        *,
        max_sections: int = MAX_SCENE_SECTIONS,
        max_doc_tokens: int = MAX_DOC_TOKENS,
    ) -> Tuple[Dict[str, torch.Tensor], int, bool]:
        """Exact training-parity SceneDoc encoder (`depth='deep'`, `exclude_wordings=('caption',)`, 0.5*mean + 0.5*last)."""
        with self._lock:
            raw = (scenedoc_text or "").strip()
            if not raw:
                raise ValueError("SceneDoc text is empty.")
            if raw in self._scenedoc_cache:
                self._scenedoc_cache.move_to_end(raw)
                b, n_s = self._scenedoc_cache[raw]
                return b, n_s, True
            doc = parse_lucia_document(raw, depth="deep")
            rendered, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
            if not spans:
                rendered, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=())
            if not spans:
                doc = parse_lucia_document(f"see: {clean_one_line(raw)}", depth="deep")
                rendered, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
            spans = spans[: int(max_sections)]
            _, tok, _, lm = self._ensure_vlm()
            self.enable_lucia_lora()
            orig_side = getattr(tok, "padding_side", "right")
            tok.padding_side = "right"
            try:
                with self._use_module(lm):
                    enc = tok([rendered if rendered.strip() else "see: scene"], padding=True, truncation=True, max_length=int(max_doc_tokens), return_offsets_mapping=True, return_tensors="pt")
                    offsets = enc.pop("offset_mapping")[0].tolist()
                    ids, am = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
                    no_ac = torch.autocast("cuda", enabled=False) if self.device.type == "cuda" else contextlib.nullcontext()
                    with no_ac:
                        h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
                    valid_len = int(am[0].bool().sum().item())
            finally:
                tok.padding_side = orig_side
            D = int(h.shape[-1])
            sec_embs = torch.zeros((1, int(max_sections), D), dtype=torch.bfloat16)
            role_ids = torch.zeros((1, int(max_sections)), dtype=torch.long)
            facet_ids = torch.zeros((1, int(max_sections)), dtype=torch.long)
            prov_ids = torch.full((1, int(max_sections)), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
            valid_mask = torch.zeros((1, int(max_sections)), dtype=torch.bool)
            n_valid = 0
            for si, (sec, c_start, c_end) in enumerate(spans):
                if sec.provenance == "unknown":
                    continue
                tok_idxs = [ti for ti in range(valid_len) if (offsets[ti][1] > offsets[ti][0]) and (offsets[ti][1] > c_start) and (offsets[ti][0] < c_end)]
                if not tok_idxs:
                    continue
                span_h = h[0, tok_idxs]
                sec_embs[0, si] = (0.5 * span_h.mean(dim=0) + 0.5 * span_h[-1]).to(torch.bfloat16)
                role_ids[0, si], facet_ids[0, si], prov_ids[0, si] = int(sec.role_id), int(sec.facet_id), int(sec.provenance_id)
                valid_mask[0, si] = True
                n_valid += 1
            bundle = {"section_embs": sec_embs, "role_ids": role_ids, "facet_ids": facet_ids, "prov_ids": prov_ids, "valid_mask": valid_mask}
            self._scenedoc_cache[raw] = (bundle, n_valid)
            while len(self._scenedoc_cache) > self.max_cache_entries:
                self._scenedoc_cache.popitem(last=False)
            return bundle, n_valid, False

    @torch.no_grad()
    def _vlm_generate(self, prompt_text: str, *, pil_img: Optional[Image.Image] = None, use_lucia_lora: bool = True, max_new_tokens: int = 320) -> str:
        with self._lock:
            proc, tok, vlm, _ = self._ensure_vlm()
            vlm_dt = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if self.device.type == "cuda" else torch.float32)
            content: List[Dict[str, Any]] = []
            im_in = _bound_image_for_vlm(pil_img, max_side=768) if pil_img is not None else None
            if im_in is not None:
                content.append({"type": "image", "image": im_in})
            content.append({"type": "text", "text": prompt_text})
            msgs = [{"role": "user", "content": content}]
            try:
                chat_txt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            except TypeError:
                chat_txt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            lora_ctx = contextlib.nullcontext() if use_lucia_lora else self.lucia_lora_disabled()
            if use_lucia_lora:
                self.enable_lucia_lora()
            with lora_ctx, self._use_module(vlm):
                inputs = proc(text=[chat_txt], images=[im_in], return_tensors="pt") if im_in is not None else proc(text=[chat_txt], return_tensors="pt")
                inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
                plen = int(inputs["input_ids"].shape[1])
                ac_ctx = torch.autocast("cuda", dtype=vlm_dt) if self.device.type == "cuda" else contextlib.nullcontext()
                with ac_ctx:
                    gen = vlm.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=tok.pad_token_id)
                return proc.batch_decode(gen[:, plen:].cpu(), skip_special_tokens=True)[0].strip()

    def run_stage1_base_caption(self, pil_img: Image.Image) -> str:
        return clean_one_line(self._vlm_generate(BASE_CAPTION_ASK_DETAILED, pil_img=pil_img, use_lucia_lora=False, max_new_tokens=160))

    @torch.no_grad()
    def run_stage2_tagger(self, pil_img: Image.Image, tagger_repo: str, *, hf_token: Optional[str] = None) -> Tuple[str, str, Optional[str]]:
        with self._lock:
            bundle, used_repo, fb_note = self._ensure_tagger(tagger_repo, hf_token=hf_token)
            im_rgb = white_rgb(pil_img)
            if bundle["kind"] == "wd":
                side = max(im_rgb.size)
                sq = Image.new("RGB", (side, side), (255, 255, 255))
                sq.paste(im_rgb, ((side - im_rgb.width) // 2, (side - im_rgb.height) // 2))
                x = bundle["transform"](sq)[[2, 1, 0]].unsqueeze(0)
            else:
                x = bundle["transform"](im_rgb).unsqueeze(0)
            with self._use_module(bundle["model"]):
                no_ac = torch.autocast("cuda", enabled=False) if self.device.type == "cuda" else contextlib.nullcontext()
                with no_ac:
                    probs = torch.sigmoid(bundle["model"](x.to(self.device, dtype=torch.float32)).float())[0].cpu().tolist()
            hits = sorted([(n, p, c) for n, p, c, t in zip(bundle["names"], probs, bundle["cats"], bundle["thresholds"]) if c in _BOORU_KEEP_CATS and p >= t], key=lambda it: (-it[1], it[0]))
            kept = [n for n, _p, _c in hits if booru_keep(n, bundle["precision"].get(n), floor=0.4, keep_clothes=True)]
            return ", ".join(merge_helper_tags("", kept)[:MAX_HELPER_TAGS]), used_repo, fb_note

    def run_stage3_lucia_doc(self, pil_img: Image.Image, helper_caption: str, helper_tags: str, *, depth: str = "medium") -> Tuple[str, str, bool]:
        ask = format_lucia_image_prompt(depth=depth, full=True, helper_caption=helper_caption, helper_tags=helper_tags)
        raw = self._vlm_generate(ask, pil_img=pil_img, use_lucia_lora=True, max_new_tokens=380)
        doc = parse_lucia_document(raw, depth=depth)
        return raw, extract_diffusion_prompt_from_doc(doc, fallback=helper_caption), bool(doc.is_well_formed)

    def expand_prompt_to_scenedoc(self, prompt: str, *, depth: str = "medium") -> Tuple[str, bool]:
        raw = self._vlm_generate(format_lucia_spec_prompt(prompt, depth=depth, full=True), pil_img=None, use_lucia_lora=True, max_new_tokens=360)
        return raw, bool(parse_lucia_document(raw, depth=depth).is_well_formed)

    @torch.no_grad()
    def vae_encode_pil(self, pil_img: Image.Image) -> torch.Tensor:
        with self._lock:
            self.ensure_dit_loaded()
            assert self.mean_128 is not None and self.std_128 is not None
            vae = self._ensure_vae()
            x = torch.from_numpy(np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
            with self._use_module(vae):
                return norm_latents(vae.encode(x.to(device=self.device, dtype=torch.float32)).latent_dist.mean, self.mean_128, self.std_128).cpu()

    @torch.no_grad()
    def vae_decode_latents(self, z_norm: torch.Tensor) -> List[Image.Image]:
        with self._lock:
            self.ensure_dit_loaded()
            assert self.mean_128 is not None and self.std_128 is not None
            vae = self._ensure_vae()
            pils: List[Image.Image] = []
            with self._use_module(vae):
                for i in range(int(z_norm.shape[0])):
                    zb = denorm_latents(z_norm[i : i + 1].to(device=self.device, dtype=torch.float32), self.mean_128, self.std_128)
                    rgb = vae.decode(zb).sample.float().clamp(-1.0, 1.0)
                    pils.append(Image.fromarray(((rgb + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy(), mode="RGB"))
            return pils

    @torch.no_grad()
    def estimate_depth(self, pil_img: Image.Image, out_h: int, out_w: int) -> torch.Tensor:
        with self._lock:
            proc, mod = self._ensure_depth_anything()
            with self._use_module(mod):
                inp = proc(images=[pil_img.convert("RGB")], return_tensors="pt").to(self.device)
                ac = torch.autocast("cuda", dtype=torch.bfloat16) if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else contextlib.nullcontext()
                with ac:
                    pred = mod(**inp).predicted_depth
                d_r = F.interpolate(pred.float().unsqueeze(1), size=(int(out_h), int(out_w)), mode="bilinear", align_corners=False)[0, 0]
                flat = d_r.reshape(-1)
                lo, hi = torch.quantile(flat, 0.02), torch.quantile(flat, 0.98)
                return ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0).cpu()

    @torch.no_grad()
    def sample_latents(self, cond: torch.Tensor, cond_mask: torch.Tensor, tok_owner: Optional[torch.Tensor], uncond: torch.Tensor, uncond_mask: torch.Tensor, **sample_kwargs: Any) -> torch.Tensor:
        with self._lock:
            dit = self.ensure_dit_loaded()
            assert self.phase_bank is not None
            patch_size = int(self.meta.get("latent_patch_size", 2))
            if "batch_size" not in sample_kwargs and self.low_vram:
                sample_kwargs["batch_size"] = 1
            with self._use_module(dit):
                return sample_unified_flow_dit(
                    dit, self.phase_bank, cond, cond_mask, tok_owner, uncond, uncond_mask,
                    autocast_dtype=self.autocast_dtype, patch_size=patch_size, **sample_kwargs,
                )

    @torch.no_grad()
    def run_blind_3d(self, pil_img: Image.Image, width: int, height: int, t_probe: float = 0.02) -> Tuple[Image.Image, Dict[str, torch.Tensor]]:
        with self._lock:
            w, h = snap_resolution(width, height)
            fitted = ImageOps.fit(pil_img.convert("RGB"), (w, h), method=Image.LANCZOS)
            z_norm = self.vae_encode_pil(fitted)
            uncond, umask = self.encode_uncond(" ")
            dit = self.ensure_dit_loaded()
            patch_size = int(self.meta.get("latent_patch_size", 2))
            with self._use_module(dit):
                pred = predict_blind_3d_spine(dit, z_norm, uncond, umask, t_probe=float(t_probe), autocast_dtype=self.autocast_dtype, patch_size=patch_size)
            return fitted, pred

    def bridge_compat_note(self, eff_coop: float, eff_scene_scale: float) -> str:
        if eff_coop <= 0.0:
            return "OFF"
        if self.dit is not None and self.dit.scene_blob_bridge is not None:
            sbb_d = int(self.dit.scene_blob_bridge.scene_dim)
            if eff_scene_scale > 0.0 and self.dit.scene_encoder is not None:
                sc_d = int(self.dit.scene_encoder.config.scene_dim)
                if sbb_d == sc_d:
                    return f"LIVE SceneDoc<->3D ({sbb_d}d, scale={eff_coop:.2f})"
                return f"bypassed (SceneDoc {sc_d}d != bridge {sbb_d}d)"
            if sbb_d == int(self.dit.config.cond_dim):
                return f"LIVE Cond<->3D ({sbb_d}d, scale={eff_coop:.2f})"
            return f"standby (needs SceneDoc {sbb_d}d)"
        return f"{eff_coop:.2f}"

    def status_markdown(self) -> str:
        dev_str, vram_str = str(self.device), "CPU"
        if self.device.type == "cuda":
            try:
                dev_str = f"{self.device} ({torch.cuda.get_device_name(self.device)})"
                vram_str = f"{torch.cuda.memory_allocated(self.device)/1e9:.2f} / {torch.cuda.get_device_properties(self.device).total_memory/1e9:.1f} GB (peak {torch.cuda.max_memory_allocated(self.device)/1e9:.2f} GB)"
            except Exception:
                pass
        if self.dit is None:
            return f"**Status:** Not loaded yet (lazy-loads on first generate or **Load / Switch Checkpoint**) | **Pending:** `{self.pending_spec}` | **Device:** `{dev_str}` | **Offload:** `{'ON' if self.low_vram else 'OFF'}` | **Autocast:** `{self.autocast_dtype}`"
        n_params = sum(p.numel() for p in self.dit.parameters())
        arch_str = f"{self.dit.config.num_layers}L×{self.dit.config.hidden_dim}d/{self.dit.config.num_heads}h"
        organs = []
        if self.dit.imprint3d_encoder is not None:
            imp_d = int(self.dit.imprint3d_config.inner_dim) if self.dit.imprint3d_config else 0
            organs.append(f"CoreImprint3D({imp_d}d)")
        if self.dit.scene_encoder is not None and len(self.dit.scene_conditioners) > 0:
            organs.append(f"SceneDoc({len(self.dit.scene_conditioners)}L/{self.dit.scene_encoder.config.scene_dim}d)")
        if self.dit.cond_bridge is not None:
            organs.append("CondBridge+scene_fusers" if self.dit.cond_bridge.scene_fusers is not None else "CondBridge")
        if self.dit.scene_blob_bridge is not None:
            organs.append(f"SceneBlobBridge({self.dit.scene_blob_bridge.scene_dim}d)")
        fg_vals = [float(b.find_attn.find_gain.detach().float().mean().item()) for b in self.dit.blocks if getattr(b, "find_attn", None) is not None]
        if fg_vals:
            organs.append(f"FIND(gain={np.mean(fg_vals):.2f})")
        aux = []
        if self._vlm is not None:
            aux.append(f"Qwen3.5-2B+LuciaLoRA({self._lora_pairs_attached})")
        if self._vae is not None:
            aux.append("FLUX.2-VAE")
        if self._da_model is not None:
            aux.append("Depth-Anything-V2")
        if self._tagger_repo is not None:
            aux.append(f"Tagger({self._tagger_repo.split('/')[-1]})")
        return (
            f"**Loaded:** `{self.loaded_label}` (`{n_params/1e6:.1f}M` fp32 | `{arch_str}`) | **Organs:** `{', '.join(organs) or 'base trunk'}` | "
            f"**Device:** `{dev_str}` | **VRAM:** `{vram_str}` | **Offload:** `{'ON' if self.low_vram else 'OFF'}` | "
            f"**Autocast:** `{self.autocast_dtype}` (`patch_out+spine=fp32`) | **Aux:** `{', '.join(aux) or 'lazy'}` | "
            f"**Cache:** `{len(self._text_cache)} txt / {len(self._scenedoc_cache)} scene`"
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
    assert gr is not None, "Gradio is not installed. Install with: pip install gradio"
    theme = _make_theme()
    b_kwargs: Dict[str, Any] = {"title": title}
    if _gradio_major_version() < 6:
        if theme is not None:
            b_kwargs["theme"] = theme
        b_kwargs["css"] = _APP_CSS
    blocks = gr.Blocks(**_safe_kwargs(gr.Blocks.__init__, b_kwargs))
    setattr(blocks, "_playground_theme", theme)
    setattr(blocks, "_playground_css", _APP_CSS)
    return blocks


def _launch_blocks(blocks: Any, *, host: str, port: int, share: bool) -> None:
    l_kwargs: Dict[str, Any] = {"server_name": host, "server_port": int(port), "share": bool(share)}
    if _gradio_major_version() >= 6:
        if getattr(blocks, "_playground_theme", None) is not None:
            l_kwargs["theme"] = getattr(blocks, "_playground_theme")
        if getattr(blocks, "_playground_css", None) is not None:
            l_kwargs["css"] = getattr(blocks, "_playground_css")
    blocks.launch(**_safe_kwargs(blocks.launch, l_kwargs))


def _build_layer_3d_controls(*, default_use_clay: bool = True, open_accordion: bool = False) -> List[Any]:
    with gr.Accordion("Layered 3D Undertone Flags & Noise Capacity (16-ch Control)", open=open_accordion):
        gr.Markdown(
            "Toggle individual 3D undertone layers **ON/OFF** and inject seeded **Noise Capacity** (`0.0`=lock, `0.2-0.5`=refine, `1.0`=noise). "
            "*All 6 layers ON (`noise=0.0`) matches `chicken-run-apache` L0/L1/L2 training.*"
        )
        with gr.Row():
            u_depth = gr.Checkbox(label="Use Depth (ch 0)", value=True, scale=1)
            n_depth = gr.Slider(label="Depth Noise", minimum=0.0, maximum=1.0, step=0.05, value=0.0, scale=2)
            u_norm = gr.Checkbox(label="Use Normals (ch 1–3)", value=True, scale=1)
            n_norm = gr.Slider(label="Normals Noise (re-unit)", minimum=0.0, maximum=1.0, step=0.05, value=0.0, scale=2)
        with gr.Row():
            u_mask = gr.Checkbox(label="Use Masks: FG+Surface (ch 6–7)", value=True, scale=1)
            n_mask = gr.Slider(label="Mask Noise", minimum=0.0, maximum=1.0, step=0.05, value=0.0, scale=2)
            u_edge = gr.Checkbox(label="Use Depth Edges/Grads (ch 4–5)", value=True, scale=1)
            n_edge = gr.Slider(label="Edges Noise", minimum=0.0, maximum=1.0, step=0.05, value=0.0, scale=2)
        with gr.Row():
            u_clus = gr.Checkbox(label="Use Cluster IDs & Local 3D (ch 8–14)", value=True, scale=1)
            n_clus = gr.Slider(label="Cluster/Coords Noise", minimum=0.0, maximum=1.0, step=0.05, value=0.0, scale=2)
            u_clay = gr.Checkbox(label="Use 3D Clay Luma (ch 15)", value=bool(default_use_clay), scale=1)
            n_clay = gr.Slider(label="Clay Noise", minimum=0.0, maximum=1.0, step=0.05, value=0.0, scale=2)
    return [u_depth, n_depth, u_norm, n_norm, u_mask, n_mask, u_edge, n_edge, u_clus, n_clus, u_clay, n_clay]


# --------------------------------------------------------------------------- Gradio App Builder

def build_app(
    manager: Optional[ModelManager] = None,
    *,
    initial_preset: Optional[str] = None,
    initial_custom_path: str = "",
    initial_base_repo: str = DEFAULT_OUT_MODEL_REPO,
    live_discover: bool = False,
) -> Any:
    if gr is None:
        raise ImportError("`gradio` is required to build the UI. Install it with `pip install gradio`.")

    active_presets: Dict[str, str] = (
        discover_chicken_run_checkpoints(initial_base_repo)
        if live_discover
        else dict(CHECKPOINT_PRESETS)
    )
    preset_names = list(active_presets.keys())
    default_preset = initial_preset if (initial_preset in active_presets) else preset_names[0]
    default_custom = initial_custom_path or active_presets.get(default_preset, "")
    mgr = manager or ModelManager(base_repo=initial_base_repo, default_spec=default_custom)
    res_choices = list(RESOLUTION_PRESETS.keys())

    def _resolve_active_spec(preset_name: str, custom_path: str) -> Tuple[str, str]:
        if preset_name == CUSTOM_PRESET_LABEL or preset_name not in active_presets:
            spec_s = (custom_path or "").strip() or mgr.base_repo
            return spec_s, spec_s
        return active_presets[preset_name], preset_name

    def _make_const_fn(val: str) -> Callable[[], str]:
        return lambda: val

    def _make_flagship_fn(p_txt: str, d_txt: str) -> Callable[[], Tuple[str, str]]:
        return lambda: (p_txt, d_txt)

    def on_refresh_checkpoints(base_repo: str, hf_token: str):
        target_repo = (base_repo or DEFAULT_CHICKEN_RUN_REPO).strip() or DEFAULT_CHICKEN_RUN_REPO
        discovered = discover_chicken_run_checkpoints(target_repo, hf_token=(hf_token or None))
        active_presets.clear()
        active_presets.update(discovered)
        new_names = list(active_presets.keys())
        top_name = new_names[0]
        top_spec = active_presets[top_name]
        if mgr.dit is None and top_spec:
            mgr.pending_spec = top_spec
        dd_upd = gr.update(choices=new_names, value=top_name) if hasattr(gr, "update") else top_name
        return (
            dd_upd,
            top_spec,
            f"{mgr.status_markdown()}  \n*Refreshed `{target_repo}`: found `{len(new_names) - 1}` checkpoints — top pick: `{top_name}`*",
        )

    def on_preset_change(preset_name: str, cur_custom: str):
        val = cur_custom if preset_name == CUSTOM_PRESET_LABEL else active_presets.get(preset_name, cur_custom)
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
        return f"{mgr.load_checkpoint(spec_s, base_repo=base_repo, label=label_s)}  \n*Loaded in {time.monotonic() - t0:.1f}s*"

    def on_toggle_low_vram(low_vram: bool):
        mgr.set_low_vram(low_vram)
        return mgr.status_markdown()

    def on_change_autocast(ac_dtype: str):
        mgr.set_autocast_dtype(ac_dtype)
        return mgr.status_markdown()

    def on_clear_cache():
        return f"{mgr.status_markdown()}  \n*{mgr.clear_prompt_cache()}*"

    def on_res_preset_change(preset_name: str, cur_w: Any, cur_h: Any, cur_shift: float, auto_shift: bool):
        w, h = resolve_resolution_from_preset(preset_name, cur_w, cur_h)
        return w, h, resolve_flow_shift(w, h, cur_shift, auto_shift)

    def on_wh_or_autoshift_change(w: Any, h: Any, cur_shift: float, auto_shift: bool):
        w_s, h_s = snap_resolution(w, h)
        return resolve_flow_shift(w_s, h_s, cur_shift, auto_shift)

    def on_photo_mode_change(mode: str):
        return 0.0 if mode.startswith("Level 0") else (0.45 if mode.startswith("Level 1") else 0.72)

    def on_send_t1_to_t4(gallery: Any):
        im = _extract_first_gallery_pil(gallery)
        if im is None:
            raise gr.Error("Generate an image on Tab 1 first.")
        return im, "*Received Tab 1 image! Ready to Probe Native 3D Spine, Introspect, or Generate.*"

    def on_send_stage3_to_t1(stage3_prompt: str, stage3_scenedoc: str):
        p, s = (stage3_prompt or "").strip(), (stage3_scenedoc or "").strip()
        if not p and not s:
            raise gr.Error("Run Introspect (Stage 3) first.")
        live = mgr.has_live_scenedoc()
        next_mode = "Dual: English + SceneDoc" if (live and s) else "Plain English Bare"
        return p, s, next_mode, f"*Sent Stage 3 Lucia Prompt & SceneDoc -> Tab 1 (`{next_mode}`).*"

    def on_clear_introspect():
        return "", "", "", "", "", "*Cleared cached Stage 1 / 2 / 3 introspect outputs.*"

    # ---- Tab 1 Handlers ----
    def run_expand_scenedoc(prompt: str, depth: str):
        if not (prompt or "").strip():
            raise gr.Error("Enter a prompt first.")
        t0 = time.monotonic()
        raw_doc, wf = mgr.expand_prompt_to_scenedoc(prompt, depth=str(depth or "medium"))
        n_sec = len(parse_lucia_document(raw_doc, depth=str(depth or "medium")).sections(include_unknown=False))
        next_mode = "Dual: English + SceneDoc" if mgr.has_live_scenedoc() else "Plain English Bare"
        return (
            raw_doc,
            next_mode,
            f"**Expanded SceneDoc** (`{n_sec}` sections, `well_formed={wf}`, `{time.monotonic()-t0:.2f}s`, mode=`{next_mode}`)",
            mgr.status_markdown(),
        )

    def run_t2i(
        prompt: str, cond_mode: str, scene_scale: float, cb_scale: float, scenedoc_text: str,
        use_custom_neg: bool, neg_prompt: str, res_preset: str, width: int, height: int,
        steps: int, sampler: str, enable_cfg: bool, cfg_scale: float, flow_shift: float, auto_shift: bool,
        seed: int, randomize_seed: bool, batch_count: int, progress=gr.Progress(track_tqdm=False),
    ):
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        eff_shift = resolve_flow_shift(w, h, flow_shift, auto_shift)
        eff_neg = neg_prompt if use_custom_neg else " "
        n_batch = max(1, min(4, int(batch_count)))
        base_seed = resolve_seed(seed, randomize_seed)
        seeds = [base_seed + i for i in range(n_batch)]
        mgr.ensure_dit_loaded()

        mode_str = str(cond_mode or DEFAULT_COND_MODE)
        sdoc_clean = (scenedoc_text or "").strip()
        uncond, umask = mgr.encode_uncond(eff_neg)

        if mode_str == "SceneDoc ONLY":
            if not sdoc_clean:
                raise gr.Error("SceneDoc ONLY mode requires a SceneDoc — pick a Flagship Preset, type a SceneDoc, or click 'Expand Prompt → SceneDoc'.")
            # Exact training parity (`train_chicken_run_apache_ddp.py` lines 458-460 & 1022-1028):
            # primary text stream receives pure uncond `" "` while LuciaSceneDocumentEncoder drives conditioning!
            cond, cmask = mgr.encode_uncond(" ")
            owner = torch.zeros_like(cmask, dtype=torch.long)
            scene_bundle, n_sec, sc_hit = mgr.encode_scenedoc_bundle(sdoc_clean)
            eff_sc = float(scene_scale) if float(scene_scale) > 0.0 else 1.0
            sc_info = f"SceneDoc ONLY ({n_sec} sections, scale={eff_sc:.2f}, cache={'HIT' if sc_hit else 'MISS'})"
        elif mode_str == "Plain English Bare":
            cond, cmask, owner = mgr.encode_prompt(prompt, ())
            scene_bundle, eff_sc, sc_info = None, 0.0, "OFF (Plain English Bare)"
        else:
            cond, cmask, owner = mgr.encode_prompt(prompt, ())
            scene_bundle, eff_sc, sc_info = None, 0.0, "OFF (SceneDoc box empty)"
            if sdoc_clean and float(scene_scale) > 0.0:
                scene_bundle, n_sec, sc_hit = mgr.encode_scenedoc_bundle(sdoc_clean)
                eff_sc = float(scene_scale)
                sc_info = f"Dual Eng+SceneDoc ({n_sec} sections, scale={eff_sc:.2f}, cache={'HIT' if sc_hit else 'MISS'})"

        z = mgr.sample_latents(
            cond.expand(n_batch, -1, -1), cmask.expand(n_batch, -1), owner.expand(n_batch, -1), uncond, umask,
            lat_h=h // 8, lat_w=w // 8, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False,
            scene_bundle=scene_bundle, scene_scale=eff_sc, cond_bridge_scale=float(cb_scale),
            steps=int(steps), sampler=sampler, enable_cfg=bool(enable_cfg), cfg_scale=float(cfg_scale), shift=eff_shift, seeds=seeds,
        )
        pils = mgr.vae_decode_latents(z)
        sharps = [compute_laplacian_sharpness(im) for im in pils]
        cfg_txt = f"{float(cfg_scale):.2f}" if enable_cfg else "OFF (1.0)"
        meta = f"**Seeds:** `{seeds}` | **Res:** `{w}x{h}` | **Shift:** `{eff_shift:.2f}` | **Sampler:** `{sampler}` (`{int(steps)}`) | **CFG:** `{cfg_txt}` | **Cond:** `{sc_info}` | **Wall:** `{time.monotonic()-t0:.2f}s` | **Sharpness:** `{np.mean(sharps):.6f}`"
        return [(im, f"seed={s} | {w}x{h} | sharp={sh:.5f}") for im, s, sh in zip(pils, seeds, sharps)], meta, mgr.status_markdown()

    # ---- Tab 2 Handlers ----
    def _collect_blobs(*args) -> List[BlobSpec]:
        return [
            BlobSpec(
                enabled=bool(args[i * 10 + 0]), description=str(args[i * 10 + 1] or ""), shape=str(args[i * 10 + 2] or "ellipsoid"),
                center_x=float(args[i * 10 + 3]), center_y=float(args[i * 10 + 4]), radius_x=float(args[i * 10 + 5]), radius_y=float(args[i * 10 + 6]),
                depth=float(args[i * 10 + 7]), thickness=float(args[i * 10 + 8]), angle_deg=float(args[i * 10 + 9]),
            )
            for i in range(3)
        ]

    def preview_3d_blobs(res_preset: str, width: int, height: int, optics_text: str, caption_text: str, *blob_args):
        w, h = snap_resolution(width, height)
        bundle, prompt, spans, blob_labels = build_blob_scene_bundle(_collect_blobs(*blob_args), width=w, height=h, optics_text=optics_text, caption_text=caption_text)
        preview = clay_and_clusters_to_pil(bundle, blob_labels=blob_labels, max_side=448)
        span_desc = ", ".join(f"cluster#{cid}='{prompt[a:b]}'" for cid, a, b in spans) or "(none)"
        return preview, f"**Prompt:** `{prompt}`  \n**Bound Spans:** `{span_desc}` | **Canvas:** `{w}x{h}`"

    def _run_3d_scene(
        do_swap: bool, res_preset: str, width: int, height: int, optics_text: str, caption_text: str,
        enable_i3d: bool, i3d_scale: float, looseness: float, enable_bridge: bool, coop_scale: float,
        enable_find: bool, find_gain_override: float, steps: int, sampler: str, enable_cfg: bool,
        cfg_scale: float, flow_shift: float, auto_shift: bool, seed: int, randomize_seed: bool, *tail_args,
    ):
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        eff_shift, eff_seed = resolve_flow_shift(w, h, flow_shift, auto_shift), resolve_seed(seed, randomize_seed)
        blobs = _collect_blobs(*tail_args[:30])
        layer_cfg = parse_layer_3d_args(tail_args[30:42])
        bundle, prompt, spans, blob_labels = build_blob_scene_bundle(blobs, width=w, height=h, optics_text=optics_text, caption_text=caption_text)
        u_comp = compose_layered_undertone(bundle.undertone, layer_cfg, seed=eff_seed)
        vis_b = BlobUndertoneBundle(u_comp, bundle.cluster_map, bundle.token_cluster_map, bundle.surviving_clusters, bundle.pruned_object_ids)
        preview = clay_and_clusters_to_pil(vis_b, blob_labels=blob_labels, max_side=448)
        if do_swap and len(blob_labels) < 2:
            raise gr.Error("Causal Swap A|B vs B|A requires at least 2 enabled visible 3D blobs!")
        mgr.ensure_dit_loaded()
        cond_ab, cmask_ab, own_ab = mgr.encode_prompt(prompt, spans)
        uncond, umask = mgr.encode_uncond(" ")
        eff_i3d = float(i3d_scale) if (enable_i3d and layer_cfg.any_active()) else 0.0
        eff_coop = float(coop_scale) if (enable_bridge and eff_i3d > 0.0) else 0.0
        eff_find = bool(enable_find and eff_i3d > 0.0)
        if do_swap:
            c_a, lbl_a = blob_labels[0]
            c_b, lbl_b = blob_labels[1]
            own_ba = swap_token_owners(own_ab, c_a, c_b)
            z = mgr.sample_latents(
                torch.cat([cond_ab, cond_ab.clone()], 0), torch.cat([cmask_ab, cmask_ab.clone()], 0), torch.cat([own_ab, own_ba], 0), uncond, umask,
                lat_h=h // 8, lat_w=w // 8, undertone=u_comp.unsqueeze(0), cluster_map=bundle.token_cluster_map.unsqueeze(0),
                looseness=float(looseness), imprint3d_scale=eff_i3d, coop_scale=eff_coop, find_enabled=eff_find, find_gain_override=float(find_gain_override),
                steps=int(steps), sampler=sampler, enable_cfg=bool(enable_cfg), cfg_scale=float(cfg_scale), shift=eff_shift, seeds=[eff_seed, eff_seed],
            )
            pils = mgr.vae_decode_latents(z)
            gal = [(pils[0], f"A|B: #{c_a}={lbl_a} / #{c_b}={lbl_b}"), (pils[1], f"B|A: #{c_a}={lbl_b} / #{c_b}={lbl_a}"), (preview, "Layered 3D")]
            return preview, gal, f"**BIT-IDENTICAL TEXT** | **Layers:** `{layer_cfg.summary()}` | **Wall:** `{time.monotonic()-t0:.2f}s`", mgr.status_markdown()
        z = mgr.sample_latents(
            cond_ab, cmask_ab, own_ab, uncond, umask,
            lat_h=h // 8, lat_w=w // 8, undertone=u_comp.unsqueeze(0), cluster_map=bundle.token_cluster_map.unsqueeze(0),
            looseness=float(looseness), imprint3d_scale=eff_i3d, coop_scale=eff_coop, find_enabled=eff_find, find_gain_override=float(find_gain_override),
            steps=int(steps), sampler=sampler, enable_cfg=bool(enable_cfg), cfg_scale=float(cfg_scale), shift=eff_shift, seeds=[eff_seed],
        )
        pils = mgr.vae_decode_latents(z)
        return preview, [(pils[0], f"3D Scene | seed={eff_seed}"), (preview, "Layered 3D")], f"**Layers:** `{layer_cfg.summary()}` | **Wall:** `{time.monotonic()-t0:.2f}s`", mgr.status_markdown()

    def run_3d_generate(*args):
        return _run_3d_scene(False, *args)

    def run_3d_causal_swap(*args):
        return _run_3d_scene(True, *args)

    # ---- Tab 3 Handlers ----
    def _extract_photo_bundle(pil_img: Image.Image, depth_source: str, mode: str, sigma: float, policy: str, max_blobs: int, width: int, height: int, seed: int, layer_cfg: Layer3DConfig):
        w, h = snap_resolution(width, height)
        fitted = ImageOps.fit(pil_img.convert("RGB"), (w, h), method=Image.LANCZOS)
        lat_h, lat_w = h // 8, w // 8
        if str(depth_source or "").startswith("Native"):
            _, pred = mgr.run_blind_3d(fitted, w, h, t_probe=0.02)
            depth_inv, normals_cam, fg_prob = pred["depth_inv"][0, 0], pred["normals_cam"][0], pred["fg_mask_prob"][0, 0]
            if mode.startswith("Level 2"):
                bundle, _ = fit_primitive_blobs_from_masks_and_depth(depth_inv, None, out_h=lat_h, out_w=lat_w, patch_size=2, max_instances=int(max_blobs), shape_policy=str(policy), seed=int(seed))
                u_in = bundle.undertone
            else:
                bundle = undertone_from_blind_3d_spine(depth_inv, normals_cam, fg_prob, out_h=lat_h, out_w=lat_w, patch_size=2)
                u_in = coarsen_undertone_to_soft_blob(bundle.undertone, sigma=float(sigma)) if mode.startswith("Level 1") else bundle.undertone
        else:
            depth_inv = mgr.estimate_depth(fitted, out_h=lat_h, out_w=lat_w)
            if mode.startswith("Level 2"):
                bundle, _ = fit_primitive_blobs_from_masks_and_depth(depth_inv, None, out_h=lat_h, out_w=lat_w, patch_size=2, max_instances=int(max_blobs), shape_policy=str(policy), seed=int(seed))
                u_in = bundle.undertone
            else:
                bundle = extract_undertone_from_real_image(depth_inv, out_h=lat_h, out_w=lat_w, patch_size=2)
                u_in = coarsen_undertone_to_soft_blob(bundle.undertone, sigma=float(sigma)) if mode.startswith("Level 1") else bundle.undertone
        return fitted, depth_inv, bundle, compose_layered_undertone(u_in, layer_cfg, seed=seed)

    def run_photo_preview(img, depth_source, mode, sigma, policy, max_blobs, res_preset, width, height, seed, *layer_args):
        if img is None:
            raise gr.Error("Upload a source image first.")
        layer_cfg = parse_layer_3d_args(layer_args[:12])
        w, h = snap_resolution(width, height)
        _, depth_inv, bundle, u_in = _extract_photo_bundle(img, depth_source, mode, sigma, policy, max_blobs, w, h, resolve_seed(seed, False), layer_cfg)
        clay_im = clay_and_clusters_to_pil(BlobUndertoneBundle(u_in, bundle.cluster_map, bundle.token_cluster_map, bundle.surviving_clusters, bundle.pruned_object_ids), max_side=448)
        return [(depth_to_pil(depth_inv, target_size=clay_im.size), f"{depth_source} Depth"), (clay_im, f"{mode}")], f"**Layers:** `{layer_cfg.summary()}`", mgr.status_markdown()

    def run_photo_reskin(hf_token, img, depth_source, mode, sigma, policy, max_blobs, prompt, introspect_on, tagger_repo, use_scene, scene_scale, cb_scale, scenedoc_text, use_custom_neg, neg_prompt, looseness, i3d_scale, enable_bridge, coop_scale, res_preset, width, height, steps, sampler, enable_cfg, cfg_scale, flow_shift, auto_shift, seed, randomize_seed, *layer_args):
        if img is None:
            raise gr.Error("Upload a source image first.")
        t0 = time.monotonic()
        layer_cfg = parse_layer_3d_args(layer_args[:12])
        w, h = snap_resolution(width, height)
        eff_shift, eff_seed = resolve_flow_shift(w, h, flow_shift, auto_shift), resolve_seed(seed, randomize_seed)
        eff_prompt, eff_scenedoc, eff_use_scene = (prompt or "").strip(), (scenedoc_text or "").strip(), bool(use_scene)
        if bool(introspect_on) and not eff_scenedoc:
            s1 = mgr.run_stage1_base_caption(img)
            s2_tags, _, _ = mgr.run_stage2_tagger(img, tagger_repo, hf_token=(hf_token or None))
            eff_scenedoc, s3_prm, _ = mgr.run_stage3_lucia_doc(img, s1, s2_tags)
            if not eff_prompt:
                eff_prompt = s3_prm
            if mgr.has_live_scenedoc():
                eff_use_scene = True
        fitted, depth_inv, bundle, u_in = _extract_photo_bundle(img, depth_source, mode, sigma, policy, max_blobs, w, h, eff_seed, layer_cfg)
        clay_im = clay_and_clusters_to_pil(BlobUndertoneBundle(u_in, bundle.cluster_map, bundle.token_cluster_map, bundle.surviving_clusters, bundle.pruned_object_ids), max_side=448)
        cond, cmask, owner = mgr.encode_prompt(eff_prompt, ())
        uncond, umask = mgr.encode_uncond(neg_prompt if use_custom_neg else " ")
        sc_b, eff_sc, sc_info = None, 0.0, "OFF"
        if eff_use_scene and float(scene_scale) > 0.0 and eff_scenedoc:
            sc_b, n_sec, _ = mgr.encode_scenedoc_bundle(eff_scenedoc)
            eff_sc = float(scene_scale)
            sc_info = f"ON ({n_sec} sections, scale={eff_sc:.2f})"
        eff_i3d = float(i3d_scale) if layer_cfg.any_active() else 0.0
        eff_coop = float(coop_scale) if (enable_bridge and eff_i3d > 0.0) else 0.0
        bridge_note = mgr.bridge_compat_note(eff_coop, eff_sc)
        z = mgr.sample_latents(
            cond, cmask, owner, uncond, umask,
            lat_h=h // 8, lat_w=w // 8, undertone=u_in.unsqueeze(0), cluster_map=bundle.token_cluster_map.unsqueeze(0),
            looseness=float(looseness), imprint3d_scale=eff_i3d, coop_scale=eff_coop,
            find_enabled=False, scene_bundle=sc_b, scene_scale=eff_sc, cond_bridge_scale=float(cb_scale),
            steps=int(steps), sampler=sampler, enable_cfg=bool(enable_cfg), cfg_scale=float(cfg_scale), shift=eff_shift, seeds=[eff_seed],
        )
        out_im = mgr.vae_decode_latents(z)[0]
        prev_gal = [(depth_to_pil(depth_inv, target_size=clay_im.size), f"{depth_source} Depth"), (clay_im, mode)]
        return prev_gal, [(out_im, f"Reskinned ({w}x{h})"), (fitted, "Source")], eff_prompt, eff_scenedoc, eff_use_scene, f"**Layers:** `{layer_cfg.summary()}` | **Scene:** `{sc_info}` | **Bridge:** `{bridge_note}` | **Wall:** `{time.monotonic()-t0:.2f}s`", mgr.status_markdown()

    # ---- Tab 4 Handlers ----
    def run_blind_3d_probe(img, res_preset, width, height, t_probe):
        if img is None:
            raise gr.Error("Upload or send an image into Tab 4 first.")
        t0 = time.monotonic()
        w, h = snap_resolution(width, height)
        fitted, pred = mgr.run_blind_3d(img, w, h, t_probe=float(t_probe))
        d_t, n_t, fg_t = pred["depth_inv"][0, 0], pred["normals_cam"][0], pred["fg_mask_prob"][0, 0]
        state = pack_spine_state(d_t, n_t, fg_t, width=w, height=h, t_probe=float(t_probe), img_digest=_image_digest(img), ckpt_spec=mgr.loaded_spec or mgr.pending_spec)
        return fitted, depth_to_pil(d_t, target_size=(w, h)), normals_to_pil(n_t, target_size=(w, h)), mask_to_pil(fg_t, target_size=(w, h)), state, f"**Cached Native 3D Spine** (`{w}x{h}`, `t={float(t_probe):.2f}`, `{time.monotonic()-t0:.2f}s`)", mgr.status_markdown()

    def run_introspect_full(hf_token, img, tagger_repo, lucia_depth):
        if img is None:
            raise gr.Error("Upload or send an image into Tab 4 first.")
        t0 = time.monotonic()
        s1 = mgr.run_stage1_base_caption(img)
        s2_tags, used_repo, fb_note = mgr.run_stage2_tagger(img, tagger_repo, hf_token=(hf_token or None))
        s2_fused = format_fused_context(s1, s2_tags)
        s3_doc, s3_prm, wf = mgr.run_stage3_lucia_doc(img, s1, s2_tags, depth=str(lucia_depth or "medium"))
        live_sc = mgr.has_live_scenedoc()
        fb_tail = f"  \n> **Tagger note:** {fb_note}" if fb_note else ""
        return s1, s2_tags, s2_fused, s3_doc, s3_prm, s3_prm, live_sc, f"**Introspect Complete** (`{time.monotonic()-t0:.2f}s`, `{used_repo}`, `well_formed={wf}`, Scene Inference=`{'ON' if live_sc else 'OFF'}`){fb_tail}", mgr.status_markdown()

    def run_introspect_stage3_only(img, s1, s2_tags, s2_fused, lucia_depth):
        if img is None:
            raise gr.Error("Upload or send an image into Tab 4 first.")
        t0 = time.monotonic()
        c, t = parse_fused_context(s2_fused, fallback_caption=s1, fallback_tags=s2_tags)
        s3_doc, s3_prm, wf = mgr.run_stage3_lucia_doc(img, c, t, depth=str(lucia_depth or "medium"))
        live_sc = mgr.has_live_scenedoc()
        return format_fused_context(c, t), s3_doc, s3_prm, s3_prm, live_sc, f"**Stage 3 Re-run Complete** (`{time.monotonic()-t0:.2f}s`, `well_formed={wf}`, Scene Inference=`{'ON' if live_sc else 'OFF'}`)", mgr.status_markdown()

    def run_tab4_generate(hf_token, img, res_preset, width, height, t_probe, spine_state, introspect_on, tagger_repo, lucia_depth, s1, s2_tags, s2_fused, s3_doc, s3_prm, gen_prompt, use_scene, scene_scale, cb_scale, use_custom_neg, neg_prompt, looseness, i3d_scale, enable_bridge, coop_scale, steps, sampler, enable_cfg, cfg_scale, flow_shift, auto_shift, seed, randomize_seed, *layer_args):
        if img is None and spine_state is None:
            raise gr.Error("Upload/send an image or probe Native 3D Spine first.")
        t0 = time.monotonic()
        layer_cfg = parse_layer_3d_args(layer_args[:12])
        w, h = snap_resolution(width, height)
        eff_shift, eff_seed = resolve_flow_shift(w, h, flow_shift, auto_shift), resolve_seed(seed, randomize_seed)
        fitted = ImageOps.fit(img.convert("RGB"), (w, h), method=Image.LANCZOS) if img is not None else None
        cur_dig = _image_digest(img) if img is not None else (spine_state.get("img_digest", "") if spine_state else "")
        cur_spec = mgr.loaded_spec or mgr.pending_spec
        can_reuse = isinstance(spine_state, dict) and "npz_b64" in spine_state and int(spine_state.get("width", -1)) == w and int(spine_state.get("height", -1)) == h and abs(float(spine_state.get("t_probe", -1)) - float(t_probe)) < 1e-3 and str(spine_state.get("ckpt_spec", "")) == cur_spec and (img is None or str(spine_state.get("img_digest", "")) == cur_dig)
        if can_reuse:
            d_t, n_t, fg_t = unpack_spine_state(spine_state)  # type: ignore[arg-type]
            out_state, spine_note = spine_state, "REUSED cached 3D Spine"
        else:
            assert fitted is not None
            _, pred = mgr.run_blind_3d(fitted, w, h, t_probe=float(t_probe))
            d_t, n_t, fg_t = pred["depth_inv"][0, 0], pred["normals_cam"][0], pred["fg_mask_prob"][0, 0]
            out_state = pack_spine_state(d_t, n_t, fg_t, width=w, height=h, t_probe=float(t_probe), img_digest=cur_dig, ckpt_spec=cur_spec)
            spine_note = "FRESH Blind 3D Probe"
        s1_o, s2t_o, s2f_o, s3d_o, s3p_o = (s1 or "").strip(), (s2_tags or "").strip(), (s2_fused or "").strip(), (s3_doc or "").strip(), (s3_prm or "").strip()
        eff_prompt, eff_use_scene, i_status = (gen_prompt or "").strip(), bool(use_scene), "*Introspect OFF.*"
        if bool(introspect_on):
            if s3d_o:
                if not eff_prompt:
                    eff_prompt = s3p_o or extract_diffusion_prompt_from_doc(parse_lucia_document(s3d_o))
                i_status = "*Reused populated Stage 3 Prompt & SceneDoc.*"
            else:
                if img is None:
                    raise gr.Error("Image required for auto-introspect.")
                if not s1_o:
                    s1_o = mgr.run_stage1_base_caption(img)
                if not s2t_o:
                    s2t_o, _, _ = mgr.run_stage2_tagger(img, tagger_repo, hf_token=(hf_token or None))
                c_eff, t_eff = parse_fused_context(s2f_o, fallback_caption=s1_o, fallback_tags=s2t_o)
                s2f_o = format_fused_context(c_eff, t_eff)
                s3d_o, s3p_o, wf = mgr.run_stage3_lucia_doc(img, c_eff, t_eff, depth=str(lucia_depth or "medium"))
                if not eff_prompt:
                    eff_prompt = s3p_o
                if mgr.has_live_scenedoc():
                    eff_use_scene = True
                i_status = f"**Auto-Introspect Ran** (`well_formed={wf}`) — *Stage 1/2/3 boxes populated for reuse.*"
        if not eff_prompt:
            eff_prompt = s3p_o or s1_o or "crisp natural photograph, realistic textures"
        bundle = undertone_from_blind_3d_spine(d_t, n_t, fg_t, out_h=h // 8, out_w=w // 8, patch_size=2)
        u_comp = compose_layered_undertone(bundle.undertone, layer_cfg, seed=eff_seed)
        vis = clay_and_clusters_to_pil(BlobUndertoneBundle(u_comp, bundle.cluster_map, bundle.token_cluster_map, bundle.surviving_clusters, bundle.pruned_object_ids), max_side=448)
        cond, cmask, owner = mgr.encode_prompt(eff_prompt, ())
        uncond, umask = mgr.encode_uncond(neg_prompt if use_custom_neg else " ")
        sc_b, eff_sc, sc_info = None, 0.0, "OFF"
        if eff_use_scene and float(scene_scale) > 0.0 and s3d_o:
            sc_b, n_sec, _ = mgr.encode_scenedoc_bundle(s3d_o)
            eff_sc = float(scene_scale)
            sc_info = f"ON ({n_sec} sections, scale={eff_sc:.2f})"
        eff_i3d = float(i3d_scale) if layer_cfg.any_active() else 0.0
        eff_coop = float(coop_scale) if (enable_bridge and eff_i3d > 0.0) else 0.0
        bridge_note = mgr.bridge_compat_note(eff_coop, eff_sc)
        z = mgr.sample_latents(
            cond, cmask, owner, uncond, umask,
            lat_h=h // 8, lat_w=w // 8, undertone=u_comp.unsqueeze(0), cluster_map=bundle.token_cluster_map.unsqueeze(0),
            looseness=float(looseness), imprint3d_scale=eff_i3d, coop_scale=eff_coop,
            find_enabled=False, scene_bundle=sc_b, scene_scale=eff_sc, cond_bridge_scale=float(cb_scale),
            steps=int(steps), sampler=sampler, enable_cfg=bool(enable_cfg), cfg_scale=float(cfg_scale), shift=eff_shift, seeds=[eff_seed],
        )
        out_im = mgr.vae_decode_latents(z)[0]
        gal = [(out_im, f"Native 3D Gen ({w}x{h} | seed={eff_seed})"), (vis, "Active 16-ch Layers")]
        if fitted is not None:
            gal.append((fitted, "Source"))
        meta = f"**Spine:** `{spine_note}` | **Layers:** `{layer_cfg.summary()}` | **Scene:** `{sc_info}` | **Bridge:** `{bridge_note}` | **Wall:** `{time.monotonic()-t0:.2f}s`"
        return fitted, depth_to_pil(d_t, target_size=(w, h)), normals_to_pil(n_t, target_size=(w, h)), mask_to_pil(fg_t, target_size=(w, h)), out_state, s1_o, s2t_o, s2f_o, s3d_o, s3p_o, eff_prompt, eff_use_scene, i_status, gal, meta, mgr.status_markdown()

    # ---- Layout ----
    blocks = _create_blocks("chicken-run-apache 706M — Native 768px Full-Organ Studio")
    with blocks:
        gr.Markdown(
            "# `chicken-run-apache` (706M Option C) — Native 768px Full-Organ Studio\n"
            "Clean-room **`Apache-2.0`** `UnifiedFlowDiT` (`24L × 1024d`, `16h`, `imp_dim=512`) from "
            "`AbstractPhil/lucia-diffusion-chicken-run` with **live 5-facet `SceneDoc`** (`Plain English Bare` / `SceneDoc ONLY` / `Dual`), "
            "**CoreImprint3D + `1024d <-> 512d` SceneBlobBridge**, **Native Blind 3D Spine**, **3-Stage `introspect`**, "
            "native multi-aspect **`768px`** + experimental **`1024px`** headroom, and dynamic HF checkpoint discovery."
        )
        with gr.Group():
            with gr.Row():
                ckpt_preset = gr.Dropdown(label="Checkpoint Preset (Auto-ranked latest Stage 768 -> 512 -> 256 -> Legacy)", choices=preset_names, value=default_preset, scale=4)
                refresh_btn = gr.Button("Refresh Checkpoints", variant="secondary", scale=1)
                ckpt_custom = gr.Textbox(label="Checkpoint Path / HF Spec", value=default_custom, scale=4)
                load_btn = gr.Button("Load / Switch Checkpoint", variant="primary", scale=1)
            with gr.Row():
                base_repo_box = gr.Textbox(label="Model / Config Repo", value=initial_base_repo, scale=3)
                ac_dtype_dd = gr.Dropdown(label="Autocast Dtype", choices=["bf16", "fp16", "fp32"], value=mgr.autocast_dtype, scale=1)
                low_vram_cb = gr.Checkbox(label="Low-VRAM Offload", value=mgr.low_vram, scale=1)
                clear_cache_btn = gr.Button("Clear Prompt/Scene Cache", variant="secondary", scale=1)
            with gr.Accordion("Optional HF Token (for gated animetimm taggers)", open=False):
                hf_token_box = gr.Textbox(label="HF Token (optional)", value="", type="password")
            status_md = gr.Markdown(value=mgr.status_markdown(), elem_classes=["status-bar"])

        refresh_btn.click(fn=on_refresh_checkpoints, inputs=[base_repo_box, hf_token_box], outputs=[ckpt_preset, ckpt_custom, status_md])
        ckpt_preset.change(fn=on_preset_change, inputs=[ckpt_preset, ckpt_custom], outputs=[ckpt_custom, status_md])
        ckpt_custom.change(fn=on_custom_path_change, inputs=[ckpt_custom], outputs=[status_md])
        base_repo_box.change(fn=on_base_repo_change, inputs=[base_repo_box], outputs=[])
        load_btn.click(fn=on_load_checkpoint, inputs=[ckpt_preset, ckpt_custom, base_repo_box, low_vram_cb, ac_dtype_dd], outputs=[status_md])
        low_vram_cb.change(fn=on_toggle_low_vram, inputs=[low_vram_cb], outputs=[status_md])
        ac_dtype_dd.change(fn=on_change_autocast, inputs=[ac_dtype_dd], outputs=[status_md])
        clear_cache_btn.click(fn=on_clear_cache, inputs=[], outputs=[status_md])

        with gr.Tabs():
            with gr.Tab("1. Text-to-Image + Live 5-Facet SceneDoc"):
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("**1-Click Flagship Showcase Presets** *(populates BOTH Plain English & 5-Facet SceneDoc)*")
                        with gr.Row():
                            t1_preset_btns: List[Tuple[Any, str, str]] = []
                            for item in FLAGSHIP_SHOWCASE_PROMPTS[:3]:
                                t1_preset_btns.append((gr.Button(item["label"], variant="secondary"), item["prompt"], item["doc_text"]))
                        with gr.Row():
                            for item in FLAGSHIP_SHOWCASE_PROMPTS[3:]:
                                t1_preset_btns.append((gr.Button(item["label"], variant="secondary"), item["prompt"], item["doc_text"]))

                        t1_prompt = gr.Textbox(label="Plain English Prompt", lines=4, value=PROMPT_PRESETS[DEFAULT_SHOWCASE_LABEL])
                        t1_cond_mode = gr.Radio(label="Conditioning Mode", choices=list(COND_MODES), value=DEFAULT_COND_MODE)

                        with gr.Accordion("Lucia 5-Facet SceneDoc (see/form/place/light/colour/mood/check)", open=True):
                            with gr.Row():
                                t1_scene_scale = gr.Slider(label="Scene Scale (1.0 = chicken-run-apache native)", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                                t1_cb_scale = gr.Slider(label="Cond Bridge Scale", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                            with gr.Row():
                                t1_expand_depth = gr.Dropdown(label="Expansion Depth", choices=list(LUCIA_DEPTH_CHOICES), value="medium")
                                t1_expand_btn = gr.Button("Expand Prompt → SceneDoc (Lucia 2B Text-Only)", variant="secondary")
                            t1_scenedoc = gr.Textbox(label="SceneDoc (editable)", lines=7, value=SCENEDOC_PRESETS[DEFAULT_SHOWCASE_LABEL])

                        for btn, p_txt, d_txt in t1_preset_btns:
                            btn.click(fn=_make_flagship_fn(p_txt, d_txt), inputs=[], outputs=[t1_prompt, t1_scenedoc])

                        t1_use_neg = gr.Checkbox(label="Use custom negative prompt (unchecked = exact training uncond ' ')", value=False)
                        t1_neg = gr.Textbox(label="Negative Prompt", value=" ", lines=1)
                        with gr.Row():
                            t1_res = gr.Dropdown(label="Resolution Preset", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t1_w = gr.Slider(label="Width (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_WIDTH, scale=2)
                            t1_h = gr.Slider(label="Height (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_HEIGHT, scale=2)
                        with gr.Row():
                            t1_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t1_sampler = gr.Radio(label="ODE Sampler", choices=SAMPLER_CHOICES, value="midpoint")
                        with gr.Row():
                            t1_cfg_on = gr.Checkbox(label="Enable CFG", value=True)
                            t1_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0)
                            t1_auto_shift = gr.Checkbox(label="Auto-Shift (1.5/2.5/3.1/3.5)", value=True)
                            t1_shift = gr.Slider(label="Flow Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1)
                        with gr.Row():
                            t1_seed = gr.Number(label="Seed", value=7700, precision=0)
                            t1_rand = gr.Checkbox(label="Randomize Seed", value=False)
                            t1_batch = gr.Slider(label="Batch Count", minimum=1, maximum=4, step=1, value=1)
                        t1_btn = gr.Button("Generate Image(s)", variant="primary")
                    with gr.Column(scale=6):
                        t1_gallery = gr.Gallery(label="Generated Images", columns=2, height=540)
                        t1_send_t4_btn = gr.Button("Send Output → Tab 4 (Native 3D Spine & Introspect)", variant="secondary")
                        t1_meta = gr.Markdown(value="*Ready — default preset: The Pet Bus (Storybook) @ 768×768 (`shift=3.1`).*", elem_classes=["meta-box"])
                t1_res.change(fn=on_res_preset_change, inputs=[t1_res, t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_w, t1_h, t1_shift])
                t1_w.change(fn=on_wh_or_autoshift_change, inputs=[t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_shift])
                t1_h.change(fn=on_wh_or_autoshift_change, inputs=[t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_shift])
                t1_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t1_w, t1_h, t1_shift, t1_auto_shift], outputs=[t1_shift])
                t1_expand_btn.click(fn=run_expand_scenedoc, inputs=[t1_prompt, t1_expand_depth], outputs=[t1_scenedoc, t1_cond_mode, t1_meta, status_md])
                t1_btn.click(fn=run_t2i, inputs=[t1_prompt, t1_cond_mode, t1_scene_scale, t1_cb_scale, t1_scenedoc, t1_use_neg, t1_neg, t1_res, t1_w, t1_h, t1_steps, t1_sampler, t1_cfg_on, t1_cfg, t1_shift, t1_auto_shift, t1_seed, t1_rand, t1_batch], outputs=[t1_gallery, t1_meta, status_md])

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
                            with gr.Accordion(f"Blob {bi}", open=(bi <= 2)):
                                with gr.Row():
                                    b_en = gr.Checkbox(label="Enabled", value=en)
                                    b_desc = gr.Textbox(label="Object Description", value=desc)
                                    b_shp = gr.Dropdown(label="Shape", choices=list(PRIMITIVE_SHAPES), value=shp)
                                with gr.Row():
                                    b_cx = gr.Slider(label="Center X", minimum=-0.8, maximum=0.8, step=0.02, value=cx)
                                    b_cy = gr.Slider(label="Center Y", minimum=-0.8, maximum=0.8, step=0.02, value=cy)
                                    b_rx = gr.Slider(label="Radius X", minimum=0.08, maximum=0.55, step=0.01, value=rx)
                                    b_ry = gr.Slider(label="Radius Y", minimum=0.08, maximum=0.55, step=0.01, value=ry)
                                with gr.Row():
                                    b_dep = gr.Slider(label="Depth", minimum=0.2, maximum=0.92, step=0.01, value=dep)
                                    b_thk = gr.Slider(label="Thickness", minimum=0.05, maximum=0.30, step=0.01, value=thk)
                                    b_ang = gr.Slider(label="Angle deg", minimum=-90.0, maximum=90.0, step=1.0, value=ang)
                                blob_components.extend([b_en, b_desc, b_shp, b_cx, b_cy, b_rx, b_ry, b_dep, b_thk, b_ang])
                        t2_optics = gr.Textbox(label="Optics / Lighting", value=DEFAULT_OPTICS_TEXT, lines=2)
                        with gr.Row():
                            for oname, otext in OPTICS_PRESETS.items():
                                gr.Button(oname, variant="secondary").click(fn=_make_const_fn(otext), inputs=[], outputs=[t2_optics])
                        t2_caption = gr.Textbox(label="Extra Scene Context", value="")
                        with gr.Row():
                            t2_i3d_on = gr.Checkbox(label="CoreImprint3D", value=True)
                            t2_i3d_scale = gr.Slider(label="Imprint3D Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            t2_loose = gr.Slider(label="Looseness (0.0=exact -> 0.72=loose blobs)", minimum=0.0, maximum=1.0, step=0.02, value=0.72)
                        with gr.Row():
                            t2_bridge_on = gr.Checkbox(label="Scene-Blob Bridge", value=True)
                            t2_coop_scale = gr.Slider(label="Coop Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            t2_find_on = gr.Checkbox(label="Simplex FIND", value=True)
                            t2_find_gain = gr.Slider(label="FIND Gain", minimum=-1.0, maximum=8.0, step=0.25, value=-1.0)
                        t2_layer_inputs = _build_layer_3d_controls(default_use_clay=True, open_accordion=False)
                        with gr.Row():
                            t2_res = gr.Dropdown(label="Resolution Preset", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t2_w = gr.Slider(label="Width (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_WIDTH, scale=2)
                            t2_h = gr.Slider(label="Height (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_HEIGHT, scale=2)
                        with gr.Row():
                            t2_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t2_sampler = gr.Radio(label="ODE Sampler", choices=SAMPLER_CHOICES, value="midpoint")
                        with gr.Row():
                            t2_cfg_on = gr.Checkbox(label="Enable CFG", value=True)
                            t2_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0)
                            t2_auto_shift = gr.Checkbox(label="Auto-Shift", value=True)
                            t2_shift = gr.Slider(label="Flow Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1)
                        with gr.Row():
                            t2_seed = gr.Number(label="Seed", value=7700, precision=0)
                            t2_rand = gr.Checkbox(label="Randomize Seed", value=False)
                        with gr.Row():
                            t2_prev_btn = gr.Button("Live 3D Clay Preview", variant="secondary")
                            t2_gen_btn = gr.Button("Generate 3D Scene", variant="primary")
                            t2_swap_btn = gr.Button("Generate + Causal Swap A|B vs B|A", variant="primary")
                    with gr.Column(scale=5):
                        init_bu, init_p, _, init_lbls = build_blob_scene_bundle([BlobSpec(*r) for r in blob_defaults], width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, optics_text=DEFAULT_OPTICS_TEXT)
                        t2_preview = gr.Image(label="Live 3D Preview", value=clay_and_clusters_to_pil(init_bu, blob_labels=init_lbls, max_side=448), type="pil", height=320)
                        t2_gallery = gr.Gallery(label="3D Output", columns=2, height=420)
                        t2_meta = gr.Markdown(value=f"**Prompt:** `{init_p}`", elem_classes=["meta-box"])
                t2_res.change(fn=on_res_preset_change, inputs=[t2_res, t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_w, t2_h, t2_shift])
                t2_w.change(fn=on_wh_or_autoshift_change, inputs=[t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_shift])
                t2_h.change(fn=on_wh_or_autoshift_change, inputs=[t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_shift])
                t2_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t2_w, t2_h, t2_shift, t2_auto_shift], outputs=[t2_shift])
                prev_in = [t2_res, t2_w, t2_h, t2_optics, t2_caption, *blob_components]
                t2_prev_btn.click(fn=preview_3d_blobs, inputs=prev_in, outputs=[t2_preview, t2_meta])
                t2_run_in = [t2_res, t2_w, t2_h, t2_optics, t2_caption, t2_i3d_on, t2_i3d_scale, t2_loose, t2_bridge_on, t2_coop_scale, t2_find_on, t2_find_gain, t2_steps, t2_sampler, t2_cfg_on, t2_cfg, t2_shift, t2_auto_shift, t2_seed, t2_rand, *blob_components, *t2_layer_inputs]
                t2_gen_btn.click(fn=run_3d_generate, inputs=t2_run_in, outputs=[t2_preview, t2_gallery, t2_meta, status_md])
                t2_swap_btn.click(fn=run_3d_causal_swap, inputs=t2_run_in, outputs=[t2_preview, t2_gallery, t2_meta, status_md])

            with gr.Tab("3. Photo -> 3D Undertone / Blob Morph Reskinning"):
                with gr.Row():
                    with gr.Column(scale=5):
                        t3_img = gr.Image(label="Source Photo", type="pil", height=280)
                        t3_depth_src = gr.Radio(label="Depth / 3D Source", choices=list(DEPTH_SOURCES), value=DEPTH_SOURCES[0])
                        t3_mode = gr.Radio(label="3D Extraction Mode", choices=list(PHOTO_3D_MODES), value=PHOTO_3D_MODES[0])
                        with gr.Row():
                            t3_sigma = gr.Slider(label="Sigma", minimum=1.0, maximum=6.0, step=0.25, value=3.0)
                            t3_policy = gr.Dropdown(label="Shape Policy", choices=["aspect_heuristic", "random", "ellipsoid", "capsule", "box"], value="aspect_heuristic")
                            t3_max_blobs = gr.Slider(label="Max Blobs", minimum=1, maximum=6, step=1, value=4)
                        t3_layer_inputs = _build_layer_3d_controls(default_use_clay=True, open_accordion=False)
                        t3_prompt = gr.Textbox(label="New Reskin Prompt", lines=3, value="")
                        with gr.Accordion("Scene Inference & Auto-Introspect", open=False):
                            t3_introspect = gr.Checkbox(label="introspect (auto-run if SceneDoc empty)", value=False)
                            t3_tagger = gr.Dropdown(label="Tagger", choices=list(TAGGER_CHOICES), value=DEFAULT_TAGGER_REPO)
                            t3_use_scene = gr.Checkbox(label="Use Scene Inference (SceneDoc)", value=True)
                            t3_scene_scale = gr.Slider(label="Scene Scale (1.0 = chicken-run-apache native)", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                            t3_cb_scale = gr.Slider(label="Cond Bridge Scale", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                            t3_scenedoc = gr.Textbox(label="SceneDoc", lines=4, value="")
                        t3_use_neg = gr.Checkbox(label="Custom negative", value=False)
                        t3_neg = gr.Textbox(label="Negative", value=" ")
                        with gr.Row():
                            t3_loose = gr.Slider(label="Looseness (0.0=exact 3D lock, 0.72=morph)", minimum=0.0, maximum=1.0, step=0.02, value=0.0)
                            t3_i3d_scale = gr.Slider(label="Imprint3D Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            t3_bridge_on = gr.Checkbox(label="Bridge", value=True)
                            t3_coop_scale = gr.Slider(label="Coop Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                        with gr.Row():
                            t3_res = gr.Dropdown(label="Resolution", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t3_w = gr.Slider(label="Width (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_WIDTH, scale=2)
                            t3_h = gr.Slider(label="Height (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_HEIGHT, scale=2)
                        with gr.Row():
                            t3_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t3_sampler = gr.Radio(label="Sampler", choices=SAMPLER_CHOICES, value="midpoint")
                        with gr.Row():
                            t3_cfg_on = gr.Checkbox(label="CFG", value=True)
                            t3_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0)
                            t3_auto_shift = gr.Checkbox(label="Auto-Shift", value=True)
                            t3_shift = gr.Slider(label="Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1)
                        with gr.Row():
                            t3_seed = gr.Number(label="Seed", value=7700, precision=0)
                            t3_rand = gr.Checkbox(label="Randomize", value=False)
                        with gr.Row():
                            t3_prev_btn = gr.Button("Extract Preview", variant="secondary")
                            t3_run_btn = gr.Button("Extract & Reskin", variant="primary")
                    with gr.Column(scale=6):
                        t3_prev_gal = gr.Gallery(label="Extracted 3D", columns=2, height=280)
                        t3_out_gal = gr.Gallery(label="Reskinned", columns=2, height=420)
                        t3_meta = gr.Markdown(value="*Upload a photo.*", elem_classes=["meta-box"])
                t3_mode.change(fn=on_photo_mode_change, inputs=[t3_mode], outputs=[t3_loose])
                t3_res.change(fn=on_res_preset_change, inputs=[t3_res, t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_w, t3_h, t3_shift])
                t3_w.change(fn=on_wh_or_autoshift_change, inputs=[t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_shift])
                t3_h.change(fn=on_wh_or_autoshift_change, inputs=[t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_shift])
                t3_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t3_w, t3_h, t3_shift, t3_auto_shift], outputs=[t3_shift])
                t3_prev_btn.click(fn=run_photo_preview, inputs=[t3_img, t3_depth_src, t3_mode, t3_sigma, t3_policy, t3_max_blobs, t3_res, t3_w, t3_h, t3_seed, *t3_layer_inputs], outputs=[t3_prev_gal, t3_meta, status_md])
                t3_run_btn.click(fn=run_photo_reskin, inputs=[hf_token_box, t3_img, t3_depth_src, t3_mode, t3_sigma, t3_policy, t3_max_blobs, t3_prompt, t3_introspect, t3_tagger, t3_use_scene, t3_scene_scale, t3_cb_scale, t3_scenedoc, t3_use_neg, t3_neg, t3_loose, t3_i3d_scale, t3_bridge_on, t3_coop_scale, t3_res, t3_w, t3_h, t3_steps, t3_sampler, t3_cfg_on, t3_cfg, t3_shift, t3_auto_shift, t3_seed, t3_rand, *t3_layer_inputs], outputs=[t3_prev_gal, t3_out_gal, t3_prompt, t3_scenedoc, t3_use_scene, t3_meta, status_md])

            with gr.Tab("4. Native 3D Spine + Introspect & Direct Generation"):
                t4_spine_state = gr.State(value=None)
                with gr.Row():
                    with gr.Column(scale=4):
                        t4_img = gr.Image(label="Input RGB Image", type="pil", height=300)
                        with gr.Row():
                            t4_res = gr.Dropdown(label="Bucket", choices=res_choices, value=DEFAULT_RESOLUTION_PRESET, scale=2)
                            t4_w = gr.Slider(label="Width (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_WIDTH, scale=2)
                            t4_h = gr.Slider(label="Height (px, ×16)", minimum=256, maximum=1280, step=16, value=DEFAULT_HEIGHT, scale=2)
                        t4_t = gr.Slider(label="Probe Timestep t (0.02 = training eval default)", minimum=0.01, maximum=0.50, step=0.01, value=0.02)
                        t4_probe_btn = gr.Button("1. Probe Native 3D Spine", variant="primary")
                        t4_probe_meta = gr.Markdown(value="*Ready.*", elem_classes=["meta-box"])
                    with gr.Column(scale=7):
                        with gr.Row():
                            t4_fitted = gr.Image(label="Fitted", type="pil", height=220)
                            t4_depth = gr.Image(label="Depth", type="pil", height=220)
                        with gr.Row():
                            t4_normals = gr.Image(label="Normals", type="pil", height=220)
                            t4_fg = gr.Image(label="FG Mask", type="pil", height=220)
                with gr.Accordion("2. `introspect` Pipeline (Base Qwen3.5-2B -> animetimm/WD -> Lucia 2B)", open=True):
                    with gr.Row():
                        t4_introspect_cb = gr.Checkbox(label="introspect (auto-run if empty; reuse when populated)", value=False)
                        t4_tagger_dd = gr.Dropdown(label="Stage 2 Tagger", choices=list(TAGGER_CHOICES), value=DEFAULT_TAGGER_REPO)
                        t4_depth_dd = gr.Dropdown(label="Stage 3 Depth", choices=list(LUCIA_DEPTH_CHOICES), value="medium")
                    with gr.Row():
                        t4_introspect_btn = gr.Button("Run Full Introspect (Stage 1 -> 2 -> 3)", variant="primary")
                        t4_stage3_btn = gr.Button("Re-run Stage 3 Only", variant="secondary")
                        t4_clear_intro_btn = gr.Button("Clear Cached Introspect", variant="secondary")
                        t4_send_t1_btn = gr.Button("Send Stage 3 -> Tab 1", variant="secondary")
                    t4_introspect_status = gr.Markdown(value="*Ready.*", elem_classes=["meta-box"])
                    with gr.Row():
                        t4_stage1_box = gr.Textbox(label="Stage 1: Base Qwen3.5-2B Caption", lines=3, value="")
                        t4_stage2_tags_box = gr.Textbox(label="Stage 2a: Tagger Output", lines=3, value="")
                    t4_stage2_fused_box = gr.Textbox(label="Stage 2b: Fused Context", lines=3, value="")
                    with gr.Row():
                        t4_stage3_scenedoc_box = gr.Textbox(label="Stage 3a: Lucia 2B SceneDoc", lines=6, value="")
                        t4_stage3_prompt_box = gr.Textbox(label="Stage 3b: Lucia 2B Extracted Prompt", lines=6, value="")
                with gr.Row():
                    with gr.Column(scale=5):
                        t4_gen_prompt = gr.Textbox(label="Generation Prompt", lines=3, value="")
                        with gr.Row():
                            t4_use_scene = gr.Checkbox(label="Use Scene Inference (SceneDoc)", value=True)
                            t4_scene_scale = gr.Slider(label="Scene Scale (1.0 = chicken-run-apache native)", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                            t4_cb_scale = gr.Slider(label="Cond Bridge Scale", minimum=0.0, maximum=2.0, step=0.05, value=1.0)
                        t4_layer_inputs = _build_layer_3d_controls(default_use_clay=True, open_accordion=True)
                        with gr.Row():
                            t4_loose = gr.Slider(label="Looseness (0.0=exact 3D lock, 0.72=morph)", minimum=0.0, maximum=1.0, step=0.02, value=0.0)
                            t4_i3d_scale = gr.Slider(label="Imprint3D Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                            t4_bridge_on = gr.Checkbox(label="Bridge", value=True)
                            t4_coop_scale = gr.Slider(label="Coop Scale", minimum=0.0, maximum=1.5, step=0.05, value=1.0)
                        t4_use_neg = gr.Checkbox(label="Custom negative", value=False)
                        t4_neg = gr.Textbox(label="Negative", value=" ")
                        with gr.Row():
                            t4_steps = gr.Slider(label="Steps", minimum=4, maximum=60, step=1, value=28)
                            t4_sampler = gr.Radio(label="Sampler", choices=SAMPLER_CHOICES, value="midpoint")
                        with gr.Row():
                            t4_cfg_on = gr.Checkbox(label="CFG", value=True)
                            t4_cfg = gr.Slider(label="CFG Scale", minimum=1.0, maximum=10.0, step=0.1, value=5.0)
                            t4_auto_shift = gr.Checkbox(label="Auto-Shift", value=True)
                            t4_shift = gr.Slider(label="Shift", minimum=1.0, maximum=5.0, step=0.05, value=3.1)
                        with gr.Row():
                            t4_seed = gr.Number(label="Seed", value=7700, precision=0)
                            t4_rand = gr.Checkbox(label="Randomize", value=False)
                        t4_gen_btn = gr.Button("Generate / Reskin Using Native 3D Spine", variant="primary")
                    with gr.Column(scale=6):
                        t4_out_gal = gr.Gallery(label="Native 3D Spine Output", columns=2, height=520)
                        t4_gen_meta = gr.Markdown(value="*Ready.*", elem_classes=["meta-box"])

                t4_res.change(fn=on_res_preset_change, inputs=[t4_res, t4_w, t4_h, t4_shift, t4_auto_shift], outputs=[t4_w, t4_h, t4_shift])
                t4_w.change(fn=on_wh_or_autoshift_change, inputs=[t4_w, t4_h, t4_shift, t4_auto_shift], outputs=[t4_shift])
                t4_h.change(fn=on_wh_or_autoshift_change, inputs=[t4_w, t4_h, t4_shift, t4_auto_shift], outputs=[t4_shift])
                t4_auto_shift.change(fn=on_wh_or_autoshift_change, inputs=[t4_w, t4_h, t4_shift, t4_auto_shift], outputs=[t4_shift])
                t1_send_t4_btn.click(fn=on_send_t1_to_t4, inputs=[t1_gallery], outputs=[t4_img, t4_probe_meta])
                t4_send_t1_btn.click(fn=on_send_stage3_to_t1, inputs=[t4_stage3_prompt_box, t4_stage3_scenedoc_box], outputs=[t1_prompt, t1_scenedoc, t1_cond_mode, t4_introspect_status])
                t4_clear_intro_btn.click(fn=on_clear_introspect, inputs=[], outputs=[t4_stage1_box, t4_stage2_tags_box, t4_stage2_fused_box, t4_stage3_scenedoc_box, t4_stage3_prompt_box, t4_introspect_status])
                t4_probe_btn.click(fn=run_blind_3d_probe, inputs=[t4_img, t4_res, t4_w, t4_h, t4_t], outputs=[t4_fitted, t4_depth, t4_normals, t4_fg, t4_spine_state, t4_probe_meta, status_md])
                t4_introspect_btn.click(fn=run_introspect_full, inputs=[hf_token_box, t4_img, t4_tagger_dd, t4_depth_dd], outputs=[t4_stage1_box, t4_stage2_tags_box, t4_stage2_fused_box, t4_stage3_scenedoc_box, t4_stage3_prompt_box, t4_gen_prompt, t4_use_scene, t4_introspect_status, status_md])
                t4_stage3_btn.click(fn=run_introspect_stage3_only, inputs=[t4_img, t4_stage1_box, t4_stage2_tags_box, t4_stage2_fused_box, t4_depth_dd], outputs=[t4_stage2_fused_box, t4_stage3_scenedoc_box, t4_stage3_prompt_box, t4_gen_prompt, t4_use_scene, t4_introspect_status, status_md])
                t4_gen_btn.click(fn=run_tab4_generate, inputs=[hf_token_box, t4_img, t4_res, t4_w, t4_h, t4_t, t4_spine_state, t4_introspect_cb, t4_tagger_dd, t4_depth_dd, t4_stage1_box, t4_stage2_tags_box, t4_stage2_fused_box, t4_stage3_scenedoc_box, t4_stage3_prompt_box, t4_gen_prompt, t4_use_scene, t4_scene_scale, t4_cb_scale, t4_use_neg, t4_neg, t4_loose, t4_i3d_scale, t4_bridge_on, t4_coop_scale, t4_steps, t4_sampler, t4_cfg_on, t4_cfg, t4_shift, t4_auto_shift, t4_seed, t4_rand, *t4_layer_inputs], outputs=[t4_fitted, t4_depth, t4_normals, t4_fg, t4_spine_state, t4_stage1_box, t4_stage2_tags_box, t4_stage2_fused_box, t4_stage3_scenedoc_box, t4_stage3_prompt_box, t4_gen_prompt, t4_use_scene, t4_introspect_status, t4_out_gal, t4_gen_meta, status_md])

    return blocks


build_demo = build_app


# --------------------------------------------------------------------------- CLI Entrypoint

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Local Gradio Playground for chicken-run-apache (706M) Full-Organ Studio")
    ap.add_argument("--ckpt", default="", help="Checkpoint to pre-select/load (defaults to latest chicken-run-apache 706M Stage 768).")
    ap.add_argument("--base-repo", default=DEFAULT_OUT_MODEL_REPO, help="Base HF repo ID or local dir providing config.json.")
    ap.add_argument("--host", default="127.0.0.1", help="Server bind host.")
    ap.add_argument("--port", type=int, default=7860, help="Server bind port.")
    ap.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    ap.add_argument("--no-low-vram", action="store_true", help="Keep all submodels resident on GPU.")
    ap.add_argument("--preload", action="store_true", help="Eagerly load the selected checkpoint on startup.")
    ap.add_argument("--no-live-discover", action="store_true", help="Skip live HF checkpoint listing on startup.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    presets = CHECKPOINT_PRESETS if args.no_live_discover else discover_chicken_run_checkpoints(args.base_repo)
    default_preset = next(iter(presets.keys()))
    initial_preset, initial_custom = default_preset, presets[default_preset]
    if args.ckpt:
        matched = next((k for k, v in presets.items() if v == args.ckpt), None)
        initial_preset, initial_custom = (matched, presets[matched]) if matched is not None else (CUSTOM_PRESET_LABEL, args.ckpt)
    mgr = ModelManager(low_vram=(not args.no_low_vram), base_repo=args.base_repo, default_spec=initial_custom)
    if args.preload:
        print(mgr.load_checkpoint(initial_custom, base_repo=args.base_repo, label=initial_preset), flush=True)
    app = build_app(
        mgr,
        initial_preset=initial_preset,
        initial_custom_path=initial_custom,
        initial_base_repo=args.base_repo,
        live_discover=(not args.no_live_discover),
    )
    _launch_blocks(app, host=args.host, port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
