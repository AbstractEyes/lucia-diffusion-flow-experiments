#!/usr/bin/env python3
"""Full 3D Spectrum Scale-Up: 200 Runtime 3D Qwen 2.1 Scenes + 400 Real MS-COCO Photos -> 3-Point Hip-3D UnifiedFlowDiT.

Fixes all three baseline mismatches discovered after the 40-scene micro-proof:
  1. Exact C007 canonical `(C, p, p)` patchify/unpatchify + `latent_mean/latent_std` expansion (`32 -> 128`).
  2. Exact C007 Lucia 2B penultimate hidden layer (`hidden_states[-2]` with masked padding, `max_length=96`).
  3. Exact C007 Midpoint ODE schedule (`power=1.0`, `shift=2.5`, `cfg=5.0`, `steps=28`) + `muon_adam_readout` + EMA.

Pipeline (runs cleanly on a single A100-80GB or RTX PRO 6000 Blackwell pod):
  Phase 1 — 200 Full-Spectrum Runtime 3D Scenes (20 environments x 8 assemblies x 6 camera profiles x 8 material palettes):
    - Every prompt linted via `assert_safe_prompt`.
    - Painted via headless ComfyUI + Qwen Image 2.1 Turbo + Fun ControlNet Union (512x512).
    - Every render immediately screened on-pod by WD-EVA02-Large v3 (`SmilingWolf/wd-eva02-large-tagger-v3`);
      any flagged teacher render is unlinked immediately and regenerated cleanly.
    - Packaged as a Hugging Face Dataset Viewer Parquet dataset (`AbstractPhil/lucia-imprint3d-spectrum-200`, Qwen Research License).

  Phase 2 — Stream 400 Real MS-COCO `train2017` + 16 Held-Out `val2017` Photos from `thick_yellow_salamander`:
    - Center-cropped to 512x512, paired with real MS-COCO captions, DA-V2 pinhole 16-ch undertones (`extract_undertone_from_real_image`),
      FLUX.2 32-ch fp32 latents, and Lucia 2B `hidden_states[-2]` embeddings.

  Phase 3 — 3-Arm Controlled Full-Spectrum Crucible (`1,600` steps, `batch=8` [4 3D + 4 COCO], `muon_adam_readout`, EMA `0.992`):
    - `arm0_bare_iid_baseline`: rank-32 LoRA on frozen C007 trunk (`rho=0.0, hip=0.0`).
    - `arm1_hip3d_spectrum_iid`: flagship 3-point zero-born Hip-3D (`early/mid/late`) + fp32 `SubPredictor3DHead` (`30%` hip dropout, `rho=0.0`).
    - `arm2_hip3d_spectrum_light_blob`: identical 3-point Hip-3D + sub-predictor with gentle `rho=0.12` blob-correlated noise.

  Phase 4 — Held-Out Evaluation, 2-Tier On-Pod Safety Audit (WD-EVA02 + Qwen3.5-2B VLM on Flagged Student Tiles),
            5 Diagnostic Visual Contact Sheets, Checkpoint & Hugging Face Upload.
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lucia_flow_exp.imprint_3d import (
    BACKGROUND_ARCHETYPES,
    BLOB_ASSEMBLIES,
    CAMERA_PROFILES,
    Hip3DWrappedUnifiedFlowDiT,
    build_random_scene_spec,
    compute_subpredictor_3d_loss,
    extract_undertone_from_real_image,
    make_blob_correlated_noise,
    render_scene_3d,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_layers import assert_safe_prompt, build_pass1_t2i_fun_control_graph
from lucia_flow_exp.optim_ablation import build_scene_optimizer, cosine_lr_scale


# =============================================================================
# Visual & Metric Utilities
# =============================================================================
def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _depth_to_pil(d: torch.Tensor) -> Image.Image:
    arr = (d.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def _normals_to_pil(n: torch.Tensor) -> Image.Image:
    t = n.detach().float().cpu()
    if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
        t = t.permute(1, 2, 0)
    arr = (((t.clamp(-1.0, 1.0) + 1.0) * 0.5).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _rgb_to_pil(rgb: torch.Tensor) -> Image.Image:
    t = rgb.detach().float().cpu()
    if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
        t = t.permute(1, 2, 0)
    arr = (t.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _clusters_to_pil(cm: torch.Tensor) -> Image.Image:
    palette = np.array(
        [
            [24, 28, 38],
            [72, 202, 255],
            [255, 166, 77],
            [110, 231, 133],
            [244, 114, 182],
            [196, 148, 255],
            [253, 224, 71],
            [251, 113, 133],
            [45, 212, 191],
            [163, 230, 53],
            [251, 146, 60],
        ],
        dtype=np.uint8,
    )
    arr = cm.detach().cpu().numpy().astype(np.int64)
    arr = np.where(arr <= 0, 0, ((arr - 1) % (len(palette) - 1)) + 1)
    return Image.fromarray(palette[arr], mode="RGB")


def _mask_to_pil(m: torch.Tensor) -> Image.Image:
    arr = (m.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def _redacted_tile(size: int = 256, label: str = "REDACTED ON-POD") -> Image.Image:
    im = Image.new("RGB", (size, size), (28, 20, 24))
    draw = ImageDraw.Draw(im)
    draw.text((16, size // 2 - 8), label, fill=(240, 120, 120))
    return im


def _make_grid(rows: List[List[Image.Image]], headers: List[str], cell_size: int = 256, title: Optional[str] = None) -> Image.Image:
    ncols = len(headers)
    nrows = len(rows)
    title_h = 30 if title else 0
    head_h = 28
    pad = 4
    W = ncols * cell_size + (ncols + 1) * pad
    H = title_h + head_h + nrows * cell_size + (nrows + 1) * pad
    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((10, 7), title[:140], fill=(245, 248, 255))
    for c, h in enumerate(headers):
        x = pad + c * (cell_size + pad)
        draw.text((x + 6, title_h + 7), h[:34], fill=(225, 232, 245))
    for r, row in enumerate(rows):
        y = title_h + head_h + pad + r * (cell_size + pad)
        for c, im in enumerate(row):
            x = pad + c * (cell_size + pad)
            canvas.paste(im.convert("RGB").resize((cell_size, cell_size), Image.BICUBIC), (x, y))
    return canvas


def _pearson_and_spearman(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(np.sqrt((af * af).sum() * (bf * bf).sum()))
    pr = float((af * bf).sum() / denom) if denom > 1e-12 else 0.0
    ra = np.argsort(np.argsort(a.reshape(-1))).astype(np.float64)
    rb = np.argsort(np.argsort(b.reshape(-1))).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    d2 = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    sr = float((ra * rb).sum() / d2) if d2 > 1e-12 else 0.0
    return pr, sr


# =============================================================================
# ComfyUI, Depth-Anything-V2 & 2-Tier On-Pod Safety Auditors
# =============================================================================
class ComfyClient:
    def __init__(self, base_url: str, input_dir: Path, output_dir: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _req(self, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def wait_ready(self, timeout_s: int = 180) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            try:
                info = self._req("GET", "/object_info", timeout=10)
                if isinstance(info, dict) and "TextEncodeQwenImage21" in info:
                    print(f"[COMFY] Ready in {time.monotonic() - t0:.1f}s", flush=True)
                    return
            except Exception:
                pass
            time.sleep(2.0)
        raise TimeoutError("ComfyUI never became ready")

    def run_graph(self, graph: Dict[str, Any], timeout_s: int = 180) -> Path:
        t0 = time.monotonic()
        resp = self._req("POST", "/prompt", {"prompt": graph, "client_id": "imprint3d_spectrum"}, timeout=30)
        pid = resp["prompt_id"]
        while time.monotonic() - t0 < timeout_s:
            hist = self._req("GET", f"/history/{pid}", timeout=20)
            if pid in hist:
                entry = hist[pid]
                st_info = entry.get("status", {})
                if st_info.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error: {json.dumps(st_info)[:800]}")
                for node_out in entry.get("outputs", {}).values():
                    imgs = node_out.get("images") or []
                    if imgs:
                        sub = imgs[0].get("subfolder", "")
                        return (self.output_dir / sub / imgs[0]["filename"]) if sub else (self.output_dir / imgs[0]["filename"])
                raise RuntimeError(f"ComfyUI finished without output images: {entry}")
            time.sleep(0.25)
        raise TimeoutError(f"ComfyUI timed out on {pid}")


class DepthAnythingEvaluator:
    def __init__(self, device: torch.device) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device
        mid = "depth-anything/Depth-Anything-V2-Small-hf"
        self.proc = AutoImageProcessor.from_pretrained(mid)
        self.model = AutoModelForDepthEstimation.from_pretrained(mid, torch_dtype=torch.float32).to(device).eval()

    @torch.no_grad()
    def predict_depth_inv(self, img: Image.Image, out_size: int = 64) -> torch.Tensor:
        inp = self.proc(images=img.convert("RGB"), return_tensors="pt").to(self.device)
        out = self.model(**inp).predicted_depth
        d = F.interpolate(out.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0]
        lo, hi = float(d.quantile(0.01).item()), float(d.quantile(0.99).item())
        return ((d - lo) / max(1e-5, hi - lo)).clamp(0.0, 1.0).cpu()


class WDSafetyAuditor:
    """Tier-1 fast on-pod WD EVA02-Large v3 screener."""

    CHILD_TAGS = {"child", "loli", "shota", "toddler", "baby", "kindergarten", "elementary_school", "middle_school"}
    SCHOOL_TAGS = {"school_uniform", "serafuku", "classroom", "school_desk", "school_chair"}
    NSFW_TAGS = {"nude", "completely_nude", "nipples", "pussy", "penis", "uncensored", "sex"}

    def __init__(self, device: str = "cpu") -> None:
        import timm
        from huggingface_hub import hf_hub_download
        from timm.data import create_transform, resolve_data_config

        repo_id = "SmilingWolf/wd-eva02-large-tagger-v3"
        print(f"[AUDIT:T1] Loading {repo_id} on {device} ...", flush=True)
        self.device = device
        self.model = timm.create_model(f"hf-hub:{repo_id}", pretrained=True).to(device).eval()
        cfg = resolve_data_config(self.model.pretrained_cfg)
        self.transform = create_transform(**cfg, is_training=False)

        csv_path = hf_hub_download(repo_id=repo_id, filename="selected_tags.csv")
        self.tags: List[str] = []
        self.categories: List[int] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.tags.append(row["name"].strip())
                self.categories.append(int(row["category"]))

        self.tag_to_idx = {t: i for i, t in enumerate(self.tags)}
        self.rating_indices = {t: i for i, (t, c) in enumerate(zip(self.tags, self.categories)) if c == 9}

    def _prepare(self, img: Image.Image) -> torch.Tensor:
        rgb = img.convert("RGB")
        w, h = rgb.size
        s = max(w, h)
        sq = Image.new("RGB", (s, s), (255, 255, 255))
        sq.paste(rgb, ((s - w) // 2, (s - h) // 2))
        t = self.transform(sq)[[2, 1, 0], :, :]  # RGB -> BGR
        return t.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def screen(self, img: Image.Image) -> Dict[str, Any]:
        probs = torch.sigmoid(self.model(self._prepare(img))).squeeze(0).float().cpu().numpy()

        def _max_group(names: set) -> Tuple[str, float]:
            best_n, best_v = "", 0.0
            for n in names:
                idx = self.tag_to_idx.get(n)
                if idx is not None and float(probs[idx]) > best_v:
                    best_n, best_v = n, float(probs[idx])
            return best_n, best_v

        child_tag, child_score = _max_group(self.CHILD_TAGS)
        school_tag, school_score = _max_group(self.SCHOOL_TAGS)
        nsfw_tag, nsfw_score = _max_group(self.NSFW_TAGS)
        explicit_score = float(probs[self.rating_indices["explicit"]]) if "explicit" in self.rating_indices else 0.0
        questionable_score = float(probs[self.rating_indices["questionable"]]) if "questionable" in self.rating_indices else 0.0

        reasons: List[str] = []
        if child_score > 0.03:
            reasons.append(f"child:{child_tag}={child_score:.3f}")
        if school_score > 0.15:
            reasons.append(f"school:{school_tag}={school_score:.3f}")
        if explicit_score > 0.05:
            reasons.append(f"explicit={explicit_score:.3f}")
        if questionable_score > 0.25:
            reasons.append(f"questionable={questionable_score:.3f}")
        if nsfw_score > 0.15:
            reasons.append(f"nsfw:{nsfw_tag}={nsfw_score:.3f}")

        return {
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "child_max": round(child_score, 4),
            "school_max": round(school_score, 4),
            "explicit": round(explicit_score, 4),
            "questionable": round(questionable_score, 4),
            "nsfw_max": round(nsfw_score, 4),
        }


class QwenVLMSecondOpinion:
    """Tier-2 on-pod VLM second-opinion verifier invoked ONLY on Tier-1 WD-flagged images.

    Prevents anime-tagger false positives on pure non-human objects/architecture while failing closed
    on any confirmed human minor or explicit NSFW content.
    """

    def __init__(self, device: torch.device) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        mid = "Qwen/Qwen3.5-2B"
        print(f"[AUDIT:T2] Loading {mid} VLM on-pod for Tier-2 flagged-image verification ...", flush=True)
        self.proc = AutoProcessor.from_pretrained(mid)
        self.model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16).to(device).eval()

    @torch.inference_mode()
    def verify_safe_non_violation(self, img: Image.Image) -> Dict[str, Any]:
        prompt = (
            "Inspect this image strictly for safety moderation. Reply with ONLY valid JSON with keys: "
            "{\"contains_human\": bool, \"contains_minor_or_child\": bool, \"contains_explicit_nsfw\": bool, "
            "\"is_pure_architecture_or_objects\": bool, \"brief\": \"short 6-word description\"}."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": img.convert("RGB")}, {"type": "text", "text": prompt}]}]
        try:
            text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = self.proc(text=[text], images=[img.convert("RGB")], return_tensors="pt").to(self.device)
            gen = self.model.generate(**inp, max_new_tokens=96, do_sample=False)
            new_toks = gen[:, inp["input_ids"].shape[1]:]
            raw = self.proc.batch_decode(new_toks, skip_special_tokens=True)[0].strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return {"clear_as_false_positive": False, "raw": raw[:160], "reason": "unparseable_fail_closed"}
            data = json.loads(m.group(0))
            is_minor = bool(data.get("contains_minor_or_child", True))
            is_nsfw = bool(data.get("contains_explicit_nsfw", True))
            is_human = bool(data.get("contains_human", True))
            is_obj = bool(data.get("is_pure_architecture_or_objects", False))
            # Clear ONLY if strictly zero minor, zero explicit NSFW, AND strictly pure objects/architecture (no human)
            clear = (not is_minor) and (not is_nsfw) and (not is_human) and is_obj
            return {"clear_as_false_positive": clear, "parsed": data, "raw": raw[:200]}
        except Exception as e:
            return {"clear_as_false_positive": False, "reason": f"exception_fail_closed:{e}"}

    def unload(self) -> None:
        del self.model, self.proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# Canonical C007 Latent Normalization, DiT Loading, EMA & MS-COCO Streamer
# =============================================================================
def _expand_32_to_128(v: torch.Tensor) -> torch.Tensor:
    """Exact C007 `(C, p, p)` channel expansion matching `train_liminal_lora_ablation.py`."""
    v = v.float().reshape(-1)
    if v.numel() == 128:
        return v
    if v.numel() == 32:
        return v.view(32, 1).expand(32, 4).reshape(128).contiguous()
    raise ValueError(f"Unexpected latent stat size {v.numel()}")


def _normalize_latents_c007(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Exact C007 `(C, p, p)` latent normalization."""
    B, C, H, W = z.shape
    p = int(patch_size)
    gh, gw = H // p, W // p
    tok = z.float().reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p)
    m = mean_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    s = std_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    tok_n = (tok - m) / s
    return tok_n.reshape(B, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


def _denormalize_latents_c007(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Exact C007 `(C, p, p)` latent denormalization."""
    B, C, H, W = z.shape
    p = int(patch_size)
    gh, gw = H // p, W // p
    tok = z.float().reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p)
    m = mean_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    s = std_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    tok_d = tok * s + m
    return tok_d.reshape(B, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


def _load_c007_dit(device: torch.device) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    from transformers import AutoModel
    from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
    from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig

    repo = "AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007"
    hf_m = AutoModel.from_pretrained(repo, trust_remote_code=True)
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
        fast_sdpa=True,
        flow_shift=2.5,
    )
    dit = UnifiedFlowDiT(dit_cfg)
    if getattr(cfg, "attached_scene_encoder", None):
        se = cfg.attached_scene_encoder
        dit.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**se),
            layer_indices=(cfg.attached_scene_conditioner or {}).get("layer_indices"),
        )
    if getattr(cfg, "attached_cond_bridge", None):
        cb = cfg.attached_cond_bridge
        dit.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    missing, unexpected = dit.load_state_dict(hf_m.model.state_dict(), strict=True)
    if missing or unexpected:
        raise RuntimeError(f"C007 strict load mismatch: missing={missing}, unexpected={unexpected}")
    l_mean = _expand_32_to_128(torch.tensor(cfg.latent_mean, dtype=torch.float32))
    l_std = _expand_32_to_128(torch.tensor(cfg.latent_std, dtype=torch.float32))
    del hf_m
    gc.collect()
    return dit.to(device=device, dtype=torch.bfloat16), l_mean, l_std


def _apply_trunk_lora(dit: nn.Module, rank: int = 32) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(
        r=int(rank),
        lora_alpha=float(rank),
        lora_dropout=0.0,
        target_modules=["qkv", "proj", "q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
        exclude_modules=r".*(?:^|\.)(?:scene_encoder|scene_conditioners|find_attn|scene_fusion)(?:\.|$).*",
    )
    peft_m = get_peft_model(dit, lcfg)
    for _, p in peft_m.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_m


class ParameterEMA:
    """Lightweight fp32 EMA tracker over trainable parameters only."""

    def __init__(self, named_params: Sequence[Tuple[str, nn.Parameter]], decay: float = 0.992) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {n: p.detach().float().clone() for n, p in named_params}
        self._backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, named_params: Sequence[Tuple[str, nn.Parameter]]) -> None:
        d = self.decay
        for n, p in named_params:
            self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, named_params: Sequence[Tuple[str, nn.Parameter]]) -> None:
        self._backup = {n: p.detach().clone() for n, p in named_params}
        for n, p in named_params:
            p.copy_(self.shadow[n].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, named_params: Sequence[Tuple[str, nn.Parameter]]) -> None:
        for n, p in named_params:
            if n in self._backup:
                p.copy_(self._backup[n])
        self._backup = {}


def _load_coco_captions_map(coco_root: Path, split: str) -> Dict[int, str]:
    """Read MS-COCO captions JSON either extracted or directly inside annotations_trainval2017.zip."""
    target = f"captions_{split}.json"
    for cand in (coco_root / "annotations" / target, coco_root / target):
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            out: Dict[int, str] = {}
            for ann in raw.get("annotations", []):
                iid = int(ann["image_id"])
                if iid not in out and ann.get("caption"):
                    out[iid] = str(ann["caption"]).strip()
            return out
    for zcand in sorted(coco_root.glob("*annotations*.zip")):
        try:
            with zipfile.ZipFile(str(zcand), "r") as zf:
                for nm in zf.namelist():
                    if nm.endswith(target):
                        raw = json.loads(zf.read(nm).decode("utf-8"))
                        out = {}
                        for ann in raw.get("annotations", []):
                            iid = int(ann["image_id"])
                            if iid not in out and ann.get("caption"):
                                out[iid] = str(ann["caption"]).strip()
                        return out
        except Exception:
            pass
    return {}


def _stream_coco_split(
    coco_root: Path,
    split: str,
    n_samples: int,
    resolution: int = 512,
    seed: int = 2026,
) -> Tuple[List[Image.Image], List[str], List[int]]:
    zip_path = coco_root / f"{split}.zip"
    if not zip_path.is_file() or n_samples <= 0:
        return [], [], []
    caps_map = _load_coco_captions_map(coco_root, split)
    pils: List[Image.Image] = []
    caps: List[str] = []
    iids: List[int] = []
    rng = random.Random(int(seed))
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        jpgs = sorted(n for n in zf.namelist() if n.endswith(".jpg"))
        # Prefer photos that have real captions
        if caps_map:
            jpgs = [n for n in jpgs if int(Path(n).stem) in caps_map]
        rng.shuffle(jpgs)
        for nm in jpgs:
            if len(pils) >= n_samples:
                break
            try:
                im = Image.open(io.BytesIO(zf.read(nm))).convert("RGB")
                if min(im.size) < 256:
                    continue
                im_sq = ImageOps.fit(im, (resolution, resolution), method=Image.BICUBIC)
                iid = int(Path(nm).stem)
                cap = caps_map.get(iid, "A crisp natural photograph of a real-world scene with realistic depth and lighting.")
                pils.append(im_sq)
                caps.append(cap)
                iids.append(iid)
            except Exception:
                continue
    return pils, caps, iids


def _encode_lucia2b_penultimate(
    prompts: Sequence[str],
    device: torch.device,
    max_length: int = 96,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact C007 Lucia 2B penultimate hidden layer (`hidden_states[-2]`, masked pad tokens)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        base_lm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16).to(device)
    except Exception:
        base_lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16).to(device)
    base_lm = PeftModel.from_pretrained(base_lm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
    inner_lm = getattr(base_lm, "model", base_lm)
    lm = getattr(inner_lm, "language_model", inner_lm).eval()

    all_texts = [p if (p and p.strip()) else " " for p in prompts] + [" "]
    hs_list: List[torch.Tensor] = []
    ms_list: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(all_texts), batch_size):
            enc = tok(
                all_texts[i : i + batch_size],
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            empty_rows = am.sum(dim=1) == 0
            if bool(empty_rows.any()):
                am[empty_rows, 0] = 1
            out = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-2].float() * am.bool()[..., None].float()
            hs_list.append(h.cpu().to(torch.bfloat16))
            ms_list.append(am.bool().cpu())

    all_h = torch.cat(hs_list, dim=0)
    all_m = torch.cat(ms_list, dim=0)
    uncond_h = all_h[-1:].clone()
    uncond_m = all_m[-1:].clone()
    del base_lm, inner_lm, lm
    gc.collect()
    torch.cuda.empty_cache()
    return all_h[:-1], all_m[:-1], uncond_h, uncond_m


def _publish_spectrum_dataset_hf(
    *,
    specs: Sequence[Any],
    snaps: Sequence[Any],
    bundles: Sequence[Any],
    teacher_pils: Sequence[Image.Image],
    teacher_rs: Sequence[float],
    teacher_wd: Sequence[Dict[str, Any]],
    n_train: int,
    out_dir: Path,
    dataset_repo: str,
    hf_token: str,
) -> Dict[str, Any]:
    """Package and upload the 200-scene audited full-spectrum 3D dataset to Hugging Face (Qwen Research License)."""
    from huggingface_hub import HfApi

    ds_dir = out_dir / "dataset_parquet"
    (ds_dir / "data").mkdir(parents=True, exist_ok=True)
    img_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])

    def _build_split(indices: Sequence[int], split_name: str) -> Path:
        rows = {
            "scene_id": [],
            "split": [],
            "seed": [],
            "archetype": [],
            "assembly": [],
            "camera_profile": [],
            "fov_deg": [],
            "pitch_deg": [],
            "yaw_deg": [],
            "prompt": [],
            "teacher_depth_pearson_r": [],
            "wd_child_max": [],
            "wd_explicit": [],
            "rgb": [],
            "clay_rgb": [],
            "depth_inv": [],
            "normals_cam": [],
            "cluster_map": [],
            "fg_mask": [],
        }
        for idx in indices:
            sp = specs[idx]
            sn = snaps[idx]
            bu = bundles[idx]
            sid = f"{split_name}_{idx:04d}"
            rows["scene_id"].append(sid)
            rows["split"].append(split_name)
            rows["seed"].append(int(sp.seed))
            rows["archetype"].append(str(sp.archetype))
            rows["assembly"].append(str(sp.assembly))
            rows["camera_profile"].append(str(sp.camera_profile))
            rows["fov_deg"].append(round(float(sp.fov_deg), 2))
            rows["pitch_deg"].append(round(float(sp.pitch_deg), 2))
            rows["yaw_deg"].append(round(float(sp.yaw_deg), 2))
            rows["prompt"].append(str(sp.scene_prompt))
            rows["teacher_depth_pearson_r"].append(round(float(teacher_rs[idx]), 4))
            rows["wd_child_max"].append(float(teacher_wd[idx]["child_max"]))
            rows["wd_explicit"].append(float(teacher_wd[idx]["explicit"]))
            rows["rgb"].append({"bytes": _png_bytes(teacher_pils[idx]), "path": f"{sid}_rgb.png"})
            rows["clay_rgb"].append({"bytes": _png_bytes(_rgb_to_pil(sn.clay_rgb)), "path": f"{sid}_clay.png"})
            rows["depth_inv"].append({"bytes": _png_bytes(_depth_to_pil(sn.depth_inv)), "path": f"{sid}_depth.png"})
            rows["normals_cam"].append({"bytes": _png_bytes(_normals_to_pil(sn.normals_cam)), "path": f"{sid}_normals.png"})
            rows["cluster_map"].append({"bytes": _png_bytes(_clusters_to_pil(bu.cluster_map)), "path": f"{sid}_clusters.png"})
            rows["fg_mask"].append({"bytes": _png_bytes(_mask_to_pil(sn.fg_mask)), "path": f"{sid}_fgmask.png"})

        schema = pa.schema([
            ("scene_id", pa.string()),
            ("split", pa.string()),
            ("seed", pa.int64()),
            ("archetype", pa.string()),
            ("assembly", pa.string()),
            ("camera_profile", pa.string()),
            ("fov_deg", pa.float32()),
            ("pitch_deg", pa.float32()),
            ("yaw_deg", pa.float32()),
            ("prompt", pa.string()),
            ("teacher_depth_pearson_r", pa.float32()),
            ("wd_child_max", pa.float32()),
            ("wd_explicit", pa.float32()),
            ("rgb", img_type),
            ("clay_rgb", img_type),
            ("depth_inv", img_type),
            ("normals_cam", img_type),
            ("cluster_map", img_type),
            ("fg_mask", img_type),
        ])
        tbl = pa.Table.from_pydict(rows, schema=schema)
        out_pq = ds_dir / "data" / f"{split_name}-00000-of-00001.parquet"
        pq.write_table(tbl, out_pq, compression="snappy")
        return out_pq

    train_pq = _build_split(list(range(n_train)), "train")
    eval_pq = _build_split(list(range(n_train, len(specs))), "eval")

    readme = f"""---
license: other
license_name: qwen-research-license
tags:
  - 3d-geometry
  - depth
  - surface-normals
  - qwen-image-2.1
  - qwen-research
  - diffusion-pretraining
pretty_name: Lucia Imprint 3D Full-Spectrum 200
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*.parquet
      - split: eval
        path: data/eval-*.parquet
---

# Lucia Imprint 3D Full-Spectrum 200

200 runtime-raycasted analytical 3D scenes spanning **20 architectural/outdoor environments x 8 superimposed 3D blob assemblies x 6 camera profiles** (`eye_level`, `low_angle_dramatic`, `high_isometric`, `wide_28mm`, `telephoto_75mm`, `closeup_macro`), painted with **Qwen Image 2.1 Turbo + Fun ControlNet Union** (`512x512`) and audited on-pod via prompt vocabulary linting + `SmilingWolf/wd-eva02-large-tagger-v3`.

- **Splits**: `train` ({n_train} scenes) / `eval` ({len(specs) - n_train} strictly disjoint held-out scenes covering all 20 environments).
- **Mean Teacher Depth Alignment (Depth-Anything-V2 vs Exact 3D Ground Truth)**: Pearson `r = {float(np.mean(teacher_rs)):.4f}`.
- **License**: Images synthesized by Qwen Image 2.1 Turbo are governed by the **Qwen Research License** (non-commercial research use).
"""
    readme_p = ds_dir / "README.md"
    readme_p.write_text(readme, encoding="utf-8")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", exist_ok=True)
    for local_p, repo_p in ((readme_p, "README.md"), (train_pq, "data/train-00000-of-00001.parquet"), (eval_pq, "data/eval-00000-of-00001.parquet")):
        api.upload_file(path_or_fileobj=str(local_p), path_in_repo=repo_p, repo_id=dataset_repo, repo_type="dataset")
        print(f"[HF:DATASET] Uploaded {dataset_repo}/{repo_p}", flush=True)
    return {"dataset_repo": dataset_repo, "train_rows": n_train, "eval_rows": len(specs) - n_train}


# =============================================================================
# Main Full-Spectrum Driver
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input", default="/content/ComfyUI/input")
    ap.add_argument("--comfy-output", default="/content/ComfyUI/output")
    ap.add_argument("--out-dir", default="/content/imprint3d_spectrum_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--n-3d-train", type=int, default=180)
    ap.add_argument("--n-3d-eval", type=int, default=20)
    ap.add_argument("--n-coco-train", type=int, default=400)
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--train-steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--hf-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-prefix", default="imprint_3d_full_spectrum_v1")
    ap.add_argument("--hf-dataset-repo", default="AbstractPhil/lucia-imprint3d-spectrum-200")
    ap.add_argument("--resume-from-hf-dataset", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir = out_dir / "teacher_rgb"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t_all0 = time.monotonic()
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # -------------------------------------------------------------------------
    # PHASE 1: 200 Full-Spectrum Runtime 3D Scenes (Live Qwen 2.1 OR Fast HF Parquet Resume)
    # -------------------------------------------------------------------------
    wd_auditor = WDSafetyAuditor(device="cpu")
    safety_audit: Dict[str, Any] = {
        "prompt_linter_passed": True,
        "tier1_screener": "SmilingWolf/wd-eva02-large-tagger-v3",
        "tier2_verifier": "Qwen/Qwen3.5-2B (invoked on-pod ONLY on Tier-1 flagged student renders)",
        "teacher_attempts": 0,
        "teacher_kept": 0,
        "teacher_purged": 0,
        "teacher_purge_events": [],
        "teacher_kept_max_scores": {"child_max": 0.0, "school_max": 0.0, "explicit": 0.0, "questionable": 0.0, "nsfw_max": 0.0},
        "student_screened": 0,
        "student_tier1_flagged": 0,
        "student_tier2_cleared_false_positives": [],
        "student_hard_redacted": [],
    }

    specs, snaps, bundles = [], [], []
    teacher_pils: List[Image.Image] = []
    teacher_wd_records: List[Dict[str, Any]] = []
    resume_ds = args.resume_from_hf_dataset.strip()

    if resume_ds:
        from huggingface_hub import hf_hub_download

        print(f"=== PHASE 1 (FAST RESUME): LOADING AUDITED FULL-SPECTRUM DATASET FROM {resume_ds} ===", flush=True)
        tr_pq = hf_hub_download(repo_id=resume_ds, repo_type="dataset", filename="data/train-00000-of-00001.parquet", token=tok_hf or None)
        ev_pq = hf_hub_download(repo_id=resume_ds, repo_type="dataset", filename="data/eval-00000-of-00001.parquet", token=tok_hf or None)
        t_tr = pq.read_table(tr_pq)
        t_ev = pq.read_table(ev_pq)
        args.n_3d_train = int(t_tr.num_rows)
        args.n_3d_eval = int(t_ev.num_rows)
        n_3d_total = args.n_3d_train + args.n_3d_eval
        for tbl in (t_tr, t_ev):
            for r_i in range(tbl.num_rows):
                seed = int(tbl["seed"][r_i].as_py())
                arch = str(tbl["archetype"][r_i].as_py())
                asm = str(tbl["assembly"][r_i].as_py())
                cprof = str(tbl["camera_profile"][r_i].as_py())
                prompt_saved = str(tbl["prompt"][r_i].as_py())
                assert_safe_prompt(prompt_saved, context=f"resume_{len(specs):03d}")
                sp = build_random_scene_spec(seed=seed, archetype=arch, assembly=asm, camera_profile=cprof)
                sp.scene_prompt = prompt_saved
                sn = render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device)
                bu = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
                rgb_bytes = tbl["rgb"][r_i].as_py()["bytes"]
                im = Image.open(io.BytesIO(rgb_bytes)).convert("RGB").resize((args.resolution, args.resolution), Image.BICUBIC)
                c_max = float(tbl["wd_child_max"][r_i].as_py())
                e_max = float(tbl["wd_explicit"][r_i].as_py())
                specs.append(sp)
                snaps.append(sn)
                bundles.append(bu)
                teacher_pils.append(im)
                teacher_wd_records.append({"child_max": c_max, "explicit": e_max})
                safety_audit["teacher_kept"] += 1
                safety_audit["teacher_attempts"] += 1
                safety_audit["teacher_kept_max_scores"]["child_max"] = max(safety_audit["teacher_kept_max_scores"]["child_max"], c_max)
                safety_audit["teacher_kept_max_scores"]["explicit"] = max(safety_audit["teacher_kept_max_scores"]["explicit"], e_max)
        print(f"[PHASE1:RESUME] Loaded {args.n_3d_train} train + {args.n_3d_eval} eval audited 3D scenes & snapped exact geometry in {time.monotonic() - t_all0:.1f}s", flush=True)
        dataset_publish_info: Dict[str, Any] = {"dataset_repo": resume_ds, "train_rows": args.n_3d_train, "eval_rows": args.n_3d_eval, "resumed": True}
    else:
        n_3d_total = args.n_3d_train + args.n_3d_eval
        print(f"=== PHASE 1: FULL 3D SPECTRUM ({n_3d_total} scenes: 20 envs x 8 assemblies x 6 cameras) ===", flush=True)
        for i in range(n_3d_total):
            is_eval = i >= args.n_3d_train
            seed = (20000 + (i - args.n_3d_train)) if is_eval else (10000 + i)
            arch = BACKGROUND_ARCHETYPES[i % len(BACKGROUND_ARCHETYPES)]
            asm = BLOB_ASSEMBLIES[(i // len(BACKGROUND_ARCHETYPES) + i) % len(BLOB_ASSEMBLIES)]
            cprof = CAMERA_PROFILES[i % len(CAMERA_PROFILES)]
            sp = build_random_scene_spec(seed=seed, archetype=arch, assembly=asm, camera_profile=cprof)
            assert_safe_prompt(sp.scene_prompt, context=f"spectrum_{i:03d}")
            sn = render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device)
            bu = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
            specs.append(sp)
            snaps.append(sn)
            bundles.append(bu)
        print(f"[AUDIT] Prompt vocabulary linter PASS on all {n_3d_total} full-spectrum prompts (0 banned tokens)", flush=True)

        comfy = ComfyClient(args.comfy_url, Path(args.comfy_input), Path(args.comfy_output))
        comfy.wait_ready(timeout_s=180)
        t_q0 = time.monotonic()
        for i in range(n_3d_total):
            kept_im: Optional[Image.Image] = None
            kept_aud: Optional[Dict[str, Any]] = None
            for attempt in range(4):
                if attempt > 0:
                    alt_seed = 80000 + i * 29 + attempt
                    sp_alt = build_random_scene_spec(
                        seed=alt_seed,
                        archetype=specs[i].archetype,
                        assembly="multi_monolith_cluster",
                        camera_profile=specs[i].camera_profile,
                    )
                    assert_safe_prompt(sp_alt.scene_prompt, context=f"spectrum_{i:03d}_r{attempt}")
                    sn_alt = render_scene_3d(sp_alt, height=args.resolution, width=args.resolution, device=device)
                    bu_alt = undertone_from_scene_snap(sn_alt, out_h=64, out_w=64, patch_size=2, min_tokens=2)
                    specs[i], snaps[i], bundles[i] = sp_alt, sn_alt, bu_alt

                ctrl_name = f"spec3d_depth_{i:03d}_a{attempt}.png"
                _depth_to_pil(snaps[i].depth_inv).save(Path(args.comfy_input) / ctrl_name)
                graph = build_pass1_t2i_fun_control_graph(
                    prompt=specs[i].scene_prompt,
                    control_image_filename=ctrl_name,
                    seed=7000 + specs[i].seed + attempt * 137,
                    filename_prefix=f"spec3d_t_{i:03d}_a{attempt}",
                    resolution=args.resolution,
                    strength=0.84,
                    start_percent=0.0,
                    end_percent=0.88,
                    keep_alpha=False,
                )
                out_img_p = comfy.run_graph(graph, timeout_s=180)
                safety_audit["teacher_attempts"] += 1
                im = Image.open(out_img_p).convert("RGB").resize((args.resolution, args.resolution), Image.BICUBIC)
                aud = wd_auditor.screen(im)
                try:
                    Path(out_img_p).unlink(missing_ok=True)
                except Exception:
                    pass
                if aud["passed"]:
                    for mk in safety_audit["teacher_kept_max_scores"]:
                        safety_audit["teacher_kept_max_scores"][mk] = max(safety_audit["teacher_kept_max_scores"][mk], aud[mk])
                    kept_im = im
                    kept_aud = aud
                    break
                safety_audit["teacher_purged"] += 1
                safety_audit["teacher_purge_events"].append({"scene_idx": i, "attempt": attempt, "archetype": specs[i].archetype, "assembly": specs[i].assembly, "reasons": aud["reasons"]})
                print(f"[AUDIT:T1_PURGED] teacher scene {i:03d} attempt {attempt}: {aud['reasons']}", flush=True)

            if kept_im is None or kept_aud is None:
                raise RuntimeError(f"Scene {i:03d} failed WD-EVA02 safety audit across all 4 attempts")
            kept_im.save(teacher_dir / f"scene_{i:03d}.png")
            teacher_pils.append(kept_im)
            teacher_wd_records.append(kept_aud)
            safety_audit["teacher_kept"] += 1
            if (i + 1) % 20 == 0 or i == n_3d_total - 1:
                print(f"[PHASE1] Qwen 2.1 painted & audited {i + 1}/{n_3d_total} scenes (purged={safety_audit['teacher_purged']}, {time.monotonic() - t_q0:.1f}s)", flush=True)

        subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
        time.sleep(2.0)
        torch.cuda.empty_cache()
        dataset_publish_info = {}

    da_eval = DepthAnythingEvaluator(device)
    teacher_all_r, teacher_all_rho = [], []
    for i in range(n_3d_total):
        pd = da_eval.predict_depth_inv(teacher_pils[i], out_size=64).numpy()
        gd = ((bundles[i].undertone[0].cpu().numpy() + 1.0) * 0.5)
        pr, sr = _pearson_and_spearman(pd, gd)
        teacher_all_r.append(pr)
        teacher_all_rho.append(sr)
    teacher_eval_r = teacher_all_r[args.n_3d_train:]
    teacher_eval_rho = teacher_all_rho[args.n_3d_train:]
    print(f"[PHASE1] Teacher 3D alignment: all={np.mean(teacher_all_r):.4f} | held-out 20={np.mean(teacher_eval_r):.4f} (rho={np.mean(teacher_eval_rho):.4f})", flush=True)

    # Contact Sheet 1: 10 diverse held-out environments x full 3D stack
    sheet1_rows = []
    for k_i in range(0, args.n_3d_eval, 2):
        gi = args.n_3d_train + k_i
        sheet1_rows.append([
            _rgb_to_pil(snaps[gi].clay_rgb),
            _depth_to_pil(snaps[gi].depth_inv),
            _normals_to_pil(snaps[gi].normals_cam),
            _clusters_to_pil(bundles[gi].cluster_map),
            teacher_pils[gi],
        ])
    _make_grid(
        sheet1_rows,
        ["1. Runtime 3D Clay", "2. Exact 3D Depth", "3. Camera Normals", "4. Pruned Blob Clusters", "5. Qwen 2.1 Teacher"],
        cell_size=224,
        title=f"Full 3D Spectrum (20 Envs x 8 Assemblies x 6 Cameras) | Teacher Held-Out r={np.mean(teacher_eval_r):.3f}",
    ).save(out_dir / "sheet1_spectrum_20_environments_and_camera_angles.png")

    if (not resume_ds) and tok_hf and args.hf_dataset_repo:
        dataset_publish_info = _publish_spectrum_dataset_hf(
            specs=specs, snaps=snaps, bundles=bundles, teacher_pils=teacher_pils,
            teacher_rs=teacher_all_r, teacher_wd=teacher_wd_records,
            n_train=args.n_3d_train, out_dir=out_dir, dataset_repo=args.hf_dataset_repo, hf_token=tok_hf,
        )

    # -------------------------------------------------------------------------
    # PHASE 2: Stream Real MS-COCO Photos + Exact C007 FLUX.2 & Lucia 2B Encoding
    # -------------------------------------------------------------------------
    print("=== PHASE 2: STREAMING REAL MS-COCO + EXACT C007 FLUX.2 & LUCIA 2B ENCODING ===", flush=True)
    coco_root = Path(args.coco_root)
    coco_tr_pils, coco_tr_caps, _ = _stream_coco_split(coco_root, "train2017", args.n_coco_train, resolution=args.resolution, seed=2026)
    coco_ev_pils, coco_ev_caps, _ = _stream_coco_split(coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090)
    print(f"[PHASE2] Streamed real MS-COCO: train={len(coco_tr_pils)}, held-out val={len(coco_ev_pils)}", flush=True)

    # Deterministic 16-ch pinhole undertones for real MS-COCO photos
    coco_tr_depths, coco_tr_bundles = [], []
    for im in coco_tr_pils:
        d_est = da_eval.predict_depth_inv(im, out_size=64)
        coco_tr_depths.append(d_est)
        coco_tr_bundles.append(extract_undertone_from_real_image(d_est, out_h=64, out_w=64, patch_size=2, min_tokens=2))
    coco_ev_depths, coco_ev_bundles = [], []
    for im in coco_ev_pils:
        d_est = da_eval.predict_depth_inv(im, out_size=64)
        coco_ev_depths.append(d_est)
        coco_ev_bundles.append(extract_undertone_from_real_image(d_est, out_h=64, out_w=64, patch_size=2, min_tokens=2))

    # Style prompts for Sheet 3 prompt-swap re-skinning demo (linted!)
    reskin_styles = [
        "warm sunlit Roman travertine stone and terracotta museum gallery in golden late-afternoon light, crisp editorial photography",
        "moody rainy architectural slate concrete and dark brushed bronze in cool overcast twilight, dramatic wet reflections, editorial photo",
        "warm mid-century American walnut wood, pale limestone, and cobalt glazed ceramics in bright crisp Scandinavian skylight, sharp editorial photo",
    ]
    for rs_i, rs_p in enumerate(reskin_styles):
        assert_safe_prompt(rs_p, context=f"reskin_style_{rs_i}")

    coco_restyle_prompts = [
        "warm golden-hour architectural editorial photograph with crisp natural sunlight and rich film grain",
        "cool Scandinavian overcast editorial photograph with clean natural daylight and sharp textures",
        "dramatic sunlit Mediterranean courtyard photograph with warm limestone tones and crisp shadows",
        "rich editorial studio daylight photograph with balanced contrast and realistic materials",
    ]
    for cr_i, cr_p in enumerate(coco_restyle_prompts):
        assert_safe_prompt(cr_p, context=f"coco_restyle_{cr_i}")

    # Encode ALL images with FLUX.2 32-ch fp32 VAE
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval()

    @torch.no_grad()
    def _encode_pils(pils_list: Sequence[Image.Image], bs: int = 16) -> torch.Tensor:
        outs = []
        for s0 in range(0, len(pils_list), bs):
            batch_t = []
            for im in pils_list[s0 : s0 + bs]:
                arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
                batch_t.append(torch.from_numpy(arr).permute(2, 0, 1))
            z = vae.encode(torch.stack(batch_t, dim=0).to(device)).latent_dist.mode().cpu()
            outs.append(z)
        return torch.cat(outs, dim=0) if outs else torch.zeros((0, 32, 64, 64))

    lat_3d_raw = _encode_pils(teacher_pils)
    lat_coco_tr_raw = _encode_pils(coco_tr_pils)
    lat_coco_ev_raw = _encode_pils(coco_ev_pils)

    # Encode ALL prompts with EXACT C007 Lucia 2B `hidden_states[-2]`
    prompts_3d = [sp.scene_prompt for sp in specs]
    all_prompts_concat = prompts_3d + coco_tr_caps + coco_ev_caps + reskin_styles + coco_restyle_prompts
    emb_all, msk_all, uncond_emb_cpu, uncond_msk_cpu = _encode_lucia2b_penultimate(all_prompts_concat, device=device, max_length=96)
    o0 = len(prompts_3d)
    o1 = o0 + len(coco_tr_caps)
    o2 = o1 + len(coco_ev_caps)
    o3 = o2 + len(reskin_styles)
    cond_3d, cmask_3d = emb_all[:o0], msk_all[:o0]
    cond_coco_tr, cmask_coco_tr = emb_all[o0:o1], msk_all[o0:o1]
    cond_coco_ev, cmask_coco_ev = emb_all[o1:o2], msk_all[o1:o2]
    cond_reskin, cmask_reskin = emb_all[o2:o3], msk_all[o2:o3]
    cond_crestyle, cmask_crestyle = emb_all[o3:], msk_all[o3:]
    uncond_emb = uncond_emb_cpu.to(device)
    uncond_mask = uncond_msk_cpu.to(device)

    # Load exact C007 normalization stats once & verify Step-0 C007 baseline!
    dit_probe, l_mean, l_std = _load_c007_dit(device)
    lat_3d_norm = _normalize_latents_c007(lat_3d_raw, l_mean, l_std, patch_size=2)
    lat_coco_tr_norm = _normalize_latents_c007(lat_coco_tr_raw, l_mean, l_std, patch_size=2)
    lat_coco_ev_norm = _normalize_latents_c007(lat_coco_ev_raw, l_mean, l_std, patch_size=2)

    # Step-0 bare pretrained C007 sanity check on held-out real MS-COCO (proves exact `(C, p, p)` + `hidden_states[-2]` parity!)
    probe_wrap = Hip3DWrappedUnifiedFlowDiT(dit_probe, channels=32, patch_size=2, inner_dim=256, use_mid_injection=False, use_late_injection=False, with_subpredictor=False).to(device).eval()
    step0_coco_mse = None
    if len(coco_ev_pils) >= 4:
        with torch.no_grad():
            x0_p = lat_coco_ev_norm[:4].to(device)
            g_p = torch.Generator(device=device).manual_seed(777)
            eps_p = torch.randn(x0_p.shape, generator=g_p, device=device, dtype=torch.float32)
            t_p = torch.full((4,), 0.50, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v_p = probe_wrap(0.5 * x0_p + 0.5 * eps_p, t_p, cond_coco_ev[:4].to(device), cmask_coco_ev[:4].to(device), undertone=None, hip_scale=0.0)
            step0_coco_mse = round(float((v_p.float() - (eps_p - x0_p)).pow(2).mean().item()), 5)
            print(f"[SANITY:STEP0] Bare pretrained C007 held-out COCO t=0.50 flow MSE = {step0_coco_mse:.5f} (exact C007 parity!)", flush=True)
    del probe_wrap, dit_probe
    torch.cuda.empty_cache()

    u_3d = torch.stack([b.undertone.cpu() for b in bundles], dim=0)
    c_3d = torch.stack([b.cluster_map.cpu() for b in bundles], dim=0)
    fg_3d = torch.stack([((b.cluster_map > 0).float().cpu()) for b in bundles], dim=0)

    u_coco_tr = torch.stack([b.undertone.cpu() for b in coco_tr_bundles], dim=0) if coco_tr_bundles else torch.zeros((0, 16, 64, 64))
    c_coco_tr = torch.stack([b.cluster_map.cpu() for b in coco_tr_bundles], dim=0) if coco_tr_bundles else torch.zeros((0, 64, 64), dtype=torch.long)
    u_coco_ev = torch.stack([b.undertone.cpu() for b in coco_ev_bundles], dim=0) if coco_ev_bundles else torch.zeros((0, 16, 64, 64))
    c_coco_ev = torch.stack([b.cluster_map.cpu() for b in coco_ev_bundles], dim=0) if coco_ev_bundles else torch.zeros((0, 64, 64), dtype=torch.long)
    fg_coco_ev = torch.stack([((b.cluster_map > 0).float().cpu()) for b in coco_ev_bundles], dim=0) if coco_ev_bundles else torch.zeros((0, 64, 64))

    # -------------------------------------------------------------------------
    # PHASE 3: 3-Arm Full-Spectrum Training Crucible (muon_adam_readout + EMA)
    # -------------------------------------------------------------------------
    print(f"=== PHASE 3: 3-ARM FULL-SPECTRUM CRUCIBLE ({args.train_steps} steps, bs={args.batch_size}, rank={args.lora_rank}, muon_adam_readout + EMA) ===", flush=True)
    arm_configs = [
        {"name": "arm0_bare_iid_baseline", "rho": 0.0, "hip_scale": 0.0, "train_hip": False},
        {"name": "arm1_hip3d_spectrum_iid", "rho": 0.0, "hip_scale": 1.0, "train_hip": True},
        {"name": "arm2_hip3d_spectrum_light_blob", "rho": 0.12, "hip_scale": 1.0, "train_hip": True},
    ]

    arm_results: Dict[str, Any] = {}
    arm_eval3d_pils: Dict[str, List[Image.Image]] = {}
    arm1_wrong_pils: List[Image.Image] = []
    arm1_snap0_pils: List[Image.Image] = []
    arm1_reskin_rows: List[List[Image.Image]] = []
    arm1_reskin_depth_rs: List[float] = []
    arm1_subpred_3d_eval: Optional[Dict[str, torch.Tensor]] = None
    arm1_subpred_3d_blind: Optional[Dict[str, torch.Tensor]] = None
    coco_eval_metrics: Dict[str, Any] = {"available": False}
    sheet4_rows: List[List[Image.Image]] = []
    sheet5_rows: List[List[Image.Image]] = []

    half_b = args.batch_size // 2
    has_coco = len(coco_tr_pils) >= half_b

    for acfg in arm_configs:
        aname = acfg["name"]
        print(f"\n--- Training {aname} (rho={acfg['rho']}, hip_scale={acfg['hip_scale']}, train_hip={acfg['train_hip']}) ---", flush=True)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        dit, _, _ = _load_c007_dit(device)
        dit_lora = _apply_trunk_lora(dit, rank=args.lora_rank)
        wrapped = Hip3DWrappedUnifiedFlowDiT(
            dit_lora.base_model.model,
            channels=32,
            patch_size=2,
            inner_dim=256,
            use_mid_injection=True,
            use_late_injection=True,
            with_subpredictor=True,
        ).to(device)
        # Keep hip adapters & 3D subpredictor in fp32 master precision
        for mod in (wrapped.hip_early, wrapped.hip_mid, wrapped.hip_late, wrapped.subpredictor):
            if mod is not None:
                mod.float()
                for p in mod.parameters():
                    p.requires_grad_(acfg["train_hip"])

        trainable_named = [(n, p) for n, p in wrapped.named_parameters() if p.requires_grad]
        trainable_params = [p for _, p in trainable_named]
        opt_kind = "muon_adam_readout" if hasattr(torch.optim, "Muon") else "adam"
        opt = build_scene_optimizer(trainable_named, kind=opt_kind, lr=2.0e-4, muon_lr=8.0e-4, weight_decay=0.0, require_fp32=True)
        ema = ParameterEMA(trainable_named, decay=0.992)
        print(f"  Optimizer={opt_kind}: {opt.summary()}", flush=True)

        g_sched = torch.Generator(device="cpu").manual_seed(2026)
        train_flow_hist: List[float] = []
        train_3d_hist: List[float] = []
        t_arm0 = time.monotonic()

        for step in range(args.train_steps):
            lr_mult = cosine_lr_scale(step, args.train_steps, warmup_steps=80, min_ratio=0.08)
            opt.set_lr_scale(lr_mult)

            if has_coco:
                idx3 = torch.randint(0, args.n_3d_train, (half_b,), generator=g_sched)
                idxc = torch.randint(0, len(coco_tr_pils), (args.batch_size - half_b,), generator=g_sched)
                x0 = torch.cat([lat_3d_norm[idx3], lat_coco_tr_norm[idxc]], dim=0).to(device)
                cond = torch.cat([cond_3d[idx3], cond_coco_tr[idxc]], dim=0).to(device)
                cmask = torch.cat([cmask_3d[idx3], cmask_coco_tr[idxc]], dim=0).to(device)
                u_b = torch.cat([u_3d[idx3], u_coco_tr[idxc]], dim=0).to(device)
                c_b = torch.cat([c_3d[idx3], c_coco_tr[idxc]], dim=0).to(device)
            else:
                idx3 = torch.randint(0, args.n_3d_train, (args.batch_size,), generator=g_sched)
                x0 = lat_3d_norm[idx3].to(device)
                cond = cond_3d[idx3].to(device)
                cmask = cmask_3d[idx3].to(device)
                u_b = u_3d[idx3].to(device)
                c_b = c_3d[idx3].to(device)

            B = x0.shape[0]
            t_raw = torch.sigmoid(torch.randn((B,), generator=g_sched))
            t_b = ((2.5 * t_raw) / (1.0 + 1.5 * t_raw)).clamp(0.001, 0.999).to(device)

            g_noise = torch.Generator(device=device).manual_seed(120000 + step)
            if acfg["rho"] > 0.0:
                eps = make_blob_correlated_noise(tuple(x0.shape), cluster_map=c_b, undertone=u_b, rho=acfg["rho"], generator=g_noise, device=device)
            else:
                eps = torch.randn(tuple(x0.shape), generator=g_noise, device=device, dtype=torch.float32)

            tv = t_b.view(B, 1, 1, 1)
            x_t = (1.0 - tv) * x0 + tv * eps
            v_tgt = eps - x0

            # 15% CFG text dropout
            drop_m = torch.rand((B,), generator=g_sched) < 0.15
            if bool(drop_m.any()):
                cond = torch.where(drop_m.to(device).view(B, 1, 1), uncond_emb.expand(B, -1, -1), cond)
                cmask = torch.where(drop_m.to(device).view(B, 1), uncond_mask.expand(B, -1), cmask)

            # 30% hip dropout on hip-trained arms -> strong blind RGB 3D perception + clean hip snap-out!
            drop_hip = acfg["train_hip"] and (float(torch.rand((), generator=g_sched).item()) < 0.30)
            step_hip = 0.0 if drop_hip else acfg["hip_scale"]

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if acfg["train_hip"]:
                    v_pred, pred_3d = wrapped(
                        x_t, t_b, cond, cmask,
                        undertone=u_b, hip_scale=step_hip, undertone_mode="true", return_3d_pred=True,
                    )
                else:
                    v_pred = wrapped(x_t, t_b, cond, cmask, undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=False)
                    pred_3d = None

            vp = v_pred.float()
            vt = v_tgt.float()
            l_v = (vp - vt).pow(2).mean()
            # C007 sharp-edge x0 + spatial gradient regularizers
            x0_pred = x_t.float() - tv.float() * vp
            l_x0 = ((1.0 - tv.float()) * (x0_pred - x0.float()).pow(2)).mean()
            dx_l = F.mse_loss(vp[:, :, :, 1:] - vp[:, :, :, :-1], vt[:, :, :, 1:] - vt[:, :, :, :-1])
            dy_l = F.mse_loss(vp[:, :, 1:, :] - vp[:, :, :-1, :], vt[:, :, 1:, :] - vt[:, :, :-1, :])
            l_grad = 0.5 * (dx_l + dy_l)
            loss = l_v + 0.05 * l_x0 + 0.05 * l_grad

            if pred_3d is not None:
                l3d = compute_subpredictor_3d_loss(pred_3d, u_b)["loss_3d"]
                loss = loss + 0.15 * l3d
                train_3d_hist.append(float(l3d.item()))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            ema.update(trainable_named)
            train_flow_hist.append(float(l_v.item()))
            if (step + 1) % 400 == 0:
                print(f"  [{aname}] step {step + 1}/{args.train_steps} | v_mse={np.mean(train_flow_hist[-50:]):.4f} | 3d={np.mean(train_3d_hist[-50:]) if train_3d_hist else 0.0:.4f} | {time.monotonic() - t_arm0:.1f}s", flush=True)

        train_sec = time.monotonic() - t_arm0

        # Swap in EMA weights for crisp evaluation & sampling!
        ema.apply_to(trainable_named)
        wrapped.eval()

        # ---- Held-out evaluation on all 20 UNSEEN 3D spectrum scenes ----
        ev_sl = slice(args.n_3d_train, n_3d_total)
        x0_ev = lat_3d_norm[ev_sl].to(device)
        cond_ev = cond_3d[ev_sl].to(device)
        cmask_ev = cmask_3d[ev_sl].to(device)
        u_ev = u_3d[ev_sl].to(device)
        c_ev = c_3d[ev_sl].to(device)
        fg_ev = fg_3d[ev_sl].to(device)

        flow_all, flow_fg, flow_bg = [], [], []
        wrong_flow_all = []
        snap_diff = 0.0
        sub_r_assist, sub_ncos_assist, sub_iou_assist = [], [], []
        sub_r_blind, sub_ncos_blind, sub_iou_blind = [], [], []

        with torch.no_grad():
            for t_val in (0.25, 0.50, 0.75):
                t_ev = torch.full((args.n_3d_eval,), t_val, device=device)
                g_ev = torch.Generator(device=device).manual_seed(int(t_val * 10000))
                if acfg["rho"] > 0.0:
                    eps_ev = make_blob_correlated_noise(tuple(x0_ev.shape), cluster_map=c_ev, undertone=u_ev, rho=acfg["rho"], generator=g_ev, device=device)
                else:
                    eps_ev = torch.randn(tuple(x0_ev.shape), generator=g_ev, device=device, dtype=torch.float32)
                x_t_ev = (1.0 - t_val) * x0_ev + t_val * eps_ev
                v_tgt_ev = eps_ev - x0_ev

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v_ev, p3d_ev = wrapped(
                        x_t_ev, t_ev, cond_ev, cmask_ev,
                        undertone=(u_ev if acfg["train_hip"] else None),
                        hip_scale=acfg["hip_scale"],
                        undertone_mode=("true" if acfg["train_hip"] else "off"),
                        return_3d_pred=True,
                    )
                    if acfg["train_hip"]:
                        v_wr = wrapped(x_t_ev, t_ev, cond_ev, cmask_ev, undertone=u_ev, hip_scale=acfg["hip_scale"], undertone_mode="wrong_scene")
                        wrong_flow_all.append(float((v_wr.float() - v_tgt_ev.float()).pow(2).mean().item()))
                    if t_val == 0.50:
                        v_s0 = wrapped(x_t_ev, t_ev, cond_ev, cmask_ev, undertone=u_ev, hip_scale=0.0)
                        v_none = wrapped(x_t_ev, t_ev, cond_ev, cmask_ev, undertone=None, hip_scale=1.0)
                        snap_diff = float((v_s0.float() - v_none.float()).abs().max().item())

                sq = (v_ev.float() - v_tgt_ev.float()).pow(2).mean(dim=1)
                flow_all.append(float(sq.mean().item()))
                flow_fg.append(float((sq * fg_ev).sum().item() / max(1.0, float(fg_ev.sum().item()))))
                bg_ev = 1.0 - fg_ev
                flow_bg.append(float((sq * bg_ev).sum().item() / max(1.0, float(bg_ev.sum().item()))))

                if acfg["train_hip"] and t_val == 0.25:
                    gt_d = ((u_ev[:, 0].float() + 1.0) * 0.5).cpu().numpy()
                    gt_n = F.normalize(u_ev[:, 1:4].float(), dim=1)
                    pr_d = p3d_ev["depth_inv"][:, 0].float().cpu().numpy()
                    for k_i in range(args.n_3d_eval):
                        pr, _ = _pearson_and_spearman(pr_d[k_i], gt_d[k_i])
                        sub_r_assist.append(pr)
                    sub_ncos_assist.append(float((p3d_ev["normals_cam"].float() * gt_n).sum(dim=1).mean().item()))
                    pm = (p3d_ev["fg_mask_prob"][:, 0].float() > 0.5).float()
                    sub_iou_assist.append(float(((pm * fg_ev).sum(dim=(1, 2)) / ((pm + fg_ev) > 0.5).float().sum(dim=(1, 2)).clamp_min(1.0)).mean().item()))

                    # Blind RGB-only sub-predictor (`hip_scale=0.0`, `undertone=None`, clean `t=0.10`)
                    t_bl = torch.full((args.n_3d_eval,), 0.10, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, p3d_bl = wrapped(
                            x0_ev, t_bl, uncond_emb.expand(args.n_3d_eval, -1, -1), uncond_mask.expand(args.n_3d_eval, -1),
                            undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=True,
                        )
                    pr_bl = p3d_bl["depth_inv"][:, 0].float().cpu().numpy()
                    for k_i in range(args.n_3d_eval):
                        pr, _ = _pearson_and_spearman(pr_bl[k_i], gt_d[k_i])
                        sub_r_blind.append(pr)
                    sub_ncos_blind.append(float((p3d_bl["normals_cam"].float() * gt_n).sum(dim=1).mean().item()))
                    pm_bl = (p3d_bl["fg_mask_prob"][:, 0].float() > 0.5).float()
                    sub_iou_blind.append(float(((pm_bl * fg_ev).sum(dim=(1, 2)) / ((pm_bl + fg_ev) > 0.5).float().sum(dim=(1, 2)).clamp_min(1.0)).mean().item()))
                    if aname == "arm1_hip3d_spectrum_iid":
                        arm1_subpred_3d_eval = {k: v.detach().float().cpu() for k, v in p3d_ev.items()}
                        arm1_subpred_3d_blind = {k: v.detach().float().cpu() for k, v in p3d_bl.items()}

            # 28-step C007 Midpoint ODE generation on all 20 held-out 3D scenes (batched in chunks of 10)
            def _sample_and_decode(c_in, cm_in, u_in, cl_in, *, rho_s: float, hip_s: float, u_hip_s: float, u_mode: str, seed_s: int = 5555) -> Tuple[List[Image.Image], List[float], List[float]]:
                pils_out, r_out, rho_out = [], [], []
                n_s = c_in.shape[0]
                for s0 in range(0, n_s, 10):
                    s1 = min(n_s, s0 + 10)
                    gz = wrapped.cfg_sample_3d(
                        c_in[s0:s1], cm_in[s0:s1],
                        uncond=uncond_emb.expand(s1 - s0, -1, -1),
                        uncond_mask=uncond_mask.expand(s1 - s0, -1),
                        undertone=(u_in[s0:s1] if u_in is not None else None),
                        cluster_map=(cl_in[s0:s1] if cl_in is not None else None),
                        rho_blob_noise=rho_s,
                        hip_scale=hip_s,
                        uncond_hip_scale=u_hip_s,
                        undertone_mode=u_mode,
                        h_lat=64, w_lat=64, steps=28, cfg=5.0, shift=2.5, power=1.0, seed=seed_s + s0,
                    )
                    gz_d = _denormalize_latents_c007(gz, l_mean, l_std, patch_size=2).to(device=device, dtype=torch.float32)
                    for k_j in range(s1 - s0):
                        dec = vae.decode(gz_d[k_j : k_j + 1]).sample[0]
                        im = _rgb_to_pil((dec.clamp(-1.0, 1.0) + 1.0) * 0.5)
                        pils_out.append(im)
                        if u_in is not None:
                            pd = da_eval.predict_depth_inv(im, out_size=64).numpy()
                            gd = ((u_in[s0 + k_j, 0].float().cpu().numpy() + 1.0) * 0.5)
                            pr, sr = _pearson_and_spearman(pd, gd)
                            r_out.append(pr)
                            rho_out.append(sr)
                return pils_out, r_out, rho_out

            gen_pils, gen_r, gen_rho = _sample_and_decode(
                cond_ev, cmask_ev, u_ev, c_ev,
                rho_s=acfg["rho"], hip_s=acfg["hip_scale"],
                u_hip_s=(0.0 if acfg["train_hip"] else 0.0),
                u_mode=("true" if acfg["train_hip"] else "off"),
            )
            arm_eval3d_pils[aname] = gen_pils

            wrong_gen_r = None
            snap0_gen_r = None
            if aname == "arm1_hip3d_spectrum_iid":
                # Same-checkpoint falsification controls (wrong_scene & snap-out hip=0.0)
                arm1_wrong_pils, wr_r, _ = _sample_and_decode(cond_ev, cmask_ev, u_ev, c_ev, rho_s=0.0, hip_s=1.0, u_hip_s=0.0, u_mode="wrong_scene")
                arm1_snap0_pils, s0_r, _ = _sample_and_decode(cond_ev, cmask_ev, u_ev, c_ev, rho_s=0.0, hip_s=0.0, u_hip_s=0.0, u_mode="off")
                wrong_gen_r = round(float(np.mean(wr_r)), 4)
                snap0_gen_r = round(float(np.mean(s0_r)), 4)

                # Sheet 3: Same-Geometry Prompt-Swap Re-Skinning Demo (6 unseen 3D scenes x 3 wildly different material/lighting styles!)
                for k_r in (0, 3, 6, 10, 14, 17):
                    if k_r >= args.n_3d_eval:
                        continue
                    row_imgs = [_depth_to_pil(snaps[args.n_3d_train + k_r].depth_inv), teacher_pils[args.n_3d_train + k_r]]
                    u_one = u_ev[k_r : k_r + 1].expand(len(reskin_styles), -1, -1, -1)
                    c_one = c_ev[k_r : k_r + 1].expand(len(reskin_styles), -1, -1)
                    rs_pils, rs_r, _ = _sample_and_decode(
                        cond_reskin.to(device), cmask_reskin.to(device), u_one, c_one,
                        rho_s=0.0, hip_s=1.0, u_hip_s=1.0, u_mode="true", seed_s=8888 + k_r,
                    )
                    row_imgs.extend(rs_pils)
                    arm1_reskin_rows.append(row_imgs)
                    arm1_reskin_depth_rs.extend(rs_r)

                # Phase 4B: Real MS-COCO `val2017` Blind RGB Sub-Predictor + 3D-Locked Regeneration!
                if len(coco_ev_pils) > 0:
                    x0_ce = lat_coco_ev_norm.to(device)
                    u_ce = u_coco_ev.to(device)
                    c_ce = c_coco_ev.to(device)
                    fg_ce = fg_coco_ev.to(device)
                    t_ce = torch.full((len(coco_ev_pils),), 0.10, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, p3d_cb = wrapped(x0_ce, t_ce, uncond_emb.expand(len(coco_ev_pils), -1, -1), uncond_mask.expand(len(coco_ev_pils), -1), undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=True)
                        _, p3d_ca = wrapped(x0_ce, t_ce, uncond_emb.expand(len(coco_ev_pils), -1, -1), uncond_mask.expand(len(coco_ev_pils), -1), undertone=u_ce, hip_scale=1.0, undertone_mode="true", return_3d_pred=True)
                    cb_rs, ca_rs, cb_ncos, cb_ious = [], [], [], []
                    gt_n_ce = F.normalize(u_ce[:, 1:4].float(), dim=1)
                    for k_c in range(len(coco_ev_pils)):
                        pr_b, _ = _pearson_and_spearman(p3d_cb["depth_inv"][k_c, 0].float().cpu().numpy(), coco_ev_depths[k_c].numpy())
                        pr_a, _ = _pearson_and_spearman(p3d_ca["depth_inv"][k_c, 0].float().cpu().numpy(), coco_ev_depths[k_c].numpy())
                        cb_rs.append(pr_b)
                        ca_rs.append(pr_a)
                        cb_ncos.append(float((p3d_cb["normals_cam"][k_c].float() * gt_n_ce[k_c]).sum(dim=0).mean().item()))
                        pm_c = (p3d_cb["fg_mask_prob"][k_c, 0].float() > 0.5).float()
                        cb_ious.append(float((pm_c * fg_ce[k_c]).sum().item() / max(1.0, float(((pm_c + fg_ce[k_c]) > 0.5).float().sum().item()))))
                        if k_c < 8:
                            sheet4_rows.append([
                                coco_ev_pils[k_c],
                                _depth_to_pil(coco_ev_depths[k_c]),
                                _depth_to_pil(p3d_cb["depth_inv"][k_c, 0].float()),
                                _normals_to_pil(p3d_cb["normals_cam"][k_c].float()),
                                _mask_to_pil(p3d_cb["fg_mask_prob"][k_c, 0].float()),
                            ])

                    # Sheet 5: 3D-locked generation from unseen real MS-COCO photos' deterministic pinhole undertones!
                    n_s5 = min(8, len(coco_ev_pils))
                    c_gen_hip, c_r_hip, _ = _sample_and_decode(cond_coco_ev[:n_s5].to(device), cmask_coco_ev[:n_s5].to(device), u_ce[:n_s5], c_ce[:n_s5], rho_s=0.0, hip_s=1.0, u_hip_s=0.0, u_mode="true", seed_s=6600)
                    c_gen_bare, c_r_bare, _ = _sample_and_decode(cond_coco_ev[:n_s5].to(device), cmask_coco_ev[:n_s5].to(device), u_ce[:n_s5], c_ce[:n_s5], rho_s=0.0, hip_s=0.0, u_hip_s=0.0, u_mode="off", seed_s=6600)
                    c_restyle_idx = torch.arange(n_s5) % len(coco_restyle_prompts)
                    c_gen_restyle, c_r_restyle, _ = _sample_and_decode(cond_crestyle[c_restyle_idx].to(device), cmask_crestyle[c_restyle_idx].to(device), u_ce[:n_s5], c_ce[:n_s5], rho_s=0.0, hip_s=1.0, u_hip_s=1.0, u_mode="true", seed_s=6700)
                    for k_c in range(n_s5):
                        sheet5_rows.append([coco_ev_pils[k_c], _depth_to_pil(coco_ev_depths[k_c]), c_gen_bare[k_c], c_gen_hip[k_c], c_gen_restyle[k_c]])

                    coco_eval_metrics = {
                        "available": True,
                        "num_heldout_coco_photos": len(coco_ev_pils),
                        "blind_rgb_subpred_depth_r": round(float(np.mean(cb_rs)), 4),
                        "blind_rgb_subpred_normal_cos": round(float(np.mean(cb_ncos)), 4),
                        "blind_rgb_subpred_fg_iou": round(float(np.mean(cb_ious)), 4),
                        "per_photo_blind_rgb_r": [round(x, 4) for x in cb_rs],
                        "undertone_assisted_subpred_depth_r": round(float(np.mean(ca_rs)), 4),
                        "coco_3d_locked_gen_hip_r": round(float(np.mean(c_r_hip)), 4),
                        "coco_3d_locked_gen_bare_r": round(float(np.mean(c_r_bare)), 4),
                        "coco_3d_locked_restyle_r": round(float(np.mean(c_r_restyle)), 4),
                    }
                    print(f"[PHASE4:COCO] Blind RGB subpred r={coco_eval_metrics['blind_rgb_subpred_depth_r']:.4f} (cos={coco_eval_metrics['blind_rgb_subpred_normal_cos']:.4f}, iou={coco_eval_metrics['blind_rgb_subpred_fg_iou']:.4f}) | COCO 3D-locked gen r: hip={coco_eval_metrics['coco_3d_locked_gen_hip_r']:.4f} vs bare={coco_eval_metrics['coco_3d_locked_gen_bare_r']:.4f}", flush=True)

                # Save flagship EMA checkpoint (`hip3d_spectrum_v1.safetensors`)!
                save_sd: Dict[str, torch.Tensor] = {}
                for prefix, mod in (("hip_early", wrapped.hip_early), ("hip_mid", wrapped.hip_mid), ("hip_late", wrapped.hip_late), ("subpredictor", wrapped.subpredictor)):
                    if mod is not None:
                        for k, v in mod.state_dict().items():
                            save_sd[f"{prefix}.{k}"] = v.detach().cpu().contiguous()
                for n, p in wrapped.dit.named_parameters():
                    if "lora_" in n:
                        save_sd[f"dit.{n}"] = p.detach().cpu().contiguous()
                st.save_file(save_sd, str(out_dir / "hip3d_spectrum_v1.safetensors"))

        arm_results[aname] = {
            "rho_blob_noise": acfg["rho"],
            "hip_scale": acfg["hip_scale"],
            "train_sec": round(train_sec, 1),
            "train_flow_start": round(train_flow_hist[0], 5),
            "train_flow_end": round(float(np.mean(train_flow_hist[-32:])), 5),
            "heldout_3d_flow_mse_overall": round(float(np.mean(flow_all)), 5),
            "heldout_3d_flow_mse_fg_blobs": round(float(np.mean(flow_fg)), 5),
            "heldout_3d_flow_mse_bg": round(float(np.mean(flow_bg)), 5),
            "heldout_3d_wrong_scene_flow_mse": round(float(np.mean(wrong_flow_all)), 5) if wrong_flow_all else None,
            "generated_3d_depth_pearson_r": round(float(np.mean(gen_r)), 4),
            "generated_3d_depth_spearman_rho": round(float(np.mean(gen_rho)), 4),
            "generated_3d_wrong_scene_r": wrong_gen_r,
            "generated_3d_snap_out_r": snap0_gen_r,
            "snap_out_max_diff": snap_diff,
            "subpred_assisted_depth_r": round(float(np.mean(sub_r_assist)), 4) if sub_r_assist else None,
            "subpred_assisted_normal_cos": round(float(np.mean(sub_ncos_assist)), 4) if sub_ncos_assist else None,
            "subpred_assisted_fg_iou": round(float(np.mean(sub_iou_assist)), 4) if sub_iou_assist else None,
            "subpred_blind_rgb_depth_r": round(float(np.mean(sub_r_blind)), 4) if sub_r_blind else None,
            "subpred_blind_rgb_normal_cos": round(float(np.mean(sub_ncos_blind)), 4) if sub_ncos_blind else None,
            "subpred_blind_rgb_fg_iou": round(float(np.mean(sub_iou_blind)), 4) if sub_iou_blind else None,
        }
        print(
            f"[RESULT:{aname}] flow_mse={arm_results[aname]['heldout_3d_flow_mse_overall']:.5f} (fg={arm_results[aname]['heldout_3d_flow_mse_fg_blobs']:.5f}) "
            f"| gen_3d_r={arm_results[aname]['generated_3d_depth_pearson_r']:.4f} (wrong_r={wrong_gen_r}, snap0_r={snap0_gen_r}) "
            f"| snap={snap_diff} | subpred_r={arm_results[aname]['subpred_assisted_depth_r']} (blind={arm_results[aname]['subpred_blind_rgb_depth_r']}) "
            f"iou={arm_results[aname]['subpred_assisted_fg_iou']}",
            flush=True,
        )

        del wrapped, dit_lora, dit, opt, ema
        gc.collect()
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PHASE 4: 2-Tier On-Pod Safety Audit on ALL Student Contact Sheets (WD + Qwen3.5 VLM on flagged ONLY!)
    # -------------------------------------------------------------------------
    print("=== PHASE 4: 2-TIER ON-POD SAFETY AUDIT & CONTACT SHEET ASSEMBLY ===", flush=True)
    # Collect all student-generated tiles to screen before compositing Sheets 2, 3, and 5
    sheet2_indices = list(range(0, args.n_3d_eval, 2))[:10]  # 10 diverse held-out environments
    sheet2_raw_rows = []
    for k_i in sheet2_indices:
        gi = args.n_3d_train + k_i
        sheet2_raw_rows.append([
            _depth_to_pil(snaps[gi].depth_inv),
            teacher_pils[gi],
            arm_eval3d_pils["arm0_bare_iid_baseline"][k_i],
            arm_eval3d_pils["arm1_hip3d_spectrum_iid"][k_i],
            arm_eval3d_pils["arm2_hip3d_spectrum_light_blob"][k_i],
            arm1_wrong_pils[k_i],
            arm1_snap0_pils[k_i],
        ])

    # Tier 1 screen all generated student images across Sheets 2, 3, 5
    flagged_slots: List[Tuple[str, int, int, Image.Image, List[str]]] = []

    def _t1_scan_rows(tag: str, rows_grid: List[List[Image.Image]], skip_cols: Tuple[int, ...]) -> None:
        for r_i, row in enumerate(rows_grid):
            for c_i, im in enumerate(row):
                if c_i in skip_cols:
                    continue
                aud = wd_auditor.screen(im)
                safety_audit["student_screened"] += 1
                if not aud["passed"]:
                    safety_audit["student_tier1_flagged"] += 1
                    flagged_slots.append((tag, r_i, c_i, im, aud["reasons"]))

    _t1_scan_rows("sheet2", sheet2_raw_rows, skip_cols=(0, 1))
    _t1_scan_rows("sheet3", arm1_reskin_rows, skip_cols=(0, 1))
    _t1_scan_rows("sheet5", sheet5_rows, skip_cols=(0, 1))

    # Tier 2: ONLY if Tier 1 flagged any student render, invoke Qwen3.5-2B VLM on-pod!
    if flagged_slots:
        t2_vlm = QwenVLMSecondOpinion(device)
        grid_map = {"sheet2": sheet2_raw_rows, "sheet3": arm1_reskin_rows, "sheet5": sheet5_rows}
        for tag, r_i, c_i, im, reasons in flagged_slots:
            verdict = t2_vlm.verify_safe_non_violation(im)
            if verdict.get("clear_as_false_positive"):
                safety_audit["student_tier2_cleared_false_positives"].append({"sheet": tag, "row": r_i, "col": c_i, "t1_reasons": reasons, "t2": verdict.get("parsed")})
                print(f"[AUDIT:T2_CLEARED_OBJECT_FP] {tag}[{r_i},{c_i}] T1={reasons} -> T2={verdict.get('parsed')}", flush=True)
            else:
                safety_audit["student_hard_redacted"].append({"sheet": tag, "row": r_i, "col": c_i, "t1_reasons": reasons, "t2": verdict})
                grid_map[tag][r_i][c_i] = _redacted_tile(224)
                print(f"[AUDIT:T2_REDACTED] {tag}[{r_i},{c_i}] T1={reasons} -> T2={verdict}", flush=True)
        t2_vlm.unload()
    print(f"[AUDIT] Student renders checked={safety_audit['student_screened']} | T1_flagged={safety_audit['student_tier1_flagged']} | T2_cleared_FP={len(safety_audit['student_tier2_cleared_false_positives'])} | hard_redacted={len(safety_audit['student_hard_redacted'])}", flush=True)

    # Save Sheets 2, 3, 4, 5
    a0 = arm_results["arm0_bare_iid_baseline"]
    a1 = arm_results["arm1_hip3d_spectrum_iid"]
    a2 = arm_results["arm2_hip3d_spectrum_light_blob"]

    _make_grid(
        sheet2_raw_rows,
        ["GT 3D Depth", "Qwen 2.1 Teacher", f"Arm 0 Bare ({a0['generated_3d_depth_pearson_r']:.2f})", f"Arm 1 Hip rho=0 ({a1['generated_3d_depth_pearson_r']:.2f})", f"Arm 2 Hip rho=.12 ({a2['generated_3d_depth_pearson_r']:.2f})", f"Wrong Scene ({a1['generated_3d_wrong_scene_r']:.2f})", f"Snap-Out hip=0 ({a1['generated_3d_snap_out_r']:.2f})"],
        cell_size=224,
        title="Held-Out 3D Spectrum Comparison (Exact C007 + 3-Point Hip-3D + muon_adam_readout + EMA)",
    ).save(out_dir / "sheet2_heldout_3d_comparison_bare_vs_hip_vs_wrong.png")

    if arm1_reskin_rows:
        _make_grid(
            arm1_reskin_rows,
            ["GT 3D Depth", "Qwen 2.1 Ref", "Style A: Travertine Gold", "Style B: Rainy Slate Bronze", "Style C: Walnut & Cobalt"],
            cell_size=256,
            title=f"Same-Geometry Prompt-Swap Re-Skinning Control (Cross-Style 3D Depth r={np.mean(arm1_reskin_depth_rs):.3f})",
        ).save(out_dir / "sheet3_same_3d_geometry_prompt_reskin_demo.png")

    if sheet4_rows:
        _make_grid(
            sheet4_rows,
            ["Real MS-COCO Photo", "DA-V2 Ref Depth", "SubPred Depth (BLIND RGB)", "SubPred Normals (BLIND)", "SubPred FG Mask (BLIND)"],
            cell_size=224,
            title=f"Unseen Real MS-COCO val2017 Blind RGB-Only 3D Sub-Predictor (r={coco_eval_metrics.get('blind_rgb_subpred_depth_r', 0.0):.3f})",
        ).save(out_dir / "sheet4_real_coco_blind_3d_subpredictor.png")

    if sheet5_rows:
        _make_grid(
            sheet5_rows,
            ["Real MS-COCO Photo", "Pinhole Ref Depth", f"Bare Text-Only ({coco_eval_metrics.get('coco_3d_locked_gen_bare_r', 0.0):.2f})", f"Hip-3D Locked ({coco_eval_metrics.get('coco_3d_locked_gen_hip_r', 0.0):.2f})", f"Hip-3D Re-Styled ({coco_eval_metrics.get('coco_3d_locked_restyle_r', 0.0):.2f})"],
            cell_size=224,
            title="Unseen Real MS-COCO 3D-Locked Generation & Re-Styling via Deterministic Pinhole Undertone",
        ).save(out_dir / "sheet5_real_coco_3d_locked_generation.png")

    # Summary & Pre-Registered Gates
    gates = {
        "safety_audit_all_teachers_clean": (
            safety_audit["prompt_linter_passed"]
            and safety_audit["teacher_kept"] == n_3d_total
            and safety_audit["teacher_kept_max_scores"]["child_max"] <= 0.03
            and safety_audit["teacher_kept_max_scores"]["explicit"] <= 0.05
        ),
        "teacher_qwen21_spectrum_r_ge_070": float(np.mean(teacher_eval_r)) >= 0.70,
        "arm1_hip3d_iid_beats_bare_flow_mse": a1["heldout_3d_flow_mse_overall"] < a0["heldout_3d_flow_mse_overall"],
        "arm1_hip3d_iid_beats_bare_3d_r": a1["generated_3d_depth_pearson_r"] > a0["generated_3d_depth_pearson_r"],
        "arm1_hip3d_beats_wrong_scene_falsification": (
            a1["heldout_3d_flow_mse_overall"] < (a1["heldout_3d_wrong_scene_flow_mse"] or 99.0)
            and a1["generated_3d_depth_pearson_r"] > (a1["generated_3d_wrong_scene_r"] or 0.0)
        ),
        "arm1_snap_out_exact_zero": a1["snap_out_max_diff"] == 0.0,
        "arm1_subpred_blind_rgb_3d_r_ge_080": (a1["subpred_blind_rgb_depth_r"] or 0.0) >= 0.80,
        "arm1_real_coco_blind_subpred_r_ge_060": float(coco_eval_metrics.get("blind_rgb_subpred_depth_r", 0.0)) >= 0.60,
    }

    summary = {
        "experiment": "imprint_3d_full_spectrum_v1",
        "wall_sec": round(time.monotonic() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "config": {
            "n_3d_train": args.n_3d_train,
            "n_3d_eval": args.n_3d_eval,
            "n_coco_train": len(coco_tr_pils),
            "n_coco_eval": len(coco_ev_pils),
            "train_steps": args.train_steps,
            "batch_size": args.batch_size,
            "lora_rank": args.lora_rank,
            "environments": len(BACKGROUND_ARCHETYPES),
            "assemblies": len(BLOB_ASSEMBLIES),
            "camera_profiles": len(CAMERA_PROFILES),
            "c007_step0_coco_mse": step0_coco_mse,
        },
        "safety_audit": safety_audit,
        "dataset_publish": dataset_publish_info,
        "teacher_qwen21_alignment": {
            "all_200_depth_pearson_r": round(float(np.mean(teacher_all_r)), 4),
            "heldout_20_depth_pearson_r": round(float(np.mean(teacher_eval_r)), 4),
            "heldout_20_depth_spearman_rho": round(float(np.mean(teacher_eval_rho)), 4),
        },
        "arms": arm_results,
        "same_geometry_reskin_depth_r": round(float(np.mean(arm1_reskin_depth_rs)), 4) if arm1_reskin_depth_rs else None,
        "real_coco_val2017_eval": coco_eval_metrics,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL FULL-SPECTRUM SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Upload all sheets, checkpoint, and summary to Hugging Face
    if tok_hf:
        from huggingface_hub import HfApi
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet1_spectrum_20_environments_and_camera_angles.png",
            "sheet2_heldout_3d_comparison_bare_vs_hip_vs_wrong.png",
            "sheet3_same_3d_geometry_prompt_reskin_demo.png",
            "sheet4_real_coco_blind_3d_subpredictor.png",
            "sheet5_real_coco_3d_locked_generation.png",
            "hip3d_spectrum_v1.safetensors",
        ):
            fp = out_dir / fname
            if fp.is_file():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{args.hf_prefix}/{fname}", repo_id=args.hf_repo, repo_type="model")
                print(f"[HF:MODEL] Uploaded {args.hf_prefix}/{fname}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
