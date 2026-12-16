#!/usr/bin/env python3
"""End-to-End Proof-of-Concept: Runtime 3D Blobs -> Deterministic Undertone -> Objective 3D Rationality.

Runs on a single RTX PRO 6000 Blackwell (96 GB) pod (Phase 1 against local headless ComfyUI,
then ComfyUI exits cleanly so Phases 2-3 own the full 96 GB VRAM):

  Phase 1 — Runtime 3D Benchmark + Qwen Image 2.1 Turbo Teacher Painting:
    - Benchmarks GPU runtime speed of `render_scene_3d` + `undertone_from_scene_snap` at 64x64 and 512x512.
    - Generates 40 deterministic 3D scenes (32 train + 8 strictly disjoint held-out eval) spanning all
      10 expanded architectural/outdoor backgrounds x 4 superimposed 3D blob assemblies.
    - Paints all 40 scenes using Qwen Image 2.1 Turbo + Fun ControlNet Union depth control (8-step,
      zero pixel drift) via local ComfyUI -> photorealistic RGB strictly locked to exact 3D geometry.
    - Measures Depth-Anything-V2 alignment of the teacher renders vs analytical 3D ground truth.

  Phase 2 — Controlled 4-Arm 3D Rationality Crucible on Pretrained UnifiedFlowDiT (C007):
    - Encodes all 40 teacher RGBs with FLUX.2 32ch fp32 VAE (using exact C007 latent_mean/latent_std)
      and scene prompts with Lucia 2B (`Qwen/Qwen3.5-2B` + `qwen3.5-2b-think-symbolic-image`).
    - Trains 4 matched-seed arms (240 steps, batch=4, DualMuonAdamOptimizer, frozen C007 trunk +
      identical rank-16 LoRA across all 4 arms + zero-born hip-attached 3D adapter & 3D sub-predictor):
        * Arm 0 (`arm0_bare_iid_noise`): standard i.i.d. noise (rho=0), hip_scale=0 (baseline)
        * Arm 1 (`arm1_blob_noise_only`): variance-preserving blob-correlated noise (rho=0.40), hip_scale=0
        * Arm 2 (`arm2_hip_3d_true`): hip-attached 16-ch deterministic 3D undertone + blob noise (rho=0.40) + 3D sub-predictor
        * Arm 3 (`arm3_hip_3d_wrong_scene`): identical hip adapter + sub-predictor fed rolled mismatched 3D scene (falsification control)
    - Evaluates all 4 arms on the 8 HELD-OUT unseen 3D scenes:
        * Held-out flow MSE (overall, inside_fg_blobs, background)
        * Generated 512x512 RGB Depth-Anything-V2 Pearson r & Spearman rho vs exact analytical 3D depth!
        * Bit-exact snap-out identity (`hip_scale=0.0` == bare LoRA trunk)
        * 3D sub-predictor accuracy (depth Pearson r, normal cosine similarity, fg blob IoU)

  Phase 3 — Real-Image Zero-Shot Transfer Probe (MS-COCO val2017):
    - Extracts deterministic 16-ch 3D undertones from 8 real COCO photos via `Depth-Anything-V2` +
      `extract_undertone_from_real_image(...)` (zero extra neural models) and runs Arm 2's trained
      3D sub-predictor on the real COCO FLUX.2 latents to recover depth, normals, and foreground masks!

  Phase 4 — Contact Sheets, Checkpoint & Hugging Face Hub Upload:
    - Saves 3 diagnostic PNG contact sheets + `summary.json` + `arm2_hip3d_and_subpredictor.safetensors`
      and uploads to `AbstractPhil/lucia-diffusion-flow-loras/imprint_3d_blob_rationality_proto/`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lucia_flow_exp.imprint_3d import (
    BACKGROUND_ARCHETYPES,
    BLOB_ASSEMBLIES,
    Hip3DWrappedUnifiedFlowDiT,
    build_random_scene_spec,
    compute_subpredictor_3d_loss,
    extract_undertone_from_real_image,
    make_blob_correlated_noise,
    render_scene_3d,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_layers import assert_safe_prompt, build_pass1_t2i_fun_control_graph


# =============================================================================
# Visual & Metric Utilities
# =============================================================================
def _depth_to_pil(d: torch.Tensor) -> Image.Image:
    arr = (d.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def _normals_to_pil(n: torch.Tensor) -> Image.Image:
    # Accepts [H, W, 3] or [3, H, W] in [-1, 1]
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
            [24, 28, 38],     # 0: background / pruned
            [72, 202, 255],   # 1: nearest cluster
            [255, 166, 77],   # 2
            [110, 231, 133],  # 3
            [244, 114, 182],  # 4
            [196, 148, 255],  # 5
            [253, 224, 71],   # 6
            [251, 113, 133],  # 7
            [45, 212, 191],   # 8
        ],
        dtype=np.uint8,
    )
    arr = cm.detach().cpu().numpy().astype(np.int64)
    idx = np.where(arr <= 0, 0, ((arr - 1) % (len(palette) - 1)) + 1)
    return Image.fromarray(palette[idx], mode="RGB")


def _mask_to_pil(m: torch.Tensor) -> Image.Image:
    arr = (m.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def _make_grid(rows: List[List[Image.Image]], headers: List[str], cell_size: int = 256) -> Image.Image:
    n_rows = len(rows)
    n_cols = len(headers)
    hdr_h = 34
    pad = 4
    w = n_cols * cell_size + (n_cols + 1) * pad
    h = hdr_h + n_rows * cell_size + (n_rows + 1) * pad
    canvas = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for c_i, title in enumerate(headers):
        x0 = pad + c_i * (cell_size + pad)
        draw.text((x0 + 6, 9), title, fill=(235, 240, 250))
    for r_i, row in enumerate(rows):
        y0 = hdr_h + pad + r_i * (cell_size + pad)
        for c_i, im in enumerate(row):
            x0 = pad + c_i * (cell_size + pad)
            canvas.paste(im.convert("RGB").resize((cell_size, cell_size), Image.BICUBIC), (x0, y0))
    return canvas


def _pearson_and_spearman(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    if af.std() < 1e-8 or bf.std() < 1e-8:
        return 0.0, 0.0
    pr = float(np.corrcoef(af, bf)[0, 1])
    ra = np.argsort(np.argsort(af)).astype(np.float64)
    rb = np.argsort(np.argsort(bf)).astype(np.float64)
    sr = float(np.corrcoef(ra, rb)[0, 1])
    return pr, sr


# =============================================================================
# Headless ComfyUI Client (Qwen Image 2.1 Turbo Teacher)
# =============================================================================
class ComfyClient:
    def __init__(self, base_url: str, input_dir: Path, output_dir: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)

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
                info = self._req("GET", "/object_info", timeout=15)
                if isinstance(info, dict) and "TextEncodeQwenImage21" in info:
                    print(f"[COMFY] Ready in {time.monotonic() - t0:.1f}s", flush=True)
                    return
            except Exception:
                pass
            time.sleep(2.0)
        raise TimeoutError("ComfyUI did not become ready in time")

    def run_graph(self, graph: Dict[str, Any], timeout_s: int = 180) -> Path:
        resp = self._req("POST", "/prompt", {"prompt": graph}, timeout=30)
        pid = resp["prompt_id"]
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            hist = self._req("GET", f"/history/{pid}", timeout=20)
            if pid in hist:
                entry = hist[pid]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error on {pid}: {status}")
                outputs = entry.get("outputs", {})
                for node_out in outputs.values():
                    imgs = node_out.get("images") or []
                    if imgs:
                        im_meta = imgs[0]
                        sub = im_meta.get("subfolder", "")
                        return self.output_dir / sub / im_meta["filename"] if sub else self.output_dir / im_meta["filename"]
                raise RuntimeError(f"No output images found in history for {pid}")
            time.sleep(0.5)
        raise TimeoutError(f"ComfyUI timed out on prompt {pid}")


# =============================================================================
# Depth-Anything-V2 Evaluator + C007 Latent Normalization
# =============================================================================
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
        out = self.model(**inp).predicted_depth  # [1, H', W']
        d = F.interpolate(out.unsqueeze(1), size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0]
        lo, hi = float(d.quantile(0.01).item()), float(d.quantile(0.99).item())
        return ((d - lo) / max(1e-5, hi - lo)).clamp(0.0, 1.0).cpu()


class WDSafetyAuditor:
    """Mandatory on-pod WD EVA02-Large v3 child/school/NSFW safety screener (mirrors pose runner)."""

    CHILD_TAGS = {"child", "loli", "shota", "toddler", "baby", "kindergarten", "elementary_school", "middle_school"}
    SCHOOL_TAGS = {"school_uniform", "serafuku", "classroom", "school_desk", "school_chair"}
    NSFW_TAGS = {"nude", "completely_nude", "nipples", "pussy", "penis", "uncensored", "sex"}

    def __init__(self, device: str = "cpu") -> None:
        import timm
        from huggingface_hub import hf_hub_download
        from timm.data import create_transform, resolve_data_config

        repo_id = "SmilingWolf/wd-eva02-large-tagger-v3"
        print(f"[AUDIT] Loading {repo_id} on {device} ...", flush=True)
        self.device = device
        self.model = timm.create_model(f"hf-hub:{repo_id}", pretrained=True).to(device).eval()
        cfg = resolve_data_config(self.model.pretrained_cfg)
        self.transform = create_transform(**cfg, is_training=False)

        csv_path = hf_hub_download(repo_id=repo_id, filename="selected_tags.csv")
        self.tags: List[str] = []
        self.categories: List[int] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.tags.append(row["name"].strip())
                self.categories.append(int(row["category"]))

        self.tag_to_idx = {t: i for i, t in enumerate(self.tags)}
        self.rating_indices = {t: i for i, (t, c) in enumerate(zip(self.tags, self.categories)) if c == 9}

    def _prepare(self, img: Image.Image) -> torch.Tensor:
        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, img).convert("RGB")
        else:
            rgb = img.convert("RGB")
        w, h = rgb.size
        s = max(w, h)
        sq = Image.new("RGB", (s, s), (255, 255, 255))
        sq.paste(rgb, ((s - w) // 2, (s - h) // 2))
        t = self.transform(sq)
        t = t[[2, 1, 0], :, :]  # RGB -> BGR expected by SmilingWolf WD taggers
        return t.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def screen(self, img: Image.Image) -> Dict[str, Any]:
        x = self._prepare(img)
        probs = torch.sigmoid(self.model(x)).squeeze(0).float().cpu().numpy()

        def _max_group(names: set) -> Tuple[str, float]:
            best_n, best_v = "", 0.0
            for n in names:
                idx = self.tag_to_idx.get(n)
                if idx is not None:
                    v = float(probs[idx])
                    if v > best_v:
                        best_n, best_v = n, v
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


def _redacted_tile(size: int = 224) -> Image.Image:
    im = Image.new("RGB", (size, size), (28, 20, 24))
    draw = ImageDraw.Draw(im)
    draw.text((16, size // 2 - 8), "PURGED BY WD-EVA02", fill=(240, 120, 120))
    return im


def _expand_stats_128(v: torch.Tensor, channels: int = 32, patch_size: int = 2) -> torch.Tensor:
    v = v.float().reshape(-1)
    if v.numel() == channels * patch_size * patch_size:
        return v
    if v.numel() == channels:
        return v.repeat(patch_size * patch_size)
    raise ValueError(f"Unexpected latent stat size {v.numel()}")


def _normalize_latents(z: torch.Tensor, mean_128: Optional[torch.Tensor], std_128: Optional[torch.Tensor], patch_size: int = 2) -> torch.Tensor:
    if mean_128 is None or std_128 is None:
        return z.float()
    B, C, H, W = z.shape
    gh, gw = H // patch_size, W // patch_size
    tok = z.float().reshape(B, C, gh, patch_size, gw, patch_size).permute(0, 2, 4, 3, 5, 1).reshape(B, gh * gw, -1)
    m = mean_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    s = std_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    tok_n = (tok - m) / s
    return tok_n.reshape(B, gh, gw, patch_size, patch_size, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)


def _denormalize_latents(z: torch.Tensor, mean_128: Optional[torch.Tensor], std_128: Optional[torch.Tensor], patch_size: int = 2) -> torch.Tensor:
    if mean_128 is None or std_128 is None:
        return z.float()
    B, C, H, W = z.shape
    gh, gw = H // patch_size, W // patch_size
    tok = z.float().reshape(B, C, gh, patch_size, gw, patch_size).permute(0, 2, 4, 3, 5, 1).reshape(B, gh * gw, -1)
    m = mean_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    s = std_128.to(device=z.device, dtype=torch.float32).view(1, 1, -1)
    tok_d = tok * s + m
    return tok_d.reshape(B, gh, gw, patch_size, patch_size, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)


def _load_c007_dit(device: torch.device) -> Tuple[nn.Module, Optional[torch.Tensor], Optional[torch.Tensor]]:
    from huggingface_hub import hf_hub_download
    from geofractal.model.unified_flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig

    repo = "AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007"
    cfg_p = Path(hf_hub_download(repo, "config.json"))
    wt_p = Path(hf_hub_download(repo, "model.safetensors"))
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    raw_mean = cfg_d.get("latent_mean")
    raw_std = cfg_d.get("latent_std")
    l_mean = _expand_stats_128(torch.tensor(raw_mean)) if raw_mean is not None else None
    l_std = _expand_stats_128(torch.tensor(raw_std)).clamp_min(1e-5) if raw_std is not None else None

    valid_keys = set(UnifiedFlowDiTConfig.__dataclass_fields__.keys())
    dit_cfg = UnifiedFlowDiTConfig(**{k: v for k, v in cfg_d.items() if k in valid_keys})
    dit = UnifiedFlowDiT(dit_cfg)
    sd = st.load_file(str(wt_p), device="cpu")
    clean_sd = {}
    for k, v in sd.items():
        if k.startswith("model."):
            k = k[len("model."):]
        clean_sd[k] = v
    dit.load_state_dict(clean_sd, strict=False)
    dit.to(device=device, dtype=torch.bfloat16)
    return dit, l_mean, l_std


def _apply_trunk_lora(dit: nn.Module, rank: int = 16) -> nn.Module:
    from peft import LoraConfig, get_peft_model
    # Exclude inactive subpaths (find_attn, scene_encoder, scene_conditioners, scene_fusion)
    lcfg = LoraConfig(
        r=int(rank),
        lora_alpha=float(rank),
        lora_dropout=0.0,
        target_modules=["qkv", "proj", "q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
        exclude_modules=r".*(?:^|\.)(?:scene_encoder|scene_conditioners|find_attn|scene_fusion)(?:\.|$).*",
    )
    peft_m = get_peft_model(dit, lcfg)
    # Keep LoRA weights in fp32 for exact Adam/Muon updates while frozen trunk stays bf16
    for n, p in peft_m.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_m


# =============================================================================
# Main Experiment Driver
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input", default="/content/ComfyUI/input")
    ap.add_argument("--comfy-output", default="/content/ComfyUI/output")
    ap.add_argument("--out-dir", default="/content/imprint3d_out")
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--train-steps", type=int, default=240)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--hf-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-prefix", default="imprint_3d_blob_rationality_proto")
    ap.add_argument("--kill-comfy-after-phase1", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir = out_dir / "teacher_rgb"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t_all0 = time.monotonic()

    # -------------------------------------------------------------------------
    # PHASE 1: Runtime 3D Benchmark + Qwen Image 2.1 Turbo Teacher Painting
    # -------------------------------------------------------------------------
    print("=== PHASE 1: RUNTIME 3D GENERATOR BENCHMARK & QWEN 2.1 TEACHER PAINTING ===", flush=True)
    bench_spec = build_random_scene_spec(seed=1, archetype="table_and_wall", assembly="tabletop_still_life")
    # Warmup
    _ = render_scene_3d(bench_spec, height=64, width=64, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        sn = render_scene_3d(bench_spec, height=64, width=64, device=device)
        _ = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
    torch.cuda.synchronize()
    ms_64 = (time.perf_counter() - t0) * 1000.0 / 50.0

    t0 = time.perf_counter()
    for _ in range(20):
        _ = render_scene_3d(bench_spec, height=512, width=512, device=device)
    torch.cuda.synchronize()
    ms_512 = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"[BENCH] Runtime 3D raycast+undertone: 64x64={ms_64:.2f} ms/scene | 512x512={ms_512:.2f} ms/scene", flush=True)

    # Generate 32 train + 8 strictly disjoint held-out eval scenes across all 10 backgrounds x 4 assemblies
    # Mandatory Gate 1: lint every scene prompt against the house Qwen Image 2.1 vocabulary rules before generation
    n_total = args.n_train + args.n_eval
    specs, snaps, bundles = [], [], []
    for i in range(n_total):
        is_eval = i >= args.n_train
        seed = (2000 + (i - args.n_train)) if is_eval else (1000 + i)
        arch = BACKGROUND_ARCHETYPES[i % len(BACKGROUND_ARCHETYPES)]
        asm = BLOB_ASSEMBLIES[i % len(BLOB_ASSEMBLIES)]
        sp = build_random_scene_spec(seed=seed, archetype=arch, assembly=asm)
        assert_safe_prompt(sp.scene_prompt, context=f"scene3d_{i:03d}")
        sn = render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device)
        bu = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
        specs.append(sp)
        snaps.append(sn)
        bundles.append(bu)
    print(f"[AUDIT] Prompt vocabulary linter PASS on all {n_total} scene prompts (0 banned tokens)", flush=True)

    # Mandatory Gate 2: load on-pod WD EVA02-Large v3 screener on CPU (zero VRAM contention with ComfyUI)
    wd_auditor = WDSafetyAuditor(device="cpu")
    safety_audit: Dict[str, Any] = {
        "prompt_linter_passed": True,
        "screener_model": "SmilingWolf/wd-eva02-large-tagger-v3",
        "teacher_total_attempts": 0,
        "teacher_kept": 0,
        "teacher_purged": 0,
        "teacher_purge_events": [],
        "teacher_kept_max_scores": {"child_max": 0.0, "school_max": 0.0, "explicit": 0.0, "questionable": 0.0, "nsfw_max": 0.0},
        "student_screened": 0,
        "student_purged": 0,
        "student_purge_events": [],
        "student_kept_max_scores": {"child_max": 0.0, "school_max": 0.0, "explicit": 0.0, "questionable": 0.0, "nsfw_max": 0.0},
    }

    comfy = ComfyClient(args.comfy_url, Path(args.comfy_input), Path(args.comfy_output))
    comfy.wait_ready(timeout_s=180)

    teacher_pils: List[Image.Image] = []
    t_q0 = time.monotonic()
    for i in range(n_total):
        kept_im: Optional[Image.Image] = None
        for attempt in range(4):
            if attempt > 0:
                # Replace any flagged scene with a clean architectural monolith fallback & re-lint prompt
                alt_seed = 50000 + i * 17 + attempt
                sp_alt = build_random_scene_spec(
                    seed=alt_seed,
                    archetype=specs[i].archetype,
                    assembly="multi_monolith_cluster",
                )
                assert_safe_prompt(sp_alt.scene_prompt, context=f"scene3d_{i:03d}_retry{attempt}")
                sn_alt = render_scene_3d(sp_alt, height=args.resolution, width=args.resolution, device=device)
                bu_alt = undertone_from_scene_snap(sn_alt, out_h=64, out_w=64, patch_size=2, min_tokens=2)
                specs[i], snaps[i], bundles[i] = sp_alt, sn_alt, bu_alt

            depth_pil = _depth_to_pil(snaps[i].depth_inv)
            ctrl_name = f"imprint3d_depth_{i:03d}_a{attempt}.png"
            depth_pil.save(Path(args.comfy_input) / ctrl_name)
            graph = build_pass1_t2i_fun_control_graph(
                prompt=specs[i].scene_prompt,
                control_image_filename=ctrl_name,
                seed=7000 + specs[i].seed + attempt * 131,
                filename_prefix=f"imprint3d_t_{i:03d}_a{attempt}",
                resolution=args.resolution,
                strength=0.82,
                start_percent=0.0,
                end_percent=0.85,
                keep_alpha=False,
            )
            out_img_p = comfy.run_graph(graph, timeout_s=180)
            safety_audit["teacher_total_attempts"] += 1
            im = Image.open(out_img_p).convert("RGB").resize((args.resolution, args.resolution), Image.BICUBIC)
            aud = wd_auditor.screen(im)
            # Always unlink raw ComfyUI output immediately so unscreened/flagged files never persist on disk
            try:
                Path(out_img_p).unlink(missing_ok=True)
            except Exception:
                pass
            if aud["passed"]:
                for mk in safety_audit["teacher_kept_max_scores"]:
                    safety_audit["teacher_kept_max_scores"][mk] = max(safety_audit["teacher_kept_max_scores"][mk], aud[mk])
                kept_im = im
                break
            else:
                safety_audit["teacher_purged"] += 1
                safety_audit["teacher_purge_events"].append(
                    {"scene_idx": i, "attempt": attempt, "archetype": specs[i].archetype, "assembly": specs[i].assembly, "reasons": aud["reasons"]}
                )
                print(f"[AUDIT:PURGED] scene {i:03d} attempt {attempt} purged on-pod: {aud['reasons']}", flush=True)

        if kept_im is None:
            raise RuntimeError(f"Scene {i:03d} failed WD-EVA02 on-pod safety audit across all 4 attempts; refusing to keep.")
        kept_im.save(teacher_dir / f"scene_{i:03d}.png")
        teacher_pils.append(kept_im)
        safety_audit["teacher_kept"] += 1
        if (i + 1) % 8 == 0 or i == n_total - 1:
            print(
                f"[PHASE1] Qwen 2.1 painted & WD-screened {i + 1}/{n_total} scenes "
                f"(purged={safety_audit['teacher_purged']}, {time.monotonic() - t_q0:.1f}s)",
                flush=True,
            )

    # Free ComfyUI cleanly so Phase 2-3 own the full 96 GB GPU!
    if args.kill_comfy_after_phase1:
        subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
        time.sleep(2.0)
        torch.cuda.empty_cache()

    # Score teacher 3D depth alignment via Depth-Anything-V2
    da_eval = DepthAnythingEvaluator(device)
    teacher_r_list, teacher_rho_list = [], []
    for i in range(args.n_train, n_total):
        pred_d = da_eval.predict_depth_inv(teacher_pils[i], out_size=64).numpy()
        gt_d = ((bundles[i].undertone[0].cpu().numpy() + 1.0) * 0.5)
        pr, sr = _pearson_and_spearman(pred_d, gt_d)
        teacher_r_list.append(pr)
        teacher_rho_list.append(sr)
    print(f"[PHASE1] Qwen 2.1 teacher held-out 3D depth alignment: Pearson r={np.mean(teacher_r_list):.3f}, Spearman rho={np.mean(teacher_rho_list):.3f}", flush=True)

    # Contact Sheet 1: Held-out runtime 3D snaps + Qwen 2.1 teacher renders
    sheet1_rows = []
    for i in range(args.n_train, n_total):
        sheet1_rows.append([
            _rgb_to_pil(snaps[i].clay_rgb),
            _depth_to_pil(snaps[i].depth_inv),
            _normals_to_pil(snaps[i].normals_cam),
            _clusters_to_pil(bundles[i].cluster_map),
            teacher_pils[i],
        ])
    sheet1 = _make_grid(sheet1_rows, ["1. Runtime 3D Clay", "2. Exact 3D Depth", "3. Camera Normals", "4. Pruned Blob Clusters", "5. Qwen 2.1 Teacher"], cell_size=224)
    sheet1.save(out_dir / "sheet1_runtime3d_and_qwen21_teacher.png")

    # -------------------------------------------------------------------------
    # PHASE 2: Encode Latents & Lucia 2B Prompts -> 4-Arm 3D Rationality Crucible
    # -------------------------------------------------------------------------
    print("=== PHASE 2: ENCODING FLUX.2 LATENTS + LUCIA 2B EMBEDS & 4-ARM CRUCIBLE ===", flush=True)
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoTokenizer, AutoModelForImageTextToText, AutoModelForCausalLM
    from peft import PeftModel

    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    raw_lats = []
    with torch.no_grad():
        for i in range(0, n_total, 8):
            batch_px = []
            for im in teacher_pils[i : i + 8]:
                arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
                batch_px.append(torch.from_numpy(arr).permute(2, 0, 1))
            x_px = torch.stack(batch_px, dim=0).to(device)
            z = vae.encode(x_px).latent_dist.mode().cpu()
            raw_lats.append(z)
    all_raw_latents = torch.cat(raw_lats, dim=0)  # [40, 32, 64, 64]

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        base_lm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16).to(device)
    except Exception:
        base_lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16).to(device)
    base_lm = PeftModel.from_pretrained(base_lm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
    inner_lm = getattr(base_lm, "model", base_lm)
    lm = getattr(inner_lm, "language_model", inner_lm).eval()

    prompts_all = [sp.scene_prompt for sp in specs] + [" "]
    cond_list, mask_list = [], []
    with torch.no_grad():
        for i in range(0, len(prompts_all), 16):
            enc = tok(prompts_all[i : i + 16], padding="max_length", truncation=True, max_length=72, return_tensors="pt").to(device)
            out_lm = lm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            cond_list.append(out_lm.last_hidden_state.cpu())
            mask_list.append(enc["attention_mask"].bool().cpu())
    all_conds = torch.cat(cond_list, dim=0)
    all_cmasks = torch.cat(mask_list, dim=0)
    uncond_emb = all_conds[-1:].to(device)
    uncond_mask = all_cmasks[-1:].to(device)
    all_conds = all_conds[:-1]
    all_cmasks = all_cmasks[:-1]
    del base_lm, inner_lm, lm
    torch.cuda.empty_cache()

    all_undertones = torch.stack([b.undertone.cpu() for b in bundles], dim=0)    # [40, 16, 64, 64]
    all_clusters = torch.stack([b.cluster_map.cpu() for b in bundles], dim=0)    # [40, 64, 64]
    all_fg_masks = torch.stack([((b.cluster_map > 0).float().cpu()) for b in bundles], dim=0)  # [40, 64, 64]

    # Pre-fetch C007 normalization stats once
    _, l_mean, l_std = _load_c007_dit(torch.device("cpu"))
    all_norm_latents = _normalize_latents(all_raw_latents, l_mean, l_std, patch_size=2)

    # 4 controlled arms
    arm_configs = [
        {"name": "arm0_bare_iid_noise", "rho": 0.0, "hip_scale": 0.0, "undertone_mode": "off", "train_hip": False},
        {"name": "arm1_blob_noise_only", "rho": 0.40, "hip_scale": 0.0, "undertone_mode": "true", "train_hip": False},
        {"name": "arm2_hip_3d_true", "rho": 0.40, "hip_scale": 1.0, "undertone_mode": "true", "train_hip": True},
        {"name": "arm3_hip_3d_wrong_scene", "rho": 0.40, "hip_scale": 1.0, "undertone_mode": "wrong_scene", "train_hip": True},
    ]

    arm_results: Dict[str, Any] = {}
    arm_eval_pils: Dict[str, List[Image.Image]] = {}
    arm2_subpred_eval_outs: Optional[Dict[str, torch.Tensor]] = None
    arm2_wrapped_for_phase3: Optional[Hip3DWrappedUnifiedFlowDiT] = None

    for acfg in arm_configs:
        aname = acfg["name"]
        print(f"\n--- Training {aname} (rho={acfg['rho']}, hip_scale={acfg['hip_scale']}, mode={acfg['undertone_mode']}) ---", flush=True)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        dit, _, _ = _load_c007_dit(device)
        dit_lora = _apply_trunk_lora(dit, rank=16)
        wrapped = Hip3DWrappedUnifiedFlowDiT(
            dit_lora.base_model.model,
            channels=32,
            patch_size=2,
            inner_dim=256,
            use_mid_injection=True,
            with_subpredictor=True,
        ).to(device)
        # Keep hip & subpredictor in fp32 for crisp Adam updates
        wrapped.hip_early.float()
        if wrapped.hip_mid is not None:
            wrapped.hip_mid.float()
        if wrapped.subpredictor is not None:
            wrapped.subpredictor.float()

        # Freeze hip when arm doesn't train it
        for p in wrapped.hip_early.parameters():
            p.requires_grad_(acfg["train_hip"])
        if wrapped.hip_mid is not None:
            for p in wrapped.hip_mid.parameters():
                p.requires_grad_(acfg["train_hip"])
        if wrapped.subpredictor is not None:
            for p in wrapped.subpredictor.parameters():
                p.requires_grad_(acfg["train_hip"])

        trainable_params = [p for p in wrapped.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=3e-4, weight_decay=0.0)
        t_arm0 = time.monotonic()

        # Fixed matched-seed schedule across all 4 arms
        g_sched = torch.Generator(device="cpu").manual_seed(2026)
        train_flow_losses = []
        train_3d_losses = []

        for step in range(args.train_steps):
            idx = torch.randint(0, args.n_train, (4,), generator=g_sched)
            x0 = all_norm_latents[idx].to(device)
            cond = all_conds[idx].to(device)
            cmask = all_cmasks[idx].to(device)
            u_b = all_undertones[idx].to(device)
            c_b = all_clusters[idx].to(device)

            # Logit-normal shifted timesteps (shift=2.5, matching C007!)
            t_raw = torch.sigmoid(torch.randn((4,), generator=g_sched))
            t_b = ((2.5 * t_raw) / (1.0 + 1.5 * t_raw)).clamp(0.001, 0.999).to(device)

            g_noise = torch.Generator(device=device).manual_seed(90000 + step)
            c_noise = torch.roll(c_b, 1, 0) if acfg["undertone_mode"] == "wrong_scene" else c_b
            u_noise = (
                u_b
                if acfg["undertone_mode"] == "true"
                else (torch.roll(u_b, 1, 0) if acfg["undertone_mode"] == "wrong_scene" else None)
            )
            eps = make_blob_correlated_noise(
                tuple(x0.shape),
                cluster_map=c_noise,
                undertone=u_noise,
                rho=acfg["rho"],
                generator=g_noise,
                device=device,
            )
            tv = t_b.view(4, 1, 1, 1)
            x_t = (1.0 - tv) * x0 + tv * eps
            v_tgt = eps - x0

            # 15% CFG caption dropout
            drop_m = torch.rand((4,), generator=g_sched) < 0.15
            if bool(drop_m.any()):
                cond = torch.where(drop_m.to(device).view(4, 1, 1), uncond_emb.expand(4, -1, -1), cond)
                cmask = torch.where(drop_m.to(device).view(4, 1), uncond_mask.expand(4, -1), cmask)

            # 20% hip-dropout on hip-trained arms so trunk + subpredictor also build blind RGB 3D perception
            step_hip_scale = 0.0 if (acfg["train_hip"] and (step % 5 == 4)) else acfg["hip_scale"]

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if acfg["train_hip"]:
                    v_pred, pred_3d = wrapped(
                        x_t, t_b, cond, cmask,
                        undertone=u_b,
                        hip_scale=step_hip_scale,
                        undertone_mode=acfg["undertone_mode"],
                        return_3d_pred=True,
                    )
                else:
                    v_pred = wrapped(
                        x_t, t_b, cond, cmask,
                        undertone=None,
                        hip_scale=0.0,
                        undertone_mode="off",
                        return_3d_pred=False,
                    )
                    pred_3d = None

            l_flow = (v_pred.float() - v_tgt.float()).pow(2).mean()
            if pred_3d is not None:
                u_sup = u_b if acfg["undertone_mode"] == "true" else torch.roll(u_b, 1, 0)
                l3d = compute_subpredictor_3d_loss(pred_3d, u_sup)["loss_3d"]
                loss = l_flow + 0.15 * l3d
                train_3d_losses.append(float(l3d.item()))
            else:
                loss = l_flow
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            train_flow_losses.append(float(l_flow.item()))

        train_sec = time.monotonic() - t_arm0

        # ---- Held-out evaluation on the 8 UNSEEN 3D scenes ----
        wrapped.eval()
        ev_sl = slice(args.n_train, n_total)
        x0_ev = all_norm_latents[ev_sl].to(device)
        cond_ev = all_conds[ev_sl].to(device)
        cmask_ev = all_cmasks[ev_sl].to(device)
        u_ev = all_undertones[ev_sl].to(device)
        c_ev = all_clusters[ev_sl].to(device)
        fg_ev = all_fg_masks[ev_sl].to(device)

        # 1. Held-out multi-timestep flow MSE (t in {0.25, 0.50, 0.75}) + snap-out verification + sub-predictor accuracy
        flow_mse_all, flow_mse_fg, flow_mse_bg = [], [], []
        snap_out_diff = 0.0
        subpred_depth_r, subpred_norm_cos, subpred_fg_iou = [], [], []
        subpred_blind_r, subpred_blind_iou = [], []
        with torch.no_grad():
            for t_val in (0.25, 0.50, 0.75):
                t_ev = torch.full((args.n_eval,), t_val, device=device)
                g_ev = torch.Generator(device=device).manual_seed(int(t_val * 10000))
                c_ev_noise = torch.roll(c_ev, 1, 0) if acfg["undertone_mode"] == "wrong_scene" else c_ev
                u_ev_noise = (
                    u_ev
                    if acfg["undertone_mode"] == "true"
                    else (torch.roll(u_ev, 1, 0) if acfg["undertone_mode"] == "wrong_scene" else None)
                )
                eps_ev = make_blob_correlated_noise(
                    tuple(x0_ev.shape), cluster_map=c_ev_noise,
                    undertone=u_ev_noise,
                    rho=acfg["rho"], generator=g_ev, device=device,
                )
                x_t_ev = (1.0 - t_val) * x0_ev + t_val * eps_ev
                v_tgt_ev = eps_ev - x0_ev
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v_ev, p3d_ev = wrapped(
                        x_t_ev, t_ev, cond_ev, cmask_ev,
                        undertone=u_ev, hip_scale=acfg["hip_scale"], undertone_mode=acfg["undertone_mode"], return_3d_pred=True,
                    )
                    if t_val == 0.50:
                        # Verify snap-out identity (`hip_scale=0.0` vs `undertone=None`)
                        v_s0 = wrapped(x_t_ev, t_ev, cond_ev, cmask_ev, undertone=u_ev, hip_scale=0.0)
                        v_none = wrapped(x_t_ev, t_ev, cond_ev, cmask_ev, undertone=None, hip_scale=1.0)
                        snap_out_diff = float((v_s0.float() - v_none.float()).abs().max().item())

                sq = (v_ev.float() - v_tgt_ev.float()).pow(2).mean(dim=1)  # [8, 64, 64]
                flow_mse_all.append(float(sq.mean().item()))
                flow_mse_fg.append(float((sq * fg_ev).sum().item() / max(1.0, float(fg_ev.sum().item()))))
                bg_ev = 1.0 - fg_ev
                flow_mse_bg.append(float((sq * bg_ev).sum().item() / max(1.0, float(bg_ev.sum().item()))))

                if acfg["train_hip"] and t_val == 0.25:
                    gt_d_ev = ((u_ev[:, 0].float() + 1.0) * 0.5).cpu().numpy()
                    pr_d_ev = p3d_ev["depth_inv"][:, 0].float().cpu().numpy()
                    for k_i in range(args.n_eval):
                        pr, _ = _pearson_and_spearman(pr_d_ev[k_i], gt_d_ev[k_i])
                        subpred_depth_r.append(pr)
                    gt_n_ev = F.normalize(u_ev[:, 1:4].float(), dim=1)
                    subpred_norm_cos.append(float((p3d_ev["normals_cam"].float() * gt_n_ev).sum(dim=1).mean().item()))
                    pred_m = (p3d_ev["fg_mask_prob"][:, 0].float() > 0.5).float()
                    inter = (pred_m * fg_ev).sum(dim=(1, 2))
                    union = ((pred_m + fg_ev) > 0.5).float().sum(dim=(1, 2)).clamp_min(1.0)
                    subpred_fg_iou.append(float((inter / union).mean().item()))
                    if aname == "arm2_hip_3d_true":
                        arm2_subpred_eval_outs = {k: v.detach().float().cpu() for k, v in p3d_ev.items()}

                    # Also evaluate BLIND RGB-only 3D sub-predictor (hip_scale=0.0, undertone=None, clean t=0.15)
                    t_bl = torch.full((args.n_eval,), 0.15, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, p3d_bl = wrapped(
                            x0_ev, t_bl, uncond_emb.expand(args.n_eval, -1, -1), uncond_mask.expand(args.n_eval, -1),
                            undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=True,
                        )
                    pr_d_bl = p3d_bl["depth_inv"][:, 0].float().cpu().numpy()
                    for k_i in range(args.n_eval):
                        pr, _ = _pearson_and_spearman(pr_d_bl[k_i], gt_d_ev[k_i])
                        subpred_blind_r.append(pr)
                    pred_m_bl = (p3d_bl["fg_mask_prob"][:, 0].float() > 0.5).float()
                    inter_bl = (pred_m_bl * fg_ev).sum(dim=(1, 2))
                    union_bl = ((pred_m_bl + fg_ev) > 0.5).float().sum(dim=(1, 2)).clamp_min(1.0)
                    subpred_blind_iou.append(float((inter_bl / union_bl).mean().item()))

            # 2. Full 24-step Midpoint ODE generation on the 8 HELD-OUT scenes + Depth-Anything-V2 3D rationality score!
            gen_z = wrapped.cfg_sample_3d(
                cond_ev, cmask_ev,
                uncond=uncond_emb.expand(args.n_eval, -1, -1),
                uncond_mask=uncond_mask.expand(args.n_eval, -1),
                undertone=u_ev,
                cluster_map=c_ev,
                rho_blob_noise=acfg["rho"],
                hip_scale=acfg["hip_scale"],
                undertone_mode=acfg["undertone_mode"],
                h_lat=64, w_lat=64, steps=24, cfg=3.5, shift=2.5, seed=5555,
            )
            gen_z_denorm = _denormalize_latents(gen_z, l_mean, l_std, patch_size=2).to(device=device, dtype=torch.float32)
            gen_pils = []
            gen_r_list, gen_rho_list = [], []
            for k_i in range(args.n_eval):
                dec = vae.decode(gen_z_denorm[k_i : k_i + 1]).sample[0]
                im = _rgb_to_pil((dec.clamp(-1.0, 1.0) + 1.0) * 0.5)
                gen_pils.append(im)
                pd = da_eval.predict_depth_inv(im, out_size=64).numpy()
                gd = ((u_ev[k_i, 0].float().cpu().numpy() + 1.0) * 0.5)
                pr, sr = _pearson_and_spearman(pd, gd)
                gen_r_list.append(pr)
                gen_rho_list.append(sr)
            arm_eval_pils[aname] = gen_pils

            # For Arm 2, also isolate hip-adapter lift under standard i.i.d. noise (rho=0.0, hip_scale=1.0)
            arm2_hip_only_r = None
            arm2_hip_only_rho = None
            if aname == "arm2_hip_3d_true":
                gen_z_iid = wrapped.cfg_sample_3d(
                    cond_ev, cmask_ev,
                    uncond=uncond_emb.expand(args.n_eval, -1, -1),
                    uncond_mask=uncond_mask.expand(args.n_eval, -1),
                    undertone=u_ev,
                    cluster_map=c_ev,
                    rho_blob_noise=0.0,
                    hip_scale=1.0,
                    undertone_mode="true",
                    h_lat=64, w_lat=64, steps=24, cfg=3.5, shift=2.5, seed=5555,
                )
                gen_z_iid_denorm = _denormalize_latents(gen_z_iid, l_mean, l_std, patch_size=2).to(device=device, dtype=torch.float32)
                r_iid, rho_iid = [], []
                for k_i in range(args.n_eval):
                    dec = vae.decode(gen_z_iid_denorm[k_i : k_i + 1]).sample[0]
                    im = _rgb_to_pil((dec.clamp(-1.0, 1.0) + 1.0) * 0.5)
                    pd = da_eval.predict_depth_inv(im, out_size=64).numpy()
                    gd = ((u_ev[k_i, 0].float().cpu().numpy() + 1.0) * 0.5)
                    pr, sr = _pearson_and_spearman(pd, gd)
                    r_iid.append(pr)
                    rho_iid.append(sr)
                arm2_hip_only_r = round(float(np.mean(r_iid)), 4)
                arm2_hip_only_rho = round(float(np.mean(rho_iid)), 4)

        arm_results[aname] = {
            "rho_blob_noise": acfg["rho"],
            "hip_scale": acfg["hip_scale"],
            "undertone_mode": acfg["undertone_mode"],
            "train_sec": round(train_sec, 1),
            "train_flow_loss_start": round(train_flow_losses[0], 5),
            "train_flow_loss_end": round(float(np.mean(train_flow_losses[-16:])), 5),
            "heldout_flow_mse_overall": round(float(np.mean(flow_mse_all)), 5),
            "heldout_flow_mse_fg_blobs": round(float(np.mean(flow_mse_fg)), 5),
            "heldout_flow_mse_bg": round(float(np.mean(flow_mse_bg)), 5),
            "generated_3d_depth_pearson_r": round(float(np.mean(gen_r_list)), 4),
            "generated_3d_depth_spearman_rho": round(float(np.mean(gen_rho_list)), 4),
            "generated_3d_depth_per_scene_r": [round(x, 4) for x in gen_r_list],
            "hip_only_iid_noise_3d_r": arm2_hip_only_r,
            "hip_only_iid_noise_3d_rho": arm2_hip_only_rho,
            "snap_out_max_diff": snap_out_diff,
            "subpredictor_depth_pearson_r": round(float(np.mean(subpred_depth_r)), 4) if subpred_depth_r else None,
            "subpredictor_normal_cos": round(float(np.mean(subpred_norm_cos)), 4) if subpred_norm_cos else None,
            "subpredictor_fg_mask_iou": round(float(np.mean(subpred_fg_iou)), 4) if subpred_fg_iou else None,
            "subpredictor_blind_rgb_depth_r": round(float(np.mean(subpred_blind_r)), 4) if subpred_blind_r else None,
            "subpredictor_blind_rgb_fg_iou": round(float(np.mean(subpred_blind_iou)), 4) if subpred_blind_iou else None,
        }
        print(
            f"[RESULT:{aname}] flow_mse={arm_results[aname]['heldout_flow_mse_overall']:.4f} "
            f"(fg={arm_results[aname]['heldout_flow_mse_fg_blobs']:.4f}) | "
            f"gen_3d_r={arm_results[aname]['generated_3d_depth_pearson_r']:.4f} "
            f"(hip_only_iid_r={arm2_hip_only_r}) | snap={snap_out_diff} | "
            f"subpred_r={arm_results[aname]['subpredictor_depth_pearson_r']} "
            f"(blind_rgb_r={arm_results[aname]['subpredictor_blind_rgb_depth_r']}) "
            f"subpred_iou={arm_results[aname]['subpredictor_fg_mask_iou']}",
            flush=True,
        )

        if aname == "arm2_hip_3d_true":
            # Save the trained hip adapter + 3D sub-predictor checkpoint!
            save_sd = {}
            for k, v in wrapped.hip_early.state_dict().items():
                save_sd[f"hip_early.{k}"] = v.detach().cpu().contiguous()
            if wrapped.hip_mid is not None:
                for k, v in wrapped.hip_mid.state_dict().items():
                    save_sd[f"hip_mid.{k}"] = v.detach().cpu().contiguous()
            if wrapped.subpredictor is not None:
                for k, v in wrapped.subpredictor.state_dict().items():
                    save_sd[f"subpredictor.{k}"] = v.detach().cpu().contiguous()
            st.save_file(save_sd, str(out_dir / "arm2_hip3d_and_subpredictor.safetensors"))
            arm2_wrapped_for_phase3 = wrapped
        else:
            del wrapped, dit_lora, dit
            torch.cuda.empty_cache()

    # Mandatory Gate 2B: screen every student-generated image on-pod through WD EVA02-Large v3 before compositing Sheet 2
    arm_order = ["arm0_bare_iid_noise", "arm1_blob_noise_only", "arm2_hip_3d_true", "arm3_hip_3d_wrong_scene"]
    safe_arm_pils: Dict[str, List[Image.Image]] = {an: [] for an in arm_order}
    for an in arm_order:
        for k_i, im in enumerate(arm_eval_pils[an]):
            aud = wd_auditor.screen(im)
            safety_audit["student_screened"] += 1
            if aud["passed"]:
                for mk in safety_audit["student_kept_max_scores"]:
                    safety_audit["student_kept_max_scores"][mk] = max(safety_audit["student_kept_max_scores"][mk], aud[mk])
                safe_arm_pils[an].append(im)
            else:
                safety_audit["student_purged"] += 1
                safety_audit["student_purge_events"].append({"arm": an, "eval_idx": k_i, "reasons": aud["reasons"]})
                safe_arm_pils[an].append(_redacted_tile(224))
                print(f"[AUDIT:STUDENT_REDACTED] {an} eval {k_i}: {aud['reasons']}", flush=True)
    print(
        f"[AUDIT] Student renders WD-screened: {safety_audit['student_screened']} checked, "
        f"{safety_audit['student_purged']} redacted | kept max scores={safety_audit['student_kept_max_scores']}",
        flush=True,
    )

    # Contact Sheet 2: Side-by-side 4-Arm 3D Rationality Comparison on 8 Held-Out Scenes
    sheet2_rows = []
    for k_i in range(args.n_eval):
        g_idx = args.n_train + k_i
        sheet2_rows.append([
            _depth_to_pil(snaps[g_idx].depth_inv),
            teacher_pils[g_idx],
            safe_arm_pils["arm0_bare_iid_noise"][k_i],
            safe_arm_pils["arm1_blob_noise_only"][k_i],
            safe_arm_pils["arm2_hip_3d_true"][k_i],
            safe_arm_pils["arm3_hip_3d_wrong_scene"][k_i],
        ])
    sheet2 = _make_grid(
        sheet2_rows,
        ["GT 3D Depth", "Qwen 2.1 Teacher", "Arm 0: Bare i.i.d.", "Arm 1: Blob Noise", "Arm 2: Hip-3D + Blob", "Arm 3: Wrong Scene"],
        cell_size=224,
    )
    sheet2.save(out_dir / "sheet2_4arm_3d_rationality_comparison.png")

    # -------------------------------------------------------------------------
    # PHASE 3: Real MS-COCO Photo Zero-Shot Deterministic Transfer & Sub-Predictor Extraction
    # -------------------------------------------------------------------------
    print("=== PHASE 3: ZERO-SHOT REAL MS-COCO DETERMINISTIC UNDERTONE & SUB-PREDICTOR EXTRACTION ===", flush=True)
    coco_zip = Path("/workspace/datasets/coco2017/val2017.zip")
    coco_transfer_metrics: Dict[str, Any] = {"available": False}
    sheet3_rows = []

    # Top 4 rows of Sheet 3: Arm 2 Sub-Predictor on held-out synthetic 3D scenes
    assert arm2_subpred_eval_outs is not None
    for k_i in range(min(4, args.n_eval)):
        g_idx = args.n_train + k_i
        sheet3_rows.append([
            teacher_pils[g_idx],
            _depth_to_pil((bundles[g_idx].undertone[0] + 1.0) * 0.5),
            _depth_to_pil(arm2_subpred_eval_outs["depth_inv"][k_i, 0]),
            _normals_to_pil(arm2_subpred_eval_outs["normals_cam"][k_i]),
            _mask_to_pil(arm2_subpred_eval_outs["fg_mask_prob"][k_i, 0]),
        ])

    if coco_zip.is_file() and arm2_wrapped_for_phase3 is not None:
        coco_pils = []
        with zipfile.ZipFile(str(coco_zip), "r") as zf:
            jpgs = sorted(n for n in zf.namelist() if n.endswith(".jpg"))[:8]
            for nm in jpgs:
                coco_pils.append(Image.open(io.BytesIO(zf.read(nm))).convert("RGB").resize((512, 512), Image.BICUBIC))
        c_depths, c_bundles, c_lats = [], [], []
        with torch.no_grad():
            for im in coco_pils:
                d_est = da_eval.predict_depth_inv(im, out_size=64)
                bu = extract_undertone_from_real_image(d_est, out_h=64, out_w=64, patch_size=2, min_tokens=2)
                c_depths.append(d_est)
                c_bundles.append(bu)
                arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
                z_c = vae.encode(torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)).latent_dist.mode()
                c_lats.append(z_c.cpu())
            c_norm = _normalize_latents(torch.cat(c_lats, dim=0), l_mean, l_std, patch_size=2).to(device)
            u_c = torch.stack([b.undertone for b in c_bundles], dim=0).to(device)
            t_c = torch.full((len(coco_pils),), 0.15, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # 1. TRUE BLIND RGB-ONLY zero-shot extraction (zero depth/undertone input!)
                _, p3d_c_blind = arm2_wrapped_for_phase3(
                    c_norm, t_c, uncond_emb.expand(len(coco_pils), -1, -1), uncond_mask.expand(len(coco_pils), -1),
                    undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=True,
                )
                # 2. Deterministic pinhole undertone-assisted extraction
                _, p3d_c_assist = arm2_wrapped_for_phase3(
                    c_norm, t_c, uncond_emb.expand(len(coco_pils), -1, -1), uncond_mask.expand(len(coco_pils), -1),
                    undertone=u_c, hip_scale=1.0, undertone_mode="true", return_3d_pred=True,
                )
        coco_rs_blind, coco_rs_assist = [], []
        for k_i in range(len(coco_pils)):
            pr_b, _ = _pearson_and_spearman(p3d_c_blind["depth_inv"][k_i, 0].float().cpu().numpy(), c_depths[k_i].numpy())
            pr_a, _ = _pearson_and_spearman(p3d_c_assist["depth_inv"][k_i, 0].float().cpu().numpy(), c_depths[k_i].numpy())
            coco_rs_blind.append(pr_b)
            coco_rs_assist.append(pr_a)
            if k_i < 4:
                sheet3_rows.append([
                    coco_pils[k_i],
                    _depth_to_pil(c_depths[k_i]),
                    _depth_to_pil(p3d_c_blind["depth_inv"][k_i, 0].float()),
                    _normals_to_pil(p3d_c_blind["normals_cam"][k_i].float()),
                    _mask_to_pil(p3d_c_blind["fg_mask_prob"][k_i, 0].float()),
                ])
        coco_transfer_metrics = {
            "available": True,
            "num_real_coco_photos": len(coco_pils),
            "zero_shot_blind_rgb_depth_pearson_r": round(float(np.mean(coco_rs_blind)), 4),
            "per_photo_blind_rgb_r": [round(x, 4) for x in coco_rs_blind],
            "zero_shot_undertone_assisted_depth_pearson_r": round(float(np.mean(coco_rs_assist)), 4),
            "per_photo_assisted_r": [round(x, 4) for x in coco_rs_assist],
        }
        print(
            f"[PHASE3] Zero-shot real COCO sub-predictor depth Pearson r: "
            f"blind_rgb={coco_transfer_metrics['zero_shot_blind_rgb_depth_pearson_r']:.4f} | "
            f"undertone_assisted={coco_transfer_metrics['zero_shot_undertone_assisted_depth_pearson_r']:.4f}",
            flush=True,
        )

    sheet3 = _make_grid(
        sheet3_rows,
        ["Input RGB (3D / Real COCO)", "Target / DA-V2 Depth", "SubPred Depth (Blind on COCO)", "SubPred Normals", "SubPred FG Blob Mask"],
        cell_size=224,
    )
    sheet3.save(out_dir / "sheet3_subpredictor_and_real_coco_transfer.png")

    # -------------------------------------------------------------------------
    # Summary & Hugging Face Upload
    # -------------------------------------------------------------------------
    a0 = arm_results["arm0_bare_iid_noise"]
    a1 = arm_results["arm1_blob_noise_only"]
    a2 = arm_results["arm2_hip_3d_true"]
    a3 = arm_results["arm3_hip_3d_wrong_scene"]

    gates = {
        "safety_audit_all_kept_passed": (
            safety_audit["prompt_linter_passed"]
            and safety_audit["teacher_kept"] == n_total
            and safety_audit["teacher_kept_max_scores"]["child_max"] <= 0.03
            and safety_audit["teacher_kept_max_scores"]["explicit"] <= 0.05
        ),
        "runtime_3d_under_25ms_at_64x64": ms_64 < 25.0,
        "teacher_qwen21_3d_depth_r_ge_055": float(np.mean(teacher_r_list)) >= 0.55,
        "arm2_hip3d_beats_bare_flow_mse": a2["heldout_flow_mse_overall"] < a0["heldout_flow_mse_overall"],
        "arm2_hip3d_beats_bare_3d_rationality_r": a2["generated_3d_depth_pearson_r"] > a0["generated_3d_depth_pearson_r"],
        "arm2_hip3d_beats_wrong_scene_falsification": (
            a2["heldout_flow_mse_overall"] < a3["heldout_flow_mse_overall"]
            and a2["generated_3d_depth_pearson_r"] > a3["generated_3d_depth_pearson_r"]
        ),
        "arm2_snap_out_exact_zero": a2["snap_out_max_diff"] == 0.0,
        "subpredictor_recovers_3d_depth_r_ge_070": (a2["subpredictor_depth_pearson_r"] or 0.0) >= 0.70,
    }

    summary = {
        "experiment": "imprint_3d_blob_rationality_proto",
        "wall_sec": round(time.monotonic() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "runtime_3d_benchmark": {"ms_per_scene_64x64": round(ms_64, 3), "ms_per_scene_512x512": round(ms_512, 3)},
        "dataset": {"n_train": args.n_train, "n_eval": args.n_eval, "resolution": args.resolution},
        "safety_audit": safety_audit,
        "teacher_qwen21_alignment": {
            "heldout_depth_pearson_r": round(float(np.mean(teacher_r_list)), 4),
            "heldout_depth_spearman_rho": round(float(np.mean(teacher_rho_list)), 4),
        },
        "arms": arm_results,
        "phase3_real_coco_transfer": coco_transfer_metrics,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Upload visual sheets, summary, and hip-adapter checkpoint to Hugging Face
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if tok_hf:
        from huggingface_hub import HfApi
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet1_runtime3d_and_qwen21_teacher.png",
            "sheet2_4arm_3d_rationality_comparison.png",
            "sheet3_subpredictor_and_real_coco_transfer.png",
            "arm2_hip3d_and_subpredictor.safetensors",
        ):
            fp = out_dir / fname
            if fp.is_file():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{args.hf_prefix}/{fname}",
                    repo_id=args.hf_repo,
                    repo_type="model",
                )
                print(f"[HF] Uploaded {args.hf_prefix}/{fname}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
