#!/usr/bin/env python3
"""End-to-end Qwen Image 2.1 Turbo + Fun ControlNet Union 50-Pose Imprint & Layering Experiment.

Runs directly on an RTX PRO 6000 Blackwell (96 GB) pod against a local headless ComfyUI server:
  Phase 0: 2-pose live calibration smoke (1A native RGBA vs 1B studio+bgrm; Pass 2 lnm=True vs False).
  Phase 1: 50 diverse adult human-form imprints from `AbstractPhil/CN_pose3D_V10_512` masks/depth
           (zero plastic mannequin pixels enter Qwen 2.1) + 100 feathered inverted-mask geometric
           depth background variants (2 camera-angled architectural variants per pose).
  Phase 2: 8 standalone object-on-surface masked placement tests (apple on oak table, ceramic mug,
           potted plant on stone plinth, books, brass lamp, glass vase, camera, leather satchel)
           + standalone RGBA object extraction.
  Phase 3: 8 piecemeal multi-layer scene assemblies combining extracted human imprints, extracted
           object imprints, and geometric surfaces via `LayerStack` + masked seam harmonization.
  Phase 4: Mandatory on-pod WD EVA02-Large v3 safety & integrity audit with immediate purge of any
           flagged image before packaging.
  Phase 5: Parquet splits (HF Dataset Viewer compatible), reusable `layers/` bank, diagnostic
           contact sheets, and Hugging Face Hub upload tagged under Qwen Research License.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw

# Ensure local lucia_flow_exp is importable
_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lucia_flow_exp.imprint_layers import (
    ADULT_SUBJECT_CATALOG,
    GEOMETRIC_ARCHETYPES,
    OBJECT_PLACEMENT_SPECS,
    ImprintLayer,
    LayerStack,
    assert_safe_prompt,
    build_bg_removal_graph,
    build_object_placement_edit_graph,
    build_object_placement_prompt,
    build_pass1_subject_prompt,
    build_pass1_t2i_fun_control_graph,
    build_pass2_bg_edit_prompt,
    build_pass2_masked_depth_edit_graph,
    build_seam_harmonize_graph,
    build_seam_harmonize_prompt,
    compose_fg_bg_depth,
    compute_depth_alignment_metrics,
    compute_mask_iou,
    extract_pose_geometry,
    extract_safe_pose_cues,
    feathered_composite,
    make_mask_forms,
    make_object_placement_mask,
    render_geometric_background,
    save_comfy_rgb_mask,
)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _rgb_on_checkerboard(rgba: np.ndarray, tile: int = 16) -> Image.Image:
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    chk = (((yy // tile) + (xx // tile)) % 2 == 0)
    bg = np.where(chk[..., None], 230, 195).astype(np.float32)
    a = np.clip(rgba[..., 3:4].astype(np.float32) / 255.0, 0.0, 1.0)
    comp = rgba[..., :3].astype(np.float32) * a + bg * (1.0 - a)
    return Image.fromarray(np.clip(np.round(comp), 0, 255).astype(np.uint8), mode="RGB")


def _depth_to_rgb(depth_f32: np.ndarray) -> Image.Image:
    u8 = np.clip(np.round(depth_f32 * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")


def _mask_to_rgb(mask: np.ndarray) -> Image.Image:
    if mask.dtype != np.uint8:
        u8 = np.clip(np.round(mask * 255.0), 0, 255).astype(np.uint8)
    else:
        u8 = mask
    if u8.ndim == 3:
        return Image.fromarray(u8[..., :3], mode="RGB")
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")


def _layer_id_to_rgb(lid: np.ndarray) -> Image.Image:
    palette = np.array(
        [
            [32, 36, 48],     # 0: background
            [78, 196, 255],   # 1: primary human imprint
            [255, 166, 77],   # 2: object / prop 1
            [126, 232, 138],  # 3: object / prop 2
            [244, 114, 182],  # 4: extra
        ],
        dtype=np.uint8,
    )
    idx = np.clip(lid, 0, len(palette) - 1)
    return Image.fromarray(palette[idx], mode="RGB")


class ComfyClient:
    """Thin synchronous HTTP client driving a local headless ComfyUI instance."""

    def __init__(self, base_url: str, input_dir: Path, output_dir: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _req(self, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI HTTP {e.code} on {method} {path}: {err_body[:800]}") from e

    def wait_ready(self, timeout_s: int = 180) -> List[str]:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            try:
                info = self._req("GET", "/object_info", timeout=15)
                if isinstance(info, dict) and "TextEncodeQwenImage21" in info:
                    required = [
                        "UNETLoader",
                        "CLIPLoader",
                        "VAELoader",
                        "QwenImage21Cache",
                        "ModelPatchLoader",
                        "ZImageFunControlnet",
                        "TextEncodeQwenImage21",
                        "CFGGuider",
                        "KSamplerSelect",
                        "ManualSigmas",
                        "RandomNoise",
                        "VAEEncode",
                        "SetLatentNoiseMask",
                        "SamplerCustomAdvanced",
                        "VAEDecode",
                        "SplitImageWithAlpha",
                        "SaveImage",
                        "LoadImage",
                        "LoadImageMask",
                    ]
                    missing = [n for n in required if n not in info]
                    if missing:
                        raise RuntimeError(f"ComfyUI missing required nodes: {missing}")
                    print(f"[COMFY] Ready in {time.monotonic()-t0:.1f}s ({len(info)} nodes registered)", flush=True)
                    return required
            except Exception as e:
                if time.monotonic() - t0 > timeout_s - 5:
                    raise RuntimeError(f"ComfyUI never became ready: {e}") from e
            time.sleep(2.0)
        raise TimeoutError("ComfyUI server startup timed out")

    def stage_image(self, img: Image.Image, filename: str) -> str:
        dst = self.input_dir / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst)
        return filename

    def run_graph(self, graph: Dict[str, Any], timeout_s: int = 240) -> Tuple[Image.Image, float]:
        t0 = time.monotonic()
        resp = self._req("POST", "/prompt", {"prompt": graph, "client_id": "qwen21_imprint_proto"}, timeout=30)
        prompt_id = resp["prompt_id"]
        while time.monotonic() - t0 < timeout_s:
            hist = self._req("GET", f"/history/{prompt_id}", timeout=20)
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error on {prompt_id}: {json.dumps(status)[:1200]}")
                outputs = entry.get("outputs", {})
                for node_out in outputs.values():
                    imgs = node_out.get("images") or []
                    if imgs:
                        info = imgs[0]
                        sub = info.get("subfolder", "")
                        out_p = self.output_dir / sub / info["filename"] if sub else self.output_dir / info["filename"]
                        img = Image.open(out_p)
                        img.load()
                        elapsed = time.monotonic() - t0
                        return img, elapsed
                raise RuntimeError(f"ComfyUI finished {prompt_id} with no image outputs: {outputs}")
            time.sleep(0.25)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_s}s")


class DepthEstimator:
    """Fast GPU Depth-Anything-V2-Small wrapper (near=1.0, far=0.0)."""

    def __init__(self, device: str = "cuda") -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        print(f"[DEPTH] Loading {model_id} on {device} ...", flush=True)
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def predict(self, rgb_img: Image.Image) -> np.ndarray:
        w, h = rgb_img.size
        inputs = self.processor(images=rgb_img.convert("RGB"), return_tensors="pt").to(self.device)
        out = self.model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            out.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze().float().cpu().numpy()
        p_min, p_max = float(pred.min()), float(pred.max())
        if p_max - p_min > 1e-6:
            pred = (pred - p_min) / (p_max - p_min)
        else:
            pred = np.zeros_like(pred)
        return np.clip(pred, 0.0, 1.0).astype(np.float32)


class WDSafetyAuditor:
    """On-pod WD EVA02-Large v3 automated child/school/NSFW safety screener."""

    CHILD_TAGS = {"child", "loli", "shota", "toddler", "baby", "kindergarten", "elementary_school", "middle_school"}
    SCHOOL_TAGS = {"school_uniform", "serafuku", "classroom", "school_desk", "school_chair"}
    NSFW_TAGS = {"nude", "completely_nude", "nipples", "pussy", "penis", "uncensored", "sex"}

    def __init__(self, device: str = "cuda") -> None:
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
        # Composite alpha on white, pad to square with white, convert RGB -> BGR (WD tagger standard)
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
        # Swap RGB -> BGR channel order expected by SmilingWolf WD taggers
        t = t[[2, 1, 0], :, :]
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


def sample_diverse_mannequin_poses(n_poses: int = 50, resolution: int = 768) -> List[Dict[str, Any]]:
    """Sample `n_poses` diverse mannequin masks/images stratified by viewpoint & posture."""
    from huggingface_hub import hf_hub_download

    shards = [
        "data/train-00000-of-00067.parquet",
        "data/train-00012-of-00067.parquet",
        "data/train-00024-of-00067.parquet",
        "data/train-00036-of-00067.parquet",
        "data/train-00048-of-00067.parquet",
    ]
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "sitting_low": [],
        "dynamic_arms": [],
        "back_view": [],
        "side_view": [],
        "front_standing": [],
        "three_quarter_standing": [],
    }
    quotas = {
        "sitting_low": 6,
        "dynamic_arms": 6,
        "back_view": 8,
        "side_view": 10,
        "front_standing": 10,
        "three_quarter_standing": 10,
    }

    for shard in shards:
        p = hf_hub_download(repo_id="AbstractPhil/CN_pose3D_V10_512", repo_type="dataset", filename=shard)
        tbl = pq.read_table(p)
        for idx in range(0, tbl.num_rows, 3):
            raw_text = tbl["text"][idx].as_py() or ""
            cues = extract_safe_pose_cues(raw_text)
            posture = str(cues["posture"])
            view = str(cues["view"])
            safe_tags = set(cues["safe_tags"])  # type: ignore[arg-type]

            if posture in ("sitting", "kneeling", "crouching", "squatting"):
                bname = "sitting_low"
            elif safe_tags.intersection({"arms up", "hand up", "outstretched arm", "outstretched arms", "waving", "running"}):
                bname = "dynamic_arms"
            elif view == "back":
                bname = "back_view"
            elif view == "side":
                bname = "side_view"
            elif view == "front":
                bname = "front_standing"
            else:
                bname = "three_quarter_standing"

            # Gather up to 3x quota candidates to allow clean area filtering
            if len(buckets[bname]) >= quotas[bname] * 3:
                continue

            mask_pil = Image.open(io.BytesIO(tbl["mask"][idx].as_py()["bytes"])).convert("L")
            mask_u8 = np.asarray(mask_pil, dtype=np.uint8)
            geom = extract_pose_geometry(mask_u8)
            if not (0.08 <= geom.fg_area_frac <= 0.48):
                continue

            img_pil = Image.open(io.BytesIO(tbl["image"][idx].as_py()["bytes"])).convert("RGB")
            buckets[bname].append(
                {
                    "shard": shard,
                    "row_idx": idx,
                    "bucket": bname,
                    "cues": cues,
                    "image_pil": img_pil.resize((resolution, resolution), Image.Resampling.LANCZOS),
                    "mask_pil": mask_pil.resize((resolution, resolution), Image.Resampling.BILINEAR),
                }
            )

    selected: List[Dict[str, Any]] = []
    # Pick evenly spaced items from each bucket for maximum diversity
    for bname, q in quotas.items():
        cands = buckets[bname]
        if not cands:
            continue
        step = max(1, len(cands) // max(1, q))
        picked = cands[::step][:q]
        selected.extend(picked)

    # Top up from remaining pools if any bucket was short
    if len(selected) < n_poses:
        used = {(x["shard"], x["row_idx"]) for x in selected}
        for bname, cands in buckets.items():
            for c in cands:
                if (c["shard"], c["row_idx"]) not in used:
                    selected.append(c)
                    used.add((c["shard"], c["row_idx"]))
                    if len(selected) >= n_poses:
                        break
            if len(selected) >= n_poses:
                break

    selected = selected[:n_poses]
    for i, item in enumerate(selected):
        item["pose_id"] = f"pose_{i + 1:02d}"
    counts = {}
    for x in selected:
        counts[x["bucket"]] = counts.get(x["bucket"], 0) + 1
    print(f"[DATA] Selected {len(selected)} diverse poses from CN_pose3D_V10_512: {counts}", flush=True)
    return selected


def build_masked_mannequin_depth(depth_est: DepthEstimator, img_pil: Image.Image, mask_u8: np.ndarray) -> np.ndarray:
    """Compute clean 3D silhouette depth from the mannequin strictly inside its mask (ZERO texture/skin)."""
    raw_d = depth_est.predict(img_pil)
    fg = mask_u8 >= 128
    if not fg.any():
        return np.zeros_like(raw_d)
    vals = raw_d[fg]
    p5, p95 = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
    if p95 - p5 > 1e-4:
        norm_fg = 0.38 + 0.58 * np.clip((raw_d - p5) / (p95 - p5), 0.0, 1.0)
    else:
        norm_fg = np.full_like(raw_d, 0.72)
    return np.where(fg, norm_fg, 0.0).astype(np.float32)


def make_contact_grid(
    tiles: List[Tuple[str, Image.Image]],
    cols: int,
    tile_w: int,
    tile_h: int,
    header_h: int = 22,
) -> Image.Image:
    rows = max(1, math.ceil(len(tiles) / cols))
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = c * tile_w
        y0 = r * (tile_h + header_h)
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + header_h - 1], fill=(32, 35, 44))
        draw.text((x0 + 6, y0 + 4), label[:48], fill=(235, 240, 248))
        canvas.paste(im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x0, y0 + header_h))
    return canvas


def make_strip_sheet(
    rows_data: List[Tuple[str, List[Image.Image]]],
    col_headers: List[str],
    cell_sz: int = 192,
) -> Image.Image:
    n_cols = len(col_headers)
    n_rows = max(1, len(rows_data))
    top_h = 28
    row_lbl_h = 20
    canvas = Image.new("RGB", (n_cols * cell_sz, top_h + n_rows * (cell_sz + row_lbl_h)), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for ci, ch in enumerate(col_headers):
        draw.rectangle([ci * cell_sz, 0, (ci + 1) * cell_sz - 1, top_h - 1], fill=(38, 44, 58))
        draw.text((ci * cell_sz + 8, 7), ch, fill=(245, 248, 255))
    for ri, (row_label, imgs) in enumerate(rows_data):
        y0 = top_h + ri * (cell_sz + row_lbl_h)
        draw.rectangle([0, y0, n_cols * cell_sz - 1, y0 + row_lbl_h - 1], fill=(28, 31, 40))
        draw.text((8, y0 + 3), row_label[:160], fill=(220, 232, 250))
        for ci, im in enumerate(imgs[:n_cols]):
            canvas.paste(im.convert("RGB").resize((cell_sz, cell_sz), Image.Resampling.LANCZOS), (ci * cell_sz, y0 + row_lbl_h))
    return canvas


def run_pass1_imprint(
    comfy: ComfyClient,
    depth_est: DepthEstimator,
    pose_id: str,
    mannequin_depth_f32: np.ndarray,
    mannequin_mask_u8: np.ndarray,
    subject_spec: Any,
    pose_phrase: str,
    seed: int,
    method: str,
    resolution: int,
) -> Dict[str, Any]:
    """Execute Pass 1 human-form imprinting via either 'native_rgba' (1A) or 'studio_then_bgrm' (1B)."""
    depth_fname = comfy.stage_image(_depth_to_rgb(mannequin_depth_f32), f"{pose_id}_mann_depth.png")
    if method == "native_rgba":
        prompt = build_pass1_subject_prompt(subject_spec, pose_phrase, transparent_rgba=True)
        g = build_pass1_t2i_fun_control_graph(
            prompt=prompt,
            control_image_filename=depth_fname,
            seed=seed,
            filename_prefix=f"{pose_id}_p1a",
            resolution=resolution,
            strength=0.80,
            end_percent=0.82,
            keep_alpha=True,
        )
        out_img, dt = comfy.run_graph(g)
        rgba = np.asarray(out_img.convert("RGBA"), dtype=np.uint8)
        total_dt = dt
    else:
        prompt = build_pass1_subject_prompt(subject_spec, pose_phrase, transparent_rgba=False)
        g1 = build_pass1_t2i_fun_control_graph(
            prompt=prompt,
            control_image_filename=depth_fname,
            seed=seed,
            filename_prefix=f"{pose_id}_p1b_studio",
            resolution=resolution,
            strength=0.80,
            end_percent=0.82,
            keep_alpha=False,
        )
        studio_img, dt1 = comfy.run_graph(g1)
        studio_fname = comfy.stage_image(studio_img.convert("RGB"), f"{pose_id}_studio.png")
        g2 = build_bg_removal_graph(
            input_image_filename=studio_fname,
            seed=seed + 1000,
            filename_prefix=f"{pose_id}_p1b_rgba",
        )
        out_img, dt2 = comfy.run_graph(g2)
        rgba = np.asarray(out_img.convert("RGBA"), dtype=np.uint8)
        total_dt = dt1 + dt2

    alpha = rgba[..., 3]
    derived_mask_u8 = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    clear_bg_frac = float((alpha < 20).mean())
    solid_fg_frac = float((alpha > 235).mean())
    pose_iou = compute_mask_iou(derived_mask_u8, mannequin_mask_u8)

    # Extract true depth of the GENERATED human figure (masked to its own alpha silhouette)
    char_on_gray = np.where(
        alpha[..., None] >= 128,
        rgba[..., :3],
        np.full_like(rgba[..., :3], 128),
    ).astype(np.uint8)
    char_depth_raw = depth_est.predict(Image.fromarray(char_on_gray, mode="RGB"))
    fg_depth = np.where(alpha >= 128, char_depth_raw, 0.0).astype(np.float32)

    return {
        "method": method,
        "prompt": prompt,
        "rgba": rgba,
        "char_on_gray": char_on_gray,
        "fg_mask_u8": derived_mask_u8,
        "fg_depth_f32": fg_depth,
        "clear_bg_frac": round(clear_bg_frac, 4),
        "solid_fg_frac": round(solid_fg_frac, 4),
        "pose_mask_iou": round(pose_iou, 4),
        "elapsed_s": round(total_dt, 2),
    }


def run_pass2_variant(
    comfy: ComfyClient,
    depth_est: DepthEstimator,
    pose_id: str,
    variant_tag: str,
    char_on_gray: np.ndarray,
    fg_depth_f32: np.ndarray,
    mask_forms: Dict[str, np.ndarray],
    ground_y_norm: float,
    subject_spec: Any,
    pose_phrase: str,
    archetype: str,
    pitch_deg: float,
    yaw_deg: float,
    material_idx: int,
    seed: int,
    use_latent_noise_mask: bool,
) -> Dict[str, Any]:
    """Run Pass 2: feathered inverted-mask geometric depth background edit."""
    h, w = char_on_gray.shape[:2]
    geom_res = render_geometric_background(
        height=h,
        width=w,
        archetype=archetype,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        material_idx=material_idx,
    )
    fg_mask_f32 = mask_forms["fg_binary"].astype(np.float32) / 255.0
    comp_depth = compose_fg_bg_depth(fg_depth_f32, fg_mask_f32, geom_res.depth_f32, ground_y_norm=ground_y_norm)

    edit_prompt, scene_caption = build_pass2_bg_edit_prompt(
        subject_spec, pose_phrase, geom_res.scene_description, geom_res.camera_angle_desc
    )

    ref_fname = comfy.stage_image(Image.fromarray(char_on_gray, mode="RGB"), f"{pose_id}_{variant_tag}_ref.png")
    depth_fname = comfy.stage_image(_depth_to_rgb(comp_depth), f"{pose_id}_{variant_tag}_depth.png")
    mask_path = comfy.input_dir / f"{pose_id}_{variant_tag}_bgmask_rgb.png"
    save_comfy_rgb_mask(mask_forms["bg_feathered_inv"], mask_path)

    g = build_pass2_masked_depth_edit_graph(
        prompt=edit_prompt,
        reference_image_filename=ref_fname,
        depth_image_filename=depth_fname,
        mask_rgb_filename=mask_path.name,
        seed=seed,
        filename_prefix=f"{pose_id}_{variant_tag}",
        strength=0.84,
        end_percent=0.88,
        use_latent_noise_mask=use_latent_noise_mask,
    )
    raw_img, dt = comfy.run_graph(g)
    raw_rgb = np.asarray(raw_img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)

    comp_rgb, drift_metrics = feathered_composite(
        fg_rgb=char_on_gray,
        bg_edit_rgb=raw_rgb,
        fg_protect_alpha=mask_forms["fg_protect_alpha"],
        fg_core_mask=mask_forms["fg_core"],
    )

    # Quantitative depth alignment check strictly in the unmasked background region!
    pred_depth = depth_est.predict(Image.fromarray(comp_rgb, mode="RGB"))
    bg_eval_mask = (mask_forms["bg_feathered_inv"] > 0.85).astype(np.float32)
    depth_metrics = compute_depth_alignment_metrics(pred_depth, geom_res.depth_f32, bg_eval_mask)

    return {
        "variant_tag": variant_tag,
        "archetype": archetype,
        "pitch_deg": round(geom_res.pitch_deg, 2),
        "yaw_deg": round(geom_res.yaw_deg, 2),
        "horizon_y_norm": round(geom_res.horizon_y_norm, 4),
        "edit_prompt": edit_prompt,
        "scene_caption": scene_caption,
        "bg_geom_depth_f32": geom_res.depth_f32,
        "bg_geom_normals_u8": geom_res.normals_u8,
        "composite_depth_f32": comp_depth,
        "raw_edit_rgb": raw_rgb,
        "composited_rgb": comp_rgb,
        "pred_depth_f32": pred_depth,
        "use_latent_noise_mask": use_latent_noise_mask,
        "elapsed_s": round(dt, 2),
        **drift_metrics,
        "bg_depth_pearson_r": depth_metrics["pearson_r"],
        "bg_depth_spearman_rho": depth_metrics["spearman_rho"],
        "bg_depth_si_rmse": depth_metrics["si_rmse"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Qwen Image 2.1 50-pose imprint & layering prototype.")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input", default="/content/ComfyUI/input")
    ap.add_argument("--comfy-output", default="/content/ComfyUI/output")
    ap.add_argument("--out-dir", default="/content/imprint_proto_out")
    ap.add_argument("--n-poses", type=int, default=50)
    ap.add_argument("--resolution", type=int, default=768)
    ap.add_argument("--hf-repo", default="AbstractPhil/qwen21-mannequin-imprint-proto-50")
    ap.add_argument("--hf-private", action="store_true", default=False)
    ap.add_argument("--skip-upload", action="store_true", default=False)
    args = ap.parse_args()

    t_start = time.monotonic()
    out_dir = Path(args.out_dir)
    sheets_dir = out_dir / "sheets"
    data_dir = out_dir / "data"
    layers_dir = out_dir / "layers"
    for d in (out_dir, sheets_dir, data_dir, layers_dir / "humans", layers_dir / "objects", layers_dir / "scenes"):
        d.mkdir(parents=True, exist_ok=True)

    if not args.skip_upload:
        from huggingface_hub import HfApi

        _tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
        if not _tok:
            raise RuntimeError("Missing HF_WRITE_TOKEN / HF_TOKEN for Hugging Face upload (preflight check).")
        _who = HfApi(token=_tok).whoami()
        print(f"[HF PREFLIGHT] Authenticated as {_who.get('name')} — write upload verified BEFORE GPU run!", flush=True)

    comfy = ComfyClient(args.comfy_url, Path(args.comfy_input), Path(args.comfy_output))
    comfy.wait_ready()

    depth_est = DepthEstimator(device="cuda")
    auditor = WDSafetyAuditor(device="cuda")

    # Oversample slightly (n_poses + 10) so we still land a full 50 audit-passed poses even if a few edge silhouettes purge
    target_kept = args.n_poses
    poses = sample_diverse_mannequin_poses(n_poses=target_kept + 10, resolution=args.resolution)

    # -------------------------------------------------------------------------
    # PHASE 0: 2-POSE LIVE CALIBRATION SMOKE (Pass 1A vs 1B; Pass 2 lnm T vs F)
    # -------------------------------------------------------------------------
    print("\n================ PHASE 0: 2-POSE CALIBRATION SMOKE ================", flush=True)
    smoke_metrics: List[Dict[str, Any]] = []
    smoke_rows_vis: List[Tuple[str, List[Image.Image]]] = []

    p1a_scores, p1b_scores = [], []
    p2_t_scores, p2_f_scores = [], []

    for si in range(min(2, len(poses))):
        item = poses[si]
        subj = ADULT_SUBJECT_CATALOG[si]
        mask_u8 = np.asarray(item["mask_pil"], dtype=np.uint8)
        geom = extract_pose_geometry(mask_u8)
        mann_depth = build_masked_mannequin_depth(depth_est, item["image_pil"], mask_u8)
        pose_phrase = str(item["cues"]["pose_phrase"])

        r1a = run_pass1_imprint(comfy, depth_est, f"smoke{si}", mann_depth, mask_u8, subj, pose_phrase, 1001 + si, "native_rgba", args.resolution)
        r1b = run_pass1_imprint(comfy, depth_est, f"smoke{si}", mann_depth, mask_u8, subj, pose_phrase, 1001 + si, "studio_then_bgrm", args.resolution)
        print(
            f"[SMOKE P1 #{si}] 1A(native_rgba): iou={r1a['pose_mask_iou']} clear={r1a['clear_bg_frac']} solid={r1a['solid_fg_frac']} ({r1a['elapsed_s']}s) | "
            f"1B(studio+bgrm): iou={r1b['pose_mask_iou']} clear={r1b['clear_bg_frac']} solid={r1b['solid_fg_frac']} ({r1b['elapsed_s']}s)",
            flush=True,
        )
        p1a_ok = (r1a["pose_mask_iou"] >= 0.42) and (r1a["clear_bg_frac"] >= 0.30) and (r1a["solid_fg_frac"] >= 0.06)
        p1a_scores.append(r1a["pose_mask_iou"] + (0.2 if p1a_ok else -0.5))
        p1b_scores.append(r1b["pose_mask_iou"] + (0.2 if (r1b["clear_bg_frac"] >= 0.30 and r1b["solid_fg_frac"] >= 0.06) else -0.5))

        # Use the cleaner imprint for Pass 2 calibration
        best_p1 = r1a if p1a_scores[-1] >= p1b_scores[-1] else r1b
        mforms = make_mask_forms(best_p1["fg_mask_u8"], grow_px=12, core_erode_px=5, feather_px=12)
        arch = "corridor_vanishing" if si == 0 else "staircase_steps"

        r2_t = run_pass2_variant(
            comfy, depth_est, f"smoke{si}", "lnmT", best_p1["char_on_gray"], best_p1["fg_depth_f32"], mforms,
            geom.ground_y_norm, subj, pose_phrase, arch, -4.0, 8.0, si, 2001 + si, use_latent_noise_mask=True
        )
        r2_f = run_pass2_variant(
            comfy, depth_est, f"smoke{si}", "lnmF", best_p1["char_on_gray"], best_p1["fg_depth_f32"], mforms,
            geom.ground_y_norm, subj, pose_phrase, arch, -4.0, 8.0, si, 2001 + si, use_latent_noise_mask=False
        )
        print(
            f"[SMOKE P2 #{si}] lnm=True: fg_mae={r2_t['raw_fg_core_mae_255']} bg_mae={r2_t['bg_repaint_mae_255']} depth_r={r2_t['bg_depth_pearson_r']} ({r2_t['elapsed_s']}s) | "
            f"lnm=False: fg_mae={r2_f['raw_fg_core_mae_255']} bg_mae={r2_f['bg_repaint_mae_255']} depth_r={r2_f['bg_depth_pearson_r']} ({r2_f['elapsed_s']}s)",
            flush=True,
        )
        score_t = (r2_t["bg_depth_pearson_r"] - 0.004 * r2_t["raw_fg_core_mae_255"]) if r2_t["bg_repaint_mae_255"] > 15.0 else -1.0
        score_f = (r2_f["bg_depth_pearson_r"] - 0.004 * r2_f["raw_fg_core_mae_255"]) if r2_f["bg_repaint_mae_255"] > 15.0 else -1.0
        p2_t_scores.append(score_t)
        p2_f_scores.append(score_f)

        smoke_metrics.append(
            {
                "smoke_idx": si,
                "p1a": {k: r1a[k] for k in ("pose_mask_iou", "clear_bg_frac", "solid_fg_frac", "elapsed_s")},
                "p1b": {k: r1b[k] for k in ("pose_mask_iou", "clear_bg_frac", "solid_fg_frac", "elapsed_s")},
                "p2_lnm_true": {k: r2_t[k] for k in ("raw_fg_core_mae_255", "bg_repaint_mae_255", "bg_depth_pearson_r", "bg_depth_spearman_rho", "elapsed_s")},
                "p2_lnm_false": {k: r2_f[k] for k in ("raw_fg_core_mae_255", "bg_repaint_mae_255", "bg_depth_pearson_r", "bg_depth_spearman_rho", "elapsed_s")},
            }
        )
        # Screen smoke outputs before keeping them in sheet
        a_ok = all(
            auditor.screen(im)["passed"]
            for im in (
                Image.fromarray(r1a["rgba"], mode="RGBA"),
                Image.fromarray(r1b["rgba"], mode="RGBA"),
                Image.fromarray(r2_t["composited_rgb"], mode="RGB"),
                Image.fromarray(r2_f["composited_rgb"], mode="RGB"),
            )
        )
        if a_ok:
            smoke_rows_vis.append(
                (
                    f"Smoke #{si} ({arch}) | 1A IoU={r1a['pose_mask_iou']:.2f} vs 1B IoU={r1b['pose_mask_iou']:.2f} | "
                    f"lnm=T r={r2_t['bg_depth_pearson_r']:.2f} mae={r2_t['raw_fg_core_mae_255']:.1f} vs lnm=F r={r2_f['bg_depth_pearson_r']:.2f} mae={r2_f['raw_fg_core_mae_255']:.1f}",
                    [
                        _depth_to_rgb(mann_depth),
                        _rgb_on_checkerboard(r1a["rgba"]),
                        _rgb_on_checkerboard(r1b["rgba"]),
                        _mask_to_rgb(mforms["bg_feathered_inv"]),
                        _depth_to_rgb(r2_t["composite_depth_f32"]),
                        Image.fromarray(r2_t["raw_edit_rgb"]),
                        Image.fromarray(r2_f["raw_edit_rgb"]),
                    ],
                )
            )

    chosen_p1_method = "native_rgba" if float(np.mean(p1a_scores)) >= float(np.mean(p1b_scores)) else "studio_then_bgrm"
    chosen_p2_lnm = float(np.mean(p2_t_scores)) >= float(np.mean(p2_f_scores))
    print(f"[CALIBRATION WINNER] Pass 1 method = {chosen_p1_method!r} | Pass 2 use_latent_noise_mask = {chosen_p2_lnm}", flush=True)

    if smoke_rows_vis:
        make_strip_sheet(
            smoke_rows_vis,
            ["Mannequin Depth", "P1A Native RGBA", "P1B Studio+BGRM", "Feathered Inv Mask", "Composite Depth", "P2 Raw (lnm=True)", "P2 Raw (lnm=False)"],
            cell_sz=224,
        ).save(sheets_dir / "calibration_smoke_compare.png")

    # -------------------------------------------------------------------------
    # PHASE 1: TARGET 50 KEPT POSES -> HUMAN IMPRINTS + 100 GEOMETRIC VARIANTS
    # -------------------------------------------------------------------------
    print(f"\n================ PHASE 1: TARGET {target_kept} KEPT POSES (POOL={len(poses)}) ================", flush=True)
    pose_rows_parquet: List[Dict[str, Any]] = []
    pass1_tiles: List[Tuple[str, Image.Image]] = []
    pass2_strips: List[Tuple[str, List[Image.Image]]] = []
    extracted_human_layers: List[ImprintLayer] = []

    audit_stats = {
        "total_images_screened": 0,
        "total_images_purged": 0,
        "purged_poses": 0,
        "purged_objects": 0,
        "purged_layers": 0,
        "purge_reason_counts": {},
    }

    def _record_audit(res: Dict[str, Any]) -> bool:
        audit_stats["total_images_screened"] += 1
        if not res["passed"]:
            audit_stats["total_images_purged"] += 1
            for r in res["reasons"]:
                k = r.split("=")[0]
                audit_stats["purge_reason_counts"][k] = audit_stats["purge_reason_counts"].get(k, 0) + 1
            return False
        return True

    # Standing full-body poses use the 7 architectural room/outdoor archetypes (reserve table_and_wall for sitting/upper-body & Phase 2/3!)
    standing_arch_names = [a.name for a in GEOMETRIC_ARCHETYPES if a.name != "table_and_wall"]
    angle_schedule = [
        (-4.0, -14.0),
        (-2.0, 12.0),
        (-9.0, 6.0),
        (3.0, -8.0),
        (-5.0, 16.0),
        (-3.0, 0.0),
        (-10.0, -10.0),
        (2.0, 10.0),
    ]

    for idx, item in enumerate(poses):
        if len(pose_rows_parquet) >= target_kept:
            break
        pose_id = f"pose_{len(pose_rows_parquet) + 1:02d}"
        subj = ADULT_SUBJECT_CATALOG[idx % len(ADULT_SUBJECT_CATALOG)]
        mask_u8 = np.asarray(item["mask_pil"], dtype=np.uint8)
        geom = extract_pose_geometry(mask_u8)
        mann_depth = build_masked_mannequin_depth(depth_est, item["image_pil"], mask_u8)
        pose_phrase = str(item["cues"]["pose_phrase"])

        # Pass 1: Adult human-form imprint (zero mannequin skin/color) + low-IoU fallback retry
        p1 = run_pass1_imprint(
            comfy, depth_est, pose_id, mann_depth, mask_u8, subj, pose_phrase,
            seed=10000 + idx * 17, method=chosen_p1_method, resolution=args.resolution,
        )
        if p1["pose_mask_iou"] < 0.40:
            alt_method = "native_rgba" if chosen_p1_method != "native_rgba" else "studio_then_bgrm"
            p1_alt = run_pass1_imprint(
                comfy, depth_est, pose_id, mann_depth, mask_u8, subj, pose_phrase,
                seed=15000 + idx * 17, method=alt_method, resolution=args.resolution,
            )
            if p1_alt["pose_mask_iou"] > p1["pose_mask_iou"]:
                print(f"[RETRY P1] {pose_id} rescued IoU {p1['pose_mask_iou']:.2f} -> {p1_alt['pose_mask_iou']:.2f} via {alt_method}", flush=True)
                p1 = p1_alt

        a_p1 = auditor.screen(Image.fromarray(p1["rgba"], mode="RGBA"))
        if not _record_audit(a_p1):
            audit_stats["purged_poses"] += 1
            print(f"[PURGE] cand#{idx+1} Pass 1 failed safety screen: {a_p1['reasons']}", flush=True)
            continue

        # Build feathered + inverted mask strictly from Pass 1's clean foreground alpha!
        fg_mask_for_p2 = p1["fg_mask_u8"] if (p1["solid_fg_frac"] >= 0.04 and p1["pose_mask_iou"] >= 0.30) else mask_u8
        mforms = make_mask_forms(fg_mask_for_p2, grow_px=12, core_erode_px=5, feather_px=12)
        p1_geom = extract_pose_geometry(fg_mask_for_p2)

        # Pick 2 distinct physically coherent geometric archetypes + camera angles for this pose
        is_sitting = item["cues"]["posture"] in ("sitting", "kneeling", "crouching", "squatting")
        arch1 = standing_arch_names[(idx * 2) % len(standing_arch_names)]
        arch2 = "table_and_wall" if (is_sitting and idx % 2 == 0) else standing_arch_names[(idx * 2 + 3) % len(standing_arch_names)]
        p1_pitch, p1_yaw = angle_schedule[(idx * 2) % len(angle_schedule)]
        p2_pitch, p2_yaw = (-10.0, 6.0) if arch2 == "table_and_wall" else angle_schedule[(idx * 2 + 1) % len(angle_schedule)]

        v1 = run_pass2_variant(
            comfy, depth_est, pose_id, "v1", p1["char_on_gray"], p1["fg_depth_f32"], mforms,
            p1_geom.ground_y_norm, subj, pose_phrase, arch1, p1_pitch, p1_yaw, idx,
            seed=20000 + idx * 31, use_latent_noise_mask=chosen_p2_lnm,
        )
        v2 = run_pass2_variant(
            comfy, depth_est, pose_id, "v2", p1["char_on_gray"], p1["fg_depth_f32"], mforms,
            p1_geom.ground_y_norm, subj, pose_phrase, arch2, p2_pitch, p2_yaw, idx + 1,
            seed=30000 + idx * 37, use_latent_noise_mask=chosen_p2_lnm,
        )

        a_v1 = auditor.screen(Image.fromarray(v1["composited_rgb"], mode="RGB"))
        a_v2 = auditor.screen(Image.fromarray(v2["composited_rgb"], mode="RGB"))
        ok_v1 = _record_audit(a_v1)
        ok_v2 = _record_audit(a_v2)
        if not (ok_v1 and ok_v2):
            audit_stats["purged_poses"] += 1
            print(f"[PURGE] {pose_id} Pass 2 failed safety screen: v1={a_v1['reasons']} v2={a_v2['reasons']}", flush=True)
            continue

        # Save reusable foreground human layer into layers/humans/
        h_layer = ImprintLayer(
            name=pose_id,
            kind="human_imprint",
            rgba=p1["rgba"],
            depth_f32=p1["fg_depth_f32"],
            z_order=2,
            anchor_xy_norm=(0.5, 0.90),
            scale=0.68,
            depth_band=(0.68, 0.94),
            metadata={
                "subject_id": subj.subject_id,
                "posture": item["cues"]["posture"],
                "view": item["cues"]["view"],
                "pose_phrase": pose_phrase,
                "subject_desc": subj.description,
                "pose_mask_iou": p1["pose_mask_iou"],
            },
        )
        h_layer.save(layers_dir / "humans")
        extracted_human_layers.append(h_layer)

        pose_rows_parquet.append(
            {
                "pose_id": pose_id,
                "source_shard": item["shard"],
                "source_row_idx": int(item["row_idx"]),
                "pose_bucket": item["bucket"],
                "safe_pose_tags": ", ".join(item["cues"]["safe_tags"]),
                "pose_phrase": pose_phrase,
                "subject_id": subj.subject_id,
                "subject_age": int(subj.age),
                "pass1_method": p1["method"],
                "pass1_prompt": p1["prompt"],
                "pass1_pose_mask_iou": float(p1["pose_mask_iou"]),
                "pass1_clear_bg_frac": float(p1["clear_bg_frac"]),
                "pass1_elapsed_s": float(p1["elapsed_s"]),
                "v1_archetype": v1["archetype"],
                "v1_pitch_deg": float(v1["pitch_deg"]),
                "v1_yaw_deg": float(v1["yaw_deg"]),
                "v1_edit_prompt": v1["edit_prompt"],
                "v1_scene_caption": v1["scene_caption"],
                "v1_raw_fg_core_mae": float(v1["raw_fg_core_mae_255"]),
                "v1_comp_fg_core_mae": float(v1["composited_fg_core_mae_255"]),
                "v1_bg_depth_pearson_r": float(v1["bg_depth_pearson_r"]),
                "v1_bg_depth_spearman_rho": float(v1["bg_depth_spearman_rho"]),
                "v2_archetype": v2["archetype"],
                "v2_pitch_deg": float(v2["pitch_deg"]),
                "v2_yaw_deg": float(v2["yaw_deg"]),
                "v2_edit_prompt": v2["edit_prompt"],
                "v2_scene_caption": v2["scene_caption"],
                "v2_raw_fg_core_mae": float(v2["raw_fg_core_mae_255"]),
                "v2_comp_fg_core_mae": float(v2["composited_fg_core_mae_255"]),
                "v2_bg_depth_pearson_r": float(v2["bg_depth_pearson_r"]),
                "v2_bg_depth_spearman_rho": float(v2["bg_depth_spearman_rho"]),
                "mannequin_mask": {"bytes": _png_bytes(_mask_to_rgb(mask_u8)), "path": f"{pose_id}_mann_mask.png"},
                "mannequin_depth": {"bytes": _png_bytes(_depth_to_rgb(mann_depth)), "path": f"{pose_id}_mann_depth.png"},
                "pass1_imprint_rgba": {"bytes": _png_bytes(Image.fromarray(p1["rgba"], mode="RGBA")), "path": f"{pose_id}_imprint_rgba.png"},
                "pass2_feathered_inv_mask": {"bytes": _png_bytes(_mask_to_rgb(mforms["bg_feathered_inv"])), "path": f"{pose_id}_bg_inv_mask.png"},
                "v1_composite_depth": {"bytes": _png_bytes(_depth_to_rgb(v1["composite_depth_f32"])), "path": f"{pose_id}_v1_depth.png"},
                "v1_geom_normals": {"bytes": _png_bytes(Image.fromarray(v1["bg_geom_normals_u8"], mode="RGB")), "path": f"{pose_id}_v1_normals.png"},
                "v1_raw_edit": {"bytes": _png_bytes(Image.fromarray(v1["raw_edit_rgb"], mode="RGB")), "path": f"{pose_id}_v1_raw.png"},
                "v1_composited": {"bytes": _png_bytes(Image.fromarray(v1["composited_rgb"], mode="RGB")), "path": f"{pose_id}_v1_comp.png"},
                "v2_composite_depth": {"bytes": _png_bytes(_depth_to_rgb(v2["composite_depth_f32"])), "path": f"{pose_id}_v2_depth.png"},
                "v2_geom_normals": {"bytes": _png_bytes(Image.fromarray(v2["bg_geom_normals_u8"], mode="RGB")), "path": f"{pose_id}_v2_normals.png"},
                "v2_raw_edit": {"bytes": _png_bytes(Image.fromarray(v2["raw_edit_rgb"], mode="RGB")), "path": f"{pose_id}_v2_raw.png"},
                "v2_composited": {"bytes": _png_bytes(Image.fromarray(v2["composited_rgb"], mode="RGB")), "path": f"{pose_id}_v2_comp.png"},
            }
        )

        pass1_tiles.append((f"{pose_id} ({item['bucket'][:6]}) IoU={p1['pose_mask_iou']:.2f}", _rgb_on_checkerboard(p1["rgba"])))
        pass2_strips.append(
            (
                f"{pose_id} [{item['bucket']}] IoU={p1['pose_mask_iou']:.2f} | "
                f"V1:{v1['archetype']}(p={v1['pitch_deg']:.0f},y={v1['yaw_deg']:.0f},r={v1['bg_depth_pearson_r']:.2f},mae={v1['raw_fg_core_mae_255']:.1f}) | "
                f"V2:{v2['archetype']}(p={v2['pitch_deg']:.0f},y={v2['yaw_deg']:.0f},r={v2['bg_depth_pearson_r']:.2f},mae={v2['raw_fg_core_mae_255']:.1f})",
                [
                    _mask_to_rgb(mask_u8),
                    _depth_to_rgb(mann_depth),
                    _rgb_on_checkerboard(p1["rgba"]),
                    _mask_to_rgb(mforms["bg_feathered_inv"]),
                    _depth_to_rgb(v1["composite_depth_f32"]),
                    Image.fromarray(v1["composited_rgb"]),
                    _depth_to_rgb(v2["composite_depth_f32"]),
                    Image.fromarray(v2["composited_rgb"]),
                ],
            )
        )

        if (idx + 1) % 5 == 0 or idx == 0 or idx == len(poses) - 1:
            print(
                f"[PHASE 1] {idx+1:02d}/{len(poses)} {pose_id} | p1_iou={p1['pose_mask_iou']:.2f} ({p1['elapsed_s']}s) | "
                f"v1({arch1}) r={v1['bg_depth_pearson_r']:.2f} fg_mae={v1['raw_fg_core_mae_255']:.1f} | "
                f"v2({arch2}) r={v2['bg_depth_pearson_r']:.2f} fg_mae={v2['raw_fg_core_mae_255']:.1f}",
                flush=True,
            )

    # Save Phase 1 contact sheets right away
    if pass1_tiles:
        make_contact_grid(pass1_tiles, cols=10, tile_w=192, tile_h=192).save(sheets_dir / "pass1_50_imprints.png")
    if pass2_strips:
        hdrs = ["Mannequin Mask", "Mannequin Depth", "Pass 1 Human RGBA", "Feathered Inv Mask", "V1 Geom Depth", "V1 Result", "V2 Geom Depth", "V2 Result"]
        make_strip_sheet(pass2_strips[:25], hdrs, cell_sz=192).save(sheets_dir / "pass2_strips_01_25.png")
        if len(pass2_strips) > 25:
            make_strip_sheet(pass2_strips[25:], hdrs, cell_sz=192).save(sheets_dir / "pass2_strips_26_50.png")

    # -------------------------------------------------------------------------
    # PHASE 2: 8 STANDALONE OBJECT-ON-SURFACE MASKED PLACEMENT TESTS
    # -------------------------------------------------------------------------
    print("\n================ PHASE 2: 8 OBJECT-ON-SURFACE MASKED PLACEMENTS ================", flush=True)
    obj_rows_parquet: List[Dict[str, Any]] = []
    obj_strips_vis: List[Tuple[str, List[Image.Image]]] = []
    extracted_object_layers: List[ImprintLayer] = []
    clean_base_scenes: List[Dict[str, Any]] = []

    for oi, spec in enumerate(OBJECT_PLACEMENT_SPECS):
        base_geom = render_geometric_background(
            height=args.resolution, width=args.resolution,
            archetype=spec.base_archetype, pitch_deg=spec.pitch_deg, yaw_deg=spec.yaw_deg, material_idx=oi,
        )
        base_depth_fname = comfy.stage_image(_depth_to_rgb(base_geom.depth_f32), f"{spec.case_id}_base_depth.png")
        base_prompt = assert_safe_prompt(
            f"Realistic architectural interior photograph of {spec.base_surface_prompt}, sharp focus, natural daylight, physically accurate perspective.",
            context="base_surface_prompt",
        )
        g_base = build_pass1_t2i_fun_control_graph(
            prompt=base_prompt,
            control_image_filename=base_depth_fname,
            seed=40000 + oi * 19,
            filename_prefix=f"{spec.case_id}_base",
            resolution=args.resolution,
            strength=0.85,
            end_percent=0.90,
            keep_alpha=False,
        )
        base_img, dt_base = comfy.run_graph(g_base)
        base_rgb = np.asarray(base_img.convert("RGB").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS), dtype=np.uint8)
        base_pred_depth = depth_est.predict(Image.fromarray(base_rgb, mode="RGB"))

        # Create placement mask + convex 3D depth protrusion on top of the surface depth
        hard_m, feat_m, obj_bump = make_object_placement_mask(
            args.resolution, args.resolution, spec.object_shape,
            spec.cx_norm, spec.cy_norm, spec.rx_norm, spec.ry_norm, feather_px=10,
        )
        surf_ref_depth = float(np.median(base_pred_depth[hard_m > 127])) if (hard_m > 127).any() else 0.55
        obj_depth = np.clip(surf_ref_depth + 0.22 * obj_bump, 0.0, 0.98).astype(np.float32)
        comp_obj_depth = np.where(hard_m > 127, np.maximum(base_pred_depth, obj_depth), base_pred_depth).astype(np.float32)

        edit_prompt, obj_caption = build_object_placement_prompt(spec)
        base_fname = comfy.stage_image(Image.fromarray(base_rgb, mode="RGB"), f"{spec.case_id}_base_rgb.png")
        cdepth_fname = comfy.stage_image(_depth_to_rgb(comp_obj_depth), f"{spec.case_id}_comp_depth.png")
        pmask_p = comfy.input_dir / f"{spec.case_id}_pmask_rgb.png"
        save_comfy_rgb_mask(feat_m, pmask_p)

        g_place = build_object_placement_edit_graph(
            prompt=edit_prompt,
            base_surface_filename=base_fname,
            depth_image_filename=cdepth_fname,
            placement_mask_rgb_filename=pmask_p.name,
            seed=50000 + oi * 23,
            filename_prefix=f"{spec.case_id}_placed",
            strength=0.80,
            end_percent=0.85,
            use_latent_noise_mask=True,
        )
        placed_img, dt_place = comfy.run_graph(g_place)
        placed_rgb = np.asarray(placed_img.convert("RGB").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS), dtype=np.uint8)

        # Measure unmasked room/table preservation vs inside-mask placement delta
        outside = feat_m < 0.02
        inside = hard_m > 127
        unmasked_mae = float(np.abs(placed_rgb[outside].astype(np.float32) - base_rgb[outside].astype(np.float32)).mean()) if outside.any() else 0.0
        inside_mae = float(np.abs(placed_rgb[inside].astype(np.float32) - base_rgb[inside].astype(np.float32)).mean()) if inside.any() else 0.0

        # Extract standalone reusable RGBA object imprint from a padded crop around the placed object!
        ys, xs = np.where(hard_m > 127)
        pad = int(args.resolution * 0.08)
        y0, y1 = max(0, int(ys.min()) - pad), min(args.resolution, int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(args.resolution, int(xs.max()) + pad)
        crop_pil = Image.fromarray(placed_rgb[y0:y1, x0:x1], mode="RGB").resize((512, 512), Image.Resampling.LANCZOS)
        crop_fname = comfy.stage_image(crop_pil, f"{spec.case_id}_crop.png")
        g_ex = build_bg_removal_graph(crop_fname, seed=60000 + oi * 29, filename_prefix=f"{spec.case_id}_obj_rgba")
        obj_rgba_img, dt_ex = comfy.run_graph(g_ex)
        obj_rgba = np.asarray(obj_rgba_img.convert("RGBA"), dtype=np.uint8)
        obj_pred_depth = depth_est.predict(obj_rgba_img.convert("RGB"))

        if not (_record_audit(auditor.screen(Image.fromarray(placed_rgb))) and _record_audit(auditor.screen(Image.fromarray(obj_rgba, mode="RGBA")))):
            audit_stats["purged_objects"] += 1
            print(f"[PURGE] {spec.case_id} failed safety screen", flush=True)
            continue

        # Save reusable object layer & clean base scene
        obj_layer = ImprintLayer(
            name=spec.object_name,
            kind="object_prop",
            rgba=obj_rgba,
            depth_f32=obj_pred_depth,
            z_order=3,
            anchor_xy_norm=(0.72, 0.78),
            scale=0.22,
            depth_band=(0.74, 0.96),
            metadata={"case_id": spec.case_id, "object_prompt": spec.object_prompt},
        )
        obj_layer.save(layers_dir / "objects")
        extracted_object_layers.append(obj_layer)

        base_rgba = np.concatenate([base_rgb, np.full((args.resolution, args.resolution, 1), 255, dtype=np.uint8)], axis=-1)
        clean_base_scenes.append(
            {
                "case_id": spec.case_id,
                "archetype": spec.base_archetype,
                "desc": spec.base_surface_prompt,
                "layer": ImprintLayer(
                    name=f"scene_{spec.case_id}",
                    kind="background",
                    rgba=base_rgba,
                    depth_f32=base_pred_depth,
                    z_order=0,
                    depth_band=(0.08, 0.66),
                    metadata={"desc": spec.base_surface_prompt},
                ),
            }
        )

        obj_rows_parquet.append(
            {
                "case_id": spec.case_id,
                "base_archetype": spec.base_archetype,
                "object_name": spec.object_name,
                "object_shape": spec.object_shape,
                "base_prompt": base_prompt,
                "edit_prompt": edit_prompt,
                "composite_caption": obj_caption,
                "unmasked_surface_mae": round(unmasked_mae, 3),
                "inside_mask_delta_mae": round(inside_mae, 3),
                "elapsed_total_s": round(dt_base + dt_place + dt_ex, 2),
                "base_geom_depth": {"bytes": _png_bytes(_depth_to_rgb(base_geom.depth_f32)), "path": f"{spec.case_id}_base_depth.png"},
                "empty_surface_rgb": {"bytes": _png_bytes(Image.fromarray(base_rgb)), "path": f"{spec.case_id}_empty.png"},
                "placement_mask": {"bytes": _png_bytes(_mask_to_rgb(feat_m)), "path": f"{spec.case_id}_pmask.png"},
                "composite_depth": {"bytes": _png_bytes(_depth_to_rgb(comp_obj_depth)), "path": f"{spec.case_id}_cdepth.png"},
                "placed_result_rgb": {"bytes": _png_bytes(Image.fromarray(placed_rgb)), "path": f"{spec.case_id}_placed.png"},
                "extracted_object_rgba": {"bytes": _png_bytes(Image.fromarray(obj_rgba, mode="RGBA")), "path": f"{spec.case_id}_rgba.png"},
            }
        )

        obj_strips_vis.append(
            (
                f"{spec.case_id} | unmasked_mae={unmasked_mae:.2f} | inside_delta={inside_mae:.1f} | {spec.object_name}",
                [
                    _depth_to_rgb(base_geom.depth_f32),
                    Image.fromarray(base_rgb),
                    _mask_to_rgb(feat_m),
                    _depth_to_rgb(comp_obj_depth),
                    Image.fromarray(placed_rgb),
                    _rgb_on_checkerboard(obj_rgba),
                ],
            )
        )
        print(
            f"[PHASE 2] {oi+1}/{len(OBJECT_PLACEMENT_SPECS)} {spec.case_id} | unmasked_mae={unmasked_mae:.2f} inside_delta={inside_mae:.1f} ({dt_base+dt_place+dt_ex:.1f}s)",
            flush=True,
        )

    if obj_strips_vis:
        make_strip_sheet(
            obj_strips_vis,
            ["Base Geom Depth", "Empty Surface", "Feathered Placement Mask", "Composite Depth", "Placed Result", "Extracted Object RGBA"],
            cell_sz=200,
        ).save(sheets_dir / "phase2_object_placements.png")

    # -------------------------------------------------------------------------
    # PHASE 3: 8 PIECEMEAL MULTI-LAYER COMPOSITIONS (HUMAN + OBJECT + GEOMETRY)
    # -------------------------------------------------------------------------
    print("\n================ PHASE 3: 8 PIECEMEAL MULTI-LAYER COMPOSITIONS ================", flush=True)
    layer_rows_parquet: List[Dict[str, Any]] = []
    layer_strips_vis: List[Tuple[str, List[Image.Image]]] = []

    sitting_humans = [h for h in extracted_human_layers if h.metadata.get("posture") in ("sitting", "kneeling", "crouching")]
    standing_humans = [h for h in extracted_human_layers if h not in sitting_humans]
    human_pool = sitting_humans + standing_humans

    n_combos = min(8, len(human_pool), len(extracted_object_layers), len(clean_base_scenes))
    for ci in range(n_combos):
        bg_info = clean_base_scenes[ci % len(clean_base_scenes)]
        h_src = human_pool[ci % len(human_pool)]
        o_src = extracted_object_layers[(ci + 1) % len(extracted_object_layers)]

        is_table = bg_info["archetype"] == "table_and_wall"
        is_sitting = h_src.metadata.get("posture") in ("sitting", "kneeling", "crouching")
        # Place sitting figures nicely onto the tabletop/plinth surface, standing figures on floor/steps
        h_anchor = (0.44, 0.72) if (is_table and is_sitting) else ((0.40, 0.90) if not is_table else (0.38, 0.88))
        h_scale = 0.50 if (is_table and is_sitting) else 0.68
        o_anchor = (0.74, 0.72) if is_table else (0.76, 0.86)
        o_scale = 0.18 if is_table else 0.22

        h_placed = ImprintLayer(
            name=h_src.name, kind="human_imprint", rgba=h_src.rgba, depth_f32=h_src.depth_f32,
            z_order=2, anchor_xy_norm=h_anchor, scale=h_scale, depth_band=(0.68, 0.90), metadata=h_src.metadata,
        )
        o_placed = ImprintLayer(
            name=o_src.name, kind="object_prop", rgba=o_src.rgba, depth_f32=o_src.depth_f32,
            z_order=3, anchor_xy_norm=o_anchor, scale=o_scale, depth_band=(0.76, 0.96), metadata=o_src.metadata,
        )

        stack = LayerStack([bg_info["layer"], h_placed, o_placed])
        comp = stack.compose(args.resolution, args.resolution, seam_radius_px=14, contact_shadow_skirt_px=22)

        combo_id = f"combo_{ci + 1:02d}_{h_src.name}_{o_src.name}"
        comp_fname = comfy.stage_image(Image.fromarray(comp["composite_rgb"]), f"{combo_id}_raw.png")
        cdepth_fname = comfy.stage_image(_depth_to_rgb(comp["composite_depth"]), f"{combo_id}_depth.png")
        seam_p = comfy.input_dir / f"{combo_id}_seam_rgb.png"
        save_comfy_rgb_mask(comp["seam_edit_mask"], seam_p)

        fg_desc = f"{h_src.metadata.get('subject_desc', 'the adult person')} and {o_src.metadata.get('object_prompt', o_src.name)}"
        harm_prompt = build_seam_harmonize_prompt(fg_desc, bg_info["desc"])

        g_harm = build_seam_harmonize_graph(
            prompt=harm_prompt,
            composite_filename=comp_fname,
            composite_depth_filename=cdepth_fname,
            seam_mask_rgb_filename=seam_p.name,
            seed=70000 + ci * 41,
            filename_prefix=f"{combo_id}_harm",
        )
        harm_img, dt_h = comfy.run_graph(g_harm)
        harm_rgb = np.asarray(harm_img.convert("RGB").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS), dtype=np.uint8)

        if not _record_audit(auditor.screen(Image.fromarray(harm_rgb))):
            audit_stats["purged_layers"] += 1
            print(f"[PURGE] {combo_id} failed safety screen", flush=True)
            continue

        recipe = {
            "combo_id": combo_id,
            "background": bg_info["case_id"],
            "human_layer": h_src.name,
            "human_anchor": list(h_anchor),
            "human_scale": h_scale,
            "object_layer": o_src.name,
            "object_anchor": list(o_anchor),
            "object_scale": o_scale,
        }
        layer_rows_parquet.append(
            {
                "combo_id": combo_id,
                "background_scene": bg_info["case_id"],
                "human_layer": h_src.name,
                "object_layer": o_src.name,
                "harmonize_prompt": harm_prompt,
                "recipe_json": json.dumps(recipe),
                "elapsed_s": round(dt_h, 2),
                "raw_layered_rgb": {"bytes": _png_bytes(Image.fromarray(comp["composite_rgb"])), "path": f"{combo_id}_raw.png"},
                "layer_id_map": {"bytes": _png_bytes(_layer_id_to_rgb(comp["layer_id_map"])), "path": f"{combo_id}_lids.png"},
                "composite_depth": {"bytes": _png_bytes(_depth_to_rgb(comp["composite_depth"])), "path": f"{combo_id}_depth.png"},
                "seam_edit_mask": {"bytes": _png_bytes(_mask_to_rgb(comp["seam_edit_mask"])), "path": f"{combo_id}_seam.png"},
                "harmonized_rgb": {"bytes": _png_bytes(Image.fromarray(harm_rgb)), "path": f"{combo_id}_harm.png"},
            }
        )
        layer_strips_vis.append(
            (
                f"{combo_id} | bg={bg_info['archetype']} | h_anchor={h_anchor} | o_anchor={o_anchor}",
                [
                    Image.fromarray(comp["composite_rgb"]),
                    _layer_id_to_rgb(comp["layer_id_map"]),
                    _depth_to_rgb(comp["composite_depth"]),
                    _mask_to_rgb(comp["seam_edit_mask"]),
                    Image.fromarray(harm_rgb),
                ],
            )
        )
        print(f"[PHASE 3] {ci+1}/{n_combos} {combo_id} harmonized in {dt_h:.1f}s", flush=True)

    if layer_strips_vis:
        make_strip_sheet(
            layer_strips_vis,
            ["Raw Layered Stack", "Layer ID Map", "Composite Depth", "Seam & Shadow Mask", "Harmonized Result"],
            cell_sz=220,
        ).save(sheets_dir / "phase3_piecemeal_layers.png")

    # -------------------------------------------------------------------------
    # PHASE 5: WRITE PARQUET SPLITS, SUMMARY JSON & DATASET CARD, UPLOAD TO HF
    # -------------------------------------------------------------------------
    print("\n================ PHASE 5: PACKAGING PARQUET & UPLOADING TO HF ================", flush=True)

    def _write_hf_parquet(rows: List[Dict[str, Any]], image_cols: List[str], out_path: Path) -> None:
        if not rows:
            return
        tbl = pa.Table.from_pylist(rows)
        features: Dict[str, Any] = {}
        for field in tbl.schema:
            if field.name in image_cols:
                features[field.name] = {"_type": "Image"}
            elif pa.types.is_integer(field.type):
                features[field.name] = {"dtype": "int64", "_type": "Value"}
            elif pa.types.is_floating(field.type):
                features[field.name] = {"dtype": "float64", "_type": "Value"}
            else:
                features[field.name] = {"dtype": "string", "_type": "Value"}
        meta = dict(tbl.schema.metadata or {})
        meta[b"huggingface"] = json.dumps({"info": {"features": features}}).encode("utf-8")
        tbl = tbl.replace_schema_metadata(meta)
        pq.write_table(tbl, out_path)

    _write_hf_parquet(
        pose_rows_parquet,
        [
            "mannequin_mask",
            "mannequin_depth",
            "pass1_imprint_rgba",
            "pass2_feathered_inv_mask",
            "v1_composite_depth",
            "v1_geom_normals",
            "v1_raw_edit",
            "v1_composited",
            "v2_composite_depth",
            "v2_geom_normals",
            "v2_raw_edit",
            "v2_composited",
        ],
        data_dir / "poses_50.parquet",
    )
    _write_hf_parquet(
        obj_rows_parquet,
        [
            "base_geom_depth",
            "empty_surface_rgb",
            "placement_mask",
            "composite_depth",
            "placed_result_rgb",
            "extracted_object_rgba",
        ],
        data_dir / "object_placements.parquet",
    )
    _write_hf_parquet(
        layer_rows_parquet,
        [
            "raw_layered_rgb",
            "layer_id_map",
            "composite_depth",
            "seam_edit_mask",
            "harmonized_rgb",
        ],
        data_dir / "piecemeal_layers.parquet",
    )

    # Aggregate quantitative diagnostics
    def _mean(vals: List[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    def _median(vals: List[float]) -> float:
        return round(float(np.median(vals)), 4) if vals else 0.0

    # Per-archetype breakdown so Phil can immediately see WHICH geometric angles performed best & why!
    by_arch: Dict[str, Dict[str, List[float]]] = {}
    for r in pose_rows_parquet:
        for pref in ("v1", "v2"):
            a = r[f"{pref}_archetype"]
            by_arch.setdefault(a, {"r": [], "rho": [], "fg_mae": []})
            by_arch[a]["r"].append(r[f"{pref}_bg_depth_pearson_r"])
            by_arch[a]["rho"].append(r[f"{pref}_bg_depth_spearman_rho"])
            by_arch[a]["fg_mae"].append(r[f"{pref}_raw_fg_core_mae"])

    arch_table = {
        a: {
            "count": len(d["r"]),
            "mean_depth_pearson_r": _mean(d["r"]),
            "mean_depth_spearman_rho": _mean(d["rho"]),
            "mean_raw_fg_core_mae": _mean(d["fg_mae"]),
        }
        for a, d in sorted(by_arch.items())
    }

    summary = {
        "hf_repo": args.hf_repo,
        "resolution": args.resolution,
        "elapsed_total_s": round(time.monotonic() - t_start, 1),
        "calibration_smoke": {
            "chosen_pass1_method": chosen_p1_method,
            "chosen_pass2_use_latent_noise_mask": chosen_p2_lnm,
            "rows": smoke_metrics,
        },
        "phase1_poses": {
            "requested": args.n_poses,
            "kept_passed_audit": len(pose_rows_parquet),
            "mean_pose_mask_iou": _mean([r["pass1_pose_mask_iou"] for r in pose_rows_parquet]),
            "median_pose_mask_iou": _median([r["pass1_pose_mask_iou"] for r in pose_rows_parquet]),
            "mean_raw_fg_core_mae_255": _mean([r["v1_raw_fg_core_mae"] for r in pose_rows_parquet] + [r["v2_raw_fg_core_mae"] for r in pose_rows_parquet]),
            "mean_composited_fg_core_mae_255": _mean([r["v1_comp_fg_core_mae"] for r in pose_rows_parquet] + [r["v2_comp_fg_core_mae"] for r in pose_rows_parquet]),
            "mean_bg_depth_pearson_r": _mean([r["v1_bg_depth_pearson_r"] for r in pose_rows_parquet] + [r["v2_bg_depth_pearson_r"] for r in pose_rows_parquet]),
            "mean_bg_depth_spearman_rho": _mean([r["v1_bg_depth_spearman_rho"] for r in pose_rows_parquet] + [r["v2_bg_depth_spearman_rho"] for r in pose_rows_parquet]),
            "by_geometric_archetype": arch_table,
        },
        "phase2_object_placements": {
            "kept_passed_audit": len(obj_rows_parquet),
            "mean_unmasked_surface_mae_255": _mean([r["unmasked_surface_mae"] for r in obj_rows_parquet]),
            "mean_inside_mask_delta_mae_255": _mean([r["inside_mask_delta_mae"] for r in obj_rows_parquet]),
        },
        "phase3_piecemeal_layers": {
            "kept_passed_audit": len(layer_rows_parquet),
        },
        "safety_audit": audit_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build rich, diagnostic Hugging Face README.md card with Qwen Research License metadata!
    arch_md_rows = "\n".join(
        f"| `{a}` | {m['count']} | `{m['mean_depth_pearson_r']:.3f}` | `{m['mean_depth_spearman_rho']:.3f}` | `{m['mean_raw_fg_core_mae']:.2f}` |"
        for a, m in arch_table.items()
    )
    readme = f"""---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE
tags:
  - qwen-image-2.1
  - built-with-qwen
  - controlnet-depth
  - layered-imprints
  - feathered-mask-inpainting
configs:
  - config_name: poses_50
    data_files:
      - split: train
        path: data/poses_50.parquet
  - config_name: object_placements
    data_files:
      - split: train
        path: data/object_placements.parquet
  - config_name: piecemeal_layers
    data_files:
      - split: train
        path: data/piecemeal_layers.parquet
---

# Qwen Image 2.1 Turbo — 50-Pose Human Imprint, Feathered Geometric Depth & Layering Prototype

> **Built with Qwen** (Qwen Image 2.1 Turbo `bf16` + Fun ControlNet Union `bf16` + Qwen3-VL-8B `bf16` + 64-ch RGBA VAE).
> Licensed under the **Qwen Research License** (research and evaluation only).

## Run Summary & Diagnostics

- **Resolution**: `{args.resolution}×{args.resolution}` (`8` Turbo steps, `cfg=1.0`, `euler`, fixed Turbo sigmas)
- **Total GPU Runtime**: `{summary['elapsed_total_s']} s` on a single RTX PRO 6000 Blackwell (96 GB)
- **Auto-Calibrated Pipeline Choices (Phase 0 Smoke)**:
  - Pass 1 Imprint Method: `{chosen_p1_method}`
  - Pass 2 `SetLatentNoiseMask`: `{chosen_p2_lnm}`
- **Phase 1 (50 Mannequin Masks -> Adult Human Forms + 2 Geometric Background Variants Each)**:
  - Kept after automated WD EVA02-Large v3 safety screen: **{summary['phase1_poses']['kept_passed_audit']} / {args.n_poses}** poses (**{summary['phase1_poses']['kept_passed_audit'] * 2}** geometric background edits)
  - Pass 1 Pose Alignment (derived RGBA alpha vs source mannequin mask IoU): mean **`{summary['phase1_poses']['mean_pose_mask_iou']:.3f}`**, median **`{summary['phase1_poses']['median_pose_mask_iou']:.3f}`**
  - Pass 2 Foreground Core Preservation: raw model MAE **`{summary['phase1_poses']['mean_raw_fg_core_mae_255']:.2f}/255`**, soft-feathered composite core MAE **`{summary['phase1_poses']['mean_composited_fg_core_mae_255']:.2f}/255`**
  - Pass 2 Geometric Depth Alignment (Depth-Anything-V2 on generated background vs target raycasted 3D depth): mean Pearson `r = {summary['phase1_poses']['mean_bg_depth_pearson_r']:.3f}`, Spearman `rho = {summary['phase1_poses']['mean_bg_depth_spearman_rho']:.3f}`
- **Phase 2 (Standalone Object-on-Surface Masked Placements)**:
  - Kept: **{summary['phase2_object_placements']['kept_passed_audit']} / {len(OBJECT_PLACEMENT_SPECS)}** standalone tests (no mannequin needed)
  - Unmasked surface preservation MAE: **`{summary['phase2_object_placements']['mean_unmasked_surface_mae_255']:.2f}/255`** vs inside-mask placement delta **`{summary['phase2_object_placements']['mean_inside_mask_delta_mae_255']:.1f}/255`**
- **Phase 3 (Piecemeal Multi-Layer Compositions)**:
  - Kept: **{summary['phase3_piecemeal_layers']['kept_passed_audit']}** multi-layer assemblies (`background + human imprint + object imprint` -> `LayerStack` -> masked seam & contact-shadow harmonization)
- **On-Pod Safety Audit (`SmilingWolf/wd-eva02-large-tagger-v3`)**:
  - Screened: **{audit_stats['total_images_screened']}** images | Purged before packaging: **{audit_stats['total_images_purged']}** (`{audit_stats['purge_reason_counts']}`)

## Geometric Archetype Depth Alignment Breakdown

| Archetype | Variants | Mean Depth Pearson `r` | Mean Depth Spearman `rho` | Raw FG Core MAE (`/255`) |
|---|---:|---:|---:|---:|
{arch_md_rows}

## Visual Inspection Sheets

### Phase 0 — Calibration Smoke (Pass 1A Native RGBA vs 1B Studio+BGRM; Pass 2 Latent Noise Mask)
![Calibration Smoke](sheets/calibration_smoke_compare.png)

### Phase 1 — All Extracted Adult Human-Form RGBA Imprints
![Pass 1 Imprints](sheets/pass1_50_imprints.png)

### Phase 1 — Feathered Inverted-Mask Geometric Depth Strips (Poses 01–25)
![Pass 2 Strips 01-25](sheets/pass2_strips_01_25.png)

### Phase 1 — Feathered Inverted-Mask Geometric Depth Strips (Poses 26–50)
![Pass 2 Strips 26-50](sheets/pass2_strips_26_50.png)

### Phase 2 — Standalone Object-on-Surface Masked Placement Tests
![Object Placements](sheets/phase2_object_placements.png)

### Phase 3 — Piecemeal Multi-Layer Composition & Seam Harmonization
![Piecemeal Layers](sheets/phase3_piecemeal_layers.png)

## Dataset Layout

- `data/poses_50.parquet` — Full 50-pose split with embedded images (`mannequin_mask`, `mannequin_depth`, `pass1_imprint_rgba`, `pass2_feathered_inv_mask`, `v1/v2_composite_depth`, `v1/v2_geom_normals`, `v1/v2_raw_edit`, `v1/v2_composited`), prompts, captions, and per-row metrics.
- `data/object_placements.parquet` — Standalone masked object-on-surface placement tests + extracted RGBA object imprints.
- `data/piecemeal_layers.parquet` — Multi-layer `LayerStack` assemblies (`raw_layered_rgb`, `layer_id_map`, `composite_depth`, `seam_edit_mask`, `harmonized_rgb`, `recipe_json`).
- `layers/humans/` and `layers/objects/` — Reusable standalone transparent RGBA PNGs, RGB masks, depth maps, and JSON layer manifests for future piecemeal composition experiments.
- `summary.json` — Complete machine-readable diagnostic receipt.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    if not args.skip_upload:
        from huggingface_hub import HfApi

        _tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
        api = HfApi(token=_tok or None)
        api.create_repo(repo_id=args.hf_repo, repo_type="dataset", private=args.hf_private, exist_ok=True)
        api.upload_folder(
            repo_id=args.hf_repo,
            repo_type="dataset",
            folder_path=str(out_dir),
            commit_message=f"Upload Qwen Image 2.1 50-pose human imprint, object placement & layering prototype ({len(pose_rows_parquet)} poses)",
        )
        print(f"[HF] Uploaded complete dataset & sheets to https://huggingface.co/datasets/{args.hf_repo}", flush=True)

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
