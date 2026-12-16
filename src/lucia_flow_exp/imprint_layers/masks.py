"""Mask derivation, feather-and-invert utilities, ComfyUI RGB mask export, and object masks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class PoseGeometry:
    width: int
    height: int
    x0: int
    y0: int
    x1: int
    y1: int
    fg_area_frac: float
    center_x_norm: float
    ground_y_norm: float
    head_y_norm: float
    horizon_y_norm: float
    framing: str


def extract_pose_geometry(mask_u8: np.ndarray, threshold: int = 128) -> PoseGeometry:
    """Extract tight bounding box, ground contact line, and perspective horizon estimate from a foreground mask."""
    if mask_u8.ndim == 3:
        mask_u8 = mask_u8[..., 0]
    h, w = mask_u8.shape
    fg = mask_u8 >= threshold
    fg_area = float(fg.mean())
    if not fg.any():
        return PoseGeometry(w, h, 0, 0, w - 1, h - 1, 0.0, 0.5, 0.90, 0.15, 0.45, "empty")

    ys, xs = np.where(fg)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    center_x = float(xs.mean()) / max(1, w)
    ground_y = float(y1) / max(1, h - 1)
    head_y = float(y0) / max(1, h - 1)
    span_h = (y1 - y0) / max(1, h)

    # Estimate natural eye-level / horizon line relative to the figure's vertical span
    touches_bottom = y1 >= int(h * 0.96)
    if touches_bottom and span_h < 0.65:
        framing = "upper_body"
        horizon_y = float(np.clip(head_y + 0.35 * span_h, 0.25, 0.65))
    elif touches_bottom and span_h < 0.80:
        framing = "three_quarter"
        horizon_y = float(np.clip(head_y + 0.30 * span_h, 0.28, 0.62))
    else:
        framing = "full_body"
        # Eye-level horizon for a standing full-body figure sits roughly 25-35% down from head toward feet
        horizon_y = float(np.clip(head_y + 0.32 * span_h, 0.28, 0.58))

    return PoseGeometry(
        width=w,
        height=h,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        fg_area_frac=fg_area,
        center_x_norm=center_x,
        ground_y_norm=ground_y,
        head_y_norm=head_y,
        horizon_y_norm=horizon_y,
        framing=framing,
    )


def _morph_dilate(mask_u8: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return mask_u8.copy()
    pil = Image.fromarray(mask_u8, mode="L")
    k = max(3, radius_px * 2 + 1)
    # Use iterative 3x3 or direct MaxFilter (odd kernel size)
    if k <= 15:
        out = pil.filter(ImageFilter.MaxFilter(size=k))
    else:
        out = pil
        rem = radius_px
        while rem > 0:
            step = min(rem, 7)
            out = out.filter(ImageFilter.MaxFilter(size=step * 2 + 1))
            rem -= step
    return np.asarray(out, dtype=np.uint8)


def _morph_erode(mask_u8: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return mask_u8.copy()
    pil = Image.fromarray(mask_u8, mode="L")
    k = max(3, radius_px * 2 + 1)
    if k <= 15:
        out = pil.filter(ImageFilter.MinFilter(size=k))
    else:
        out = pil
        rem = radius_px
        while rem > 0:
            step = min(rem, 7)
            out = out.filter(ImageFilter.MinFilter(size=step * 2 + 1))
            rem -= step
    return np.asarray(out, dtype=np.uint8)


def _gaussian_blur_f32(arr_f32: np.ndarray, radius_px: float) -> np.ndarray:
    if radius_px <= 0.0:
        return arr_f32.copy()
    pil = Image.fromarray(np.clip(arr_f32 * 255.0, 0, 255).astype(np.uint8), mode="L")
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=float(radius_px)))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def make_mask_forms(
    fg_mask_u8: np.ndarray,
    grow_px: int = 12,
    core_erode_px: int = 5,
    feather_px: int = 12,
    threshold: int = 128,
) -> Dict[str, np.ndarray]:
    """Derive the complete family of mask forms for Pass 1, Pass 2 (feather+invert), and Pass 3.

    Returns:
      - `fg_binary`: uint8 (0 or 255), crisp foreground silhouette.
      - `fg_grown`: uint8 (0 or 255), dilated by `grow_px` (prevents plastic silhouette halo).
      - `fg_core`: uint8 (0 or 255), eroded by `core_erode_px` (zero-drift protected interior).
      - `fg_protect_alpha`: float32 [0, 1], equals 1.0 inside `fg_core`, feathers smoothly across boundary to 0.0 outside `fg_binary`.
      - `bg_feathered_inv`: float32 [0, 1], feathered & inverted background edit mask (1.0 in background, smooth ramp across boundary, 0.0 inside `fg_core`).
      - `bg_hard_inv`: uint8 (0 or 255), crisp 255 - fg_binary.
      - `seam_band`: float32 [0, 1], smooth boundary ring centered on the silhouette contour for Pass 3 harmonization.
    """
    if fg_mask_u8.ndim == 3:
        fg_mask_u8 = fg_mask_u8[..., 0]
    fg_binary = np.where(fg_mask_u8 >= threshold, 255, 0).astype(np.uint8)
    fg_grown = _morph_dilate(fg_binary, grow_px)
    fg_core = _morph_erode(fg_binary, core_erode_px)

    # Smooth feather centered just inside the outer contour so background wrap kisses the edge
    # while fg_core stays strictly 1.0 (protected).
    fg_soft = _gaussian_blur_f32(fg_binary.astype(np.float32) / 255.0, radius_px=max(1.0, feather_px * 0.5))
    fg_core_f = fg_core.astype(np.float32) / 255.0
    fg_protect_alpha = np.clip(np.maximum(fg_core_f, fg_soft), 0.0, 1.0).astype(np.float32)

    # Feathered & inverted background edit mask: 1.0 in background, smoothly drops to 0.0 inside fg_core
    bg_feathered_inv = np.clip(1.0 - fg_protect_alpha, 0.0, 1.0).astype(np.float32)
    # Guarantee strict 0.0 inside fg_core
    bg_feathered_inv = np.where(fg_core > 0, 0.0, bg_feathered_inv).astype(np.float32)

    bg_hard_inv = (255 - fg_binary).astype(np.uint8)

    # Boundary seam ring for piecemeal harmonization (Pass 3): dilated minus eroded, blurred smoothly
    seam_raw = np.clip(fg_grown.astype(np.int16) - fg_core.astype(np.int16), 0, 255).astype(np.uint8)
    seam_band = _gaussian_blur_f32(seam_raw.astype(np.float32) / 255.0, radius_px=max(2.0, feather_px * 0.5))
    if seam_band.max() > 1e-4:
        seam_band = np.clip(seam_band / seam_band.max(), 0.0, 1.0).astype(np.float32)

    return {
        "fg_binary": fg_binary,
        "fg_grown": fg_grown,
        "fg_core": fg_core,
        "fg_protect_alpha": fg_protect_alpha,
        "bg_feathered_inv": bg_feathered_inv,
        "bg_hard_inv": bg_hard_inv,
        "seam_band": seam_band,
    }


def save_comfy_rgb_mask(mask: np.ndarray, path: Path | str) -> Path:
    """Save a mask strictly as a 3-channel RGB PNG for ComfyUI `LoadImageMask(channel='red')`.

    ComfyUI's `LoadImageMask` reads a named channel (e.g. 'red'); 1-channel greyscale ('L')
    PNGs can come back empty depending on node loader version. Always store masks as RGB.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if mask.dtype != np.uint8:
        arr = np.clip(np.round(mask * 255.0), 0, 255).astype(np.uint8)
    else:
        arr = mask
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    else:
        rgb = arr[..., :3]
    Image.fromarray(rgb, mode="RGB").save(p)
    return p


def feathered_composite(
    fg_rgb: np.ndarray,
    bg_edit_rgb: np.ndarray,
    fg_protect_alpha: np.ndarray,
    fg_core_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Composite protected foreground over the raw Qwen edit and report raw vs composited drift metrics."""
    fg_f = fg_rgb.astype(np.float32)
    ed_f = bg_edit_rgb.astype(np.float32)
    alpha = np.clip(fg_protect_alpha, 0.0, 1.0)[..., None]

    comp_f = fg_f * alpha + ed_f * (1.0 - alpha)
    comp_u8 = np.clip(np.round(comp_f), 0, 255).astype(np.uint8)

    core = fg_core_mask > 127
    bg = fg_protect_alpha < 0.05
    raw_fg_core_mae = float(np.abs(ed_f[core] - fg_f[core]).mean()) if core.any() else 0.0
    comp_fg_core_mae = float(np.abs(comp_u8.astype(np.float32)[core] - fg_f[core]).mean()) if core.any() else 0.0
    bg_repaint_mae = float(np.abs(ed_f[bg] - fg_f[bg]).mean()) if bg.any() else 0.0

    return comp_u8, {
        "raw_fg_core_mae_255": round(raw_fg_core_mae, 3),
        "composited_fg_core_mae_255": round(comp_fg_core_mae, 3),
        "bg_repaint_mae_255": round(bg_repaint_mae, 3),
    }


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray, threshold: int = 128) -> float:
    """Compute binary IoU between two foreground masks."""
    a = (mask_a[..., 0] if mask_a.ndim == 3 else mask_a) >= threshold
    b = (mask_b[..., 0] if mask_b.ndim == 3 else mask_b) >= threshold
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter / union) if union > 0 else 0.0


def make_object_placement_mask(
    height: int,
    width: int,
    shape_kind: str,
    cx_norm: float,
    cy_norm: float,
    rx_norm: float,
    ry_norm: float,
    feather_px: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a crisp silhouette mask, feathered edit mask (with contact-shadow skirt), and smooth 3D depth bump.

    Returns `(hard_mask_u8, feathered_edit_f32, object_rel_depth_f32)`.
    """
    cx = int(round(cx_norm * width))
    cy = int(round(cy_norm * height))
    rx = max(12, int(round(rx_norm * width)))
    ry = max(12, int(round(ry_norm * height)))

    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)

    if shape_kind == "apple":
        # Classic slightly wide apple silhouette + subtle stem notch
        draw.ellipse([cx - rx, cy - int(ry * 0.85), cx + rx, cy + ry], fill=255)
        draw.rectangle([cx - max(3, rx // 10), cy - int(ry * 1.15), cx + max(3, rx // 10), cy - int(ry * 0.7)], fill=255)
    elif shape_kind == "mug":
        body_w = int(rx * 0.78)
        draw.rounded_rectangle([cx - body_w, cy - ry, cx + body_w, cy + ry], radius=max(6, rx // 5), fill=255)
        # Handle on right side
        draw.ellipse([cx + int(body_w * 0.5), cy - int(ry * 0.55), cx + int(rx * 1.15), cy + int(ry * 0.55)], fill=255)
    elif shape_kind == "pot_plant":
        # Tapered pot base + broad leafy canopy crown
        pot_top = cy + int(ry * 0.10)
        draw.polygon(
            [
                (cx - int(rx * 0.55), pot_top),
                (cx + int(rx * 0.55), pot_top),
                (cx + int(rx * 0.40), cy + ry),
                (cx - int(rx * 0.40), cy + ry),
            ],
            fill=255,
        )
        draw.ellipse([cx - rx, cy - ry, cx + rx, pot_top + int(ry * 0.25)], fill=255)
    elif shape_kind == "box_stack":
        draw.rounded_rectangle([cx - rx, cy - ry, cx + rx, cy + ry], radius=max(4, rx // 12), fill=255)
    elif shape_kind == "lamp":
        # Wide dome shade + stem + circular base
        draw.pieslice([cx - rx, cy - ry, cx + rx, cy + int(ry * 0.1)], start=180, end=360, fill=255)
        draw.rectangle([cx - max(5, rx // 7), cy - int(ry * 0.35), cx + max(5, rx // 7), cy + int(ry * 0.85)], fill=255)
        draw.ellipse([cx - int(rx * 0.55), cy + int(ry * 0.72), cx + int(rx * 0.55), cy + ry], fill=255)
    elif shape_kind == "vase":
        # Fluted vase + floral top burst
        draw.ellipse([cx - int(rx * 0.62), cy - int(ry * 0.15), cx + int(rx * 0.62), cy + ry], fill=255)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + int(ry * 0.05)], fill=255)
    else:
        draw.rounded_rectangle([cx - rx, cy - ry, cx + rx, cy + ry], radius=max(8, min(rx, ry) // 4), fill=255)

    hard_u8 = np.asarray(img, dtype=np.uint8)

    # Expand bottom slightly for realistic grounded contact shadow skirt during masked editing
    shadow_img = img.copy()
    sdraw = ImageDraw.Draw(shadow_img)
    sdraw.ellipse(
        [cx - int(rx * 1.25), cy + int(ry * 0.70), cx + int(rx * 1.25), cy + int(ry * 1.22)],
        fill=255,
    )
    edit_region = _morph_dilate(np.asarray(shadow_img, dtype=np.uint8), max(4, feather_px // 2))
    feathered_edit = _gaussian_blur_f32(edit_region.astype(np.float32) / 255.0, radius_px=float(feather_px))
    feathered_edit = np.clip(np.maximum(hard_u8.astype(np.float32) / 255.0, feathered_edit), 0.0, 1.0).astype(np.float32)

    # Smooth convex 3D depth protrusion inside object silhouette (closer at center-front, tapering toward rim)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = (xx - cx) / max(1.0, float(rx))
    dy = (yy - cy) / max(1.0, float(ry))
    radial = np.clip(1.0 - 0.65 * (dx * dx + dy * dy), 0.0, 1.0)
    bump = np.sqrt(radial) * (hard_u8.astype(np.float32) / 255.0)
    bump = _gaussian_blur_f32(bump, radius_px=2.0)

    return hard_u8, feathered_edit, bump.astype(np.float32)
