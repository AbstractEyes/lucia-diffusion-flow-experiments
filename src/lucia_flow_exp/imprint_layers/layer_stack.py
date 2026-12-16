"""Composable multi-layer imprint stack for piecemeal scene assembly and reuse."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .masks import save_comfy_rgb_mask


@dataclass
class ImprintLayer:
    """A single reusable visual layer (background, adult human imprint, or extracted object/prop)."""

    name: str
    kind: str  # "background" | "human_imprint" | "object_prop"
    rgba: np.ndarray             # [H, W, 4] uint8
    depth_f32: np.ndarray        # [H, W] float32 in [0, 1], near=1.0, far=0.0
    z_order: int = 0             # Higher draws in front
    anchor_xy_norm: Tuple[float, float] = (0.5, 0.5)  # Center-bottom anchor for fg/props, center for bg
    scale: float = 1.0           # Relative scale factor against target canvas height
    depth_band: Tuple[float, float] = (0.05, 0.95)    # Target near-far band in composite depth
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, out_dir: Path | str) -> Dict[str, str]:
        """Persist reusable RGBA, RGB mask, depth map, and JSON metadata to `out_dir`."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        rgba_p = d / f"{self.name}_rgba.png"
        mask_p = d / f"{self.name}_mask_rgb.png"
        depth_p = d / f"{self.name}_depth.png"
        meta_p = d / f"{self.name}_meta.json"

        Image.fromarray(self.rgba, mode="RGBA").save(rgba_p)
        save_comfy_rgb_mask(self.rgba[..., 3], mask_p)
        depth_u8 = np.clip(np.round(self.depth_f32 * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(depth_u8, mode="L").save(depth_p)
        meta = {
            "name": self.name,
            "kind": self.kind,
            "z_order": self.z_order,
            "anchor_xy_norm": list(self.anchor_xy_norm),
            "scale": self.scale,
            "depth_band": list(self.depth_band),
            "shape": list(self.rgba.shape),
            "metadata": self.metadata,
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "rgba": str(rgba_p),
            "mask_rgb": str(mask_p),
            "depth": str(depth_p),
            "meta": str(meta_p),
        }

    @classmethod
    def load(cls, out_dir: Path | str, name: str) -> "ImprintLayer":
        d = Path(out_dir)
        meta = json.loads((d / f"{name}_meta.json").read_text(encoding="utf-8"))
        rgba = np.asarray(Image.open(d / f"{name}_rgba.png").convert("RGBA"), dtype=np.uint8)
        depth_u8 = np.asarray(Image.open(d / f"{name}_depth.png").convert("L"), dtype=np.uint8)
        return cls(
            name=meta["name"],
            kind=meta["kind"],
            rgba=rgba,
            depth_f32=depth_u8.astype(np.float32) / 255.0,
            z_order=int(meta.get("z_order", 0)),
            anchor_xy_norm=tuple(meta.get("anchor_xy_norm", (0.5, 0.5))),
            scale=float(meta.get("scale", 1.0)),
            depth_band=tuple(meta.get("depth_band", (0.05, 0.95))),
            metadata=dict(meta.get("metadata", {})),
        )


class LayerStack:
    """Composes an ordered stack of reusable ImprintLayers into unified RGB, depth, layer-ID, and seam masks."""

    def __init__(self, layers: Optional[List[ImprintLayer]] = None) -> None:
        self.layers: List[ImprintLayer] = list(layers or [])

    def add(self, layer: ImprintLayer) -> "LayerStack":
        self.layers.append(layer)
        return self

    def compose(
        self,
        height: int,
        width: int,
        seam_radius_px: int = 16,
        contact_shadow_skirt_px: int = 24,
    ) -> Dict[str, np.ndarray]:
        """Render all layers onto `(height, width)` canvas in z-order.

        Returns:
          - `composite_rgb`: uint8 [H, W, 3]
          - `composite_depth`: float32 [H, W] in [0, 1]
          - `layer_id_map`: uint8 [H, W] (0=base/bg, 1..N=placed foreground/object layers)
          - `fg_union_mask`: uint8 [H, W] (255 where any non-background layer sits)
          - `seam_edit_mask`: float32 [H, W] in [0, 1] (feathered boundary + contact-shadow skirt
            for Qwen Image 2.1 Turbo seam/lighting harmonization!)
        """
        ordered = sorted(self.layers, key=lambda l: l.z_order)
        canvas_rgb = np.full((height, width, 3), 128.0, dtype=np.float32)
        canvas_depth = np.full((height, width), 0.10, dtype=np.float32)
        layer_id_map = np.zeros((height, width), dtype=np.uint8)
        fg_union = np.zeros((height, width), dtype=np.uint8)
        seam_accum = np.zeros((height, width), dtype=np.float32)

        fg_idx = 0
        for layer in ordered:
            src_h, src_w = layer.rgba.shape[:2]
            if layer.kind == "background":
                bg_rgba = np.asarray(
                    Image.fromarray(layer.rgba, mode="RGBA").resize((width, height), Image.Resampling.LANCZOS),
                    dtype=np.float32,
                )
                bg_d = np.asarray(
                    Image.fromarray(
                        np.clip(np.round(layer.depth_f32 * 255.0), 0, 255).astype(np.uint8), mode="L"
                    ).resize((width, height), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                d_lo, d_hi = layer.depth_band
                bg_d = d_lo + (d_hi - d_lo) * bg_d
                canvas_rgb = bg_rgba[..., :3]
                canvas_depth = bg_d
                continue

            fg_idx += 1
            # Crop tightly to non-transparent bbox so anchor_xy_norm places the subject's feet/base cleanly!
            alpha_raw = layer.rgba[..., 3]
            ys, xs = np.where(alpha_raw >= 16)
            if len(ys) == 0:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop_rgba = layer.rgba[y0:y1, x0:x1]
            crop_d = layer.depth_f32[y0:y1, x0:x1]
            ch, cw = crop_rgba.shape[:2]

            target_h = max(16, int(round(height * layer.scale)))
            target_w = max(16, int(round(cw * (target_h / float(ch)))))
            if target_w > width:
                shrink = width / float(target_w)
                target_w = width
                target_h = max(16, int(round(target_h * shrink)))

            resized_rgba = np.asarray(
                Image.fromarray(crop_rgba, mode="RGBA").resize((target_w, target_h), Image.Resampling.LANCZOS),
                dtype=np.float32,
            )
            resized_d = np.asarray(
                Image.fromarray(
                    np.clip(np.round(crop_d * 255.0), 0, 255).astype(np.uint8), mode="L"
                ).resize((target_w, target_h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0

            # Center-bottom placement: anchor_xy_norm = (cx, bottom_y)
            ax = int(round(layer.anchor_xy_norm[0] * width))
            ay = int(round(layer.anchor_xy_norm[1] * height))
            dst_x0 = ax - target_w // 2
            dst_y0 = ay - target_h

            # Clip to canvas bounds
            sx0 = max(0, -dst_x0)
            sy0 = max(0, -dst_y0)
            dx0 = max(0, dst_x0)
            dy0 = max(0, dst_y0)
            copy_w = min(target_w - sx0, width - dx0)
            copy_h = min(target_h - sy0, height - dy0)
            if copy_w <= 0 or copy_h <= 0:
                continue

            sub_rgba = resized_rgba[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
            sub_d = resized_d[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
            a = np.clip(sub_rgba[..., 3] / 255.0, 0.0, 1.0)

            d_lo, d_hi = layer.depth_band
            d_min, d_max = float(sub_d.min()), float(sub_d.max())
            if d_max - d_min > 1e-4:
                sub_d_scaled = d_lo + (d_hi - d_lo) * ((sub_d - d_min) / (d_max - d_min))
            else:
                sub_d_scaled = np.full_like(sub_d, 0.5 * (d_lo + d_hi))

            # Alpha blend onto canvas
            region_rgb = canvas_rgb[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
            canvas_rgb[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = sub_rgba[..., :3] * a[..., None] + region_rgb * (1.0 - a[..., None])

            # Depth update where alpha > 0.4
            solid = a >= 0.4
            region_d = canvas_depth[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
            canvas_depth[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = np.where(solid, sub_d_scaled, region_d)

            region_id = layer_id_map[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
            layer_id_map[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = np.where(solid, min(255, fg_idx), region_id)

            layer_mask_full = np.zeros((height, width), dtype=np.uint8)
            layer_mask_full[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = np.where(solid, 255, 0).astype(np.uint8)
            fg_union = np.maximum(fg_union, layer_mask_full)

            # Build boundary seam + grounded contact shadow skirt for this layer
            m_pil = Image.fromarray(layer_mask_full, mode="L")
            k_dil = max(3, min(15, seam_radius_px | 1))
            k_ero = max(3, min(9, (seam_radius_px // 2) | 1))
            dil = np.asarray(m_pil.filter(ImageFilter.MaxFilter(size=k_dil)), dtype=np.int16)
            ero = np.asarray(m_pil.filter(ImageFilter.MinFilter(size=k_ero)), dtype=np.int16)
            ring = np.clip(dil - ero, 0, 255).astype(np.uint8)

            # Add elliptical contact shadow zone right under the anchor base
            shadow = Image.new("L", (width, height), 0)
            from PIL import ImageDraw

            sdraw = ImageDraw.Draw(shadow)
            sw = max(16, int(target_w * 0.62))
            sh = max(10, contact_shadow_skirt_px)
            sdraw.ellipse([ax - sw, ay - sh // 2, ax + sw, ay + sh], fill=255)
            ring_and_shadow = np.maximum(ring, np.asarray(shadow, dtype=np.uint8))
            blurred = np.asarray(
                Image.fromarray(ring_and_shadow, mode="L").filter(ImageFilter.GaussianBlur(radius=6.0)),
                dtype=np.float32,
            ) / 255.0
            seam_accum = np.maximum(seam_accum, blurred)

        # Keep interior cores protected during seam harmonization
        fg_core_pil = Image.fromarray(fg_union, mode="L").filter(ImageFilter.MinFilter(size=9))
        fg_core = np.asarray(fg_core_pil, dtype=np.uint8) > 127
        seam_edit = np.where(fg_core, 0.0, seam_accum).astype(np.float32)

        return {
            "composite_rgb": np.clip(np.round(canvas_rgb), 0, 255).astype(np.uint8),
            "composite_depth": np.clip(canvas_depth, 0.0, 1.0).astype(np.float32),
            "layer_id_map": layer_id_map,
            "fg_union_mask": fg_union,
            "seam_edit_mask": seam_edit,
        }
