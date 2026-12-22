"""Analytical 3D Primitive Blob Fitter (Level-2 Blob-to-Shape Morphing Curriculum).

Converts real-world photographs (MS-COCO instance masks + Depth Anything V2 depth, OR mannequin masks,
OR mask-free depth super-clusters) into **pure analytical 3D primitive blobs** (ellipsoids, capsules,
and beveled cuboids sitting on a fitted planar horizon) rendered in the EXACT 16-channel deterministic
undertone format (`UNDERTONE_CHANNELS = 16`) with ZERO leaked real-photo silhouette edges!

Why this unlocks true "turn blobs into other shapes" training:
  - Across 118k real MS-COCO photos (zero teacher renders needed!), the model receives a crude
    analytical 3D ellipsoid/capsule/box at `(cx, cy, depth)` + `looseness in [0.60, 0.90]` + the
    real caption, while denoising the REAL photograph target.
  - Because zero real silhouette pixels leak through the primitive fitter, the model MUST learn to
    morph primitive 3D blobs into real people, animals, furniture, vehicles, and objects matching
    the text and scene control while honoring 3D placement, scale, and occlusion!
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .blob_undertone import (
    BlobUndertoneBundle,
    build_deterministic_3d_undertone,
)
from .scene3d import ID_FLOOR, ID_FIRST_BLOB


PRIMITIVE_SHAPES: Tuple[str, ...] = ("ellipsoid", "capsule", "box")


@dataclass(frozen=True)
class FittedPrimitive3D:
    """Analytical 3D primitive fitted to one foreground instance mask."""
    shape: str                  # "ellipsoid" | "capsule" | "box"
    rank_id: int                # 1..K sorted nearest-to-farthest
    center_xy: Tuple[float, float]   # normalized [-1, 1]^2
    angle_rad: float            # principal axis orientation
    radii_xy: Tuple[float, float]    # (major_radius, minor_radius) in [-1, 1] units
    depth_base: float           # median inverse depth in [0, 1]
    depth_thickness: float      # relief thickness
    area_frac: float            # fraction of image pixels
    source_idx: int = -1        # index into caller's instance_masks (-1 for depth fallback)


def rasterize_coco_segmentation(
    segmentation: Any,
    orig_h: int,
    orig_w: int,
    out_h: int = 64,
    out_w: int = 64,
) -> Optional[np.ndarray]:
    """Rasterize a COCO polygon (list of float lists) or uncompressed RLE into a `[out_h, out_w]` float32 mask.

    Matches `ImageOps.fit(im, (res, res))` center-square cropping cleanly so COCO instance masks align
    pixel-for-pixel with square-cropped training images!
    """
    if not segmentation:
        return None
    # Square center crop parameters matching PIL.ImageOps.fit((S, S))
    side = min(orig_h, orig_w)
    x0 = (orig_w - side) * 0.5
    y0 = (orig_h - side) * 0.5
    sx = float(out_w) / max(1.0, float(side))
    sy = float(out_h) / max(1.0, float(side))

    if isinstance(segmentation, list):
        canvas = Image.new("L", (out_w, out_h), 0)
        draw = ImageDraw.Draw(canvas)
        drew_any = False
        for poly in segmentation:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6:
                continue
            pts = [
                ((float(poly[i]) - x0) * sx, (float(poly[i + 1]) - y0) * sy)
                for i in range(0, len(poly) - 1, 2)
            ]
            draw.polygon(pts, fill=255)
            drew_any = True
        if not drew_any:
            return None
        return (np.asarray(canvas, dtype=np.float32) > 127.0).astype(np.float32)

    if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        # Uncompressed COCO RLE (Fortran order)
        h_rle, w_rle = int(segmentation["size"][0]), int(segmentation["size"][1])
        counts = segmentation["counts"]
        flat = np.zeros(h_rle * w_rle, dtype=np.uint8)
        pos = 0
        val = 0
        for c in counts:
            c_int = int(c)
            if val == 1:
                flat[pos : pos + c_int] = 1
            pos += c_int
            val = 1 - val
        full = flat.reshape((h_rle, w_rle), order="F")
        ix0 = int(round(x0))
        iy0 = int(round(y0))
        cropped = full[iy0 : iy0 + side, ix0 : ix0 + side]
        if cropped.size == 0:
            return None
        m_t = torch.from_numpy(cropped.astype(np.float32))[None, None]
        m_r = F.interpolate(m_t, size=(out_h, out_w), mode="area")[0, 0].numpy()
        return (m_r > 0.35).astype(np.float32)

    return None


def rasterize_coco_segmentation_aspect(
    segmentation: Any,
    orig_h: int,
    orig_w: int,
    target_h: int,
    target_w: int,
    out_h: int,
    out_w: int,
) -> Optional[np.ndarray]:
    """Rasterize a COCO polygon or uncompressed RLE matching `ImageOps.fit(im, (target_w, target_h))`.

    Supports arbitrary rectangular multi-aspect buckets (e.g. `640x448`, `448x640`, `896x640`)
    so COCO instance masks stay aligned pixel-for-pixel with center-cropped multi-aspect images.
    """
    if not segmentation or orig_h <= 0 or orig_w <= 0:
        return None
    # Exact center-crop box computed by PIL.ImageOps.fit(im, (target_w, target_h))
    orig_ar = float(orig_w) / float(orig_h)
    tgt_ar = float(target_w) / float(target_h)
    if orig_ar > tgt_ar:
        crop_h = float(orig_h)
        crop_w = crop_h * tgt_ar
    else:
        crop_w = float(orig_w)
        crop_h = crop_w / tgt_ar
    x0 = (float(orig_w) - crop_w) * 0.5
    y0 = (float(orig_h) - crop_h) * 0.5
    sx = float(out_w) / max(1.0, crop_w)
    sy = float(out_h) / max(1.0, crop_h)

    if isinstance(segmentation, list):
        canvas = Image.new("L", (out_w, out_h), 0)
        draw = ImageDraw.Draw(canvas)
        drew_any = False
        for poly in segmentation:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6:
                continue
            pts = [
                ((float(poly[i]) - x0) * sx, (float(poly[i + 1]) - y0) * sy)
                for i in range(0, len(poly) - 1, 2)
            ]
            draw.polygon(pts, fill=255)
            drew_any = True
        if not drew_any:
            return None
        return (np.asarray(canvas, dtype=np.float32) > 127.0).astype(np.float32)

    if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        h_rle, w_rle = int(segmentation["size"][0]), int(segmentation["size"][1])
        counts = segmentation["counts"]
        flat = np.zeros(h_rle * w_rle, dtype=np.uint8)
        pos = 0
        val = 0
        for c in counts:
            c_int = int(c)
            if val == 1:
                flat[pos : pos + c_int] = 1
            pos += c_int
            val = 1 - val
        full = flat.reshape((h_rle, w_rle), order="F")
        ix0 = max(0, int(round(x0)))
        iy0 = max(0, int(round(y0)))
        ix1 = min(w_rle, max(ix0 + 1, int(round(x0 + crop_w))))
        iy1 = min(h_rle, max(iy0 + 1, int(round(y0 + crop_h))))
        cropped = full[iy0:iy1, ix0:ix1]
        if cropped.size == 0:
            return None
        m_t = torch.from_numpy(cropped.astype(np.float32))[None, None]
        m_r = F.interpolate(m_t, size=(out_h, out_w), mode="area")[0, 0].numpy()
        return (m_r > 0.35).astype(np.float32)

    return None


def _fit_background_plane(depth_np: np.ndarray, bg_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a smooth 2D linear plane `a*x + b*y + c` to background pixels -> `(plane_depth, plane_normals[H,W,3])`."""
    H, W = depth_np.shape
    ys = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    X_all = np.stack([xx.reshape(-1), yy.reshape(-1), np.ones(H * W, dtype=np.float64)], axis=1)

    sel = bg_mask.reshape(-1) > 0.5
    if int(sel.sum()) < 16:
        sel = np.ones(H * W, dtype=bool)
    coef, _, _, _ = np.linalg.lstsq(X_all[sel], depth_np.reshape(-1)[sel], rcond=None)
    plane = np.clip((X_all @ coef).reshape(H, W), 0.02, 0.92)

    # Exact pinhole plane surface normal in canonical camera space (+X right, +Y up, -Z toward camera):
    # for z = 1/d and tan(fov/2) = 0.4663 (50 deg), dn = (-a/(d*tan_h), +b/(d*tan_h), -1)
    d_mean = float(np.clip(plane[bg_mask > 0.5].mean() if int(sel.sum()) >= 16 else plane.mean(), 0.12, 0.85))
    pinhole_scale = float(np.clip(1.0 / (d_mean * 0.4663), 1.5, 6.0))
    nx = -float(coef[0]) * pinhole_scale
    ny = float(coef[1]) * pinhole_scale
    nz = -1.0
    n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
    n_vec = np.array([nx / n_len, ny / n_len, nz / n_len], dtype=np.float32)
    normals = np.broadcast_to(n_vec[None, None, :], (H, W, 3)).copy()
    return plane.astype(np.float32), normals


def _extract_fallback_fg_masks_from_depth(depth_np: np.ndarray, max_blobs: int = 4) -> List[np.ndarray]:
    """Connected-component foreground blob extractor when no instance masks are available (e.g., Mega-Liminal/DOCCI)."""
    H, W = depth_np.shape
    plane, _ = _fit_background_plane(depth_np, np.ones_like(depth_np))
    resid = depth_np - plane
    thr = max(0.05, float(np.quantile(resid, 0.72)))
    fg = resid >= thr
    min_px = max(12, int(0.015 * H * W))

    # Fast C-backed 4-connected components when cv2 or scipy is installed (20x+ faster at 128x128)
    try:
        import cv2  # type: ignore
        n_cc, labels = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
        if n_cc <= 1:
            return []
        counts = np.bincount(labels.ravel())[1:]
        order = np.argsort(-counts)
        return [(labels == (int(idx) + 1)).astype(np.float32) for idx in order if int(counts[idx]) >= min_px][:max_blobs]
    except Exception:
        pass
    try:
        from scipy import ndimage  # type: ignore
        labels, n_cc = ndimage.label(fg)
        if n_cc <= 0:
            return []
        counts = np.bincount(labels.ravel())[1:]
        order = np.argsort(-counts)
        return [(labels == (int(idx) + 1)).astype(np.float32) for idx in order if int(counts[idx]) >= min_px][:max_blobs]
    except Exception:
        pass

    # Pure-Python 4-connected BFS fallback
    visited = np.zeros((H, W), dtype=bool)
    masks: List[Tuple[int, np.ndarray]] = []
    for y in range(H):
        for x in range(W):
            if fg[y, x] and not visited[y, x]:
                stack = [(y, x)]
                visited[y, x] = True
                pts = []
                while stack:
                    cy, cx = stack.pop()
                    pts.append((cy, cx))
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny_, nx_ = cy + dy, cx + dx
                        if 0 <= ny_ < H and 0 <= nx_ < W and fg[ny_, nx_] and not visited[ny_, nx_]:
                            visited[ny_, nx_] = True
                            stack.append((ny_, nx_))
                if len(pts) >= min_px:
                    m = np.zeros((H, W), dtype=np.float32)
                    ys_p, xs_p = zip(*pts)
                    m[ys_p, xs_p] = 1.0
                    masks.append((len(pts), m))
    masks.sort(key=lambda t: t[0], reverse=True)
    return [m for _, m in masks[:max_blobs]]


def _render_single_primitive(
    xx: np.ndarray,
    yy: np.ndarray,
    prim: FittedPrimitive3D,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate analytical `(inside_mask, depth_inv, normals_cam[H,W,3])` for one 3D primitive."""
    dx = xx - prim.center_xy[0]
    dy = yy - prim.center_xy[1]
    ca = math.cos(prim.angle_rad)
    sa = math.sin(prim.angle_rad)
    # Local coords: lx along major axis, ly along minor axis
    lx = ca * dx + sa * dy
    ly = -sa * dx + ca * dy

    rx = max(0.06, float(prim.radii_xy[0]))
    ry = max(0.05, float(prim.radii_xy[1]))
    d_thick = max(0.06, float(prim.depth_thickness))

    if prim.shape == "capsule":
        # Stadium / rounded 3D capsule along major axis `lx`
        r_cap = min(rx, ry)
        half_seg = max(0.0, rx - r_cap)
        lx_clamped = np.clip(lx, -half_seg, half_seg)
        ux = (lx - lx_clamped) / r_cap
        uy = ly / r_cap
        r2 = ux * ux + uy * uy
        inside = r2 <= 1.0
        z_dome = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        nx_l = ux
        ny_l = uy
        nz_l = np.maximum(z_dome, 0.15)
    elif prim.shape == "box":
        # Super-ellipsoid (p=4) beveled cuboid: crisp flat faces with smooth well-conditioned edges
        ux = lx / rx
        uy = ly / ry
        r4 = (np.abs(ux) ** 4) + (np.abs(uy) ** 4)
        inside = r4 <= 1.0
        z_dome = np.power(np.clip(1.0 - r4, 0.0, 1.0), 0.25)
        nx_l = np.sign(ux) * (np.abs(ux) ** 3)
        ny_l = np.sign(uy) * (np.abs(uy) ** 3)
        nz_l = np.maximum(z_dome ** 3, 0.18)
    else:
        # Smooth 3D ellipsoid
        ux = lx / rx
        uy = ly / ry
        r2 = ux * ux + uy * uy
        inside = r2 <= 1.0
        z_dome = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        nx_l = ux
        ny_l = uy
        nz_l = np.maximum(z_dome, 0.15)

    # Rotate analytical normals back from primitive local frame to screen frame,
    # then map to canonical camera space (+X right, +Y up, -Z toward camera).
    nx_s = ca * nx_l - sa * ny_l
    ny_s = sa * nx_l + ca * ny_l
    nx = nx_s
    ny = -ny_s
    nz = -nz_l
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normals = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1).astype(np.float32)

    depth = np.clip(prim.depth_base + d_thick * (z_dome - 0.35), 0.03, 0.99).astype(np.float32)
    return inside, depth, normals


@torch.no_grad()
def fit_primitive_blobs_from_masks_and_depth(
    depth_inv: torch.Tensor | np.ndarray,
    instance_masks: Optional[Sequence[torch.Tensor | np.ndarray]] = None,
    *,
    out_h: int = 64,
    out_w: int = 64,
    patch_size: int = 2,
    max_instances: int = 8,
    min_area_frac: float = 0.012,
    radius_scale: float = 1.85,
    shape_policy: str = "random",
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[BlobUndertoneBundle, List[FittedPrimitive3D]]:
    """Fit analytical 3D primitive blobs (ellipsoids/capsules/boxes) to real-photo masks + depth.

    Returns `(BlobUndertoneBundle, list[FittedPrimitive3D])` in the exact 16-channel structural
    undertone format with ZERO real-photo edge leakage.
    """
    if isinstance(depth_inv, torch.Tensor):
        d_t = depth_inv.detach().float().cpu()
        dev = device or depth_inv.device
    else:
        d_t = torch.from_numpy(np.asarray(depth_inv, dtype=np.float32))
        dev = device or torch.device("cpu")
    while d_t.ndim > 2:
        d_t = d_t[0]
    if d_t.shape != (out_h, out_w):
        d_t = F.interpolate(d_t[None, None], size=(out_h, out_w), mode="bilinear", align_corners=False)[0, 0]
    d_np = d_t.clamp(0.0, 1.0).numpy()

    # Prepare binary instance masks on `(out_h, out_w)` preserving original source index
    norm_masks: List[Tuple[int, np.ndarray]] = []
    if instance_masks:
        for src_i, m in enumerate(instance_masks):
            if m is None:
                continue
            mt = m.detach().float().cpu() if isinstance(m, torch.Tensor) else torch.from_numpy(np.asarray(m, dtype=np.float32))
            while mt.ndim > 2:
                mt = mt[0]
            if mt.shape != (out_h, out_w):
                mt = F.interpolate(mt[None, None], size=(out_h, out_w), mode="area")[0, 0]
            mb = (mt.numpy() > 0.35).astype(np.float32)
            frac = float(mb.mean())
            if min_area_frac <= frac <= 0.88:
                norm_masks.append((src_i, mb))
    if not norm_masks:
        norm_masks = [(-1, mb) for mb in _extract_fallback_fg_masks_from_depth(d_np, max_blobs=min(4, max_instances))]

    # Build union background mask and fit clean planar horizon (zero leaked background edges!)
    fg_union = np.zeros((out_h, out_w), dtype=np.float32)
    for _, mb in norm_masks:
        fg_union = np.maximum(fg_union, mb)
    bg_depth, bg_normals = _fit_background_plane(d_np, 1.0 - fg_union)

    ys = np.linspace(-1.0, 1.0, out_h, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, out_w, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    rng = random.Random(int(seed))
    candidates: List[Tuple[float, FittedPrimitive3D]] = []
    for src_i, mb in norm_masks:
        sel = mb > 0.5
        n_px = int(sel.sum())
        if n_px < 6:
            continue
        px_x = xx[sel]
        px_y = yy[sel]
        px_d = d_np[sel]
        cx = float(px_x.mean())
        cy = float(px_y.mean())
        d_med = float(np.median(px_d))
        d_iqr = float(np.quantile(px_d, 0.85) - np.quantile(px_d, 0.15))
        d_thick = float(np.clip(max(0.08, 0.55 * d_iqr), 0.08, 0.28))

        # 2D covariance -> oriented principal axes (major/minor radii)
        dx = px_x - cx
        dy = px_y - cy
        cxx = float((dx * dx).mean()) + 1e-5
        cyy = float((dy * dy).mean()) + 1e-5
        cxy = float((dx * dy).mean())
        tr = cxx + cyy
        det = max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy)
        lam1 = max(1e-4, 0.5 * (tr + math.sqrt(det)))
        lam2 = max(1e-4, 0.5 * (tr - math.sqrt(det)))
        angle = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
        r_maj = float(np.clip(math.sqrt(lam1) * radius_scale, 0.07, 0.92))
        r_min = float(np.clip(math.sqrt(lam2) * radius_scale, 0.06, 0.85))
        aspect = r_maj / max(r_min, 1e-4)

        if shape_policy in PRIMITIVE_SHAPES:
            shp = shape_policy
        elif shape_policy == "aspect_heuristic":
            if aspect > 1.55:
                shp = "capsule"
            elif aspect < 1.25:
                shp = "ellipsoid"
            else:
                shp = "box"
        else:
            # Random mix weighted mildly by aspect so the model generalizes across ALL 3 primitive families!
            if aspect > 1.65:
                shp = rng.choices(["capsule", "ellipsoid", "box"], weights=[0.50, 0.25, 0.25], k=1)[0]
            else:
                shp = rng.choice(PRIMITIVE_SHAPES)

        candidates.append(
            (
                d_med,
                FittedPrimitive3D(
                    shape=shp,
                    rank_id=0,
                    center_xy=(cx, cy),
                    angle_rad=angle,
                    radii_xy=(r_maj, r_min),
                    depth_base=d_med,
                    depth_thickness=d_thick,
                    area_frac=float(n_px) / float(out_h * out_w),
                    source_idx=int(src_i),
                ),
            )
        )

    # Sort nearest-to-farthest (highest inverse depth first) and cap at max_instances
    candidates.sort(key=lambda t: t[0], reverse=True)
    fitted: List[FittedPrimitive3D] = []
    for rank, (_, pr) in enumerate(candidates[:max_instances], start=1):
        fitted.append(
            FittedPrimitive3D(
                shape=pr.shape,
                rank_id=rank,
                center_xy=pr.center_xy,
                angle_rad=pr.angle_rad,
                radii_xy=pr.radii_xy,
                depth_base=pr.depth_base,
                depth_thickness=pr.depth_thickness,
                area_frac=pr.area_frac,
                source_idx=pr.source_idx,
            )
        )

    # Z-buffer composite analytical primitives onto clean planar background
    zbuf = bg_depth.copy()
    nbuf = bg_normals.copy()
    obj_id = np.full((out_h, out_w), ID_FLOOR, dtype=np.int64)
    fg_mask = np.zeros((out_h, out_w), dtype=np.float32)

    for pr in fitted:
        inside, d_p, n_p = _render_single_primitive(xx, yy, pr)
        # Ensure foreground primitive sits slightly proud of the planar background if overlapping
        win = inside & (d_p >= (zbuf - 0.02))
        zbuf = np.where(win, np.maximum(d_p, bg_depth + 0.03), zbuf)
        nbuf = np.where(win[..., None], n_p, nbuf)
        obj_id = np.where(win, ID_FIRST_BLOB + (pr.rank_id - 1), obj_id)
        fg_mask = np.where(win, 1.0, fg_mask)

    # Analytical pinhole 3D back-projection & Lambertian clay shading (matching `scene3d.py`)
    z_metric = 1.0 / np.clip(0.18 + 0.82 * zbuf, 0.12, 1.0)
    wx = xx.astype(np.float32) * z_metric * 0.65
    wy = -yy.astype(np.float32) * z_metric * 0.65
    world_pos = np.stack([wx, wy, z_metric], axis=-1).astype(np.float32)

    # Key light from upper-left-front in canonical camera space (+X right, +Y up, -Z toward camera)
    l_dir = np.array([-0.42, 0.58, -0.697], dtype=np.float32)
    l_dir = l_dir / np.linalg.norm(l_dir)
    lambert = np.clip((nbuf * l_dir[None, None, :]).sum(axis=-1), 0.0, 1.0)
    clay_luma = np.clip(0.22 + 0.72 * lambert, 0.0, 1.0).astype(np.float32)

    y_norm = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    surface_mask = ((nbuf[..., 1] > 0.22) & (y_norm > 0.40) & (fg_mask < 0.5)).astype(np.float32)

    bundle = build_deterministic_3d_undertone(
        depth_inv=torch.from_numpy(zbuf).to(dev),
        normals_cam=torch.from_numpy(nbuf).to(dev),
        world_pos=torch.from_numpy(world_pos).to(dev),
        object_id=torch.from_numpy(obj_id).to(dev),
        fg_mask=torch.from_numpy(fg_mask).to(dev),
        surface_mask=torch.from_numpy(surface_mask).to(dev),
        clay_luma=torch.from_numpy(clay_luma).to(dev),
        out_h=out_h,
        out_w=out_w,
        patch_size=patch_size,
        min_tokens=1,
        max_clusters=max_instances,
        min_blob_id=ID_FIRST_BLOB,
    )
    return bundle, fitted


@torch.no_grad()
def build_custom_primitives_undertone(
    primitives: Sequence[FittedPrimitive3D],
    *,
    out_h: int = 64,
    out_w: int = 64,
    patch_size: int = 2,
    floor_slope_y: float = 0.22,
    floor_depth_base: float = 0.34,
    device: Optional[torch.device] = None,
) -> BlobUndertoneBundle:
    """Render an explicit list of user-placed `FittedPrimitive3D` blobs into the exact 16-ch undertone.

    Cluster ID `1..K` is assigned in descending `depth_base` (nearest-first), matching `ZeroBornSceneBlobBridge`.
    """
    dev = device or torch.device("cpu")
    ys = np.linspace(-1.0, 1.0, out_h, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, out_w, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    bg_depth = np.clip(floor_depth_base + floor_slope_y * yy, 0.08, 0.75).astype(np.float32)
    ny_bg = float(floor_slope_y) * 1.5
    n_len = math.sqrt(ny_bg * ny_bg + 1.0)
    bg_normals = np.broadcast_to(
        np.array([0.0, ny_bg / n_len, -1.0 / n_len], dtype=np.float32)[None, None, :], (out_h, out_w, 3)
    ).copy()

    zbuf = bg_depth.copy()
    nbuf = bg_normals.copy()
    obj_id = np.full((out_h, out_w), ID_FLOOR, dtype=np.int64)
    fg_mask = np.zeros((out_h, out_w), dtype=np.float32)

    for idx, pr in enumerate(primitives, start=1):
        inside, d_p, n_p = _render_single_primitive(xx, yy, pr)
        win = inside & (d_p >= (zbuf - 0.02))
        zbuf = np.where(win, np.maximum(d_p, bg_depth + 0.04), zbuf)
        nbuf = np.where(win[..., None], n_p, nbuf)
        oid = ID_FIRST_BLOB + (pr.rank_id - 1 if pr.rank_id > 0 else idx - 1)
        obj_id = np.where(win, oid, obj_id)
        fg_mask = np.where(win, 1.0, fg_mask)

    z_metric = 1.0 / np.clip(0.18 + 0.82 * zbuf, 0.12, 1.0)
    wx = xx.astype(np.float32) * z_metric * 0.65
    wy = -yy.astype(np.float32) * z_metric * 0.65
    world_pos = np.stack([wx, wy, z_metric], axis=-1).astype(np.float32)

    l_dir = np.array([-0.42, 0.58, -0.697], dtype=np.float32)
    l_dir = l_dir / np.linalg.norm(l_dir)
    lambert = np.clip((nbuf * l_dir[None, None, :]).sum(axis=-1), 0.0, 1.0)
    clay_luma = np.clip(0.22 + 0.72 * lambert, 0.0, 1.0).astype(np.float32)
    y_norm = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    surface_mask = ((nbuf[..., 1] > 0.22) & (y_norm > 0.40) & (fg_mask < 0.5)).astype(np.float32)

    return build_deterministic_3d_undertone(
        depth_inv=torch.from_numpy(zbuf).to(dev),
        normals_cam=torch.from_numpy(nbuf).to(dev),
        world_pos=torch.from_numpy(world_pos).to(dev),
        object_id=torch.from_numpy(obj_id).to(dev),
        fg_mask=torch.from_numpy(fg_mask).to(dev),
        surface_mask=torch.from_numpy(surface_mask).to(dev),
        clay_luma=torch.from_numpy(clay_luma).to(dev),
        out_h=out_h,
        out_w=out_w,
        patch_size=patch_size,
        min_tokens=1,
        max_clusters=max(len(primitives), 1),
        min_blob_id=ID_FIRST_BLOB,
    )
