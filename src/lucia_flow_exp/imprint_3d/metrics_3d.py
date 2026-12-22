"""Non-cheat 3D geometric evaluation gauges, channel-group masks, and liveness/effective-rank diagnostics.

Addresses the ~0.67-0.78 floor of raw depth Pearson r (where any perspective floor/ground ramp
correlates on its own) by measuring:
  1. Plane-detrended depth Pearson r (`r_detrend`): removes each map's best-fit 2D linear plane
     `a*x + b*y + c` so ONLY genuine 3D object relief contributes.
  2. Depth-gradient correlation (`r_grad`): Pearson r across spatial `(gx, gy)` edges so true
     3D silhouettes and occlusion boundaries are separated from fuzzy global ramps.
  3. Foreground relief IoU (`fg_iou`): overlap between positive detrended depth relief (matched to
     target foreground area) and the true 3D foreground mask.
  4. Write liveness (`rms(delta) / rms(h)`) and Shannon effective rank (`erank`) for anti-burial
     and low-rank drift monitoring.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# Canonical 16-channel structural undertone layout (matching `blob_undertone.py`)
CHANNEL_GROUPS: Dict[str, Tuple[int, ...]] = {
    "depth": (0,),
    "normals": (1, 2, 3),
    "grad_depth": (4, 5),
    "masks": (6, 7),
    "simplex_clusters": (8, 9, 10, 11),
    "local_3d": (12, 13, 14),
    "clay_luma": (15,),
}

CHANNEL_NAMES: Tuple[str, ...] = (
    "depth_inv",
    "normal_x",
    "normal_y",
    "normal_z",
    "grad_x",
    "grad_y",
    "fg_mask",
    "surface_mask",
    "simplex_0",
    "simplex_1",
    "simplex_2",
    "simplex_3",
    "local_x",
    "local_y",
    "local_z",
    "clay_luma",
)


def _to_2d_np(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        a = arr.detach().float().cpu().numpy()
    else:
        a = np.asarray(arr, dtype=np.float64)
    while a.ndim > 2:
        a = a[0]
    return a.astype(np.float64, copy=False)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = math.sqrt(float((af * af).sum()) * float((bf * bf).sum()))
    if denom < 1e-12:
        return 0.0
    return float((af * bf).sum() / denom)


def detrend_depth_plane(depth_2d: np.ndarray | torch.Tensor) -> np.ndarray:
    """Subtract the least-squares best-fit 2D linear plane `a*x + b*y + c` from a depth map."""
    d = _to_2d_np(depth_2d)
    H, W = d.shape
    ys = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    X = np.stack([xx.reshape(-1), yy.reshape(-1), np.ones(H * W, dtype=np.float64)], axis=1)
    y = d.reshape(-1)
    # Exact closed-form OLS via lstsq
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    plane = (X @ coef).reshape(H, W)
    return d - plane


def depth_gradients_np(depth_2d: np.ndarray | torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Centered finite-difference spatial gradients `(gx, gy)` of a 2D depth map."""
    d = _to_2d_np(depth_2d)
    gx = np.zeros_like(d)
    gy = np.zeros_like(d)
    gx[:, 1:-1] = 0.5 * (d[:, 2:] - d[:, :-2])
    gy[1:-1, :] = 0.5 * (d[2:, :] - d[:-2, :])
    return gx, gy


def compute_depth_gauges(
    pred_depth: np.ndarray | torch.Tensor,
    target_depth: np.ndarray | torch.Tensor,
    target_fg_mask: Optional[np.ndarray | torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute non-cheat 3D geometry metrics (`r_raw`, `r_detrend`, `r_grad`, `fg_iou`)."""
    p = _to_2d_np(pred_depth)
    t = _to_2d_np(target_depth)
    if p.shape != t.shape:
        pt = torch.from_numpy(p).float()[None, None]
        p = F.interpolate(pt, size=t.shape, mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)

    r_raw = _safe_pearson(p, t)

    p_dt = detrend_depth_plane(p)
    t_dt = detrend_depth_plane(t)
    r_detrend = _safe_pearson(p_dt, t_dt)

    pgx, pgy = depth_gradients_np(p)
    tgx, tgy = depth_gradients_np(t)
    r_grad = _safe_pearson(np.concatenate([pgx.reshape(-1), pgy.reshape(-1)]),
                           np.concatenate([tgx.reshape(-1), tgy.reshape(-1)]))

    out: Dict[str, float] = {
        "r_raw": float(r_raw),
        "r_detrend": float(r_detrend),
        "r_grad": float(r_grad),
    }

    if target_fg_mask is not None:
        fg = _to_2d_np(target_fg_mask)
        if fg.shape != t.shape:
            fgt = torch.from_numpy(fg).float()[None, None]
            fg = F.interpolate(fgt, size=t.shape, mode="area")[0, 0].numpy().astype(np.float64)
        fg_bin = (fg > 0.5).astype(np.float64)
        fg_frac = float(fg_bin.mean())
        if 0.005 < fg_frac < 0.995:
            # Threshold predicted detrended relief at the exact (1 - fg_frac) quantile so global
            # depth scale / offset cannot game IoU, measuring purely spatial foreground placement!
            thr = float(np.quantile(p_dt, 1.0 - fg_frac))
            pred_fg = (p_dt >= thr).astype(np.float64)
            inter = float((pred_fg * fg_bin).sum())
            union = float(((pred_fg + fg_bin) > 0.5).sum())
            out["fg_iou"] = inter / max(1.0, union)
        else:
            out["fg_iou"] = 0.0
    return out


def compute_laplacian_sharpness(pil_img: Image.Image) -> float:
    """Discrete 3x3 Laplacian variance on normalized grayscale luminance (fine-detail proxy)."""
    gray = np.asarray(pil_img.convert("L"), dtype=np.float64) / 255.0
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


@torch.no_grad()
def compute_write_liveness_and_erank(
    delta: torch.Tensor,
    base_h: torch.Tensor,
    *,
    max_rows: int = 2048,
) -> Dict[str, float]:
    """Compute write-to-trunk RMS ratio (`liveness`) and spectral effective rank (`erank`)."""
    d = delta.detach().float()
    h = base_h.detach().float()
    d_rms = float(d.pow(2).mean().sqrt().item())
    h_rms = float(h.pow(2).mean().sqrt().clamp_min(1e-8).item())
    liveness = d_rms / h_rms

    mat = d.reshape(-1, d.shape[-1])
    if mat.shape[0] > max_rows:
        stride = max(1, mat.shape[0] // max_rows)
        mat = mat[::stride][:max_rows]
    # Center rows so a constant offset cannot mask low-rank collapse
    mat = mat - mat.mean(dim=0, keepdim=True)
    if float(mat.norm().item()) < 1e-10:
        return {"liveness": liveness, "delta_rms": d_rms, "base_rms": h_rms, "erank": 0.0, "top1_energy": 1.0}
    s = torch.linalg.svdvals(mat)
    e = (s * s).clamp_min(0.0)
    tot = float(e.sum().item())
    if tot < 1e-12:
        return {"liveness": liveness, "delta_rms": d_rms, "base_rms": h_rms, "erank": 0.0, "top1_energy": 1.0}
    p = (e / tot).clamp_min(1e-12)
    ent = float(-(p * p.log()).sum().item())
    erank = math.exp(ent)
    top1 = float(p[0].item())
    return {
        "liveness": float(liveness),
        "delta_rms": float(d_rms),
        "base_rms": float(h_rms),
        "erank": float(erank),
        "top1_energy": float(top1),
    }


def make_sigma_band_schedule(name: str) -> Callable[[float], float]:
    """Return a function `t -> hip_scale_multiplier` in `[0, 1]` for sigma-band lesion studies."""
    key = name.strip().lower()
    if key == "full":
        return lambda t: 1.0
    if key == "off":
        return lambda t: 0.0
    if key == "high_only":
        return lambda t: 1.0 if t >= 0.66 else 0.0
    if key == "mid_only":
        return lambda t: 1.0 if (0.33 <= t < 0.66) else 0.0
    if key == "low_only":
        return lambda t: 1.0 if t < 0.33 else 0.0
    if key == "high_mid":
        return lambda t: 1.0 if t >= 0.33 else 0.0
    if key == "t_ge_020":
        return lambda t: 1.0 if t >= 0.20 else 0.0
    if key == "smooth_taper":
        # Full strength for t >= 0.35, smooth cosine ramp to 0.0 at t = 0.10
        def _taper(t: float) -> float:
            if t >= 0.35:
                return 1.0
            if t <= 0.10:
                return 0.0
            u = (t - 0.10) / 0.25
            return 0.5 * (1.0 - math.cos(math.pi * u))
        return _taper
    raise ValueError(f"Unknown sigma-band schedule: {name!r}")


def mask_undertone_channels(
    undertone: torch.Tensor,
    *,
    drop_groups: Sequence[str] = (),
    keep_only_groups: Optional[Sequence[str]] = None,
) -> torch.Tensor:
    """Return a cloned 16-ch undertone with specified channel groups zeroed (for ablation tests)."""
    out = undertone.clone()
    ch_dim = 1 if out.ndim == 4 else 0
    C = out.shape[ch_dim]
    if C != 16:
        raise ValueError(f"Expected 16 undertone channels, got {C}")

    if keep_only_groups is not None:
        keep_idx = set()
        for g in keep_only_groups:
            if g not in CHANNEL_GROUPS:
                raise KeyError(f"Unknown channel group {g!r}")
            keep_idx.update(CHANNEL_GROUPS[g])
        drop_idx = [i for i in range(16) if i not in keep_idx]
    else:
        drop_idx = []
        for g in drop_groups:
            if g not in CHANNEL_GROUPS:
                raise KeyError(f"Unknown channel group {g!r}")
            drop_idx.extend(CHANNEL_GROUPS[g])

    if drop_idx:
        if out.ndim == 4:
            out[:, drop_idx] = 0.0
        else:
            out[drop_idx] = 0.0
    return out


def coarsen_undertone_to_soft_blob(
    undertone: torch.Tensor,
    sigma: float = 3.0,
    *,
    scale_to_resolution: bool = True,
) -> torch.Tensor:
    """Convert a Level-0 exact 16-ch undertone into a Level-1 soft blurred blob envelope.

    Never mutates the caller's input tensor (fixes silent in-place `u_gt` corruption when `ndim == 3`),
    and scales blur `sigma` proportionally to `sqrt(H*W) / 64.0` so soft-blob coarsening is invariant
    from `256px` (`32x32`) through `1024px` (`128x128`).
    """
    single = undertone.ndim == 3
    u = (undertone.unsqueeze(0) if single else undertone).float().clone()
    H, W = int(u.shape[-2]), int(u.shape[-1])
    eff_sigma = float(sigma) * (math.sqrt(float(max(H * W, 1))) / 64.0) if scale_to_resolution else float(sigma)
    k = max(3, int(round(eff_sigma * 3.0)) * 2 + 1)
    coords = torch.arange(k, device=u.device, dtype=torch.float32) - (k - 1) / 2.0
    g1d = torch.exp(-0.5 * (coords / max(eff_sigma, 1e-4)) ** 2)
    g1d = g1d / g1d.sum()
    g2d = (g1d[:, None] * g1d[None, :])[None, None]  # [1, 1, k, k]

    # Blur continuous spatial channels (depth, normals, masks, local_3d); keep simplex sharp inside soft fg
    pad = k // 2
    blur_idx = [0, 1, 2, 3, 6, 7, 12, 13, 14]
    w = g2d.expand(len(blur_idx), 1, k, k)
    u[:, blur_idx] = F.conv2d(F.pad(u[:, blur_idx], (pad, pad, pad, pad), mode="replicate"), w, groups=len(blur_idx))
    # Re-normalize blurred normals
    u[:, 1:4] = F.normalize(u[:, 1:4], dim=1, eps=1e-6)
    # Zero out sharp high-frequency contour cues so the DiT must invent crisp silhouettes freely
    u[:, 4:6] = 0.0   # grad_depth
    u[:, 15:16] = 0.0  # clay_luma
    return u[0].to(undertone.dtype) if single else u.to(undertone.dtype)
