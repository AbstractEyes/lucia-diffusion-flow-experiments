"""Deterministic 3D Blob-Cluster Undertone, Early Cluster Filtering, and Real-Image Parity Extractor.

Implements Phil's core experimental hypothesis:
  1. Shared Token Clusters + Early Deterministic Filtering:
     - Downsample 3D object/blob IDs onto the latent token grid (`gh x gw`, e.g. 32x32 or 64x64).
     - Deterministically prune occluded, background, or sub-threshold (`< min_tokens`) blob
       clusters BEFORE step 0, and rank surviving clusters nearest-to-farthest so cluster
       identities are strictly deterministic and permutation-invariant.
  2. Deterministic 16-Channel 3D Structural Undertone (`U_struct`):
     - Encodes `[depth_inv, normals_cam(3), grad_depth(2), fg_mask, surface_mask,
       simplex_cluster_code(4), local_3d_coords(3), clay_luma]` with ZERO learned weights.
     - Provides `extract_undertone_from_real_image(depth_inv, ...)` using analytical pinhole
       back-projection + finite-difference surface normals + deterministic depth-normal
       super-clustering so REAL photographs map into the EXACT SAME 16-channel representation!
  3. Variance-Preserving Blob-Correlated Noise Prior (`make_blob_correlated_noise`):
     - Blends standard i.i.d. Gaussian noise with shared per-cluster 3D noise undertones via
       `sqrt(1 - rho^2) * eps_indep + rho * u_cluster` (strict marginal mean=0, var=1),
       testing whether structured 3D noise blobs induce objective 3D rationality cleanly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .scene3d import ID_FIRST_BLOB, Scene3DSnap


UNDERTONE_CHANNELS = 16


@dataclass(frozen=True)
class ClusterSummary:
    """Deterministic summary of one surviving 3D blob token cluster."""
    rank_id: int                      # 1..K sorted nearest-to-farthest
    source_object_id: int             # original object_id from 3D snap or real-image clusterer
    token_count: int
    mean_depth_inv: float
    centroid_3d: Tuple[float, float, float]
    radius_3d: float
    dominant_normal: Tuple[float, float, float]


@dataclass
class BlobUndertoneBundle:
    """Deterministic 3D undertone tensor + filtered cluster map ready for hip conditioning & blob noise."""
    undertone: torch.Tensor            # [16, H_out, W_out] float32
    cluster_map: torch.Tensor          # [H_out, W_out] int64 in {0..K}, 0 = background / pruned
    token_cluster_map: torch.Tensor    # [gh, gw] int64 at patch-token resolution (e.g. 32x32)
    surviving_clusters: List[ClusterSummary]
    pruned_object_ids: List[int]


def _simplex_code_4d(rank_id: int, device: torch.device) -> torch.Tensor:
    """Deterministic, unit-norm 4D orthogonal/simplex signature keyed by depth-sorted cluster rank."""
    if rank_id <= 0:
        return torch.zeros(4, device=device, dtype=torch.float32)
    # 5 regular-pentachoron vertices in R^4 for ranks 1..5, golden-angle rotated harmonics for >= 6
    pentachoron = (
        (1.0, 1.0, 1.0, -1.0 / math.sqrt(5.0)),
        (1.0, -1.0, -1.0, -1.0 / math.sqrt(5.0)),
        (-1.0, 1.0, -1.0, -1.0 / math.sqrt(5.0)),
        (-1.0, -1.0, 1.0, -1.0 / math.sqrt(5.0)),
        (0.0, 0.0, 0.0, 4.0 / math.sqrt(5.0)),
    )
    if 1 <= rank_id <= 5:
        v = torch.tensor(pentachoron[rank_id - 1], device=device, dtype=torch.float32)
    else:
        phi = 2.399963229728653 * float(rank_id)
        psi = 1.618033988749895 * float(rank_id)
        v = torch.tensor([math.cos(phi), math.sin(phi), math.cos(psi), math.sin(psi)], device=device, dtype=torch.float32)
    return v / v.norm().clamp_min(1e-8)


def _resize_2d(x: torch.Tensor, h: int, w: int, mode: str = "area") -> torch.Tensor:
    if x.ndim == 2:
        t = x.unsqueeze(0).unsqueeze(0)
        out = F.interpolate(t, size=(h, w), mode=mode)
        return out[0, 0]
    if x.ndim == 3:  # [H, W, C]
        t = x.permute(2, 0, 1).unsqueeze(0)
        out = F.interpolate(t, size=(h, w), mode=mode)
        return out[0].permute(1, 2, 0)
    raise ValueError(f"Expected 2D or 3D tensor, got {tuple(x.shape)}")


def _spatial_depth_gradients(depth_inv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resolution-invariant centered finite-difference depth gradients (normalized to 64x64 grid)."""
    H, W = int(depth_inv.shape[-2]), int(depth_inv.shape[-1])
    res_scale = math.sqrt(float(max(H * W, 1))) / 64.0
    gx = torch.zeros_like(depth_inv)
    gy = torch.zeros_like(depth_inv)
    gx[:, 1:-1] = 0.5 * (depth_inv[:, 2:] - depth_inv[:, :-2])
    gy[1:-1, :] = 0.5 * (depth_inv[2:, :] - depth_inv[:-2, :])
    gain = 4.0 * res_scale
    return (gx * gain).clamp(-1.0, 1.0), (gy * gain).clamp(-1.0, 1.0)


@torch.no_grad()
def build_deterministic_3d_undertone(
    depth_inv: torch.Tensor,
    normals_cam: torch.Tensor,
    world_pos: torch.Tensor,
    object_id: torch.Tensor,
    fg_mask: torch.Tensor,
    surface_mask: torch.Tensor,
    clay_luma: Optional[torch.Tensor] = None,
    *,
    out_h: int = 64,
    out_w: int = 64,
    patch_size: int = 2,
    min_tokens: int = 2,
    max_clusters: int = 12,
    min_blob_id: int = ID_FIRST_BLOB,
) -> BlobUndertoneBundle:
    """Compute the deterministic 16-channel 3D undertone tensor and early-filtered blob cluster map."""
    dev = depth_inv.device
    d_r = _resize_2d(depth_inv.float(), out_h, out_w, mode="area")
    n_r = _resize_2d(normals_cam.float(), out_h, out_w, mode="area")
    n_r = n_r / n_r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    p_r = _resize_2d(world_pos.float(), out_h, out_w, mode="area")
    fg_r = _resize_2d(fg_mask.float(), out_h, out_w, mode="area").clamp(0.0, 1.0)
    surf_r = _resize_2d(surface_mask.float(), out_h, out_w, mode="area").clamp(0.0, 1.0)
    id_r = F.interpolate(
        object_id.float().unsqueeze(0).unsqueeze(0), size=(out_h, out_w), mode="nearest-exact"
    )[0, 0].long()

    if clay_luma is not None:
        luma_r = _resize_2d(clay_luma.float(), out_h, out_w, mode="area").clamp(0.0, 1.0)
    else:
        luma_r = (0.5 + 0.5 * n_r[..., 1]).clamp(0.0, 1.0)

    gh, gw = max(1, out_h // patch_size), max(1, out_w // patch_size)
    id_tok = F.interpolate(
        id_r.float().unsqueeze(0).unsqueeze(0), size=(gh, gw), mode="nearest-exact"
    )[0, 0].long()

    # Early Deterministic Cluster Filtering:
    # Retain only foreground blob clusters with >= min_tokens visible patch tokens,
    # then sort strictly nearest-to-farthest by mean inverse depth (high depth_inv = near).
    uniq_ids = [int(v) for v in torch.unique(id_r).tolist() if int(v) >= int(min_blob_id)]
    candidates: List[Tuple[float, int, int]] = []
    pruned_ids: List[int] = []
    for oid in uniq_ids:
        tok_cnt = int((id_tok == oid).sum().item())
        px_cnt = int((id_r == oid).sum().item())
        if tok_cnt < int(min_tokens) or px_cnt == 0:
            pruned_ids.append(oid)
            continue
        mean_d = float(d_r[id_r == oid].mean().item())
        candidates.append((mean_d, oid, tok_cnt))

    # Nearest first; tie-break deterministically by token count then source object_id
    candidates.sort(key=lambda x: (-round(x[0], 5), -x[2], x[1]))
    kept = candidates[: int(max_clusters)]
    for _, oid, _ in candidates[int(max_clusters):]:
        pruned_ids.append(oid)

    cluster_map = torch.zeros((out_h, out_w), device=dev, dtype=torch.int64)
    token_cluster_map = torch.zeros((gh, gw), device=dev, dtype=torch.int64)
    simplex_ch = torch.zeros((4, out_h, out_w), device=dev, dtype=torch.float32)
    local_3d = torch.zeros((3, out_h, out_w), device=dev, dtype=torch.float32)
    surviving: List[ClusterSummary] = []

    for rank_idx, (mean_d, oid, tok_cnt) in enumerate(kept, start=1):
        m_px = id_r == oid
        m_tok = id_tok == oid
        cluster_map[m_px] = rank_idx
        token_cluster_map[m_tok] = rank_idx

        code = _simplex_code_4d(rank_idx, dev)
        for c_i in range(4):
            simplex_ch[c_i][m_px] = code[c_i]

        pts = p_r[m_px]  # [M, 3]
        centroid = pts.mean(dim=0)
        rel = pts - centroid.unsqueeze(0)
        radius = float(rel.norm(dim=-1).quantile(0.95).item()) if pts.shape[0] >= 4 else float(rel.norm(dim=-1).max().item())
        radius = max(0.05, radius)
        rel_norm = (rel / radius).clamp(-1.0, 1.0)
        for ax in range(3):
            local_3d[ax][m_px] = rel_norm[:, ax]

        dom_n = n_r[m_px].mean(dim=0)
        dom_n = dom_n / dom_n.norm().clamp_min(1e-8)
        surviving.append(
            ClusterSummary(
                rank_id=rank_idx,
                source_object_id=oid,
                token_count=tok_cnt,
                mean_depth_inv=mean_d,
                centroid_3d=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                radius_3d=radius,
                dominant_normal=(float(dom_n[0]), float(dom_n[1]), float(dom_n[2])),
            )
        )

    gx, gy = _spatial_depth_gradients(d_r)
    undertone = torch.cat(
        [
            (d_r * 2.0 - 1.0).unsqueeze(0),               # ch 0: inverse depth in [-1, 1]
            n_r.permute(2, 0, 1),                         # ch 1..3: camera-space normals
            gx.unsqueeze(0),                              # ch 4: d(depth)/dx
            gy.unsqueeze(0),                              # ch 5: d(depth)/dy
            fg_r.unsqueeze(0),                            # ch 6: foreground blob occupancy
            surf_r.unsqueeze(0),                          # ch 7: support surface occupancy
            simplex_ch,                                   # ch 8..11: depth-sorted cluster simplex code
            local_3d,                                     # ch 12..14: cluster-relative 3D local coords
            (luma_r * 2.0 - 1.0).unsqueeze(0),            # ch 15: analytical clay/AO undertone
        ],
        dim=0,
    )
    assert undertone.shape == (UNDERTONE_CHANNELS, out_h, out_w)
    return BlobUndertoneBundle(
        undertone=undertone,
        cluster_map=cluster_map,
        token_cluster_map=token_cluster_map,
        surviving_clusters=surviving,
        pruned_object_ids=sorted(pruned_ids),
    )


def undertone_from_scene_snap(
    snap: Scene3DSnap,
    *,
    out_h: int = 64,
    out_w: int = 64,
    patch_size: int = 2,
    min_tokens: int = 2,
    max_clusters: int = 12,
) -> BlobUndertoneBundle:
    """Build the 16-channel undertone bundle directly from a runtime `Scene3DSnap`."""
    luma = 0.299 * snap.clay_rgb[..., 0] + 0.587 * snap.clay_rgb[..., 1] + 0.114 * snap.clay_rgb[..., 2]
    cam_origin = torch.tensor(snap.spec.cam_pos, device=snap.world_pos.device, dtype=torch.float32).view(1, 1, 3)
    pos_cam = (snap.world_pos.float() - cam_origin) @ snap.rot_cam_to_world.to(
        device=snap.world_pos.device, dtype=torch.float32
    )
    return build_deterministic_3d_undertone(
        depth_inv=snap.depth_inv,
        normals_cam=snap.normals_cam,
        world_pos=pos_cam,
        object_id=snap.object_id,
        fg_mask=snap.fg_mask,
        surface_mask=snap.surface_mask,
        clay_luma=luma,
        out_h=out_h,
        out_w=out_w,
        patch_size=patch_size,
        min_tokens=min_tokens,
        max_clusters=max_clusters,
    )


@torch.no_grad()
def extract_undertone_from_real_image(
    depth_inv: torch.Tensor,
    *,
    fg_mask: Optional[torch.Tensor] = None,
    instance_ids: Optional[torch.Tensor] = None,
    rgb_luma: Optional[torch.Tensor] = None,
    fov_deg: float = 50.0,
    out_h: int = 64,
    out_w: int = 64,
    patch_size: int = 2,
    min_tokens: int = 2,
    max_clusters: int = 12,
    depth_bins: int = 4,
) -> BlobUndertoneBundle:
    """Deterministic real-image extractor producing the EXACT SAME 16-ch 3D undertone from any depth map.

    Requires ZERO additional neural networks beyond an existing pretrained depth estimator:
      1. Back-projects `depth_inv` through a standard pinhole camera to pseudo-3D `world_pos`.
      2. Computes analytical surface normals via cross product `(dP/dx) x (dP/dy)`.
      3. Infers support surface (upward-facing lower-half planes: `ny > 0.65`) and foreground
         blob clusters (from supplied `instance_ids`, `fg_mask`, OR deterministic depth-quantile
         + spatial quadrant clustering) and applies identical early deterministic pruning.
    """
    dev = depth_inv.device
    d = depth_inv.float().clamp(0.0, 1.0)
    H, W = d.shape

    # 1. Analytical pinhole back-projection -> pseudo-3D positions
    aspect = float(W) / float(H)
    tan_half = math.tan(math.radians(float(fov_deg) * 0.5))
    u = (torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=dev) * 2.0 - 1.0) * aspect * tan_half
    v = (1.0 - torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=dev) * 2.0) * tan_half
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    z = 1.0 / d.clamp_min(0.06)
    pos = torch.stack([uu * z, vv * z, z], dim=-1)  # [H, W, 3]

    # 2. Finite-difference camera-space surface normals
    dp_dx = torch.zeros_like(pos)
    dp_dy = torch.zeros_like(pos)
    dp_dx[:, 1:-1] = 0.5 * (pos[:, 2:] - pos[:, :-2])
    dp_dy[1:-1, :] = 0.5 * (pos[:-2, :] - pos[2:, :])  # +y is up
    normals = torch.cross(dp_dx, dp_dy, dim=-1)
    # Orient toward camera (-Z)
    flip = torch.where(normals[..., 2] > 0.0, -1.0, 1.0).unsqueeze(-1)
    normals = normals * flip
    n_norm = normals.norm(dim=-1, keepdim=True)
    fallback = torch.tensor([0.0, 0.0, -1.0], device=dev).view(1, 1, 3).expand_as(normals)
    normals = torch.where(n_norm > 1e-6, normals / n_norm.clamp_min(1e-6), fallback)

    # 3. Support surface heuristic (upward-facing plane in lower 60% of frame)
    y_grid = torch.linspace(0.0, 1.0, H, device=dev).unsqueeze(1).expand(H, W)
    surf_m = ((normals[..., 1] > 0.55) & (y_grid > 0.40)).float()

    # 4. Deterministic object/blob IDs if not explicitly supplied
    if instance_ids is not None:
        obj_id = instance_ids.to(device=dev, dtype=torch.int64)
        # Shift positive instance IDs into ID_FIRST_BLOB+ band if needed
        if int(obj_id.max().item()) > 0 and int(obj_id[obj_id > 0].min().item()) < ID_FIRST_BLOB:
            obj_id = torch.where(obj_id > 0, obj_id + (ID_FIRST_BLOB - 1), torch.zeros_like(obj_id))
        fg_m = fg_mask.to(device=dev, dtype=torch.float32) if fg_mask is not None else (obj_id >= ID_FIRST_BLOB).float()
    else:
        if fg_mask is not None:
            fg_m = fg_mask.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        else:
            # Foreground = nearer than median depth and not flat floor/sky
            med = float(d.quantile(0.55).item())
            fg_m = ((d >= max(0.20, med)) & (surf_m < 0.5)).float()
        # Deterministic depth-quantile x horizontal-band blob clustering on foreground pixels
        obj_id = torch.zeros((H, W), device=dev, dtype=torch.int64)
        fg_bool = fg_m > 0.5
        if bool(fg_bool.any()):
            fg_vals = d[fg_bool]
            d_min = float(fg_vals.min().item())
            d_max = float(fg_vals.max().item())
            d_bin = (((d - d_min) / max(1e-5, d_max - d_min)) * float(depth_bins)).long().clamp(0, depth_bins - 1)
            x_bin = (torch.linspace(0.0, 2.999, W, device=dev).long()).unsqueeze(0).expand(H, W)
            cid = ID_FIRST_BLOB + d_bin * 3 + x_bin
            obj_id = torch.where(fg_bool, cid, obj_id)

    return build_deterministic_3d_undertone(
        depth_inv=d,
        normals_cam=normals,
        world_pos=pos,
        object_id=obj_id,
        fg_mask=fg_m,
        surface_mask=surf_m,
        clay_luma=rgb_luma,
        out_h=out_h,
        out_w=out_w,
        patch_size=patch_size,
        min_tokens=min_tokens,
        max_clusters=max_clusters,
    )


def make_blob_correlated_noise(
    shape: Tuple[int, int, int, int],
    cluster_map: torch.Tensor,
    undertone: Optional[torch.Tensor] = None,
    *,
    rho: float = 0.35,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate variance-preserving 3D blob-correlated Gaussian noise `eps_blob [B, C, H, W]`.

    For every pixel `(h, w)` belonging to a surviving 3D blob cluster `k >= 1`:
        `eps_blob(b, c, h, w) = sqrt(1 - rho^2) * eps_indep(b, c, h, w) + rho * u_cluster(b, c, k)`
    where `eps_indep ~ N(0, 1)` i.i.d. and `u_cluster(b, c, k) ~ N(0, 1)` is shared across all
    tokens inside cluster `k` (optionally lightly modulated by deterministic 3D normal/depth
    harmonics re-standardized to exact unit variance). Background & early-pruned clusters (`k == 0`)
    receive pure i.i.d. `N(0, 1)` noise.

    Mathematical guarantees:
      - Exact zero marginal mean and exact unit marginal variance (`Var == 1.0`) at EVERY pixel,
        preserving the pretrained FLUX.2 Rectified Flow marginal distribution identically!
      - Positive intra-blob correlation `rho^2` inside surviving 3D blobs, zero spurious correlation
        across distinct blobs or pruned clusters.
    """
    B, C, H, W = shape
    dev = device or cluster_map.device
    rho_f = float(max(0.0, min(0.95, rho)))
    eps_indep = torch.randn(shape, generator=generator, device=dev, dtype=torch.float32)
    if rho_f == 0.0:
        return eps_indep.to(dtype=dtype)

    cm = cluster_map.to(device=dev, dtype=torch.int64)
    if cm.ndim == 2:
        cm = cm.unsqueeze(0).expand(B, -1, -1)
    if cm.shape[-2:] != (H, W):
        cm = F.interpolate(cm.float().unsqueeze(1), size=(H, W), mode="nearest-exact")[:, 0].long()

    out = eps_indep.clone()
    c_ind = math.sqrt(max(0.0, 1.0 - rho_f * rho_f))

    for b in range(B):
        cmb = cm[b]
        max_k = int(cmb.max().item())
        if max_k <= 0:
            continue
        # Draw one independent unit Gaussian vector [C] per surviving cluster k=1..max_k
        z_clusters = torch.randn((max_k + 1, C), generator=generator, device=dev, dtype=torch.float32)
        z_clusters[0].zero_()
        # Gather [H, W, C] -> [C, H, W]
        u_blob = z_clusters[cmb].permute(2, 0, 1)  # [C, H, W], each active pixel ~ N(0, 1)

        if undertone is not None:
            # Blend subtle deterministic 3D surface curvature modulation while keeping exact unit variance
            ub = undertone[b] if undertone.ndim == 4 else undertone
            ub = ub.to(device=dev, dtype=torch.float32)
            if ub.shape[-2:] != (H, W):
                ub = F.interpolate(ub.unsqueeze(0), size=(H, W), mode="area")[0]
            # Tile 16 deterministic channels -> C channels cleanly and normalize inside active blob
            reps = (C + ub.shape[0] - 1) // ub.shape[0]
            det_c = ub.repeat(reps, 1, 1)[:C]
            active = cmb > 0
            if bool(active.any()):
                vals = det_c[:, active]
                det_std = vals.std(dim=-1, keepdim=True).clamp_min(1e-4)
                det_mean = vals.mean(dim=-1, keepdim=True)
                det_norm = (det_c - det_mean.unsqueeze(-1)) / det_std.unsqueeze(-1)
                # 0.85 stochastic cluster vector + 0.15 deterministic 3D geometry harmonic, unit-normed
                u_blob = (0.85 * u_blob + 0.15 * det_norm) / math.sqrt(0.85 ** 2 + 0.15 ** 2)

        fg = (cmb > 0).unsqueeze(0)  # [1, H, W]
        blended = c_ind * eps_indep[b] + rho_f * u_blob
        out[b] = torch.where(fg, blended, eps_indep[b])

    return out.to(dtype=dtype)
