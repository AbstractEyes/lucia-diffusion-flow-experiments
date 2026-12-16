"""Runtime vectorized 3D procedural scene & superimposed object-blob raycaster.

Pure PyTorch analytical raycaster (zero Blender/OpenGL dependencies) that snaps
pixel-exact, physically occlusion-consistent:
  - inverse depth (`depth_inv`, near=1, far=0, Depth-Anything-V2 convention),
  - metric camera-space depth (`depth_metric`),
  - camera-space surface normals (`normals_cam`, unit vectors in [-1, 1]^3),
  - world-space 3D hit positions (`world_pos`),
  - per-object integer IDs (`object_id`: 0=sky, 1=floor, 2=walls, 3=surface/table, 4..K=3D blobs),
  - foreground blob mask (`fg_mask`) & support surface mask (`surface_mask`),
  - analytically lit clay render (`clay_rgb`) with key light, hemisphere fill, and contact AO.

Runs in ~1-3 ms on GPU (or ~15-30 ms on CPU at 64x64/128x128) so 3D scenes & blob imprints
can be snapped live at training/inference runtime as well as rendered into paired teacher
datasets via Qwen Image 2.1 Turbo.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


# Semantic object ID bands:
#   0 = sky / background infinity
#   1 = floor / ground terrain
#   2 = walls / architectural backdrop
#   3 = support surface (tabletop, plinth, stage deck)
#   4+ = foreground superimposed 3D object blobs (each object gets a unique integer ID >= 4)
ID_SKY = 0
ID_FLOOR = 1
ID_WALL = 2
ID_SURFACE = 3
ID_FIRST_BLOB = 4


BACKGROUND_ARCHETYPES: Tuple[str, ...] = (
    "corridor_vanishing",
    "angled_corner_room",
    "staircase_steps",
    "archway_colonnade",
    "window_bay_frame",
    "courtyard_terrace",
    "minimal_plinth_blocks",
    "table_and_wall",
    "open_horizon_hills",
    "stage_alcove",
    # Expanded full-spectrum environments (11..20)
    "curved_colonnade_rotunda",
    "elevated_bridge_walkway",
    "stepped_amphitheater",
    "city_street_canyon",
    "forest_pillar_clearing",
    "museum_gallery_hall",
    "desk_and_bookshelf",
    "kitchen_island_counter",
    "plaza_basin_fountain",
    "cliff_overlook_terrace",
)

BLOB_ASSEMBLIES: Tuple[str, ...] = (
    "tabletop_still_life",
    "single_sculpture_blob",
    "multi_monolith_cluster",
    "articulated_figure_blob",
    # Expanded full-spectrum 3D assemblies (5..8)
    "occlusion_depth_stack",
    "suspended_orbit_cluster",
    "arch_portal_and_vessel",
    "seated_classical_sculpture",
)

CAMERA_PROFILES: Tuple[str, ...] = (
    "eye_level",
    "low_angle_dramatic",
    "high_isometric",
    "wide_28mm",
    "telephoto_75mm",
    "closeup_macro",
)

MATERIAL_PALETTES: Tuple[str, ...] = (
    "warm honed Roman travertine, glazed terracotta, and brushed brass accents",
    "weathered natural cedar timber, matte dark stoneware, and aged bronze",
    "charcoal basalt stone, frosted architectural glass, and pale limestone",
    "sun-baked Venetian ochre plaster, cream marble, and hand-thrown olive ceramic",
    "patinated verdigris copper, sandstone masonry, and smooth slate surfaces",
    "rich American walnut wood, deep cobalt stoneware, and warm travertine",
    "sunlit golden sandstone, carved alabaster, and natural woven linen tones",
    "architectural board-formed concrete, anodized dark steel, and warm oak",
)

LIGHTING_MODES: Tuple[str, ...] = (
    "warm golden-hour raking sunlight casting crisp grounded shadows",
    "bright cool northern museum skylight with soft directional modeling",
    "dramatic late-afternoon side sunlight with rich warm bounce fill",
    "even crisp overcast natural daylight with clean contact shadows",
    "clean architectural editorial photography lighting with subtle reflections",
    "clear morning sunbeams illuminating natural surface textures and depth",
)


@dataclass(frozen=True)
class Primitive3D:
    """One analytical 3D primitive contributing to an object/blob."""
    kind: str                                  # 'sphere' | 'ellipsoid' | 'capsule' | 'box' | 'cylinder'
    object_id: int
    role: str                                  # 'surface' | 'blob' | 'wall'
    center: Tuple[float, float, float]
    params: Tuple[float, ...]                  # kind-specific dimensions
    yaw_deg: float = 0.0
    albedo: Tuple[float, float, float] = (0.76, 0.74, 0.72)
    label: str = "object"


@dataclass
class Scene3DSpec:
    """Parametric specification of one runtime 3D scene + superimposed 3D object blobs."""
    archetype: str
    assembly: str
    seed: int
    fov_deg: float = 50.0
    pitch_deg: float = -6.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    camera_profile: str = "eye_level"
    cam_pos: Tuple[float, float, float] = (0.0, 1.45, 0.0)
    light_dir: Tuple[float, float, float] = (0.45, 0.78, -0.43)
    primitives: List[Primitive3D] = field(default_factory=list)
    scene_prompt: str = ""
    blob_descriptions: List[str] = field(default_factory=list)


@dataclass
class Scene3DSnap:
    """Exact runtime 3D raycast outputs for a single scene."""
    spec: Scene3DSpec
    depth_inv: torch.Tensor        # [H, W] float32 in [0, 1], near=1.0, far=0.0
    depth_metric: torch.Tensor     # [H, W] float32 meters
    normals_cam: torch.Tensor      # [H, W, 3] float32 unit camera-space normals in [-1, 1]
    world_pos: torch.Tensor        # [H, W, 3] float32 world coordinates
    object_id: torch.Tensor        # [H, W] int64 semantic/instance IDs
    fg_mask: torch.Tensor          # [H, W] float32 in {0, 1} (object_id >= 4)
    surface_mask: torch.Tensor     # [H, W] float32 in {0, 1} (floor/table/plinth support)
    clay_rgb: torch.Tensor         # [H, W, 3] float32 in [0, 1] analytically lit clay render
    rot_cam_to_world: torch.Tensor # [3, 3] float32 camera-to-world rotation


def _camera_rays_torch(
    height: int,
    width: int,
    fov_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    device: torch.device,
    roll_deg: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    aspect = float(width) / float(height)
    tan_half = math.tan(math.radians(float(fov_deg) * 0.5))

    u = (torch.linspace(0.5 / width, 1.0 - 0.5 / width, width, device=device, dtype=torch.float32) * 2.0 - 1.0) * aspect * tan_half
    v = (1.0 - torch.linspace(0.5 / height, 1.0 - 0.5 / height, height, device=device, dtype=torch.float32) * 2.0) * tan_half
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    rays_cam = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1)
    rays_cam = rays_cam / rays_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    r = math.radians(float(roll_deg))
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], device=device, dtype=torch.float32)
    ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=device, dtype=torch.float32)
    rz = torch.tensor([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
    rot = ry @ rx @ rz
    rays_world = rays_cam @ rot.T
    return rays_world, rot


def _update_hit(
    hit: torch.Tensor,
    t_cand: torch.Tensor,
    n_cand: torch.Tensor,
    obj_id: int,
    albedo: Tuple[float, float, float],
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
) -> None:
    if not bool(hit.any()):
        return
    m3 = hit.unsqueeze(-1)
    t_best.copy_(torch.where(hit, t_cand, t_best))
    n_best.copy_(torch.where(m3, n_cand, n_best))
    id_best.copy_(torch.where(hit, torch.full_like(id_best, int(obj_id)), id_best))
    alb_t = torch.tensor(albedo, device=t_best.device, dtype=torch.float32).view(1, 1, 3)
    alb_best.copy_(torch.where(m3, alb_t.expand_as(alb_best), alb_best))


def _hit_plane(
    ro: torch.Tensor,
    rd: torch.Tensor,
    p0: Tuple[float, float, float],
    normal: Tuple[float, float, float],
    obj_id: int,
    albedo: Tuple[float, float, float],
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
    bounds_fn=None,
) -> None:
    n = torch.tensor(normal, device=rd.device, dtype=torch.float32)
    n = n / n.norm().clamp_min(1e-8)
    p0_t = torch.tensor(p0, device=rd.device, dtype=torch.float32)
    denom = (rd * n).sum(dim=-1)
    valid = denom.abs() > 1e-5
    num = float(torch.dot(p0_t - ro, n).item())
    t = torch.where(valid, num / torch.where(valid, denom, torch.ones_like(denom)), torch.full_like(denom, float("inf")))
    hit = valid & (t > 0.05) & (t < t_best)
    if bounds_fn is not None and bool(hit.any()):
        pts = ro.view(1, 1, 3) + rd * torch.where(hit, t, torch.zeros_like(t)).unsqueeze(-1)
        hit = hit & bounds_fn(pts)
    if bool(hit.any()):
        orient = torch.where(denom < 0.0, 1.0, -1.0).unsqueeze(-1)
        n_oriented = n.view(1, 1, 3) * orient
        _update_hit(hit, t, n_oriented, obj_id, albedo, t_best, n_best, id_best, alb_best)


def _hit_box_oriented(
    ro: torch.Tensor,
    rd: torch.Tensor,
    center: Tuple[float, float, float],
    half_extents: Tuple[float, float, float],
    yaw_deg: float,
    obj_id: int,
    albedo: Tuple[float, float, float],
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
) -> None:
    dev = rd.device
    c = torch.tensor(center, device=dev, dtype=torch.float32)
    he = torch.tensor(half_extents, device=dev, dtype=torch.float32)
    y = math.radians(float(yaw_deg))
    cy, sy = math.cos(y), math.sin(y)
    # Local-to-world rotation around Y; inverse is transpose
    r_l2w = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=dev, dtype=torch.float32)
    ro_l = (ro - c) @ r_l2w
    rd_l = rd @ r_l2w

    safe = torch.where(rd_l.abs() > 1e-6, rd_l, torch.ones_like(rd_l))
    inv = torch.where(rd_l.abs() > 1e-6, 1.0 / safe, torch.full_like(rd_l, 1e12))
    t0 = (-he - ro_l) * inv
    t1 = (he - ro_l) * inv
    tmin_v = torch.minimum(t0, t1)
    tmax_v = torch.maximum(t0, t1)
    t_enter = tmin_v.max(dim=-1).values
    t_exit = tmax_v.min(dim=-1).values
    hit = (t_exit >= torch.clamp(t_enter, min=0.05)) & (t_enter > 0.05) & (t_enter < t_best)
    if not bool(hit.any()):
        return
    axis = tmin_v.argmax(dim=-1)
    n_local = torch.zeros_like(rd_l)
    for ax in range(3):
        m = hit & (axis == ax)
        if bool(m.any()):
            n_local[..., ax] = torch.where(m, torch.where(rd_l[..., ax] > 0.0, -1.0, 1.0), n_local[..., ax])
    n_world = n_local @ r_l2w.T
    _update_hit(hit, t_enter, n_world, obj_id, albedo, t_best, n_best, id_best, alb_best)


def _hit_ellipsoid(
    ro: torch.Tensor,
    rd: torch.Tensor,
    center: Tuple[float, float, float],
    radii: Tuple[float, float, float],
    yaw_deg: float,
    obj_id: int,
    albedo: Tuple[float, float, float],
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
) -> None:
    dev = rd.device
    c = torch.tensor(center, device=dev, dtype=torch.float32)
    rad = torch.tensor(radii, device=dev, dtype=torch.float32).clamp_min(1e-4)
    y = math.radians(float(yaw_deg))
    cy, sy = math.cos(y), math.sin(y)
    r_l2w = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=dev, dtype=torch.float32)

    ro_l = ((ro - c) @ r_l2w) / rad
    rd_l = (rd @ r_l2w) / rad
    a = (rd_l * rd_l).sum(dim=-1)
    b = 2.0 * (ro_l * rd_l).sum(dim=-1)
    cc = float((ro_l * ro_l).sum().item()) - 1.0
    disc = b * b - 4.0 * a * cc
    valid = (disc >= 0.0) & (a > 1e-8)
    sq = torch.sqrt(disc.clamp_min(0.0))
    t = torch.where(valid, (-b - sq) / (2.0 * a.clamp_min(1e-8)), torch.full_like(a, float("inf")))
    hit = valid & (t > 0.05) & (t < t_best)
    if not bool(hit.any()):
        return
    p_unit = ro_l.view(1, 1, 3) + rd_l * torch.where(hit, t, torch.zeros_like(t)).unsqueeze(-1)
    # Normal on ellipsoid x^2/rx^2 + y^2/ry^2 + z^2/rz^2 = 1 is proportional to p_unit / rad
    n_local = p_unit / rad.view(1, 1, 3)
    n_local = n_local / n_local.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    n_world = n_local @ r_l2w.T
    _update_hit(hit, t, n_world, obj_id, albedo, t_best, n_best, id_best, alb_best)


def _hit_capsule(
    ro: torch.Tensor,
    rd: torch.Tensor,
    pa: Tuple[float, float, float],
    pb: Tuple[float, float, float],
    radius: float,
    obj_id: int,
    albedo: Tuple[float, float, float],
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
) -> None:
    """Exact analytical ray-capsule intersection (Inigo Quilez formula)."""
    dev = rd.device
    a_pt = torch.tensor(pa, device=dev, dtype=torch.float32)
    b_pt = torch.tensor(pb, device=dev, dtype=torch.float32)
    ba = b_pt - a_pt
    oa = ro - a_pt
    baba = float(torch.dot(ba, ba).item())
    if baba < 1e-8:
        _hit_ellipsoid(ro, rd, pa, (radius, radius, radius), 0.0, obj_id, albedo, t_best, n_best, id_best, alb_best)
        return
    bard = (rd * ba).sum(dim=-1)
    baoa = float(torch.dot(ba, oa).item())
    rdoa = (rd * oa).sum(dim=-1)
    oaoa = float(torch.dot(oa, oa).item())

    k2 = baba - bard * bard
    k1 = baba * rdoa - baoa * bard
    k0 = baba * oaoa - baoa * baoa - (float(radius) ** 2) * baba
    h = k1 * k1 - k2 * k0
    valid = h >= 0.0
    t_body = torch.where(valid & (k2.abs() > 1e-8), (-k1 - torch.sqrt(h.clamp_min(0.0))) / k2.clamp_min(1e-8), torch.full_like(h, float("inf")))
    y_proj = baoa + t_body * bard
    body_hit = valid & (y_proj > 0.0) & (y_proj < baba) & (t_body > 0.05) & (t_body < t_best)

    # End-caps (two spheres at a_pt and b_pt)
    if bool(body_hit.any()):
        pts = ro.view(1, 1, 3) + rd * torch.where(body_hit, t_body, torch.zeros_like(t_body)).unsqueeze(-1)
        pa_to_p = pts - a_pt.view(1, 1, 3)
        proj = ((pa_to_p * ba.view(1, 1, 3)).sum(dim=-1, keepdim=True) / baba).clamp(0.0, 1.0)
        n_body = pa_to_p - ba.view(1, 1, 3) * proj
        n_body = n_body / n_body.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        _update_hit(body_hit, t_body, n_body, obj_id, albedo, t_best, n_best, id_best, alb_best)

    _hit_ellipsoid(ro, rd, pa, (radius, radius, radius), 0.0, obj_id, albedo, t_best, n_best, id_best, alb_best)
    _hit_ellipsoid(ro, rd, pb, (radius, radius, radius), 0.0, obj_id, albedo, t_best, n_best, id_best, alb_best)


def _hit_cylinder_y(
    ro: torch.Tensor,
    rd: torch.Tensor,
    center: Tuple[float, float, float],
    radius: float,
    height: float,
    obj_id: int,
    albedo: Tuple[float, float, float],
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
) -> None:
    cx, cy_mid, cz = center
    y_min = cy_mid - 0.5 * height
    y_max = cy_mid + 0.5 * height
    ox = float(ro[0].item()) - cx
    oz = float(ro[2].item()) - cz
    dx = rd[..., 0]
    dz = rd[..., 2]
    a = dx * dx + dz * dz
    b = 2.0 * (ox * dx + oz * dz)
    c = ox * ox + oz * oz - radius * radius
    disc = b * b - 4.0 * a * c
    valid = (disc >= 0.0) & (a > 1e-8)
    sq = torch.sqrt(disc.clamp_min(0.0))
    t = torch.where(valid, (-b - sq) / (2.0 * a.clamp_min(1e-8)), torch.full_like(a, float("inf")))
    py = ro[1] + rd[..., 1] * torch.where(valid, t, torch.zeros_like(t))
    hit = valid & (t > 0.05) & (t < t_best) & (py >= y_min) & (py <= y_max)
    if bool(hit.any()):
        px = ro[0] + rd[..., 0] * torch.where(hit, t, torch.zeros_like(t))
        pz = ro[2] + rd[..., 2] * torch.where(hit, t, torch.zeros_like(t))
        n = torch.stack([px - cx, torch.zeros_like(px), pz - cz], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        _update_hit(hit, t, n, obj_id, albedo, t_best, n_best, id_best, alb_best)
    # Top disk cap
    _hit_plane(
        ro, rd, (cx, y_max, cz), (0.0, 1.0, 0.0), obj_id, albedo, t_best, n_best, id_best, alb_best,
        bounds_fn=lambda pts: ((pts[..., 0] - cx) ** 2 + (pts[..., 2] - cz) ** 2) <= (radius * radius),
    )


def _render_background(
    archetype: str,
    ro: torch.Tensor,
    rd: torch.Tensor,
    t_best: torch.Tensor,
    n_best: torch.Tensor,
    id_best: torch.Tensor,
    alb_best: torch.Tensor,
) -> float:
    """Render the selected 3D architectural/outdoor background and return support surface Y height."""
    floor_alb = (0.62, 0.60, 0.58)
    wall_alb = (0.76, 0.74, 0.72)
    surf_alb = (0.68, 0.64, 0.58)

    # Ground plane at y = 0
    _hit_plane(ro, rd, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), ID_FLOOR, floor_alb, t_best, n_best, id_best, alb_best)
    support_y = 0.0

    if archetype == "corridor_vanishing":
        _hit_plane(ro, rd, (-2.6, 0.0, 0.0), (1.0, 0.0, 0.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 3.8) & (p[..., 2] >= 0.2) & (p[..., 2] <= 18.0))
        _hit_plane(ro, rd, (2.6, 0.0, 0.0), (-1.0, 0.0, 0.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 3.8) & (p[..., 2] >= 0.2) & (p[..., 2] <= 18.0))
        _hit_plane(ro, rd, (0.0, 3.8, 0.0), (0.0, -1.0, 0.0), ID_WALL, (0.82, 0.81, 0.80), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 0].abs() <= 2.6) & (p[..., 2] >= 0.2) & (p[..., 2] <= 18.0))
        _hit_plane(ro, rd, (0.0, 0.0, 14.0), (0.0, 0.0, -1.0), ID_WALL, (0.70, 0.69, 0.68), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 0].abs() <= 2.6) & (p[..., 1] >= 0.0) & (p[..., 1] <= 3.8))
    elif archetype == "angled_corner_room":
        _hit_plane(ro, rd, (0.0, 0.0, 7.2), (-0.42, 0.0, -0.91), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 4.5) & (p[..., 0] >= -1.2))
        _hit_plane(ro, rd, (-1.2, 0.0, 7.8), (0.85, 0.0, -0.52), ID_WALL, (0.71, 0.70, 0.68), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 4.5) & (p[..., 0] <= -1.2))
    elif archetype == "staircase_steps":
        for i in range(6):
            z0 = 4.8 + i * 0.65
            y_top = (i + 1) * 0.28
            _hit_box_oriented(ro, rd, (0.0, 0.5 * y_top, z0 + 0.325), (3.4, 0.5 * y_top, 0.325), 0.0, ID_WALL, (0.72, 0.71, 0.70), t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 9.5), (0.0, 0.0, -1.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
    elif archetype == "archway_colonnade":
        for pz in (4.5, 7.2, 10.0):
            _hit_box_oriented(ro, rd, (-2.3, 1.9, pz), (0.35, 1.9, 0.35), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
            _hit_box_oriented(ro, rd, (2.3, 1.9, pz), (0.35, 1.9, 0.35), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
            _hit_box_oriented(ro, rd, (0.0, 3.6, pz), (2.65, 0.25, 0.35), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 14.5), (0.0, 0.0, -1.0), ID_WALL, (0.70, 0.69, 0.68), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
    elif archetype == "window_bay_frame":
        # Rear wall with two bright recessed sky openings
        _hit_plane(ro, rd, (0.0, 0.0, 7.5), (0.0, 0.0, -1.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & ~(((p[..., 0].abs() >= 0.55) & (p[..., 0].abs() <= 2.15)) & (p[..., 1] >= 0.95) & (p[..., 1] <= 3.15)))
        _hit_box_oriented(ro, rd, (0.0, 0.45, 7.25), (3.6, 0.45, 0.25), 0.0, ID_WALL, (0.72, 0.70, 0.68), t_best, n_best, id_best, alb_best)
    elif archetype == "courtyard_terrace":
        _hit_box_oriented(ro, rd, (0.0, 0.55, 6.2), (6.0, 0.55, 0.22), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-3.1, 2.2, 11.5), (1.4, 2.2, 1.4), 12.0, ID_WALL, (0.68, 0.69, 0.72), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (2.9, 1.8, 12.8), (1.6, 1.8, 1.2), -15.0, ID_WALL, (0.66, 0.68, 0.71), t_best, n_best, id_best, alb_best)
    elif archetype == "minimal_plinth_blocks":
        _hit_box_oriented(ro, rd, (0.0, 0.30, 3.4), (1.35, 0.30, 0.95), 0.0, ID_SURFACE, surf_alb, t_best, n_best, id_best, alb_best)
        _hit_cylinder_y(ro, rd, (-2.2, 1.5, 5.4), 0.42, 3.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 8.2), (0.0, 0.0, -1.0), ID_WALL, (0.74, 0.73, 0.71), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
        support_y = 0.60
    elif archetype == "table_and_wall":
        # Solid foreground-midground tabletop at y = 0.78
        _hit_box_oriented(ro, rd, (0.0, 0.74, 3.1), (1.45, 0.04, 0.85), 0.0, ID_SURFACE, surf_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-1.25, 0.35, 2.45), (0.05, 0.35, 0.05), 0.0, ID_SURFACE, (0.52, 0.48, 0.44), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (1.25, 0.35, 2.45), (0.05, 0.35, 0.05), 0.0, ID_SURFACE, (0.52, 0.48, 0.44), t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 6.8), (-0.15, 0.0, -0.99), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
        support_y = 0.78
    elif archetype == "open_horizon_hills":
        # Open landscape with distant smooth ridge ellipsoids behind a wide ground plain
        _hit_ellipsoid(ro, rd, (-4.5, 0.2, 15.0), (5.5, 2.1, 3.5), 10.0, ID_WALL, (0.64, 0.66, 0.68), t_best, n_best, id_best, alb_best)
        _hit_ellipsoid(ro, rd, (4.2, 0.1, 17.5), (6.5, 2.6, 4.0), -12.0, ID_WALL, (0.62, 0.65, 0.69), t_best, n_best, id_best, alb_best)
    elif archetype == "stage_alcove":
        _hit_box_oriented(ro, rd, (0.0, 0.12, 3.6), (2.2, 0.12, 1.5), 0.0, ID_SURFACE, surf_alb, t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 6.5), (0.0, 0.0, -1.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 0].abs() <= 2.4))
        _hit_plane(ro, rd, (-2.4, 0.0, 6.5), (0.65, 0.0, -0.76), ID_WALL, (0.70, 0.69, 0.68), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
        _hit_plane(ro, rd, (2.4, 0.0, 6.5), (-0.65, 0.0, -0.76), ID_WALL, (0.70, 0.69, 0.68), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
        support_y = 0.24
    elif archetype == "curved_colonnade_rotunda":
        # Semicircular colonnade of cylindrical columns curving across depth
        for ang_deg in (-65.0, -39.0, -13.0, 13.0, 39.0, 65.0):
            rad = math.radians(ang_deg)
            px = 4.2 * math.sin(rad)
            pz = 4.6 + 3.6 * math.cos(rad)
            _hit_cylinder_y(ro, rd, (px, 2.0, pz), 0.34, 4.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (0.0, 3.9, 7.6), (4.8, 0.28, 1.2), 0.0, ID_WALL, (0.74, 0.72, 0.70), t_best, n_best, id_best, alb_best)
    elif archetype == "elevated_bridge_walkway":
        # Raised stone bridge deck with low left/right side parapets and distant arch piers
        _hit_box_oriented(ro, rd, (0.0, 0.16, 6.5), (1.75, 0.16, 6.0), 0.0, ID_SURFACE, surf_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-1.68, 0.72, 6.5), (0.14, 0.42, 6.0), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (1.68, 0.72, 6.5), (0.14, 0.42, 6.0), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-4.2, 2.5, 13.5), (1.3, 2.5, 1.2), 8.0, ID_WALL, (0.66, 0.68, 0.70), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (4.4, 2.1, 14.5), (1.4, 2.1, 1.2), -10.0, ID_WALL, (0.65, 0.67, 0.70), t_best, n_best, id_best, alb_best)
        support_y = 0.32
    elif archetype == "stepped_amphitheater":
        # Curved/angled amphitheater stone seating tiers rising behind the stage floor
        for i in range(5):
            z0 = 5.2 + i * 0.78
            y_top = (i + 1) * 0.34
            _hit_box_oriented(ro, rd, (0.0, 0.5 * y_top, z0), (4.6 + i * 0.4, 0.5 * y_top, 0.36), 0.0, ID_WALL, (0.71, 0.69, 0.66), t_best, n_best, id_best, alb_best)
            _hit_box_oriented(ro, rd, (-3.6 - i * 0.2, 0.5 * y_top, z0 - 0.8), (0.85, 0.5 * y_top, 0.45), 24.0, ID_WALL, (0.69, 0.68, 0.65), t_best, n_best, id_best, alb_best)
            _hit_box_oriented(ro, rd, (3.6 + i * 0.2, 0.5 * y_top, z0 - 0.8), (0.85, 0.5 * y_top, 0.45), -24.0, ID_WALL, (0.69, 0.68, 0.65), t_best, n_best, id_best, alb_best)
    elif archetype == "city_street_canyon":
        # Urban avenue flanked by staggered multi-story building blocks receding to open sky
        for bz, bh, bx in ((5.5, 4.2, -3.4), (9.0, 5.6, -3.2), (13.2, 6.4, -3.6), (6.0, 3.8, 3.5), (9.8, 5.2, 3.3), (14.0, 6.0, 3.7)):
            _hit_box_oriented(ro, rd, (bx, 0.5 * bh, bz), (1.35, 0.5 * bh, 1.45), 0.0, ID_WALL, (0.69, 0.70, 0.72), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-2.05, 0.08, 8.0), (0.35, 0.08, 7.5), 0.0, ID_SURFACE, (0.60, 0.59, 0.58), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (2.05, 0.08, 8.0), (0.35, 0.08, 7.5), 0.0, ID_SURFACE, (0.60, 0.59, 0.58), t_best, n_best, id_best, alb_best)
    elif archetype == "forest_pillar_clearing":
        # Open outdoor clearing ringed by staggered tall vertical tree-trunk cylinders and distant hills
        for tx, tz, tr in ((-2.8, 5.2, 0.24), (2.6, 5.8, 0.26), (-1.9, 8.4, 0.22), (1.7, 9.0, 0.25), (-3.8, 10.5, 0.30), (3.5, 11.2, 0.28), (0.2, 12.6, 0.27)):
            _hit_cylinder_y(ro, rd, (tx, 2.8, tz), tr, 5.6, ID_WALL, (0.52, 0.46, 0.40), t_best, n_best, id_best, alb_best)
        _hit_ellipsoid(ro, rd, (0.0, 0.2, 16.8), (8.5, 2.3, 3.5), 0.0, ID_WALL, (0.56, 0.62, 0.54), t_best, n_best, id_best, alb_best)
    elif archetype == "museum_gallery_hall":
        # Wide exhibition hall with side pilasters, overhead skylight beams, and recessed rear wall
        _hit_plane(ro, rd, (-3.4, 0.0, 0.0), (1.0, 0.0, 0.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 4.4) & (p[..., 2] >= 0.2) & (p[..., 2] <= 12.0))
        _hit_plane(ro, rd, (3.4, 0.0, 0.0), (-1.0, 0.0, 0.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 4.4) & (p[..., 2] >= 0.2) & (p[..., 2] <= 12.0))
        _hit_plane(ro, rd, (0.0, 0.0, 11.2), (0.0, 0.0, -1.0), ID_WALL, (0.78, 0.77, 0.75), t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: (p[..., 1] >= 0.0) & (p[..., 1] <= 4.4) & (p[..., 0].abs() <= 3.4))
        for bz in (4.0, 7.2, 10.2):
            _hit_box_oriented(ro, rd, (0.0, 4.15, bz), (3.4, 0.22, 0.22), 0.0, ID_WALL, (0.80, 0.79, 0.77), t_best, n_best, id_best, alb_best)
            _hit_box_oriented(ro, rd, (-3.25, 2.2, bz), (0.20, 2.2, 0.22), 0.0, ID_WALL, (0.75, 0.74, 0.72), t_best, n_best, id_best, alb_best)
            _hit_box_oriented(ro, rd, (3.25, 2.2, bz), (0.20, 2.2, 0.22), 0.0, ID_WALL, (0.75, 0.74, 0.72), t_best, n_best, id_best, alb_best)
    elif archetype == "desk_and_bookshelf":
        # Work desk surface (y=0.78) backed by a multi-tier architectural shelving unit
        _hit_box_oriented(ro, rd, (0.0, 0.74, 3.0), (1.55, 0.04, 0.78), 0.0, ID_SURFACE, surf_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-1.35, 0.35, 2.5), (0.05, 0.35, 0.45), 0.0, ID_SURFACE, (0.54, 0.50, 0.45), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (1.35, 0.35, 2.5), (0.05, 0.35, 0.45), 0.0, ID_SURFACE, (0.54, 0.50, 0.45), t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 6.2), (0.0, 0.0, -1.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
        for sy in (1.15, 1.75, 2.35, 2.95):
            _hit_box_oriented(ro, rd, (0.0, sy, 5.85), (2.3, 0.04, 0.32), 0.0, ID_WALL, (0.64, 0.60, 0.55), t_best, n_best, id_best, alb_best)
        for sx in (-2.2, -0.75, 0.75, 2.2):
            _hit_box_oriented(ro, rd, (sx, 1.95, 5.85), (0.05, 1.10, 0.32), 0.0, ID_WALL, (0.64, 0.60, 0.55), t_best, n_best, id_best, alb_best)
        support_y = 0.78
    elif archetype == "kitchen_island_counter":
        # Wide stone island counter (y=0.88) with rear cabinetry volume and counter backsplash
        _hit_box_oriented(ro, rd, (0.0, 0.44, 3.05), (1.75, 0.44, 0.85), 0.0, ID_SURFACE, (0.72, 0.70, 0.67), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (0.0, 0.45, 6.0), (3.4, 0.45, 0.55), 0.0, ID_WALL, (0.68, 0.66, 0.64), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (0.0, 2.35, 6.1), (3.4, 0.55, 0.42), 0.0, ID_WALL, (0.74, 0.72, 0.70), t_best, n_best, id_best, alb_best)
        _hit_plane(ro, rd, (0.0, 0.0, 6.55), (0.0, 0.0, -1.0), ID_WALL, wall_alb, t_best, n_best, id_best, alb_best,
                   bounds_fn=lambda p: p[..., 1] >= 0.0)
        support_y = 0.88
    elif archetype == "plaza_basin_fountain":
        # Stepped stone plaza rim and raised central fountain basin plinth (y=0.42) in open square
        _hit_cylinder_y(ro, rd, (0.0, 0.14, 3.6), 2.35, 0.28, ID_SURFACE, (0.68, 0.67, 0.65), t_best, n_best, id_best, alb_best)
        _hit_cylinder_y(ro, rd, (0.0, 0.21, 3.6), 1.45, 0.42, ID_SURFACE, surf_alb, t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (-4.2, 2.4, 11.8), (2.2, 2.4, 1.2), 16.0, ID_WALL, (0.72, 0.70, 0.68), t_best, n_best, id_best, alb_best)
        _hit_box_oriented(ro, rd, (4.0, 2.6, 12.2), (2.2, 2.6, 1.2), -14.0, ID_WALL, (0.71, 0.69, 0.67), t_best, n_best, id_best, alb_best)
        support_y = 0.42
    elif archetype == "cliff_overlook_terrace":
        # Stone parapet overlook terrace looking past railing posts toward distant terraced ridges
        _hit_box_oriented(ro, rd, (0.0, 0.50, 5.9), (5.5, 0.50, 0.24), 0.0, ID_WALL, wall_alb, t_best, n_best, id_best, alb_best)
        for px in (-2.6, 0.0, 2.6):
            _hit_box_oriented(ro, rd, (px, 0.62, 5.88), (0.20, 0.62, 0.28), 0.0, ID_WALL, (0.74, 0.72, 0.69), t_best, n_best, id_best, alb_best)
        _hit_ellipsoid(ro, rd, (-4.0, -0.3, 13.5), (5.2, 2.6, 3.2), 14.0, ID_WALL, (0.60, 0.62, 0.65), t_best, n_best, id_best, alb_best)
        _hit_ellipsoid(ro, rd, (3.8, 0.4, 16.2), (6.4, 3.2, 3.6), -11.0, ID_WALL, (0.58, 0.61, 0.66), t_best, n_best, id_best, alb_best)
    return support_y


def _support_y_for_archetype(arch: str) -> float:
    return {
        "table_and_wall": 0.78,
        "desk_and_bookshelf": 0.78,
        "kitchen_island_counter": 0.88,
        "minimal_plinth_blocks": 0.60,
        "plaza_basin_fountain": 0.42,
        "elevated_bridge_walkway": 0.32,
        "stage_alcove": 0.24,
    }.get(arch, 0.0)


def build_random_scene_spec(
    seed: int,
    *,
    archetype: Optional[str] = None,
    assembly: Optional[str] = None,
    camera_profile: Optional[str] = None,
) -> Scene3DSpec:
    """Deterministically sample a physically grounded full-spectrum 3D scene + superimposed object blobs."""
    rng = random.Random(int(seed))
    arch = archetype or rng.choice(BACKGROUND_ARCHETYPES)
    support_y = _support_y_for_archetype(arch)
    is_elevated = support_y >= 0.55

    if assembly is not None:
        asm = assembly
    elif is_elevated and rng.random() < 0.60:
        asm = rng.choice(["tabletop_still_life", "occlusion_depth_stack", "single_sculpture_blob", "arch_portal_and_vessel"])
    else:
        asm = rng.choice(BLOB_ASSEMBLIES)

    cprof = camera_profile or rng.choice(CAMERA_PROFILES)
    base_z = 3.05 if is_elevated else rng.uniform(3.25, 4.35)
    roll = 0.0

    # Full camera-pose, lens & distance spectrum
    if cprof == "low_angle_dramatic":
        cam_y = support_y + rng.uniform(0.32, 0.62)
        pitch = rng.uniform(3.5, 11.5)
        yaw = rng.uniform(-11.0, 11.0)
        fov = rng.uniform(52.0, 64.0)
        base_z = max(2.85, base_z - 0.25)
    elif cprof == "high_isometric":
        cam_y = support_y + rng.uniform(1.65, 2.25)
        pitch = rng.uniform(-24.0, -15.5)
        yaw = rng.uniform(-10.0, 10.0)
        fov = rng.uniform(42.0, 52.0)
        base_z = max(2.90, base_z - 0.15)
    elif cprof == "wide_28mm":
        cam_y = support_y + rng.uniform(0.75, 1.30)
        pitch = rng.uniform(-9.0, 2.0)
        yaw = rng.uniform(-12.0, 12.0)
        fov = rng.uniform(62.0, 72.0)
        base_z = max(2.65, base_z - 0.45)
    elif cprof == "telephoto_75mm":
        cam_y = support_y + rng.uniform(0.85, 1.35)
        pitch = rng.uniform(-8.0, -1.0)
        yaw = rng.uniform(-6.0, 6.0)
        fov = rng.uniform(30.0, 38.0)
        base_z = base_z + 0.75 if not is_elevated else 3.10
    elif cprof == "closeup_macro":
        cam_y = support_y + rng.uniform(0.55, 0.95)
        pitch = rng.uniform(-11.0, -2.0)
        yaw = rng.uniform(-8.0, 8.0)
        fov = rng.uniform(44.0, 54.0)
        base_z = 2.65 if not is_elevated else 2.85
    else:  # eye_level
        cam_y = 1.48 if support_y < 0.5 else (support_y + 0.78)
        pitch = rng.uniform(-11.0, -4.0) if support_y >= 0.5 else rng.uniform(-8.0, -1.5)
        yaw = rng.uniform(-10.0, 10.0)
        fov = rng.uniform(44.0, 56.0)

    # Keep elevated tabletop objects comfortably inside the table depth
    if is_elevated:
        base_z = min(max(base_z, 2.75), 3.25)

    lx = rng.uniform(-0.75, 0.75)
    ly = rng.uniform(0.55, 0.95)
    lz = rng.uniform(-0.70, -0.10)
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    light_dir = (lx / ln, ly / ln, lz / ln)

    prims: List[Primitive3D] = []
    descs: List[str] = []
    oid = ID_FIRST_BLOB

    if asm == "tabletop_still_life":
        x1 = rng.uniform(-0.65, -0.20)
        z1 = base_z + rng.uniform(-0.16, 0.20)
        r1 = rng.uniform(0.11, 0.16)
        h1 = rng.uniform(0.32, 0.54)
        prims.append(Primitive3D("capsule", oid, "blob", (x1, support_y + r1, z1), (x1, support_y + r1, z1, x1, support_y + h1, z1, r1), 0.0, (0.78, 0.72, 0.66), "tall ceramic vessel"))
        descs.append("a tall matte ceramic vessel on the left")
        oid += 1

        x2 = rng.uniform(-0.10, 0.25)
        z2 = base_z - rng.uniform(0.14, 0.30)
        r2 = rng.uniform(0.13, 0.19)
        prims.append(Primitive3D("sphere", oid, "blob", (x2, support_y + r2, z2), (r2,), 0.0, (0.74, 0.68, 0.64), "smooth sphere"))
        descs.append("a smooth sculptural orb in the foreground")
        oid += 1

        x3 = rng.uniform(0.30, 0.72)
        z3 = base_z + rng.uniform(-0.05, 0.25)
        hx, hy, hz = rng.uniform(0.14, 0.22), rng.uniform(0.12, 0.24), rng.uniform(0.12, 0.20)
        prims.append(Primitive3D("box", oid, "blob", (x3, support_y + hy, z3), (hx, hy, hz), rng.uniform(-35.0, 35.0), (0.68, 0.70, 0.74), "angled geometric block"))
        descs.append("an angled carved stone block on the right")
        oid += 1

    elif asm == "single_sculpture_blob":
        cx = rng.uniform(-0.35, 0.35)
        cz = base_z
        bh = rng.uniform(0.28, 0.45)
        br = rng.uniform(0.26, 0.38)
        prims.append(Primitive3D("cylinder", oid, "blob", (cx, support_y + 0.5 * bh, cz), (br, bh), 0.0, (0.72, 0.70, 0.68), "cylindrical base"))
        oid += 1
        ry = rng.uniform(0.32, 0.46)
        prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, support_y + bh + ry * 0.85, cz), (br * 0.82, ry, br * 0.74), rng.uniform(-25.0, 25.0), (0.80, 0.78, 0.75), "sculptural ovoid form"))
        oid += 1
        sr = rng.uniform(0.14, 0.20)
        prims.append(Primitive3D("sphere", oid, "blob", (cx + rng.uniform(-0.22, 0.22), support_y + bh + ry * 1.65, cz - 0.08), (sr,), 0.0, (0.76, 0.74, 0.70), "crowning sphere"))
        descs.append("a balanced modernist geometric sculpture resting on a cylindrical plinth")

    elif asm == "multi_monolith_cluster":
        xs = [-0.82, 0.0, 0.80]
        rng.shuffle(xs)
        for idx, x0 in enumerate(xs):
            cx = x0 + rng.uniform(-0.12, 0.12)
            cz = base_z + (idx - 1) * (0.28 if is_elevated else 0.55) + rng.uniform(-0.10, 0.10)
            kind = rng.choice(["box", "cylinder", "ellipsoid"])
            sc = 0.68 if is_elevated else 1.0
            if kind == "box":
                hx, hy, hz = rng.uniform(0.20, 0.30) * sc, rng.uniform(0.35, 0.68) * sc, rng.uniform(0.20, 0.30) * sc
                prims.append(Primitive3D("box", oid, "blob", (cx, support_y + hy, cz), (hx, hy, hz), rng.uniform(-35.0, 35.0), (0.73, 0.72, 0.70), "monolith block"))
            elif kind == "cylinder":
                r, h = rng.uniform(0.18, 0.26) * sc, rng.uniform(0.55, 1.20) * sc
                prims.append(Primitive3D("cylinder", oid, "blob", (cx, support_y + 0.5 * h, cz), (r, h), 0.0, (0.76, 0.74, 0.72), "stone pillar"))
            else:
                rx, ry, rz = rng.uniform(0.20, 0.28) * sc, rng.uniform(0.32, 0.54) * sc, rng.uniform(0.20, 0.28) * sc
                prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, support_y + ry, cz), (rx, ry, rz), rng.uniform(-25.0, 25.0), (0.78, 0.76, 0.73), "organic boulder"))
            oid += 1
        descs.append("three staggered sculptural stone monoliths arranged across foreground and midground depth")

    elif asm == "occlusion_depth_stack":
        # 4 intentionally overlapping objects along close sightlines to explicitly train 3D z-order occlusion
        sc = 0.65 if is_elevated else 1.0
        x_base = rng.uniform(-0.22, 0.22)
        dz = 0.24 if is_elevated else 0.52
        # Nearest foreground sphere partially occluding cylinder behind it
        r0 = 0.19 * sc
        prims.append(Primitive3D("sphere", oid, "blob", (x_base - 0.14 * sc, support_y + r0, base_z - dz), (r0,), 0.0, (0.80, 0.73, 0.66), "front orb"))
        oid += 1
        # Mid-front angled block partially occluding tall pillar behind it
        hx1, hy1, hz1 = 0.22 * sc, 0.34 * sc, 0.18 * sc
        prims.append(Primitive3D("box", oid, "blob", (x_base + 0.16 * sc, support_y + hy1, base_z - 0.25 * dz), (hx1, hy1, hz1), rng.uniform(-28.0, 28.0), (0.70, 0.72, 0.75), "mid block"))
        oid += 1
        # Mid-back tall cylinder rising behind both front objects
        r2, h2 = 0.22 * sc, 1.05 * sc
        prims.append(Primitive3D("cylinder", oid, "blob", (x_base - 0.04 * sc, support_y + 0.5 * h2, base_z + 0.55 * dz), (r2, h2), 0.0, (0.75, 0.74, 0.71), "back pillar"))
        oid += 1
        # Far side ovoid framing the depth stack
        rx3, ry3, rz3 = 0.26 * sc, 0.48 * sc, 0.22 * sc
        prims.append(Primitive3D("ellipsoid", oid, "blob", (x_base + 0.52 * sc, support_y + ry3, base_z + 1.10 * dz), (rx3, ry3, rz3), rng.uniform(-20.0, 20.0), (0.72, 0.70, 0.68), "far sculptural stone"))
        oid += 1
        descs.append("an overlapping depth-layered cluster of foreground orb, angled block, tall stone column, and rear monolith")

    elif asm == "suspended_orbit_cluster":
        # Grounded low base + floating cantilevered orbs and tilted bars hovering cleanly in 3D space
        sc = 0.70 if is_elevated else 1.0
        cx = rng.uniform(-0.25, 0.25)
        cz = base_z
        prims.append(Primitive3D("cylinder", oid, "blob", (cx, support_y + 0.12 * sc, cz), (0.42 * sc, 0.24 * sc), 0.0, (0.68, 0.67, 0.65), "anchor disc"))
        oid += 1
        # Central hovering ellipsoid
        prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, support_y + 0.82 * sc, cz), (0.28 * sc, 0.24 * sc, 0.26 * sc), rng.uniform(-25.0, 25.0), (0.82, 0.78, 0.72), "suspended core orb"))
        oid += 1
        # Orbiting satellite spheres at staggered heights and depths
        prims.append(Primitive3D("sphere", oid, "blob", (cx - 0.46 * sc, support_y + 1.12 * sc, cz - 0.22 * sc), (0.14 * sc,), 0.0, (0.76, 0.72, 0.68), "near satellite orb"))
        oid += 1
        prims.append(Primitive3D("sphere", oid, "blob", (cx + 0.48 * sc, support_y + 0.64 * sc, cz + 0.25 * sc), (0.16 * sc,), 0.0, (0.74, 0.74, 0.76), "far satellite orb"))
        oid += 1
        # Cantilevered floating sculptural bar
        prims.append(Primitive3D("box", oid, "blob", (cx + 0.14 * sc, support_y + 1.32 * sc, cz + 0.08 * sc), (0.38 * sc, 0.07 * sc, 0.09 * sc), rng.uniform(-35.0, 35.0), (0.70, 0.69, 0.66), "floating stone beam"))
        oid += 1
        descs.append("a sculptural kinetic mobile with hovering stone orbs and a cantilevered beam balanced above a circular plinth")

    elif asm == "arch_portal_and_vessel":
        # Freestanding 3D stone frame/portal with a sphere IN FRONT and a tall vessel BEHIND/THROUGH the opening
        sc = 0.62 if is_elevated else 1.0
        cx = rng.uniform(-0.20, 0.20)
        cz = base_z
        ph = 1.25 * sc
        pw = 0.14 * sc
        span = 0.56 * sc
        # Left pillar, right pillar, top lintel (all same portal object ID or distinct solid pieces)
        prims.append(Primitive3D("box", oid, "blob", (cx - span, support_y + 0.5 * ph, cz), (pw, 0.5 * ph, pw), 0.0, (0.74, 0.72, 0.69), "portal left pier"))
        oid += 1
        prims.append(Primitive3D("box", oid, "blob", (cx + span, support_y + 0.5 * ph, cz), (pw, 0.5 * ph, pw), 0.0, (0.74, 0.72, 0.69), "portal right pier"))
        oid += 1
        prims.append(Primitive3D("box", oid, "blob", (cx, support_y + ph + 0.12 * sc, cz), (span + pw, 0.12 * sc, pw * 1.15), 0.0, (0.76, 0.74, 0.71), "portal lintel"))
        oid += 1
        # Foreground sphere IN FRONT of portal
        rf = 0.17 * sc
        prims.append(Primitive3D("sphere", oid, "blob", (cx - 0.18 * sc, support_y + rf, cz - 0.42 * sc), (rf,), 0.0, (0.80, 0.72, 0.65), "foreground orb"))
        oid += 1
        # Tall ceramic vessel BEHIND/THROUGH portal opening
        rv = 0.15 * sc
        hv = 0.78 * sc
        prims.append(Primitive3D("capsule", oid, "blob", (cx + 0.14 * sc, support_y + rv, cz + 0.50 * sc), (cx + 0.14 * sc, support_y + rv, cz + 0.50 * sc, cx + 0.14 * sc, support_y + hv, cz + 0.50 * sc, rv), 0.0, (0.72, 0.75, 0.78), "vessel beyond portal"))
        oid += 1
        descs.append("a freestanding stone frame portal with a smooth sphere in front and a tall ceramic vessel framed beyond the opening")

    elif asm == "seated_classical_sculpture":
        # Seated carved classical adult marble/bronze sculpture (1:7.5 proportions) resting on a solid stone bench
        cx = rng.uniform(-0.30, 0.30)
        cz = max(3.2, base_z)
        h_scale = rng.uniform(1.58, 1.74) if support_y < 0.35 else rng.uniform(0.85, 1.02)
        bench_h = 0.28 * h_scale
        y0 = support_y
        # Solid stone bench seat
        prims.append(Primitive3D("box", oid, "blob", (cx, y0 + 0.5 * bench_h, cz + 0.05 * h_scale), (0.34 * h_scale, 0.5 * bench_h, 0.24 * h_scale), rng.uniform(-12.0, 12.0), (0.68, 0.67, 0.65), "stone bench"))
        oid += 1
        seat_y = y0 + bench_h
        r_leg = 0.056 * h_scale
        # Upper thighs forward + lower shins grounded to floor
        prims.append(Primitive3D("capsule", oid, "blob", (cx - 0.09 * h_scale, seat_y + r_leg, cz), (cx - 0.09 * h_scale, seat_y + r_leg, cz, cx - 0.10 * h_scale, seat_y + r_leg, cz - 0.24 * h_scale, r_leg), 0.0, (0.75, 0.74, 0.72), "left thigh"))
        oid += 1
        prims.append(Primitive3D("capsule", oid, "blob", (cx + 0.09 * h_scale, seat_y + r_leg, cz), (cx + 0.09 * h_scale, seat_y + r_leg, cz, cx + 0.10 * h_scale, seat_y + r_leg, cz - 0.24 * h_scale, r_leg), 0.0, (0.75, 0.74, 0.72), "right thigh"))
        oid += 1
        prims.append(Primitive3D("capsule", oid, "blob", (cx - 0.10 * h_scale, y0 + r_leg, cz - 0.25 * h_scale), (cx - 0.10 * h_scale, y0 + r_leg, cz - 0.25 * h_scale, cx - 0.10 * h_scale, seat_y + r_leg, cz - 0.24 * h_scale, r_leg * 0.90), 0.0, (0.74, 0.73, 0.71), "left shin"))
        oid += 1
        prims.append(Primitive3D("capsule", oid, "blob", (cx + 0.10 * h_scale, y0 + r_leg, cz - 0.25 * h_scale), (cx + 0.10 * h_scale, y0 + r_leg, cz - 0.25 * h_scale, cx + 0.10 * h_scale, seat_y + r_leg, cz - 0.24 * h_scale, r_leg * 0.90), 0.0, (0.74, 0.73, 0.71), "right shin"))
        oid += 1
        # Seated torso + resting arms + adult 1:7.5 head
        prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, seat_y + 0.22 * h_scale, cz + 0.02 * h_scale), (0.145 * h_scale, 0.20 * h_scale, 0.095 * h_scale), rng.uniform(-14.0, 14.0), (0.78, 0.77, 0.75), "torso"))
        oid += 1
        r_arm = 0.042 * h_scale
        prims.append(Primitive3D("capsule", oid, "blob", (cx - 0.16 * h_scale, seat_y + 0.35 * h_scale, cz + 0.02 * h_scale), (cx - 0.16 * h_scale, seat_y + 0.35 * h_scale, cz + 0.02 * h_scale, cx - 0.18 * h_scale, seat_y + 0.11 * h_scale, cz - 0.14 * h_scale, r_arm), 0.0, (0.76, 0.75, 0.73), "left arm"))
        oid += 1
        prims.append(Primitive3D("capsule", oid, "blob", (cx + 0.16 * h_scale, seat_y + 0.35 * h_scale, cz + 0.02 * h_scale), (cx + 0.16 * h_scale, seat_y + 0.35 * h_scale, cz + 0.02 * h_scale, cx + 0.18 * h_scale, seat_y + 0.11 * h_scale, cz - 0.14 * h_scale, r_arm), 0.0, (0.76, 0.75, 0.73), "right arm"))
        oid += 1
        head_r = 0.066 * h_scale
        prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, seat_y + 0.49 * h_scale, cz + 0.01 * h_scale), (head_r * 0.86, head_r, head_r * 0.92), 0.0, (0.80, 0.79, 0.77), "head"))
        oid += 1
        descs.append("a seated draped classical marble museum statue in adult proportions resting on a stone bench")

    else:  # articulated_figure_blob (strictly adult 1:7.5 head-to-height proportions, draped classical statue)
        cx = rng.uniform(-0.40, 0.40)
        cz = max(3.4, base_z)
        h_scale = rng.uniform(1.62, 1.78) if support_y < 0.35 else rng.uniform(0.85, 1.05)
        y0 = support_y
        leg_h = 0.48 * h_scale
        r_leg = 0.055 * h_scale
        prims.append(Primitive3D("capsule", oid, "blob", (cx - 0.09 * h_scale, y0 + r_leg, cz), (cx - 0.10 * h_scale, y0 + r_leg, cz, cx - 0.07 * h_scale, y0 + leg_h, cz, r_leg), 0.0, (0.73, 0.72, 0.71), "left leg"))
        oid += 1
        prims.append(Primitive3D("capsule", oid, "blob", (cx + 0.09 * h_scale, y0 + r_leg, cz), (cx + 0.10 * h_scale, y0 + r_leg, cz, cx + 0.07 * h_scale, y0 + leg_h, cz, r_leg), 0.0, (0.73, 0.72, 0.71), "right leg"))
        oid += 1
        torso_y = y0 + 0.67 * h_scale
        prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, torso_y, cz), (0.145 * h_scale, 0.20 * h_scale, 0.095 * h_scale), rng.uniform(-15.0, 15.0), (0.77, 0.76, 0.74), "torso"))
        oid += 1
        sh_y = y0 + 0.80 * h_scale
        r_arm = 0.042 * h_scale
        prims.append(Primitive3D("capsule", oid, "blob", (cx - 0.17 * h_scale, sh_y, cz), (cx - 0.17 * h_scale, sh_y, cz, cx - 0.24 * h_scale, y0 + 0.50 * h_scale, cz - 0.05 * h_scale, r_arm), 0.0, (0.75, 0.74, 0.72), "left arm"))
        oid += 1
        prims.append(Primitive3D("capsule", oid, "blob", (cx + 0.17 * h_scale, sh_y, cz), (cx + 0.17 * h_scale, sh_y, cz, cx + 0.25 * h_scale, y0 + 0.54 * h_scale, cz + 0.04 * h_scale, r_arm), 0.0, (0.75, 0.74, 0.72), "right arm"))
        oid += 1
        head_r = 0.066 * h_scale
        prims.append(Primitive3D("ellipsoid", oid, "blob", (cx, y0 + 0.935 * h_scale, cz), (head_r * 0.86, head_r, head_r * 0.92), 0.0, (0.80, 0.78, 0.76), "head"))
        descs.append("a tall draped classical carved stone museum statue figure in adult proportions")

    arch_text = arch.replace("_", " ")
    mat_text = rng.choice(MATERIAL_PALETTES)
    light_text = rng.choice(LIGHTING_MODES)
    cam_cue = {
        "low_angle_dramatic": "shot from a dramatic low upward angle",
        "high_isometric": "shot from an elevated high architectural angle",
        "wide_28mm": "captured with a wide 28mm architectural lens",
        "telephoto_75mm": "captured with a compressed 75mm telephoto lens",
        "closeup_macro": "framed as a crisp close-up architectural study",
        "eye_level": "captured at clean eye-level perspective",
    }.get(cprof, "captured at clean eye-level perspective")

    prompt = (
        f"A crisp, photorealistic editorial architectural photograph of {arch_text} featuring {', '.join(descs)}, "
        f"crafted in {mat_text}, {cam_cue}, {light_text}, sharp fine surface grain and true optical depth."
    )
    return Scene3DSpec(
        archetype=arch,
        assembly=asm,
        seed=int(seed),
        fov_deg=fov,
        pitch_deg=pitch,
        yaw_deg=yaw,
        roll_deg=roll,
        camera_profile=cprof,
        cam_pos=(0.0, cam_y, 0.0),
        light_dir=light_dir,
        primitives=prims,
        scene_prompt=prompt,
        blob_descriptions=descs,
    )


@torch.no_grad()
def render_scene_3d(
    spec: Scene3DSpec,
    *,
    height: int = 256,
    width: int = 256,
    far_clip: float = 20.0,
    device: Optional[torch.device] = None,
) -> Scene3DSnap:
    """Vectorized runtime 3D raycast producing exact depth, camera normals, IDs, masks, and clay RGB."""
    dev = device or torch.device("cpu")
    ro = torch.tensor(spec.cam_pos, device=dev, dtype=torch.float32)
    rd, rot = _camera_rays_torch(height, width, spec.fov_deg, spec.pitch_deg, spec.yaw_deg, dev, roll_deg=spec.roll_deg)

    t_best = torch.full((height, width), float(far_clip), device=dev, dtype=torch.float32)
    n_best = torch.zeros((height, width, 3), device=dev, dtype=torch.float32)
    n_best[..., 2] = -1.0
    id_best = torch.full((height, width), ID_SKY, device=dev, dtype=torch.int64)
    alb_best = torch.full((height, width, 3), 0.86, device=dev, dtype=torch.float32)

    _render_background(spec.archetype, ro, rd, t_best, n_best, id_best, alb_best)

    for prim in spec.primitives:
        if prim.kind == "sphere":
            r = float(prim.params[0])
            _hit_ellipsoid(ro, rd, prim.center, (r, r, r), 0.0, prim.object_id, prim.albedo, t_best, n_best, id_best, alb_best)
        elif prim.kind == "ellipsoid":
            rx, ry, rz = float(prim.params[0]), float(prim.params[1]), float(prim.params[2])
            _hit_ellipsoid(ro, rd, prim.center, (rx, ry, rz), prim.yaw_deg, prim.object_id, prim.albedo, t_best, n_best, id_best, alb_best)
        elif prim.kind == "capsule":
            ax, ay, az, bx, by, bz, r = [float(v) for v in prim.params[:7]]
            _hit_capsule(ro, rd, (ax, ay, az), (bx, by, bz), r, prim.object_id, prim.albedo, t_best, n_best, id_best, alb_best)
        elif prim.kind == "box":
            hx, hy, hz = float(prim.params[0]), float(prim.params[1]), float(prim.params[2])
            _hit_box_oriented(ro, rd, prim.center, (hx, hy, hz), prim.yaw_deg, prim.object_id, prim.albedo, t_best, n_best, id_best, alb_best)
        elif prim.kind == "cylinder":
            r, h = float(prim.params[0]), float(prim.params[1])
            _hit_cylinder_y(ro, rd, prim.center, r, h, prim.object_id, prim.albedo, t_best, n_best, id_best, alb_best)

    world_pos = ro.view(1, 1, 3) + rd * t_best.unsqueeze(-1)
    # Metric camera-space Z depth along camera forward axis
    cam_fwd = rot[:, 2]
    depth_metric = (rd * cam_fwd.view(1, 1, 3)).sum(dim=-1) * t_best
    depth_metric = depth_metric.clamp(0.15, float(far_clip))

    # Inverse depth normalized to [0, 1] (near=1.0, far=0.0, Depth-Anything-V2 convention)
    inv_d = 1.0 / depth_metric
    inv_far = 1.0 / float(far_clip)
    fg_valid = id_best != ID_SKY
    if bool(fg_valid.any()):
        inv_near = float(inv_d[fg_valid].quantile(0.995).item())
    else:
        inv_near = 1.0
    depth_inv = ((inv_d - inv_far) / max(1e-5, inv_near - inv_far)).clamp(0.0, 1.0)
    depth_inv = torch.where(fg_valid, depth_inv, torch.zeros_like(depth_inv))

    # Camera-space normals (world -> cam is rot.T)
    n_world = n_best / n_best.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    normals_cam = n_world @ rot
    normals_cam = normals_cam / normals_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Analytical physically grounded clay shading (Lambert key + hemisphere sky fill + contact AO)
    ldir = torch.tensor(spec.light_dir, device=dev, dtype=torch.float32)
    ldir = ldir / ldir.norm().clamp_min(1e-8)
    ndotl = (n_world * ldir.view(1, 1, 3)).sum(dim=-1).clamp(0.0, 1.0)
    hemi = 0.5 + 0.5 * n_world[..., 1]

    # Fast analytical contact shadow darkening on floor/surface underneath foreground blobs
    ao = torch.ones((height, width), device=dev, dtype=torch.float32)
    on_support = (id_best == ID_FLOOR) | (id_best == ID_SURFACE)
    if bool(on_support.any()):
        for prim in spec.primitives:
            if prim.object_id >= ID_FIRST_BLOB:
                cx, cy, cz = prim.center
                dx = world_pos[..., 0] - cx
                dz = world_pos[..., 2] - cz
                dist_xz = torch.sqrt(dx * dx + dz * dz + 1e-6)
                rad_est = float(prim.params[0]) if prim.kind in ("sphere", "ellipsoid", "cylinder", "box") else float(prim.params[6])
                shadow = 1.0 - 0.38 * torch.exp(-((dist_xz / max(0.15, rad_est * 1.45)) ** 2))
                ao = torch.where(on_support, ao * shadow, ao)

    shade = (0.28 + 0.24 * hemi + 0.58 * ndotl) * ao
    clay_rgb = (alb_best * shade.unsqueeze(-1)).clamp(0.0, 1.0)
    # Soft sky gradient on sky pixels
    sky_grad = torch.linspace(0.76, 0.92, height, device=dev, dtype=torch.float32).view(height, 1, 1)
    sky_col = torch.cat([sky_grad * 0.94, sky_grad * 0.97, sky_grad], dim=-1).expand_as(clay_rgb)
    clay_rgb = torch.where(fg_valid.unsqueeze(-1), clay_rgb, sky_col)

    fg_mask = (id_best >= ID_FIRST_BLOB).float()
    surface_mask = ((id_best == ID_FLOOR) | (id_best == ID_SURFACE)).float()

    return Scene3DSnap(
        spec=spec,
        depth_inv=depth_inv,
        depth_metric=depth_metric,
        normals_cam=normals_cam,
        world_pos=world_pos,
        object_id=id_best,
        fg_mask=fg_mask,
        surface_mask=surface_mask,
        clay_rgb=clay_rgb,
        rot_cam_to_world=rot,
    )
