"""Procedural 3D raycasted geometric background depth and normal map generator.

Generates physically consistent pinhole-camera inverse-depth maps (near=bright, far=dark,
matching Depth-Anything-V2 convention) and camera-space surface normals for 8 distinct
architectural / geometric archetypes with controllable camera pitch, yaw, and ground plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class GeometricArchetypeSpec:
    name: str
    scene_description: str
    material_variants: Tuple[str, ...]
    default_pitch_deg: float
    default_yaw_deg: float


GEOMETRIC_ARCHETYPES: Tuple[GeometricArchetypeSpec, ...] = (
    GeometricArchetypeSpec(
        name="corridor_vanishing",
        scene_description="a minimalist architectural concrete corridor receding into a strong one-point vanishing perspective with smooth side walls, recessed ceiling beams, and a bright doorway frame at the far end",
        material_variants=(
            "warm poured limestone and matte plaster walls with oak floor planks",
            "cool brushed architectural concrete walls with pale terrazzo flooring",
            "warm travertine stone walls with recessed linear skylight strips",
        ),
        default_pitch_deg=-3.0,
        default_yaw_deg=6.0,
    ),
    GeometricArchetypeSpec(
        name="angled_corner_room",
        scene_description="a clean sunlit modern architectural gallery room with two intersecting walls meeting at an off-center two-point perspective corner, subtle baseboards, and a smooth level floor",
        material_variants=(
            "warm ivory plaster walls and pale honey oak floorboards",
            "matte dove-gray limewash walls and honed pale concrete flooring",
            "soft sandstone plaster walls and slate-gray floor tiles",
        ),
        default_pitch_deg=-4.0,
        default_yaw_deg=8.0,
    ),
    GeometricArchetypeSpec(
        name="staircase_steps",
        scene_description="a crisp architectural interior staircase with broad stepped horizontal risers ascending behind a smooth foreground landing and flanking matte plaster parapet walls",
        material_variants=(
            "pale monolithic architectural concrete steps and matte white side walls",
            "warm limestone staircase treads and soft travertine parapet walls",
            "light birch wood stair treads set between warm gray plaster walls",
        ),
        default_pitch_deg=-5.0,
        default_yaw_deg=10.0,
    ),
    GeometricArchetypeSpec(
        name="archway_colonnade",
        scene_description="a rhythmic architectural colonnade walkway lined with deep recessed semicircular stone arches and square structural pillars receding smoothly in depth",
        material_variants=(
            "warm pale sandstone arches and sun-dappled limestone paving",
            "clean cream stucco arches and muted terracotta courtyard tiles",
            "cool architectural concrete arches and smooth brushed stone floor",
        ),
        default_pitch_deg=-2.0,
        default_yaw_deg=12.0,
    ),
    GeometricArchetypeSpec(
        name="window_bay_frame",
        scene_description="a bright modern studio interior with a thick architectural rear wall pierced by tall recessed rectangular window bays, a flat stone sill ledge, and soft overcast sky outside",
        material_variants=(
            "matte off-white plaster wall with slim black aluminum mullions and oak floor",
            "warm pale gray concrete wall with deep limestone sills and terrazzo floor",
            "soft cream stucco wall with brushed bronze window frames and pale wood floor",
        ),
        default_pitch_deg=-3.0,
        default_yaw_deg=-8.0,
    ),
    GeometricArchetypeSpec(
        name="courtyard_terrace",
        scene_description="an open elevated architectural courtyard terrace with a flat paved plaza deck, a clean waist-high angled concrete parapet wall, and staggered minimalist geometric building volumes beyond under a soft sky",
        material_variants=(
            "pale travertine terrace paving and warm sunlit stucco parapet wall",
            "smooth gray architectural concrete deck and crisp minimalist limestone backdrop blocks",
            "weathered pale granite terrace slabs and muted warm-gray modernist walls",
        ),
        default_pitch_deg=-4.0,
        default_yaw_deg=-14.0,
    ),
    GeometricArchetypeSpec(
        name="minimal_plinth_blocks",
        scene_description="a minimalist architectural sculpture space containing clean stepped rectangular stone plinth blocks, a tall cylindrical column, and an angled studio partition wall on a seamless level floor",
        material_variants=(
            "honed cream travertine geometric blocks and warm matte plaster walls",
            "pale architectural concrete geometric volumes and soft neutral gray floor",
            "warm pale sandstone plinths and off-white gallery walls",
        ),
        default_pitch_deg=-5.0,
        default_yaw_deg=14.0,
    ),
    GeometricArchetypeSpec(
        name="table_and_wall",
        scene_description="a clean architectural studio room featuring a solid flat horizontal wooden table surface in the foreground-midground in front of a smooth angled room wall and calm natural daylight",
        material_variants=(
            "warm natural oak tabletop in front of a matte cream plaster wall",
            "smooth walnut timber table in front of a pale warm-gray concrete wall",
            "pale birch studio table in front of a soft sage-tinted plaster wall",
        ),
        default_pitch_deg=-10.0,
        default_yaw_deg=8.0,
    ),
)

ARCHETYPE_BY_NAME: Dict[str, GeometricArchetypeSpec] = {a.name: a for a in GEOMETRIC_ARCHETYPES}


@dataclass
class GeometricSceneResult:
    archetype: str
    pitch_deg: float
    yaw_deg: float
    horizon_y_norm: float
    depth_f32: np.ndarray        # [H, W] float32 in [0, 1], near=1.0, far=0.0
    depth_u8: np.ndarray         # [H, W] uint8 [0, 255]
    normals_u8: np.ndarray       # [H, W, 3] uint8 camera-space RGB normals
    scene_description: str
    camera_angle_desc: str


def _camera_rays(
    height: int,
    width: int,
    fov_deg: float,
    pitch_deg: float,
    yaw_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world-space unit rays (H, W, 3) and camera-to-world rotation matrix R (3, 3).

    World coordinates: +X right, +Y up, +Z forward.
    Camera looks along +Z before pitch/yaw rotations.
    """
    aspect = width / float(height)
    tan_half = math.tan(math.radians(fov_deg * 0.5))

    u = (np.linspace(0.5 / width, 1.0 - 0.5 / width, width, dtype=np.float32) * 2.0 - 1.0) * aspect * tan_half
    v = (1.0 - np.linspace(0.5 / height, 1.0 - 0.5 / height, height, dtype=np.float32) * 2.0) * tan_half
    uu, vv = np.meshgrid(u, v)

    rays_cam = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
    rays_cam /= np.linalg.norm(rays_cam, axis=-1, keepdims=True) + 1e-8

    # Pitch around X (negative pitch looks downward -Y), Yaw around Y (positive yaw turns right +X)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot = ry @ rx  # camera-to-world

    rays_world = rays_cam @ rot.T
    return rays_world, rot


def _hit_plane(
    ro: np.ndarray,
    rd: np.ndarray,
    p0: np.ndarray,
    normal: np.ndarray,
    t_best: np.ndarray,
    n_best: np.ndarray,
    bounds_fn=None,
) -> None:
    """Intersect rays with an oriented or bounded plane, updating t_best and n_best in place."""
    n = normal.astype(np.float32)
    n = n / (np.linalg.norm(n) + 1e-8)
    denom = np.einsum("hwc,c->hw", rd, n)
    valid = np.abs(denom) > 1e-5
    num = float(np.dot(p0 - ro, n))
    t = np.where(valid, num / np.where(valid, denom, 1.0), np.inf)
    hit = valid & (t > 0.05) & (t < t_best)
    if bounds_fn is not None and hit.any():
        t_safe = np.where(hit, t, 0.0)
        pts = ro[None, None, :] + rd * t_safe[..., None]
        hit = hit & bounds_fn(pts)
    if hit.any():
        # Flip normal to face incoming ray for camera-space shading
        orient = np.where(denom < 0.0, 1.0, -1.0)[..., None]
        n_oriented = n[None, None, :] * orient
        t_best[hit] = t[hit]
        n_best[hit] = n_oriented[hit]


def _hit_box(
    ro: np.ndarray,
    rd: np.ndarray,
    bmin: Tuple[float, float, float],
    bmax: Tuple[float, float, float],
    t_best: np.ndarray,
    n_best: np.ndarray,
) -> None:
    """Slab-method ray-AABB intersection updating t_best and n_best in place."""
    bmin_a = np.array(bmin, dtype=np.float32)
    bmax_a = np.array(bmax, dtype=np.float32)
    inv = np.where(np.abs(rd) > 1e-6, 1.0 / np.where(np.abs(rd) > 1e-6, rd, 1.0), 1e12)
    t0 = (bmin_a - ro) * inv
    t1 = (bmax_a - ro) * inv
    tmin_v = np.minimum(t0, t1)
    tmax_v = np.maximum(t0, t1)

    t_enter = np.max(tmin_v, axis=-1)
    t_exit = np.min(tmax_v, axis=-1)
    hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter > 0.05) & (t_enter < t_best)
    if not hit.any():
        return

    axis = np.argmax(tmin_v, axis=-1)
    normals = np.zeros_like(rd)
    for ax in range(3):
        m = hit & (axis == ax)
        if m.any():
            normals[m, ax] = np.where(rd[m, ax] > 0, -1.0, 1.0)
    t_best[hit] = t_enter[hit]
    n_best[hit] = normals[hit]


def _hit_cylinder_y(
    ro: np.ndarray,
    rd: np.ndarray,
    cx: float,
    cz: float,
    radius: float,
    y_min: float,
    y_max: float,
    t_best: np.ndarray,
    n_best: np.ndarray,
) -> None:
    """Intersect rays with a vertical cylinder centered at (cx, cz)."""
    ox = ro[0] - cx
    oz = ro[2] - cz
    dx = rd[..., 0]
    dz = rd[..., 2]
    a = dx * dx + dz * dz
    b = 2.0 * (ox * dx + oz * dz)
    c = ox * ox + oz * oz - radius * radius
    disc = b * b - 4.0 * a * c
    valid = (disc >= 0.0) & (a > 1e-6)
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    t = np.where(valid, (-b - sqrt_d) / np.where(valid, 2.0 * a, 1.0), np.inf)
    t_safe = np.where(valid, t, 0.0)
    y_hit = ro[1] + rd[..., 1] * t_safe
    hit = valid & (t > 0.05) & (t < t_best) & (y_hit >= y_min) & (y_hit <= y_max)
    if hit.any():
        px = ro[0] + dx[hit] * t[hit] - cx
        pz = ro[2] + dz[hit] * t[hit] - cz
        nn = np.stack([px, np.zeros_like(px), pz], axis=-1)
        nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-8
        t_best[hit] = t[hit]
        n_best[hit] = nn


def describe_camera_angle(pitch_deg: float, yaw_deg: float) -> str:
    if pitch_deg <= -8.0:
        pitch_str = "a gentle high-angle downward camera tilt"
    elif pitch_deg >= 5.0:
        pitch_str = "a subtle low-angle upward camera perspective"
    else:
        pitch_str = "a natural eye-level architectural horizon"

    if yaw_deg >= 12.0:
        yaw_str = "angled noticeably toward the right vanishing point"
    elif yaw_deg <= -12.0:
        yaw_str = "angled noticeably toward the left vanishing point"
    elif abs(yaw_deg) >= 4.0:
        yaw_str = f"slightly off-center ({'right' if yaw_deg > 0 else 'left'} perspective shift)"
    else:
        yaw_str = "centered symmetric one-point perspective"

    return f"{pitch_str} with {yaw_str}"


def render_geometric_background(
    height: int,
    width: int,
    archetype: str,
    pitch_deg: float | None = None,
    yaw_deg: float | None = None,
    fov_deg: float = 52.0,
    camera_height: float = 1.45,
    material_idx: int = 0,
    near_m: float = 1.0,
    far_m: float = 18.0,
) -> GeometricSceneResult:
    """Raycast a crisp, physically grounded 3D geometric background depth & normal map."""
    if archetype not in ARCHETYPE_BY_NAME:
        raise ValueError(f"Unknown geometric archetype {archetype!r}; choose from {sorted(ARCHETYPE_BY_NAME)}")
    spec = ARCHETYPE_BY_NAME[archetype]
    pitch = spec.default_pitch_deg if pitch_deg is None else float(pitch_deg)
    yaw = spec.default_yaw_deg if yaw_deg is None else float(yaw_deg)

    ro = np.array([0.0, float(camera_height), 0.0], dtype=np.float32)
    rd, rot = _camera_rays(height, width, fov_deg=fov_deg, pitch_deg=pitch, yaw_deg=yaw)

    t_best = np.full((height, width), float(far_m), dtype=np.float32)
    n_best = np.zeros((height, width, 3), dtype=np.float32)
    n_best[..., 2] = -1.0  # default far-plane normal facing camera

    # Base ground floor plane y = 0 (present in all scenes)
    _hit_plane(ro, rd, np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32), t_best, n_best)

    if archetype == "corridor_vanishing":
        # Corridor width = 3.6m, height = 3.2m, length = 14m, far wall with recessed doorway + ceiling ribs
        _hit_plane(ro, rd, np.array([0.0, 3.2, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([-1.8, 0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([1.8, 0.0, 0.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        # Far wall at z = 12.5 with doorway opening |x| < 0.75, y < 2.35
        _hit_plane(
            ro, rd,
            np.array([0.0, 0.0, 12.5], dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
            t_best, n_best,
            bounds_fn=lambda pts: ~((np.abs(pts[..., 0]) < 0.75) & (pts[..., 1] < 2.35)),
        )
        # Recessed ceiling cross-beams & side pilasters for strong depth rhythm
        for z_rib in (4.5, 7.5, 10.5):
            _hit_box(ro, rd, (-1.8, 2.85, z_rib - 0.18), (1.8, 3.2, z_rib + 0.18), t_best, n_best)
            _hit_box(ro, rd, (-1.8, 0.0, z_rib - 0.16), (-1.58, 3.2, z_rib + 0.16), t_best, n_best)
            _hit_box(ro, rd, (1.58, 0.0, z_rib - 0.16), (1.8, 3.2, z_rib + 0.16), t_best, n_best)

    elif archetype == "angled_corner_room":
        # Interior concave room corner at (x_c, z_c) = (0.6, 8.2): walls converge into the corner and sweep closer to left/right
        corner = np.array([0.6, 0.0, 8.2], dtype=np.float32)
        n_left = np.array([0.78, 0.0, -0.625], dtype=np.float32)   # left wall faces right & toward camera
        n_right = np.array([-0.78, 0.0, -0.625], dtype=np.float32) # right wall faces left & toward camera
        _hit_plane(ro, rd, corner, n_left, t_best, n_best, bounds_fn=lambda pts: pts[..., 0] <= corner[0] + 0.02)
        _hit_plane(ro, rd, corner, n_right, t_best, n_best, bounds_fn=lambda pts: pts[..., 0] >= corner[0] - 0.02)
        _hit_plane(ro, rd, np.array([0.0, 3.2, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32), t_best, n_best)
        # Architectural vertical pilaster & low gallery bench along left wall for extra depth cue
        _hit_box(ro, rd, (-2.6, 0.0, 3.8), (-2.1, 3.2, 4.35), t_best, n_best)
        _hit_box(ro, rd, (1.6, 0.0, 4.2), (2.7, 0.55, 5.2), t_best, n_best)

    elif archetype == "staircase_steps":
        # Flat foreground landing up to z=3.8, then 8 crisp rising steps behind subject + flanking parapet walls
        for s in range(8):
            z0 = 3.8 + s * 0.42
            y_top = (s + 1) * 0.22
            _hit_box(ro, rd, (-2.6, 0.0, z0), (2.6, y_top, z0 + 0.44), t_best, n_best)
        # Top upper landing & rear wall
        _hit_box(ro, rd, (-2.6, 0.0, 7.16), (2.6, 1.76, 11.0), t_best, n_best)
        _hit_plane(ro, rd, np.array([0.0, 0.0, 10.5], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32), t_best, n_best)
        # Left & right stair walls
        _hit_box(ro, rd, (-3.1, 0.0, 2.5), (-2.55, 3.8, 11.0), t_best, n_best)
        _hit_box(ro, rd, (2.55, 0.0, 2.5), (3.1, 3.8, 11.0), t_best, n_best)

    elif archetype == "archway_colonnade":
        # Back gallery wall + series of arched colonnade walls at z=4.5, 7.5, 10.5
        _hit_plane(ro, rd, np.array([0.0, 3.6, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([-3.0, 0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([3.0, 0.0, 0.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([0.0, 0.0, 14.0], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32), t_best, n_best)

        def _arch_solid(pts: np.ndarray) -> np.ndarray:
            x = pts[..., 0]
            y = pts[..., 1]
            # Arch opening: |x| < 1.35 and (y < 1.8 or circle centered at (0, 1.8) r=1.35)
            in_rect = (np.abs(x) < 1.35) & (y < 1.8)
            in_semi = (y >= 1.8) & ((x * x + (y - 1.8) ** 2) < 1.35 ** 2)
            return ~(in_rect | in_semi)

        for z_arch in (4.8, 8.2, 11.6):
            _hit_plane(
                ro, rd,
                np.array([0.0, 0.0, z_arch], dtype=np.float32),
                np.array([0.0, 0.0, -1.0], dtype=np.float32),
                t_best, n_best,
                bounds_fn=_arch_solid,
            )
            _hit_box(ro, rd, (-3.0, 0.0, z_arch - 0.15), (-1.35, 3.6, z_arch + 0.35), t_best, n_best)
            _hit_box(ro, rd, (1.35, 0.0, z_arch - 0.15), (3.0, 3.6, z_arch + 0.35), t_best, n_best)

    elif archetype == "window_bay_frame":
        # Thick rear wall at z=5.2 with two tall recessed window openings + flat sill ledge
        _hit_plane(ro, rd, np.array([0.0, 3.5, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([-3.2, 0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([3.2, 0.0, 0.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)

        def _window_wall_solid(pts: np.ndarray) -> np.ndarray:
            x = pts[..., 0]
            y = pts[..., 1]
            win_center = (np.abs(x) < 1.05) & (y > 0.85) & (y < 2.85)
            win_left = (x > -2.65) & (x < -1.35) & (y > 0.85) & (y < 2.85)
            win_right = (x > 1.35) & (x < 2.65) & (y > 0.85) & (y < 2.85)
            return ~(win_center | win_left | win_right)

        _hit_plane(
            ro, rd,
            np.array([0.0, 0.0, 5.2], dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
            t_best, n_best,
            bounds_fn=_window_wall_solid,
        )
        # Flat stone windowsill ledge protruding slightly forward
        _hit_box(ro, rd, (-3.2, 0.72, 4.95), (3.2, 0.86, 5.75), t_best, n_best)
        # Window jamb vertical piers
        _hit_box(ro, rd, (-1.35, 0.85, 5.2), (-1.05, 2.85, 5.75), t_best, n_best)
        _hit_box(ro, rd, (1.05, 0.85, 5.2), (1.35, 2.85, 5.75), t_best, n_best)

    elif archetype == "courtyard_terrace":
        # Waist-high perimeter stone parapet wall at z=4.6 + distant stepped modernist architectural blocks + open sky
        _hit_box(ro, rd, (-6.0, 0.0, 4.6), (6.0, 1.05, 5.05), t_best, n_best)
        # Left pergola / wing wall
        _hit_box(ro, rd, (-4.2, 0.0, 3.0), (-2.6, 3.4, 5.1), t_best, n_best)
        # Staggered distant architectural volumes beyond parapet
        _hit_box(ro, rd, (-5.5, 0.0, 9.5), (-1.2, 4.6, 12.5), t_best, n_best)
        _hit_box(ro, rd, (1.4, 0.0, 8.8), (5.5, 3.8, 12.0), t_best, n_best)
        _hit_box(ro, rd, (-1.6, 0.0, 12.8), (2.2, 5.2, 15.0), t_best, n_best)

    elif archetype == "minimal_plinth_blocks":
        # Gallery walls + stepped rectangular plinth blocks + cylindrical architectural pillar
        _hit_plane(ro, rd, np.array([0.0, 0.0, 8.8], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([-3.6, 0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro, rd, np.array([3.6, 0.0, 0.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)
        # Foreground-midground central plinth / stepped cubes
        _hit_box(ro, rd, (-0.85, 0.0, 3.2), (0.85, 0.92, 4.4), t_best, n_best)
        _hit_box(ro, rd, (-2.5, 0.0, 4.8), (-1.1, 1.55, 6.2), t_best, n_best)
        _hit_box(ro, rd, (1.35, 0.0, 5.4), (2.7, 2.20, 6.6), t_best, n_best)
        _hit_cylinder_y(ro, rd, cx=1.75, cz=4.1, radius=0.38, y_min=0.0, y_max=4.0, t_best=t_best, n_best=n_best)

    elif archetype == "table_and_wall":
        # Wide foreground-midground tabletop spanning lower-middle frame (y_norm ~ 0.56-0.96) + rear studio wall & side corner
        ro_table = np.array([0.0, 1.32, 0.0], dtype=np.float32)
        t_best.fill(float(far_m))
        n_best[..., 0] = 0.0
        n_best[..., 1] = 0.0
        n_best[..., 2] = -1.0
        _hit_plane(ro_table, rd, np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32), t_best, n_best)
        _hit_box(ro_table, rd, (-1.85, 0.82, 1.10), (1.85, 0.94, 2.75), t_best, n_best)
        # Table legs
        _hit_box(ro_table, rd, (-1.55, 0.0, 1.25), (-1.42, 0.82, 1.38), t_best, n_best)
        _hit_box(ro_table, rd, (1.42, 0.0, 1.25), (1.55, 0.82, 1.38), t_best, n_best)
        _hit_box(ro_table, rd, (-1.55, 0.0, 2.50), (-1.42, 0.82, 2.63), t_best, n_best)
        _hit_box(ro_table, rd, (1.42, 0.0, 2.50), (1.55, 0.82, 2.63), t_best, n_best)
        # Rear architectural wall & subtle side window wall
        _hit_plane(ro_table, rd, np.array([0.0, 0.0, 4.9], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32), t_best, n_best)
        _hit_plane(ro_table, rd, np.array([-2.3, 0.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32), t_best, n_best)

    # Convert metric ray distance t_best -> inverse disparity normalized to full Depth-Anything-V2 contrast [0.02, 0.92]
    t_clamped = np.clip(t_best, near_m, far_m)
    inv_d = 1.0 / t_clamped
    lo = float(np.percentile(inv_d, 1))
    hi = float(np.percentile(inv_d, 99))
    if hi - lo > 1e-6:
        disp = 0.02 + 0.90 * np.clip((inv_d - lo) / (hi - lo), 0.0, 1.0)
    else:
        disp = np.full_like(inv_d, 0.45)
    # Keep infinite/far sky strictly dark (0.02)
    disp = np.where(t_best >= far_m - 1e-3, 0.02, disp)
    depth_f32 = np.clip(disp, 0.0, 1.0).astype(np.float32)
    depth_u8 = np.clip(np.round(depth_f32 * 255.0), 0, 255).astype(np.uint8)

    # Camera-space normals in [0, 255]
    n_cam = n_best @ rot
    n_cam /= np.linalg.norm(n_cam, axis=-1, keepdims=True) + 1e-8
    normals_u8 = np.clip(np.round((n_cam * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # Estimate screen-space horizon y_norm for the given pitch
    tan_half = math.tan(math.radians(fov_deg * 0.5))
    horizon_v = -math.tan(math.radians(pitch)) / max(1e-5, tan_half)
    horizon_y_norm = float(np.clip(0.5 * (1.0 - horizon_v), 0.1, 0.9))

    mat = spec.material_variants[material_idx % len(spec.material_variants)]
    full_desc = f"{spec.scene_description}, finished in {mat}"
    angle_desc = describe_camera_angle(pitch, yaw)

    return GeometricSceneResult(
        archetype=archetype,
        pitch_deg=pitch,
        yaw_deg=yaw,
        horizon_y_norm=horizon_y_norm,
        depth_f32=depth_f32,
        depth_u8=depth_u8,
        normals_u8=normals_u8,
        scene_description=full_desc,
        camera_angle_desc=angle_desc,
    )


def compose_fg_bg_depth(
    fg_depth_f32: np.ndarray,
    fg_mask_f32: np.ndarray,
    bg_depth_f32: np.ndarray,
    ground_y_norm: float,
) -> np.ndarray:
    """Fuse foreground figure depth seamlessly onto a geometric background depth map.

    Aligns the foreground's foot/base depth to the geometric floor depth at `ground_y_norm`
    while ensuring the foreground subject always sits coherently in front of rear walls.
    Returns float32 [H, W] in [0, 1] (near=bright, far=dark).
    """
    h, w = bg_depth_f32.shape
    mask = np.clip(fg_mask_f32, 0.0, 1.0).astype(np.float32)
    fg_bool = mask >= 0.5

    # Compress background depth gently into [0.05, 0.72] so foreground has clear near headroom
    bg_min, bg_max = float(bg_depth_f32.min()), float(bg_depth_f32.max())
    if bg_max - bg_min > 1e-4:
        bg_norm = 0.05 + 0.67 * ((bg_depth_f32 - bg_min) / (bg_max - bg_min))
    else:
        bg_norm = np.full_like(bg_depth_f32, 0.35)

    if not fg_bool.any():
        return np.clip(bg_norm, 0.0, 1.0).astype(np.float32)

    # Read floor plane depth at the subject's ground contact row
    gy = int(np.clip(round(ground_y_norm * (h - 1)), 0, h - 1))
    floor_anchor = float(np.median(bg_norm[max(0, gy - 4) : min(h, gy + 5), :]))
    fg_floor_base = float(np.clip(max(floor_anchor + 0.04, 0.64), 0.64, 0.80))
    fg_top_cap = float(min(0.96, fg_floor_base + 0.24))

    fg_vals = fg_depth_f32[fg_bool]
    p5, p95 = float(np.percentile(fg_vals, 5)), float(np.percentile(fg_vals, 95))
    if p95 - p5 > 1e-4:
        fg_scaled = fg_floor_base + (fg_top_cap - fg_floor_base) * np.clip((fg_depth_f32 - p5) / (p95 - p5), 0.0, 1.0)
    else:
        fg_scaled = np.full_like(fg_depth_f32, 0.5 * (fg_floor_base + fg_top_cap))

    comp = fg_scaled * mask + bg_norm * (1.0 - mask)
    return np.clip(comp, 0.0, 1.0).astype(np.float32)


def compute_depth_alignment_metrics(
    pred_depth: np.ndarray,
    target_depth: np.ndarray,
    eval_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute Pearson r, Spearman rank rho, and scale-invariant RMSE inside `eval_mask`."""
    m = (eval_mask[..., 0] if eval_mask.ndim == 3 else eval_mask) > 0.5
    if int(m.sum()) < 32:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "si_rmse": 1.0}

    p = pred_depth[m].astype(np.float64)
    t = target_depth[m].astype(np.float64)

    p_std = p.std()
    t_std = t.std()
    if p_std < 1e-8 or t_std < 1e-8:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "si_rmse": 1.0}

    pearson = float(np.corrcoef(p, t)[0, 1])

    # Fast rank correlation on deterministic stride subsample if large
    step = max(1, len(p) // 8192)
    ps, ts = p[::step], t[::step]
    pr = np.argsort(np.argsort(ps)).astype(np.float64)
    tr = np.argsort(np.argsort(ts)).astype(np.float64)
    spearman = float(np.corrcoef(pr, tr)[0, 1])

    # Affine-aligned RMSE in [0, 1] space
    p_n = (p - p.min()) / max(1e-8, p.max() - p.min())
    t_n = (t - t.min()) / max(1e-8, t.max() - t.min())
    a, b = np.polyfit(p_n, t_n, 1)
    si_rmse = float(np.sqrt(np.mean((a * p_n + b - t_n) ** 2)))

    return {
        "pearson_r": round(pearson, 4),
        "spearman_rho": round(spearman, 4),
        "si_rmse": round(si_rmse, 4),
    }
