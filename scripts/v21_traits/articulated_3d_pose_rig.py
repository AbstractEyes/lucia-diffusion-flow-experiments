#!/usr/bin/env python3
"""Parametric 3D Articulated Humanoid Pose Rig & Qwen Weakspot Gap-Filler (100% Apache-2.0).

Pure-Python/NumPy analytical ray-capsule + ray-ellipsoid 3D mannequin renderer (zero Blender,
zero non-commercial meshes, zero SMPL/MANO dependencies). Renders synchronized:
  1. Shaded neutral-clay 3D articulated artist mannequin RGB (`mannequin_rgb`)
  2. Normalized foreground-only 3D metric depth map (`depth_rgb`, for `Qwen-Image-2512-Fun-Controlnet-Union`
     or `Qwen/Qwen-Image-Edit-2511`, both `Apache-2.0`)
  3. Crisp binary foreground silhouette mask (`mask_u8`)
  4. Exact 17-joint 3D world coordinates (`joints_3d`), 2D projected coordinates (`joints_2d`),
     and camera extrinsics/intrinsics (`azimuth_deg`, `elevation_deg`, `roll_deg`, `distance`, `fov_deg`)

Maps all 18 geometric buckets from `mine_cc0_skeleton_buckets.py` directly to diverse parametric
3D articulation recipes + randomized camera orbit perturbations + deficit-driven job planning
from `v21_megalith_cc0_skeleton_poses/{_DONE.json,_PROGRESS.json}`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


# --------------------------------------------------------------------------- Exact Negative Guardrail (No Bandaids / Wraps / 6 Fingers!)

QWEN_3D_CLEAN_NEGATIVE = (
    "plastic mannequin, wooden doll, grey clay figure, bald dummy, joint spheres, robotic seams, "
    "bandage, bandaid, adhesive bandage, finger wrap, taped fingers, wrist wrap, gauze, cast, sling, "
    "extra fingers, six fingers, seven fingers, missing fingers, fused fingers, melted fingers, deformed hands, "
    "extra limbs, extra legs, extra arms, detached limbs, twisted knees, headless, "
    "low resolution, blurry, watermark, text, cluttered background"
)

SKELETON_BUCKET_WEIGHTS: Dict[str, float] = {
    "arm_one_raised": 0.065,
    "arm_both_raised": 0.055,
    "arm_wide_horizontal": 0.065,
    "arm_forward_or_reaching": 0.060,
    "arm_behind_head_or_akimbo": 0.055,
    "arm_crossed_or_asymmetric": 0.050,
    "leg_crouch_squat": 0.065,
    "leg_kneeling_lunge": 0.060,
    "leg_seated_floor_or_cross": 0.065,
    "leg_seated_chair_action": 0.055,
    "leg_stride_run_wide": 0.060,
    "leg_reclining_lying": 0.055,
    "leg_bending_twisting": 0.050,
    "view_back_or_ots": 0.060,
    "view_profile_90": 0.055,
    "view_three_quarter_dynamic": 0.045,
    "view_high_angle_or_topdown": 0.040,
    "view_low_angle_fullbody": 0.040,
}


# --------------------------------------------------------------------------- Forward Kinematics (17-Joint 3D Humanoid Skeleton)

JOINT_NAMES: Tuple[str, ...] = (
    "pelvis", "spine_mid", "chest", "neck", "head",
    "l_shoulder", "l_elbow", "l_wrist",
    "r_shoulder", "r_elbow", "r_wrist",
    "l_hip", "l_knee", "l_ankle",
    "r_hip", "r_knee", "r_ankle",
)

# (parent_idx, child_idx, capsule_radius_m, color_tint)
LIMB_SEGMENTS: Tuple[Tuple[int, int, float, Tuple[float, float, float]], ...] = (
    (0, 1, 0.115, (0.76, 0.75, 0.73)),  # pelvis -> spine
    (1, 2, 0.125, (0.78, 0.77, 0.75)),  # spine -> chest
    (2, 3, 0.055, (0.75, 0.74, 0.72)),  # neck
    # Arms (subtle left/right warmth tint helps Qwen disambiguate left vs right in crossing poses!)
    (5, 6, 0.044, (0.80, 0.76, 0.73)),  # L upper arm
    (6, 7, 0.036, (0.82, 0.77, 0.74)),  # L forearm
    (8, 9, 0.044, (0.73, 0.76, 0.80)),  # R upper arm
    (9, 10, 0.036, (0.74, 0.77, 0.82)), # R forearm
    # Legs
    (11, 12, 0.068, (0.79, 0.75, 0.72)), # L thigh
    (12, 13, 0.048, (0.80, 0.76, 0.73)), # L shin
    (14, 15, 0.068, (0.72, 0.75, 0.79)), # R thigh
    (15, 16, 0.048, (0.73, 0.76, 0.80)), # R shin
)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def _euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    return _rot_y(ry) @ _rot_x(rx) @ _rot_z(rz)


@dataclass
class PoseRigParams:
    """Parametric humanoid pose + camera specification (Y-up, +Z facing forward toward camera at azim=0)."""
    # Root torso orientation (pitch forward+, yaw left+, roll tilt-right+)
    pelvis_pitch: float = 0.0
    pelvis_yaw: float = 0.0
    pelvis_roll: float = 0.0
    spine_pitch: float = 0.0
    spine_yaw: float = 0.0
    spine_roll: float = 0.0
    head_pitch: float = 0.0
    head_yaw: float = 0.0

    # Arms: (pitch forward+, abduct out+, roll) for shoulder; elbow_bend (0=straight, 130=bent forward)
    l_sh: Tuple[float, float, float] = (0.0, 10.0, 0.0)
    l_el_bend: float = 12.0
    r_sh: Tuple[float, float, float] = (0.0, 10.0, 0.0)
    r_el_bend: float = 12.0

    # Legs: (flex_forward+, abduct_out+, yaw_out+) for hip; knee_bend (0=straight, 135=deep squat)
    l_hip: Tuple[float, float, float] = (0.0, 4.0, 0.0)
    l_knee_bend: float = 4.0
    r_hip: Tuple[float, float, float] = (0.0, 4.0, 0.0)
    r_knee_bend: float = 4.0

    # Camera orbit around skeleton center (azim=0 front, 90 right profile, 180 back; elev>0 looking down, <0 low-angle)
    cam_azim_deg: float = 0.0
    cam_elev_deg: float = 4.0
    cam_roll_deg: float = 0.0
    cam_dist_m: float = 3.1
    cam_fov_deg: float = 42.0
    target_y_offset: float = 0.0


def build_skeleton_3d(p: PoseRigParams) -> Dict[str, np.ndarray]:
    """Compute exact 3D joint positions (meters, Y-up, +Z facing front)."""
    r_pelvis = _euler_xyz(p.pelvis_pitch, p.pelvis_yaw, p.pelvis_roll)
    r_spine = r_pelvis @ _euler_xyz(p.spine_pitch, p.spine_yaw, p.spine_roll)
    r_head = r_spine @ _euler_xyz(p.head_pitch, p.head_yaw, 0.0)

    pelvis = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    spine_mid = pelvis + r_pelvis @ np.array([0.0, 0.22, 0.0], dtype=np.float32)
    chest = spine_mid + r_spine @ np.array([0.0, 0.24, 0.0], dtype=np.float32)
    neck = chest + r_spine @ np.array([0.0, 0.11, 0.0], dtype=np.float32)
    head = neck + r_head @ np.array([0.0, 0.14, 0.0], dtype=np.float32)

    # Shoulders (+X is character's left, -X is character's right so front view has L on right? Wait:
    # From +Z looking at origin with Y-up: right of image is -X, left of image is +X.
    # Character facing +Z: character's LEFT is +X, character's RIGHT is -X! Matches MediaPipe front view!)
    l_sh = chest + r_spine @ np.array([+0.19, 0.03, 0.0], dtype=np.float32)
    r_sh = chest + r_spine @ np.array([-0.19, 0.03, 0.0], dtype=np.float32)

    # Arm FK: default arm hangs straight down (0, -1, 0)
    # Pitch > 0 lifts arm FORWARD (+Z) and then UP (+Y) at 180 deg: rot_x(-pitch) maps (0,-1,0) -> (0, -cos, +sin)
    # Abduct > 0 lifts arm OUTWARD (+X for left, -X for right)
    def _arm_fk(sh_pos: np.ndarray, sh_ang: Tuple[float, float, float], el_bend: float, side: float) -> Tuple[np.ndarray, np.ndarray]:
        pitch, abduct, twist = sh_ang
        # pitch lifts forward (+Z -> +Y), abduct lifts outward (+side*X), twist rolls forearm inward (+)/outward (-)
        r_upper = r_spine @ _rot_x(-pitch) @ _rot_z(side * abduct) @ _rot_y(side * twist)
        el_pos = sh_pos + r_upper @ np.array([0.0, -0.29, 0.0], dtype=np.float32)
        r_fore = r_upper @ _rot_x(-el_bend)
        wr_pos = el_pos + r_fore @ np.array([0.0, -0.27, 0.0], dtype=np.float32)
        return el_pos, wr_pos

    l_el, l_wr = _arm_fk(l_sh, p.l_sh, p.l_el_bend, +1.0)
    r_el, r_wr = _arm_fk(r_sh, p.r_sh, p.r_el_bend, -1.0)

    # Legs FK: default leg straight down (0, -1, 0)
    l_hip = pelvis + r_pelvis @ np.array([+0.105, -0.04, 0.0], dtype=np.float32)
    r_hip = pelvis + r_pelvis @ np.array([-0.105, -0.04, 0.0], dtype=np.float32)

    def _leg_fk(hip_pos: np.ndarray, hip_ang: Tuple[float, float, float], knee_bend: float, side: float) -> Tuple[np.ndarray, np.ndarray]:
        flex, abduct, yaw = hip_ang
        # flex > 0 lifts thigh forward (+Z), abduct opens outward, yaw > 0 rotates knee outward (lotus / cross-legged!)
        r_thigh = r_pelvis @ _rot_x(-flex) @ _rot_z(side * abduct) @ _rot_y(side * yaw)
        knee_pos = hip_pos + r_thigh @ np.array([0.0, -0.42, 0.0], dtype=np.float32)
        r_shin = r_thigh @ _rot_x(+knee_bend)
        ank_pos = knee_pos + r_shin @ np.array([0.0, -0.41, 0.0], dtype=np.float32)
        return knee_pos, ank_pos

    l_knee, l_ank = _leg_fk(l_hip, p.l_hip, p.l_knee_bend, +1.0)
    r_knee, r_ank = _leg_fk(r_hip, p.r_hip, p.r_knee_bend, -1.0)

    return {
        "pelvis": pelvis, "spine_mid": spine_mid, "chest": chest, "neck": neck, "head": head,
        "l_shoulder": l_sh, "l_elbow": l_el, "l_wrist": l_wr,
        "r_shoulder": r_sh, "r_elbow": r_el, "r_wrist": r_wr,
        "l_hip": l_hip, "l_knee": l_knee, "l_ankle": l_ank,
        "r_hip": r_hip, "r_knee": r_knee, "r_ankle": r_ank,
    }


# --------------------------------------------------------------------------- Analytical Vectorized Raytracer (RGB + Depth + Mask)

def _ray_capsule_hit(
    ro: np.ndarray, rd: np.ndarray, pa: np.ndarray, pb: np.ndarray, r: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytical ray-capsule intersection for vectorized rays `(N, 3)`. Returns `(t_hit, normal)`."""
    ba = pb - pa
    oa = ro - pa  # (3,)
    baba = float(np.dot(ba, ba))
    if baba < 1e-8:
        # Degenerate -> sphere
        return _ray_sphere_hit(ro, rd, pa, r)

    bard = rd @ ba  # (N,)
    baoa = float(np.dot(ba, oa))
    rdoa = rd @ oa  # (N,)
    oaoa = float(np.dot(oa, oa))

    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - r * r * baba
    h = b * b - a * c

    t = np.full(rd.shape[0], np.inf, dtype=np.float32)
    valid = (h >= 0.0) & (np.abs(a) > 1e-7)
    if np.any(valid):
        t_cyl = (-b[valid] - np.sqrt(np.maximum(0.0, h[valid]))) / a[valid]
        y = baoa + t_cyl * bard[valid]
        in_body = (t_cyl > 0.05) & (y > 0.0) & (y < baba)
        idx_v = np.nonzero(valid)[0][in_body]
        t[idx_v] = t_cyl[in_body]

    # Cap spheres at pa and pb
    for cap in (pa, pb):
        oc = ro - cap
        b_s = rd @ oc
        c_s = float(np.dot(oc, oc)) - r * r
        h_s = b_s * b_s - c_s
        ok_s = h_s >= 0.0
        if np.any(ok_s):
            t_s = -b_s[ok_s] - np.sqrt(np.maximum(0.0, h_s[ok_s]))
            better = (t_s > 0.05) & (t_s < t[ok_s])
            idx_s = np.nonzero(ok_s)[0][better]
            t[idx_s] = t_s[better]

    # Compute exact surface normal at hit points
    normals = np.zeros_like(rd)
    hit = np.isfinite(t)
    if np.any(hit):
        p_hit = ro[None, :] + rd[hit] * t[hit, None]
        p_a = p_hit - pa[None, :]
        proj = np.clip((p_a @ ba) / baba, 0.0, 1.0)
        closest = pa[None, :] + proj[:, None] * ba[None, :]
        n = p_hit - closest
        n_norm = np.linalg.norm(n, axis=-1, keepdims=True) + 1e-7
        normals[hit] = n / n_norm
    return t, normals


def _ray_sphere_hit(
    ro: np.ndarray, rd: np.ndarray, center: np.ndarray, r: float
) -> Tuple[np.ndarray, np.ndarray]:
    oc = ro - center
    b = rd @ oc
    c = float(np.dot(oc, oc)) - r * r
    h = b * b - c
    t = np.full(rd.shape[0], np.inf, dtype=np.float32)
    normals = np.zeros_like(rd)
    ok = h >= 0.0
    if np.any(ok):
        ts = -b[ok] - np.sqrt(np.maximum(0.0, h[ok]))
        good = ts > 0.05
        idx = np.nonzero(ok)[0][good]
        t[idx] = ts[good]
        p_hit = ro[None, :] + rd[idx] * t[idx, None]
        n = p_hit - center[None, :]
        normals[idx] = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-7)
    return t, normals


def render_pose_rig(
    params: PoseRigParams,
    width: int = 512,
    height: int = 512,
    bg_rgb: Tuple[int, int, int] = (232, 236, 242),
) -> Dict[str, Any]:
    """Render 3D articulated mannequin RGB, foreground depth, binary mask, and exact 2D/3D joints."""
    jmap = build_skeleton_3d(params)
    jarr = np.stack([jmap[k] for k in JOINT_NAMES], axis=0)  # (17, 3)

    # Center camera look-at on skeleton bounding midpoint
    center = 0.5 * (jarr.min(axis=0) + jarr.max(axis=0))
    center[1] += float(params.target_y_offset)

    # Camera position from azimuth & elevation
    az = math.radians(params.cam_azim_deg)
    el = math.radians(params.cam_elev_deg)
    d = float(params.cam_dist_m)
    ro = center + np.array([
        d * math.cos(el) * math.sin(az),
        d * math.sin(el),
        d * math.cos(el) * math.cos(az),
    ], dtype=np.float32)

    fwd = center - ro
    fwd = fwd / (float(np.linalg.norm(fwd)) + 1e-7)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(fwd, world_up))) > 0.98:
        world_up = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right = right / (float(np.linalg.norm(right)) + 1e-7)
    up = np.cross(right, fwd)

    if abs(params.cam_roll_deg) > 1e-3:
        rr = math.radians(params.cam_roll_deg)
        cr, sr = math.cos(rr), math.sin(rr)
        right, up = cr * right + sr * up, -sr * right + cr * up

    # Build camera rays
    aspect = float(width) / float(height)
    tan_h = math.tan(math.radians(params.cam_fov_deg) * 0.5)
    xs = (np.linspace(-1.0, 1.0, width, dtype=np.float32) * aspect * tan_h)
    ys = (np.linspace(1.0, -1.0, height, dtype=np.float32) * tan_h)
    gx, gy = np.meshgrid(xs, ys)
    rd = (
        fwd[None, None, :]
        + gx[:, :, None] * right[None, None, :]
        + gy[:, :, None] * up[None, None, :]
    ).reshape(-1, 3)
    rd = rd / (np.linalg.norm(rd, axis=-1, keepdims=True) + 1e-7)

    n_pix = width * height
    best_t = np.full(n_pix, np.inf, dtype=np.float32)
    best_n = np.zeros((n_pix, 3), dtype=np.float32)
    best_col = np.zeros((n_pix, 3), dtype=np.float32)

    def _merge(t_cur: np.ndarray, n_cur: np.ndarray, col: Tuple[float, float, float]) -> None:
        better = t_cur < best_t
        if np.any(better):
            best_t[better] = t_cur[better]
            best_n[better] = n_cur[better]
            best_col[better] = col

    # Torso & limb capsules
    for i0, i1, rad, col in LIMB_SEGMENTS:
        tc, nc = _ray_capsule_hit(ro, rd, jarr[i0], jarr[i1], rad)
        _merge(tc, nc, col)

    # Head sphere + subtle nose/brow orientation cue (lets Qwen immediately tell front vs back vs profile!)
    head_c = jmap["head"]
    th, nh = _ray_sphere_hit(ro, rd, head_c, 0.112)
    _merge(th, nh, (0.82, 0.80, 0.78))

    r_head_dir = _euler_xyz(params.pelvis_pitch, params.pelvis_yaw, params.pelvis_roll) @ _euler_xyz(params.spine_pitch, params.spine_yaw, params.spine_roll) @ _euler_xyz(params.head_pitch, params.head_yaw, 0.0)
    nose_c = head_c + r_head_dir @ np.array([0.0, -0.01, 0.115], dtype=np.float32)
    tn, nn = _ray_sphere_hit(ro, rd, nose_c, 0.024)
    _merge(tn, nn, (0.86, 0.83, 0.80))

    # Hands (paddle spheres at wrists) & feet (elongated forward capsules at ankles)
    for w_key, col in (("l_wrist", (0.84, 0.78, 0.74)), ("r_wrist", (0.74, 0.78, 0.84))):
        tw, nw = _ray_sphere_hit(ro, rd, jmap[w_key], 0.048)
        _merge(tw, nw, col)
    r_pel = _euler_xyz(params.pelvis_pitch, params.pelvis_yaw, params.pelvis_roll)
    foot_fwd = r_pel @ np.array([0.0, -0.03, 0.12], dtype=np.float32)
    for a_key, col in (("l_ankle", (0.76, 0.73, 0.70)), ("r_ankle", (0.70, 0.73, 0.76))):
        tf, nf = _ray_capsule_hit(ro, rd, jmap[a_key], jmap[a_key] + foot_fwd, 0.042)
        _merge(tf, nf, col)

    # Shade RGB with camera-relative 2-point studio key + fill light (prevents dark back-lit mannequin at 135..225 deg!)
    fg = np.isfinite(best_t)
    rgb = np.tile(np.array(bg_rgb, dtype=np.float32)[None, :] / 255.0, (n_pix, 1))
    if np.any(fg):
        cam_back = -fwd
        l_key = 0.72 * cam_back + 0.55 * up + 0.38 * right
        l_key /= (float(np.linalg.norm(l_key)) + 1e-7)
        l_fill = 0.52 * cam_back + 0.25 * up - 0.65 * right
        l_fill /= (float(np.linalg.norm(l_fill)) + 1e-7)
        nf = best_n[fg]
        diff = np.clip(nf @ l_key, 0.0, 1.0) * 0.66 + np.clip(nf @ l_fill, 0.0, 1.0) * 0.24 + 0.26
        # Soft rim highlight for crisp depth contour
        rim = np.power(np.clip(1.0 - np.abs(np.sum(nf * (-rd[fg]), axis=-1)), 0.0, 1.0), 2.5) * 0.14
        rgb[fg] = np.clip(best_col[fg] * diff[:, None] + rim[:, None], 0.0, 1.0)

    rgb_u8 = np.clip(np.round(rgb.reshape(height, width, 3) * 255.0), 0, 255).astype(np.uint8)
    mask_u8 = (fg.reshape(height, width).astype(np.uint8) * 255)

    # Foreground-only normalized inverse depth (bright = closer, 0 = background)
    depth_f32 = np.zeros(n_pix, dtype=np.float32)
    if np.any(fg):
        inv_d = 1.0 / np.maximum(0.1, best_t[fg])
        lo, hi = float(np.percentile(inv_d, 2)), float(np.percentile(inv_d, 98))
        if hi - lo > 1e-5:
            depth_f32[fg] = 0.28 + 0.68 * np.clip((inv_d - lo) / (hi - lo), 0.0, 1.0)
        else:
            depth_f32[fg] = 0.65
    depth_u8 = np.clip(np.round(depth_f32.reshape(height, width) * 255.0), 0, 255).astype(np.uint8)

    # Project 17 3D joints to 2D normalized [0, 1] image coordinates
    joints_2d: Dict[str, List[float]] = {}
    for k in JOINT_NAMES:
        v = jmap[k] - ro
        vz = float(np.dot(v, fwd))
        vx = float(np.dot(v, right)) / max(0.05, vz * aspect * tan_h)
        vy = float(np.dot(v, up)) / max(0.05, vz * tan_h)
        joints_2d[k] = [round(0.5 * (vx + 1.0), 4), round(0.5 * (1.0 - vy), 4), round(vz, 4)]

    return {
        "mannequin_rgb": Image.fromarray(rgb_u8, mode="RGB"),
        "depth_rgb": Image.fromarray(np.stack([depth_u8, depth_u8, depth_u8], axis=-1), mode="RGB"),
        "mask_u8": mask_u8,
        "joints_3d": {k: [round(float(x), 4) for x in jmap[k]] for k in JOINT_NAMES},
        "joints_2d": joints_2d,
        "camera": {
            "azimuth_deg": round(params.cam_azim_deg, 1),
            "elevation_deg": round(params.cam_elev_deg, 1),
            "roll_deg": round(params.cam_roll_deg, 1),
            "distance_m": round(params.cam_dist_m, 2),
            "fov_deg": round(params.cam_fov_deg, 1),
        },
    }


# --------------------------------------------------------------------------- 18-Bucket Parametric 3D Weakspot Generator

def sample_rig_for_bucket(bucket: str, rng: np.random.Generator) -> Tuple[PoseRigParams, str]:
    """Generate a diverse, physically valid 3D pose + camera rig matching any of the 18 geometric buckets."""
    jit = lambda lo, hi: float(rng.uniform(lo, hi))
    mirror = bool(rng.integers(0, 2) == 1)

    p = PoseRigParams(
        cam_azim_deg=jit(-28.0, 28.0),
        cam_elev_deg=jit(-6.0, 12.0),
        cam_dist_m=jit(2.85, 3.35),
        l_sh=(jit(-8, 12), jit(8, 18), jit(-10, 10)),
        r_sh=(jit(-8, 12), jit(8, 18), jit(-10, 10)),
        l_el_bend=jit(8, 22),
        r_el_bend=jit(8, 22),
        l_hip=(jit(-5, 8), jit(4, 10), jit(0, 8)),
        r_hip=(jit(-5, 8), jit(4, 10), jit(0, 8)),
        l_knee_bend=jit(3, 12),
        r_knee_bend=jit(3, 12),
    )

    if bucket == "arm_one_raised":
        # Strictly ONE arm reaching up / diagonal overhead, other arm resting/hip/down!
        up_arm = (jit(140, 175), jit(12, 35), jit(-15, 15))
        dn_arm = (jit(-10, 20), jit(8, 24), jit(-10, 10))
        if mirror:
            p.r_sh, p.r_el_bend = up_arm, jit(8, 35)
            p.l_sh, p.l_el_bend = dn_arm, jit(15, 55)
        else:
            p.l_sh, p.l_el_bend = up_arm, jit(8, 35)
            p.r_sh, p.r_el_bend = dn_arm, jit(15, 55)
        p.spine_roll = jit(-8, 8)
        desc = "reaching one single arm high upward while the opposite arm rests lower"
    elif bucket == "arm_both_raised":
        p.l_sh, p.l_el_bend = (jit(145, 178), jit(14, 34), jit(-10, 10)), jit(8, 32)
        p.r_sh, p.r_el_bend = (jit(145, 178), jit(14, 34), jit(-10, 10)), jit(8, 32)
        p.head_pitch = jit(-18, -5)
        desc = "reaching both arms high overhead with open five-fingered hands"
    elif bucket == "arm_wide_horizontal":
        p.l_sh, p.l_el_bend = (jit(-10, 25), jit(75, 105), jit(-10, 10)), jit(5, 22)
        p.r_sh, p.r_el_bend = (jit(-10, 25), jit(75, 105), jit(-10, 10)), jit(5, 22)
        p.l_hip = (jit(-5, 10), jit(12, 22), 8)
        p.r_hip = (jit(-5, 10), jit(12, 22), 8)
        desc = "arms extended wide horizontally outward for balance in an open stance"
    elif bucket == "arm_forward_or_reaching":
        reach = (jit(82, 108), jit(-6, 14), jit(-10, 10))
        if mirror:
            p.r_sh, p.r_el_bend = reach, jit(4, 18)
            p.l_sh, p.l_el_bend = (jit(-18, 12), jit(10, 25), 0), jit(20, 45)
        else:
            p.l_sh, p.l_el_bend = reach, jit(4, 18)
            p.r_sh, p.r_el_bend = (jit(-18, 12), jit(10, 25), 0), jit(20, 45)
        p.cam_azim_deg = jit(-22, 22)
        p.cam_dist_m = jit(2.45, 2.85)
        p.spine_pitch = jit(6, 14)
        desc = "extending one arm straight forward toward the viewer with foreshortened open hand"
    elif bucket == "arm_behind_head_or_akimbo":
        if rng.integers(0, 2) == 0:
            # Hands behind head: elbows lifted & flared, forearms folded inward behind head!
            p.l_sh, p.l_el_bend = (jit(10, 25), jit(125, 142), jit(62, 78)), jit(115, 132)
            p.r_sh, p.r_el_bend = (jit(10, 25), jit(125, 142), jit(62, 78)), jit(115, 132)
            desc = "standing relaxed with both hands raised behind the head and elbows flared outward"
        else:
            # Hands on hips (akimbo): elbows flared out ~45 deg, forearms tucked inward to waist!
            p.l_sh, p.l_el_bend = (jit(-5, 5), jit(42, 54), jit(-82, -68)), jit(92, 108)
            p.r_sh, p.r_el_bend = (jit(-5, 5), jit(42, 54), jit(-82, -68)), jit(92, 108)
            desc = "standing confidently with hands resting on hips and elbows angled outward"
    elif bucket == "arm_crossed_or_asymmetric":
        # Arms folded horizontally across chest via internal shoulder twist!
        p.l_sh, p.l_el_bend = (jit(22, 34), jit(10, 20), jit(-78, -64)), jit(102, 118)
        p.r_sh, p.r_el_bend = (jit(18, 30), jit(10, 20), jit(-78, -64)), jit(102, 118)
        desc = "standing with arms folded cleanly across the chest with distinct elbows and hands"
    elif bucket == "leg_crouch_squat":
        p.pelvis_pitch = jit(18, 30)
        p.spine_pitch = jit(10, 20)
        p.l_hip, p.l_knee_bend = (jit(100, 118), jit(14, 24), jit(10, 20)), jit(118, 134)
        p.r_hip, p.r_knee_bend = (jit(100, 118), jit(14, 24), jit(10, 20)), jit(118, 134)
        p.l_sh, p.l_el_bend = (jit(40, 62), jit(10, 22), 0), jit(35, 65)
        p.r_sh, p.r_el_bend = (jit(40, 62), jit(10, 22), 0), jit(35, 65)
        p.cam_azim_deg = jit(-45, 45)
        p.cam_dist_m = jit(2.55, 2.95)
        desc = "crouching low in a balanced full-body squat with both knees sharply bent"
    elif bucket == "leg_kneeling_lunge":
        # One knee forward bent ~90 deg, back knee dropped down
        front_leg = (jit(85, 102), jit(8, 16), jit(0, 10))
        back_leg = (jit(-18, 5), jit(4, 10), 0)
        if mirror:
            p.r_hip, p.r_knee_bend = front_leg, jit(86, 102)
            p.l_hip, p.l_knee_bend = back_leg, jit(92, 112)
        else:
            p.l_hip, p.l_knee_bend = front_leg, jit(86, 102)
            p.r_hip, p.r_knee_bend = back_leg, jit(92, 112)
        p.spine_pitch = jit(10, 24)
        p.l_sh, p.l_el_bend = (jit(30, 58), jit(10, 20), 0), jit(30, 60)
        p.r_sh, p.r_el_bend = (jit(30, 58), jit(10, 20), 0), jit(30, 60)
        p.cam_azim_deg = jit(-55, 55)
        desc = "kneeling down on one knee in a clear asymmetric lunge stance"
    elif bucket == "leg_seated_floor_or_cross":
        # True lotus / cross-legged: thighs flexed & externally rotated (+70 deg yaw) so bent shins tuck inward!
        p.l_hip, p.l_knee_bend = (jit(84, 96), jit(32, 46), jit(68, 82)), jit(118, 132)
        p.r_hip, p.r_knee_bend = (jit(80, 92), jit(32, 46), jit(68, 82)), jit(118, 132)
        p.l_sh, p.l_el_bend = (jit(22, 36), jit(14, 24), jit(-35, -20)), jit(45, 70)
        p.r_sh, p.r_el_bend = (jit(22, 36), jit(14, 24), jit(-35, -20)), jit(45, 70)
        p.cam_elev_deg = jit(10, 24)
        p.cam_dist_m = jit(2.45, 2.85)
        desc = "sitting comfortably cross-legged on the ground with coherent folded legs"
    elif bucket == "leg_seated_chair_action":
        p.l_hip, p.l_knee_bend = (jit(85, 98), jit(6, 16), jit(0, 8)), jit(86, 102)
        p.r_hip, p.r_knee_bend = (jit(85, 98), jit(6, 16), jit(0, 8)), jit(86, 102)
        p.l_sh, p.l_el_bend = (jit(30, 55), jit(8, 20), 0), jit(65, 95)
        p.r_sh, p.r_el_bend = (jit(20, 45), jit(8, 20), 0), jit(55, 85)
        p.cam_azim_deg = jit(-55, 55)
        desc = "seated upright on a bench or chair with knees bent at right angles"
    elif bucket == "leg_stride_run_wide":
        p.spine_pitch = jit(12, 24)
        p.l_hip, p.l_knee_bend = (jit(48, 72), jit(4, 12), 0), jit(28, 65)
        p.r_hip, p.r_knee_bend = (jit(-38, -20), jit(4, 12), 0), jit(42, 80)
        p.l_sh, p.l_el_bend = (jit(-35, -18), jit(10, 20), 0), jit(65, 95)
        p.r_sh, p.r_el_bend = (jit(42, 68), jit(10, 20), 0), jit(75, 105)
        p.cam_azim_deg = jit(45, 85) if mirror else jit(-85, -45)
        desc = "mid-stride running action with wide leg separation and natural opposite arm swing"
    elif bucket == "leg_reclining_lying":
        p.pelvis_roll = jit(62, 82) if not mirror else jit(-82, -62)
        p.spine_roll = jit(-18, -8) if not mirror else jit(8, 18)
        p.l_hip, p.l_knee_bend = (jit(25, 55), jit(8, 20), 0), jit(35, 78)
        p.r_hip, p.r_knee_bend = (jit(10, 35), jit(6, 15), 0), jit(15, 45)
        p.l_sh, p.l_el_bend = (jit(18, 45), jit(25, 50), 0), jit(45, 85)
        p.r_sh, p.r_el_bend = (jit(15, 40), jit(15, 35), 0), jit(35, 75)
        p.cam_dist_m = jit(2.9, 3.35)
        desc = "reclining horizontally on one side with clear two-leg anatomy and relaxed limbs"
    elif bucket == "leg_bending_twisting":
        p.spine_pitch = jit(26, 44)
        p.spine_yaw = jit(24, 42) if not mirror else jit(-42, -24)
        p.l_sh, p.l_el_bend = (jit(35, 65), jit(15, 30), 0), jit(20, 50)
        p.r_sh, p.r_el_bend = (jit(-20, 15), jit(15, 30), 0), jit(20, 50)
        p.l_hip, p.l_knee_bend = (jit(10, 22), jit(10, 18), 0), jit(10, 24)
        p.r_hip, p.r_knee_bend = (jit(5, 16), jit(10, 18), 0), jit(8, 20)
        p.cam_azim_deg = jit(-45, 45)
        desc = "bending forward at the waist with a dynamic twisted torso turning to look back"
    elif bucket == "view_back_or_ots":
        p.cam_azim_deg = jit(145, 215)
        p.head_yaw = jit(-48, -28) if not mirror else jit(28, 48)
        p.l_sh, p.l_el_bend = (jit(-5, 28), jit(12, 32), 0), jit(18, 55)
        p.r_sh, p.r_el_bend = (jit(-5, 28), jit(12, 32), 0), jit(18, 55)
        desc = "back view seen from behind with head turned over the shoulder in a natural walking pose"
    elif bucket == "view_profile_90":
        p.cam_azim_deg = jit(82, 98) if not mirror else jit(-98, -82)
        p.l_hip, p.l_knee_bend = (jit(18, 32), 4, 0), jit(10, 24)
        p.r_hip, p.r_knee_bend = (jit(-16, -6), 4, 0), jit(12, 26)
        p.l_sh, p.l_el_bend = (jit(20, 55), jit(8, 18), 0), jit(25, 65)
        p.r_sh, p.r_el_bend = (jit(-15, 15), jit(8, 18), 0), jit(15, 45)
        desc = "strict 90-degree side profile full-body view walking smoothly with clear silhouette"
    elif bucket == "view_three_quarter_dynamic":
        p.cam_azim_deg = jit(34, 58) if not mirror else jit(-58, -34)
        p.l_sh, p.l_el_bend = (jit(35, 95), jit(18, 42), 0), jit(25, 70)
        p.r_sh, p.r_el_bend = (jit(-12, 28), jit(14, 30), 0), jit(20, 60)
        p.l_hip, p.l_knee_bend = (jit(12, 28), jit(8, 16), 8), jit(12, 28)
        p.r_hip, p.r_knee_bend = (jit(-10, 6), jit(8, 16), 8), jit(6, 18)
        desc = "dynamic three-quarter angle full-body stance with expressive asymmetric arms"
    elif bucket == "view_high_angle_or_topdown":
        p.cam_elev_deg = jit(42, 68)
        p.cam_azim_deg = jit(-45, 45)
        p.head_pitch = jit(-32, -16)  # looking up at elevated camera
        p.l_sh, p.l_el_bend = (jit(30, 85), jit(22, 48), 0), jit(18, 55)
        p.r_sh, p.r_el_bend = (jit(10, 45), jit(16, 36), 0), jit(18, 55)
        desc = "high-angle bird's-eye camera looking steeply downward at the subject glancing up"
    elif bucket == "view_low_angle_fullbody":
        p.cam_elev_deg = jit(-32, -18)
        p.cam_azim_deg = jit(-38, 38)
        p.cam_dist_m = jit(2.7, 3.1)
        p.l_hip, p.l_knee_bend = (jit(10, 22), jit(10, 18), 8), jit(6, 18)
        p.r_hip, p.r_knee_bend = (jit(-10, 6), jit(10, 18), 8), jit(6, 16)
        p.l_sh, p.l_el_bend = (jit(20, 75), jit(18, 36), 0), jit(15, 50)
        desc = "dramatic low-angle worm's-eye camera looking upward at a full-body standing figure"
    else:
        desc = "natural dynamic full-body stance"

    return p, desc


def plan_weakspot_gap_jobs(
    deficit_json_path: Optional[Path],
    total_budget: int = 1200,
    styles: Sequence[str] = ("anime", "photo"),
    seed: int = 20261230,
) -> List[Dict[str, Any]]:
    """Build a deficit-proportional 3D-controlled Qwen synthesis plan from skeleton miner receipts."""
    # Uses module-level SKELETON_BUCKET_WEIGHTS (zero external dependency)

    if deficit_json_path and deficit_json_path.is_file():
        d = json.loads(deficit_json_path.read_text(encoding="utf-8"))
        raw_def = d.get("bucket_deficits") or {}
        if not raw_def and d.get("bucket_caps"):
            bc = d.get("bucket_counts") or {}
            raw_def = {k: max(0, int(v) - int(bc.get(k, 0))) for k, v in d["bucket_caps"].items()}
        weights = {k: float(raw_def.get(k, 0)) for k in SKELETON_BUCKET_WEIGHTS}
        if sum(weights.values()) <= 0:
            weights = dict(SKELETON_BUCKET_WEIGHTS)
    else:
        weights = dict(SKELETON_BUCKET_WEIGHTS)

    w_sum = sum(weights.values())
    counts = {k: max(1, int(round(total_budget * (w / w_sum)))) for k, w in weights.items() if w > 0}
    rng = np.random.default_rng(seed)
    jobs: List[Dict[str, Any]] = []
    for bname, n_cnt in sorted(counts.items()):
        for idx in range(n_cnt):
            st = styles[idx % len(styles)]
            rig_p, pose_desc = sample_rig_for_bucket(bname, rng)
            h_seed = int(hashlib.sha256(f"3d_gap:{bname}:{idx}:{st}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
            jobs.append({
                "job_id": f"gap3d_{bname}_{idx:03d}_{st}",
                "bucket": bname,
                "style": st,
                "pose_desc": pose_desc,
                "seed": h_seed,
                "negative_prompt": QWEN_3D_CLEAN_NEGATIVE,
                "rig_params": {
                    "pelvis_pitch": round(rig_p.pelvis_pitch, 2),
                    "pelvis_yaw": round(rig_p.pelvis_yaw, 2),
                    "pelvis_roll": round(rig_p.pelvis_roll, 2),
                    "spine_pitch": round(rig_p.spine_pitch, 2),
                    "spine_yaw": round(rig_p.spine_yaw, 2),
                    "spine_roll": round(rig_p.spine_roll, 2),
                    "head_pitch": round(rig_p.head_pitch, 2),
                    "head_yaw": round(rig_p.head_yaw, 2),
                    "l_sh": [round(x, 2) for x in rig_p.l_sh],
                    "l_el_bend": round(rig_p.l_el_bend, 2),
                    "r_sh": [round(x, 2) for x in rig_p.r_sh],
                    "r_el_bend": round(rig_p.r_el_bend, 2),
                    "l_hip": [round(x, 2) for x in rig_p.l_hip],
                    "l_knee_bend": round(rig_p.l_knee_bend, 2),
                    "r_hip": [round(x, 2) for x in rig_p.r_hip],
                    "r_knee_bend": round(rig_p.r_knee_bend, 2),
                    "cam_azim_deg": round(rig_p.cam_azim_deg, 2),
                    "cam_elev_deg": round(rig_p.cam_elev_deg, 2),
                    "cam_roll_deg": round(rig_p.cam_roll_deg, 2),
                    "cam_dist_m": round(rig_p.cam_dist_m, 2),
                    "cam_fov_deg": round(rig_p.cam_fov_deg, 2),
                },
            })
    return jobs


def render_sanity_sheet_18(out_path: Path, cell: int = 224) -> None:
    """Render all 18 geometric buckets side-by-side (Mannequin RGB + Depth) for visual verification."""
    # Uses module-level SKELETON_BUCKET_WEIGHTS (zero external dependency)

    rng = np.random.default_rng(42)
    buckets = list(SKELETON_BUCKET_WEIGHTS.keys())
    cols, pad, hh = 6, 6, 22
    rows = (len(buckets) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (cell * 2 + pad) + pad, rows * (cell + hh + pad) + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, bname in enumerate(buckets):
        rig_p, _ = sample_rig_for_bucket(bname, rng)
        out = render_pose_rig(rig_p, width=cell, height=cell)
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell * 2 + pad)
        y0 = pad + r * (cell + hh + pad)
        canvas.paste(out["mannequin_rgb"], (x0, y0 + hh))
        canvas.paste(out["depth_rgb"], (x0 + cell, y0 + hh))
        cam = out["camera"]
        lbl = f"{bname} (az={cam['azimuth_deg']:.0f} el={cam['elevation_deg']:.0f})"
        draw.text((x0 + 4, y0 + 4), lbl[:54], fill=(240, 244, 250))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[3D RIG SANITY SHEET SAVED] {out_path} ({canvas.size[0]}x{canvas.size[1]})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-sanity-sheet", default="")
    ap.add_argument("--deficit-json", default="")
    ap.add_argument("--out-plan", default="")
    ap.add_argument("--budget", type=int, default=1200)
    args = ap.parse_args()

    if args.render_sanity_sheet:
        render_sanity_sheet_18(Path(args.render_sanity_sheet))
    if args.out_plan:
        jobs = plan_weakspot_gap_jobs(
            Path(args.deficit_json) if args.deficit_json else None,
            total_budget=int(args.budget),
        )
        Path(args.out_plan).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_plan).write_text(json.dumps({"total_jobs": len(jobs), "jobs": jobs}, indent=2), encoding="utf-8")
        print(f"[3D GAP PLAN WRITTEN] {len(jobs)} jobs -> {args.out_plan}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
