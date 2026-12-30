#!/usr/bin/env python3
"""Skeleton-Bucketed Pure CC0-1.0 Arm, Leg, Pose & Camera-Angle Miner (CPU-Only).

Closes the broad human-articulation & camera-angle blind spot by classifying real
`Spawning/megalith-cc0` (strict `CC0-1.0`) photographs directly from MediaPipe 33-pt
2D + 3D world pose landmarks instead of narrow hardcoded eval keywords.

18 balanced geometric buckets (default 12,000 rows, strict per-bucket caps):
  - Group A (Arms, 6 buckets):
      arm_one_raised, arm_both_raised, arm_wide_horizontal,
      arm_forward_or_reaching, arm_behind_head_or_akimbo, arm_crossed_or_asymmetric
  - Group B (Legs & Torso, 7 buckets):
      leg_crouch_squat, leg_kneeling_lunge, leg_seated_floor_or_cross,
      leg_seated_chair_action, leg_stride_run_wide, leg_reclining_lying,
      leg_bending_twisting
  - Group C (Camera Viewpoints, 5 buckets):
      view_back_or_ots, view_profile_90, view_three_quarter_dynamic,
      view_high_angle_or_topdown, view_low_angle_fullbody

Zero synthetic pixels. Strictly `CC0-1.0`, adult-23+ text floor, border/letterbox
rejection, sharpness >= 5.5, min_short_side >= 896, and cross-split dedup.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_CORE_V2_DIR = _SCRIPTS_DIR / "core_v2_factory"
for _p in (str(_SCRIPTS_DIR.parent / "src"), str(_SCRIPTS_DIR), str(_CORE_V2_DIR), str(_SCRIPTS_DIR / "v21_traits")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mine_cc0_v21_traits import (  # noqa: E402
    HUMAN_ANCHOR_RE,
    MINOR_REJECT_RE,
    _load_existing_source_ids,
    _should_stop,
)
from mine_real_cc0_hands_and_crops import (  # noqa: E402
    has_solid_border_or_letterbox,
    laplacian_sharpness,
)
from pack_real_rebalance import (  # noqa: E402
    _AppendableShardWriter,
    _fetch_and_prepare_s3_photo,
    caption_passes_modern_photo_text_gate,
    is_strict_cc0_license_url,
)
from pack_wave_b import (  # noqa: E402
    _dl_ephemeral,
    _release_mem,
    _safe_rm,
)


# --------------------------------------------------------------------------- 18 Balanced Geometric Quotas

SKELETON_BUCKET_WEIGHTS: Dict[str, float] = {
    # Group A: Arm positioning (35%)
    "arm_one_raised": 0.065,
    "arm_both_raised": 0.055,
    "arm_wide_horizontal": 0.065,
    "arm_forward_or_reaching": 0.060,
    "arm_behind_head_or_akimbo": 0.055,
    "arm_crossed_or_asymmetric": 0.050,
    # Group B: Leg positioning & torso articulation (41%)
    "leg_crouch_squat": 0.065,
    "leg_kneeling_lunge": 0.060,
    "leg_seated_floor_or_cross": 0.065,
    "leg_seated_chair_action": 0.055,
    "leg_stride_run_wide": 0.060,
    "leg_reclining_lying": 0.055,
    "leg_bending_twisting": 0.050,
    # Group C: Camera angles & viewpoints (24%)
    "view_back_or_ots": 0.060,
    "view_profile_90": 0.055,
    "view_three_quarter_dynamic": 0.045,
    "view_high_angle_or_topdown": 0.040,
    "view_low_angle_fullbody": 0.040,
}

# Strict adult human-subject noun required (NEVER match bare verbs like "standing/looking" on birds/animals!)
BROAD_HUMAN_RE = re.compile(
    r"\b(woman|man|lady|gentleman|person|athlete|dancer|ballerina|runner|climber|hiker|yogi|gymnast|"
    r"skater|surfer|artist|musician|singer|actor|actress|model|portrait|couple|bride|groom|chef|"
    r"gardener|carpenter|painter|performer|boxer|martial\s+artist|acombat|acrobat|girlfriend|boyfriend)\b",
    re.IGNORECASE,
)

HIGH_ANGLE_HINT_RE = re.compile(
    r"\b(top[- ]down|bird'?s[- ]eye|overhead\s+view|from\s+above|high[- ]angle|looking\s+down|aerial\s+view)\b",
    re.IGNORECASE,
)
LOW_ANGLE_HINT_RE = re.compile(
    r"\b(low[- ]angle|worm'?s[- ]eye|looking\s+up|from\s+below|against\s+the\s+sky)\b",
    re.IGNORECASE,
)
BACK_VIEW_HINT_RE = re.compile(
    r"\b(from\s+behind|back\s+view|rear\s+view|over[- ]the[- ]shoulder|facing\s+away|seen\s+from\s+behind)\b",
    re.IGNORECASE,
)
NON_PHOTO_REJECT_RE = re.compile(
    r"\b(statue|sculpture|mannequin|figurine|doll|painting|drawing|illustration|cartoon|anime|"
    r"sketch|3d\s+render|silhouette\s+icon|clipart|vector|logo|poster|collage|screenshot|mural|"
    r"canvas|artwork|museum|gallery|exhibition|fresco|mosaic|"
    r"bird|cormorant|eagle|hawk|duck|swan|heron|seagull|pigeon|owl|parrot|wildlife|animal|deer|bear|lion|tiger|elephant|fish|insect|"
    r"crowd|audience|spectators|parade|protest|rally|conference|panel|podium|banquet|ceremony|press|politician|mayor|senator|minister|"
    r"hockey|lacrosse|football|soccer|baseball|basketball\s+game|stadium|arena|rink|marathon|race\s+bib|triathlon|cyclocross|peloton|"
    r"group\s+of|three\s+men|four\s+people|several\s+people|team\s+photo|class\s+photo|meeting|classroom|train\s+car|bus\s+interior)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- Pure-Math 33-Landmark Geometric Classifier

def _angle_deg_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle ABC in degrees in [0, 180]."""
    v1 = a[:2] - b[:2]
    v2 = c[:2] - b[:2]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 180.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _vis(lm2d: np.ndarray, idx: int, thr: float = 0.50) -> bool:
    return bool(lm2d[idx, 3] >= thr and -0.05 <= lm2d[idx, 0] <= 1.05 and -0.05 <= lm2d[idx, 1] <= 1.05)


def classify_skeleton_geometry(
    lm2d: np.ndarray,
    lm3d: Optional[np.ndarray],
    caption: str = "",
) -> Optional[Dict[str, Any]]:
    """Classify MediaPipe 33-pt `(x, y, z, vis)` landmarks into structured arm, leg, view & shot buckets.

    Returns dict with:
      - `candidates`: ordered list of matching bucket names (rarest/most specific first)
      - `shot`: `full_body | three_quarter | waist_up`
      - `view`: `back | profile | three_quarter | front`
      - `torso_tilt_deg`: angle of spine from vertical
      - `visible_kpts`: int count of landmarks with vis >= 0.50
      - `geom_summary`: concise human-readable geometry descriptor
    Returns None if subject is too small, incomplete, or a static front-facing bust.
    """
    vis_cnt = int(np.sum(lm2d[:, 3] >= 0.65))
    if vis_cnt < 15:
        return None

    # Require high-confidence torso core (both shoulders + at least one hip >= 0.72)
    if not (_vis(lm2d, 11, 0.72) and _vis(lm2d, 12, 0.72)):
        return None
    has_l_hip, has_r_hip = _vis(lm2d, 23, 0.68), _vis(lm2d, 24, 0.68)
    if not (has_l_hip or has_r_hip):
        return None

    # Subject span sanity: require primary subject fills >= 42% of frame (reject tiny distant event figures)
    vis_pts = lm2d[lm2d[:, 3] >= 0.65, :2]
    if len(vis_pts) < 12:
        return None
    span_x = float(vis_pts[:, 0].max() - vis_pts[:, 0].min())
    span_y = float(vis_pts[:, 1].max() - vis_pts[:, 1].min())
    if max(span_x, span_y) < 0.42:
        return None

    sh_l, sh_r = lm2d[11], lm2d[12]
    sh_mid = 0.5 * (sh_l[:2] + sh_r[:2])
    hip_l, hip_r = lm2d[23], lm2d[24]
    if has_l_hip and has_r_hip:
        hip_mid = 0.5 * (hip_l[:2] + hip_r[:2])
    else:
        hip_mid = hip_l[:2] if has_l_hip else hip_r[:2]

    spine_vec = hip_mid - sh_mid  # points downward (+y) when upright
    torso_len = float(np.linalg.norm(spine_vec))
    if torso_len < 0.13:
        return None

    # Reject sideways-EXIF-rotated standing photos (horizontal spine with straight legs extending sideways & zero reclining cue)
    if abs(float(spine_vec[0])) > 1.8 * abs(float(spine_vec[1])) and not re.search(
        r"\b(lying|reclining|lounging|sleeping|hammock|beach|sofa|couch|bed|grass|rug|floor|yoga|stretch|acrobat|gymnast)\b",
        caption or "",
        re.IGNORECASE,
    ):
        return None

    # Torso tilt from vertical (0 deg = upright, 90 deg = horizontal lying)
    torso_tilt_deg = math.degrees(math.atan2(abs(float(spine_vec[0])), max(1e-5, abs(float(spine_vec[1])))))
    if spine_vec[1] < 0:
        torso_tilt_deg = 180.0 - torso_tilt_deg  # inverted / handstand

    sh_w_signed = float(sh_l[0] - sh_r[0])  # front view: person's left shoulder is on image RIGHT (+x), so sh_l.x > sh_r.x
    sh_w = abs(sh_w_signed)
    sh_ratio = sh_w / torso_len
    hip_w = abs(float(hip_l[0] - hip_r[0])) if (has_l_hip and has_r_hip) else sh_w
    hip_ratio = hip_w / torso_len

    # Shot framing
    has_l_knee, has_r_knee = _vis(lm2d, 25, 0.45), _vis(lm2d, 26, 0.45)
    has_l_ank, has_r_ank = _vis(lm2d, 27, 0.45), _vis(lm2d, 28, 0.45)
    n_knees = int(has_l_knee) + int(has_r_knee)
    n_anks = int(has_l_ank) + int(has_r_ank)
    if n_anks >= 1 and n_knees >= 1:
        shot = "full_body"
    elif n_knees >= 1:
        shot = "three_quarter"
    else:
        shot = "waist_up"

    # Viewpoint / Yaw estimation
    nose_vis = _vis(lm2d, 0, 0.45)
    eyes_vis = _vis(lm2d, 2, 0.45) or _vis(lm2d, 5, 0.45)
    is_back = False
    if sh_w_signed < -0.14 * torso_len:
        # Left shoulder on image left and right shoulder on image right -> facing away from camera!
        is_back = True
    elif (not nose_vis and not eyes_vis) and sh_ratio > 0.28:
        is_back = True
    elif BACK_VIEW_HINT_RE.search(caption or "") and (sh_w_signed < 0.05 * torso_len or not nose_vis):
        is_back = True

    is_profile = (not is_back) and (sh_ratio < 0.26) and (hip_ratio < 0.30) and (torso_tilt_deg < 42.0)
    is_three_quarter = (not is_back) and (not is_profile) and (0.26 <= sh_ratio <= 0.56)

    if is_back:
        view = "back"
    elif is_profile:
        view = "profile"
    elif is_three_quarter:
        view = "three_quarter"
    else:
        view = "front"

    # ---- Arm geometry ----
    has_l_el, has_r_el = _vis(lm2d, 13, 0.45), _vis(lm2d, 14, 0.45)
    has_l_wr, has_r_wr = _vis(lm2d, 15, 0.45), _vis(lm2d, 16, 0.45)

    # Raised above shoulder line (smaller y = higher in image; use spine-relative threshold)
    l_up = has_l_wr and (float(sh_l[1] - lm2d[15, 1]) > 0.22 * torso_len)
    r_up = has_r_wr and (float(sh_r[1] - lm2d[16, 1]) > 0.22 * torso_len)
    l_high = has_l_wr and (float(sh_l[1] - lm2d[15, 1]) > 0.40 * torso_len)
    r_high = has_r_wr and (float(sh_r[1] - lm2d[16, 1]) > 0.40 * torso_len)

    # Wide horizontal extension
    ref_w = max(sh_w, 0.45 * torso_len)
    l_wide = has_l_wr and (abs(float(lm2d[15, 0] - sh_mid[0])) > 1.15 * ref_w) and (abs(float(lm2d[15, 1] - sh_l[1])) < 0.70 * torso_len)
    r_wide = has_r_wr and (abs(float(lm2d[16, 0] - sh_mid[0])) > 1.15 * ref_w) and (abs(float(lm2d[16, 1] - sh_r[1])) < 0.70 * torso_len)

    # 3D forward reach (world z negative = toward camera!)
    fwd_reach = False
    if lm3d is not None and lm3d.shape[0] >= 33:
        if has_l_wr and (float(lm3d[11, 2] - lm3d[15, 2]) > 0.26):
            fwd_reach = True
        if has_r_wr and (float(lm3d[12, 2] - lm3d[16, 2]) > 0.26):
            fwd_reach = True

    # Behind head OR hands on hips (akimbo) -> elbows flared out, wrists tucked inward near head or hip
    akimbo_or_behind_head = False
    if has_l_el and has_l_wr:
        el_flare_l = abs(float(lm2d[13, 0] - sh_mid[0])) > 0.85 * ref_w
        wr_near_head_l = float(np.linalg.norm(lm2d[15, :2] - lm2d[0, :2])) < 0.42 * torso_len if nose_vis else False
        wr_near_hip_l = float(np.linalg.norm(lm2d[15, :2] - hip_l[:2])) < 0.36 * torso_len if has_l_hip else False
        ang_el_l = _angle_deg_2d(sh_l, lm2d[13], lm2d[15])
        if el_flare_l and ang_el_l < 118.0 and (wr_near_head_l or wr_near_hip_l):
            akimbo_or_behind_head = True
    if has_r_el and has_r_wr:
        el_flare_r = abs(float(lm2d[14, 0] - sh_mid[0])) > 0.85 * ref_w
        wr_near_head_r = float(np.linalg.norm(lm2d[16, :2] - lm2d[0, :2])) < 0.42 * torso_len if nose_vis else False
        wr_near_hip_r = float(np.linalg.norm(lm2d[16, :2] - hip_r[:2])) < 0.36 * torso_len if has_r_hip else False
        ang_el_r = _angle_deg_2d(sh_r, lm2d[14], lm2d[16])
        if el_flare_r and ang_el_r < 118.0 and (wr_near_head_r or wr_near_hip_r):
            akimbo_or_behind_head = True

    # Crossed arms or strong asymmetric arm pose
    crossed_or_asym = False
    if has_l_wr and has_r_wr and has_l_el and has_r_el:
        # Wrists near torso midline between shoulders & hips with bent elbows
        ang_l = _angle_deg_2d(sh_l, lm2d[13], lm2d[15])
        ang_r = _angle_deg_2d(sh_r, lm2d[14], lm2d[16])
        wr_y_l = (float(lm2d[15, 1]) - float(sh_mid[1])) / torso_len
        wr_y_r = (float(lm2d[16, 1]) - float(sh_mid[1])) / torso_len
        if ang_l < 100.0 and ang_r < 100.0 and (0.15 <= wr_y_l <= 0.85) and (0.15 <= wr_y_r <= 0.85):
            # Crossed across chest or holding object centrally
            if abs(float(lm2d[15, 0] - lm2d[16, 0])) < 0.65 * ref_w:
                crossed_or_asym = True
        # Or large vertical asymmetry between left & right wrists
        if abs(wr_y_l - wr_y_r) > 0.55:
            crossed_or_asym = True

    # ---- Leg & torso geometry ----
    knee_ang_l = _angle_deg_2d(hip_l, lm2d[25], lm2d[27]) if (has_l_hip and has_l_knee and has_l_ank) else 180.0
    knee_ang_r = _angle_deg_2d(hip_r, lm2d[26], lm2d[28]) if (has_r_hip and has_r_knee and has_r_ank) else 180.0
    hip_ang_l = _angle_deg_2d(sh_l, hip_l, lm2d[25]) if (has_l_hip and has_l_knee) else 180.0
    hip_ang_r = _angle_deg_2d(sh_r, hip_r, lm2d[26]) if (has_r_hip and has_r_knee) else 180.0
    min_knee_ang = min(knee_ang_l, knee_ang_r)
    min_hip_ang = min(hip_ang_l, hip_ang_r)

    is_reclining = torso_tilt_deg >= 46.0
    # True torso twist: either 3D world yaw delta between shoulders and hips >= 28 deg,
    # or one girdle turned near-profile (<0.22) while the other is frontal (>0.50).
    has_twist = False
    if lm3d is not None and lm3d.shape[0] >= 33 and has_l_hip and has_r_hip:
        sh_yaw = math.degrees(math.atan2(float(lm3d[11, 2] - lm3d[12, 2]), float(lm3d[11, 0] - lm3d[12, 0]) + 1e-5))
        hip_yaw = math.degrees(math.atan2(float(lm3d[23, 2] - lm3d[24, 2]), float(lm3d[23, 0] - lm3d[24, 0]) + 1e-5))
        dyaw = abs(((sh_yaw - hip_yaw + 180.0) % 360.0) - 180.0)
        if dyaw >= 28.0:
            has_twist = True
    if (min(sh_ratio, hip_ratio) < 0.22 and max(sh_ratio, hip_ratio) > 0.50) or (hip_ratio - sh_ratio > 0.22):
        has_twist = True
    is_bending = (22.0 <= torso_tilt_deg < 46.0) or ((not is_reclining) and has_twist)

    is_crouch_squat = False
    is_kneel_lunge = False
    is_seated_floor = False
    is_seated_chair = False
    is_stride_wide = False

    if not is_reclining and n_knees >= 1:
        knee_y_avg = float(np.mean([lm2d[i, 1] for i, ok in ((25, has_l_knee), (26, has_r_knee)) if ok]))
        ank_y_avg = float(np.mean([lm2d[i, 1] for i, ok in ((27, has_l_ank), (28, has_r_ank)) if ok])) if n_anks >= 1 else (knee_y_avg + 0.5 * torso_len)
        hip_to_knee_y = (knee_y_avg - float(hip_mid[1])) / torso_len
        knee_to_ank_y = (ank_y_avg - knee_y_avg) / torso_len

        if n_anks >= 1 and min_knee_ang < 95.0 and hip_to_knee_y < 0.45 and knee_to_ank_y > 0.20:
            # Deep squat / crouch: hips near knee level, ankles below knees, sharp knee angle
            is_crouch_squat = True
        elif has_l_knee and has_r_knee and abs(float(lm2d[25, 1] - lm2d[26, 1])) > 0.28 * torso_len and min_knee_ang < 130.0:
            # One knee much lower than the other -> kneeling or deep lunge
            is_kneel_lunge = True
        elif n_anks == 2 and (float(np.linalg.norm(lm2d[27, :2] - lm2d[28, :2])) > 0.85 * torso_len or abs(float(lm2d[27, 1] - lm2d[28, 1])) > 0.35 * torso_len):
            if min_knee_ang < 128.0 and hip_to_knee_y < 0.55:
                is_kneel_lunge = True
            else:
                is_stride_wide = True
        elif n_anks >= 1 and hip_to_knee_y < 0.28 and abs(knee_to_ank_y) < 0.40:
            # Hips, knees, and ankles all near same vertical band -> seated on floor / cross-legged
            is_seated_floor = True
        elif n_anks >= 1 and (min_hip_ang < 132.0 or hip_to_knee_y < 0.45) and (60.0 <= min_knee_ang <= 135.0) and knee_to_ank_y > 0.35:
            # Upright torso, thighs horizontal, shins dropping down -> seated in chair / bench / stool
            is_seated_chair = True

    # ---- Camera pitch estimation (High / Low angle) ----
    is_high_angle = False
    is_low_angle = False
    if HIGH_ANGLE_HINT_RE.search(caption or ""):
        is_high_angle = True
    elif shot == "full_body" and torso_tilt_deg < 25.0 and sh_ratio > 0.68 and n_anks == 2:
        # Top-down foreshortening: wide shoulders vs compressed legs
        leg_len_l = float(np.linalg.norm(lm2d[27, :2] - hip_l[:2])) if (has_l_hip and has_l_ank) else torso_len
        leg_len_r = float(np.linalg.norm(lm2d[28, :2] - hip_r[:2])) if (has_r_hip and has_r_ank) else torso_len
        if min(leg_len_l, leg_len_r) / torso_len < 0.82 and min_knee_ang > 135.0:
            is_high_angle = True

    if LOW_ANGLE_HINT_RE.search(caption or "") and shot in ("full_body", "three_quarter"):
        is_low_angle = True
    elif shot == "full_body" and torso_tilt_deg < 22.0 and n_anks == 2 and min_knee_ang > 148.0:
        leg_len_l = float(np.linalg.norm(lm2d[27, :2] - hip_l[:2])) if (has_l_hip and has_l_ank) else 0.0
        leg_len_r = float(np.linalg.norm(lm2d[28, :2] - hip_r[:2])) if (has_r_hip and has_r_ank) else 0.0
        if max(leg_len_l, leg_len_r) / torso_len > 1.48 and float(sh_mid[1]) < 0.34:
            is_low_angle = True

    # Collect matching candidate buckets (specific/rarer articulation prioritized)
    cands: List[str] = []
    if is_high_angle:
        cands.append("view_high_angle_or_topdown")
    if is_low_angle:
        cands.append("view_low_angle_fullbody")
    if is_reclining:
        cands.append("leg_reclining_lying")
    if is_crouch_squat:
        cands.append("leg_crouch_squat")
    if is_kneel_lunge:
        cands.append("leg_kneeling_lunge")
    if is_seated_floor:
        cands.append("leg_seated_floor_or_cross")
    if is_seated_chair:
        cands.append("leg_seated_chair_action")
    if is_stride_wide:
        cands.append("leg_stride_run_wide")
    if is_back:
        cands.append("view_back_or_ots")
    if is_profile:
        cands.append("view_profile_90")
    if l_up and r_up:
        cands.append("arm_both_raised")
    elif (l_high and not r_up) or (r_high and not l_up) or (l_up != r_up):
        cands.append("arm_one_raised")
    if l_wide or r_wide:
        cands.append("arm_wide_horizontal")
    if fwd_reach:
        cands.append("arm_forward_or_reaching")
    if akimbo_or_behind_head:
        cands.append("arm_behind_head_or_akimbo")
    if is_bending:
        cands.append("leg_bending_twisting")
    if crossed_or_asym:
        cands.append("arm_crossed_or_asymmetric")
    if is_three_quarter and (cands or shot in ("full_body", "three_quarter")):
        cands.append("view_three_quarter_dynamic")

    if not cands:
        # Reject boring neutral upright front-facing portraits with arms down!
        return None

    # Enforce body-framing richness: waist-up only accepted for arm/view buckets (not leg buckets)
    if shot == "waist_up":
        cands = [c for c in cands if not c.startswith("leg_") and c != "view_low_angle_fullbody"]
        if not cands:
            return None

    arm_desc = (
        "both_arms_raised" if (l_up and r_up)
        else ("one_arm_raised" if (l_up != r_up)
              else ("arms_wide" if (l_wide or r_wide)
                    else ("forward_reach" if fwd_reach
                          else ("akimbo_or_head" if akimbo_or_behind_head
                                else ("crossed_or_asym" if crossed_or_asym else "natural")))))
    )
    leg_desc = (
        "reclining" if is_reclining
        else ("crouch_squat" if is_crouch_squat
              else ("kneel_lunge" if is_kneel_lunge
                    else ("seated_floor" if is_seated_floor
                          else ("seated_chair" if is_seated_chair
                                else ("stride_wide" if is_stride_wide
                                      else ("bending_twist" if is_bending else "standing"))))))
    )
    return {
        "candidates": cands,
        "shot": shot,
        "view": view,
        "torso_tilt_deg": round(torso_tilt_deg, 1),
        "visible_kpts": vis_cnt,
        "geom_summary": f"arm={arm_desc}, leg={leg_desc}, view={view}, shot={shot}, tilt={torso_tilt_deg:.0f}deg, kpts={vis_cnt}/33",
    }


# --------------------------------------------------------------------------- Inline MediaPipe Pose + Hands Worker

_POSE_DET = None
_HAND_DET = None


def _init_detectors() -> None:
    global _POSE_DET, _HAND_DET
    if _POSE_DET is not None:
        return
    import mediapipe as mp
    _POSE_DET = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        min_detection_confidence=0.75,
    )
    _HAND_DET = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=4,
        min_detection_confidence=0.65,
    )


def _analyze_photo_skeleton(webp_b: bytes, caption: str) -> Tuple[Optional[Dict[str, Any]], int, str]:
    """Decode WebP, apply EXIF orientation, check border/sharpness, run Heavy MediaPipe Pose (2D+3D) + hands."""
    from PIL import ImageOps
    _init_detectors()
    with Image.open(io.BytesIO(webp_b)) as im0:
        im0.load()
        im = ImageOps.exif_transpose(im0).convert("RGB")
    if has_solid_border_or_letterbox(im):
        return None, 0, "border_letterbox"
    if laplacian_sharpness(im) < 5.5:
        return None, 0, "blurry"
    arr = np.asarray(im)
    res = _POSE_DET.process(arr)
    if not res.pose_landmarks:
        return None, 0, "no_pose"
    lm2d = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark],
        dtype=np.float32,
    )
    lm3d = None
    if res.pose_world_landmarks:
        lm3d = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_world_landmarks.landmark],
            dtype=np.float32,
        )
    geom = classify_skeleton_geometry(lm2d, lm3d, caption=caption)
    if geom is None:
        return None, 0, "neutral_or_incomplete_pose"

    # Quick hand visibility bonus check (doesn't reject poses with occluded hands, e.g. back view)
    n_hands = 0
    try:
        hres = _HAND_DET.process(arr)
        if hres.multi_hand_landmarks:
            n_hands = len(hres.multi_hand_landmarks)
    except Exception:
        pass
    return geom, n_hands, "ok"


def _write_bucket_audit_sheet(bucket_samples: Dict[str, Image.Image], dst_path: Path) -> None:
    """Save a crisp 6x3 visual contact sheet showing 1 real mined photo from each of the 18 buckets."""
    ordered = list(SKELETON_BUCKET_WEIGHTS.keys())
    tiles = [(b, bucket_samples[b]) for b in ordered if b in bucket_samples]
    if not tiles:
        return
    cols, cell, pad, hh = 6, 260, 8, 26
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + hh + pad) + pad), (20, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (bname, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (cell + pad), pad + r * (cell + hh + pad)
        im_c = im.copy()
        im_c.thumbnail((cell, cell), Image.LANCZOS)
        canvas.paste(im_c, (x0 + (cell - im_c.width) // 2, y0 + hh + (cell - im_c.height) // 2))
        draw.text((x0 + 4, y0 + 5), bname[:34], fill=(240, 244, 250))
    tmp = dst_path.with_suffix(".tmp.png")
    canvas.save(tmp)
    os.replace(tmp, dst_path)


# --------------------------------------------------------------------------- Main Streaming Miner

def mine_skeleton_buckets(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota: int = 12000,
    min_aesthetic: float = 6.8,
    start_part: int = 3,
    end_part: int = 8,
    workers: int = 20,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    _init_detectors()
    ds = "v21_megalith_cc0_skeleton_poses"
    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_skel", rows_per_shard=1000)

    # Deduplicate against ALL existing core_v2 & v21 Megalith splits
    excl_dirs = [
        core_v2_dir / "megalith_cc0_v2",
        core_v2_dir / "megalith_cc0_v3",
        dst_root / "v21_megalith_cc0_traits",
        dst_root / "v21_megalith_cc0_traits_v2",
    ]
    excl_ids, excl_dhs = _load_existing_source_ids([d for d in excl_dirs if d.is_dir()])
    wr.dhashes.update(excl_dhs)

    rem_total = max(0, int(quota) - wr.total_rows)
    if rem_total == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    # Compute per-bucket caps (re-reading any resumed shard gap_buckets if present)
    bucket_caps = {k: max(1, int(round(int(quota) * frac))) for k, frac in SKELETON_BUCKET_WEIGHTS.items()}
    diff = int(quota) - sum(bucket_caps.values())
    if diff != 0:
        bucket_caps["arm_one_raised"] += diff

    bucket_counts: collections.Counter = collections.Counter()
    for p_ex in sorted((dst_root / ds).glob("shard_*.parquet")):
        try:
            t_ex = pq.read_table(p_ex, columns=["gap_bucket"])
            for b in t_ex.column("gap_bucket").to_pylist():
                if b:
                    bucket_counts[str(b)] += 1
        except Exception:
            pass

    rejected: collections.Counter = collections.Counter()
    shot_counts: collections.Counter = collections.Counter()
    bucket_samples: Dict[str, Image.Image] = {}
    seen_hashes: Set[str] = set()

    # Traverse disjoint megalith parts first, then wrap to earlier parts if needed
    all_part_idxs = list(range(int(start_part), int(end_part) + 1)) + [i for i in range(0, int(start_part))]
    parts = [f"megalith-cc0.part{i:02d}.parquet" for i in all_part_idxs]
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "aesthetic_score", "aesthetic_crop_id"]
    chunk_sz = max(16, min(36, int(workers) * 2))

    def _pick_best_open_bucket(cands: Sequence[str]) -> Optional[str]:
        # Choose candidate bucket with lowest fill fraction (count / cap) that is still < cap!
        open_b = [b for b in cands if b in bucket_caps and bucket_counts[b] < bucket_caps[b]]
        if not open_b:
            return None
        open_b.sort(key=lambda b: float(bucket_counts[b]) / float(bucket_caps[b]))
        return open_b[0]

    t_start = time.monotonic()
    last_log = t_start
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for p_name in parts:
            if wr.new_rows >= rem_total or _should_stop(stop_file):
                break
            if all(bucket_counts[b] >= cap for b, cap in bucket_caps.items()):
                break
            lp = _dl_ephemeral("Spawning/megalith-cc0", p_name, tmp_root / "dl_skel")
            pf = pq.ParquetFile(lp)
            for rb in pf.iter_batches(batch_size=4096, columns=want_cols):
                if wr.new_rows >= rem_total or _should_stop(stop_file):
                    break
                cands: List[Dict[str, Any]] = []
                for r in rb.to_pylist():
                    if not is_strict_cc0_license_url(r.get("license")):
                        continue
                    if float(r.get("aesthetic_score") or 0.0) < float(min_aesthetic):
                        rejected["aesthetic_low"] += 1
                        continue
                    cid = str(r.get("aesthetic_crop_id") or "")
                    rid = str(r.get("id") or r.get("hash") or "")
                    sid_pre = cid or rid
                    if (cid and cid in excl_ids) or (sid_pre and (sid_pre in excl_ids or sid_pre in wr.seen_source_ids)):
                        continue
                    h_val = str(r.get("hash") or "")
                    if h_val and h_val in seen_hashes:
                        continue
                    w0, h0 = int(r.get("width") or 0), int(r.get("height") or 0)
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 896 or (float(long_s) / max(1.0, float(short_s))) > 2.0:
                        continue
                    cap_s = str(r.get("caption") or "")
                    if not cap_s or MINOR_REJECT_RE.search(cap_s) or NON_PHOTO_REJECT_RE.search(cap_s):
                        continue
                    if not (BROAD_HUMAN_RE.search(cap_s) or HUMAN_ANCHOR_RE.search(cap_s)):
                        continue
                    if not caption_passes_modern_photo_text_gate(cap_s):
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    cands.append(r)

                for ci in range(0, len(cands), chunk_sz):
                    if wr.new_rows >= rem_total or _should_stop(stop_file):
                        break
                    chunk = cands[ci : ci + chunk_sz]
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=896,
                            max_aspect=2.0,
                            reject_white_document=True,
                            min_sharpness=5.5,
                            max_side=wr.max_side,
                            webp_q=wr.webp_q,
                            make_thumb=False,
                        )
                        for r in chunk
                    ]
                    for r, fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, _ = fut.result()
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            continue
                        cap_s = str(r.get("caption") or "")
                        geom, n_hands, g_why = _analyze_photo_skeleton(webp_b, cap_s)
                        if geom is None:
                            rejected[g_why] += 1
                            continue
                        chosen = _pick_best_open_bucket(geom["candidates"])
                        if chosen is None:
                            rejected["bucket_full"] += 1
                            continue

                        rid = str(r.get("id") or r.get("hash") or "")
                        need_t = (len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()) or (chosen not in bucket_samples)
                        thumb = None
                        b_thumb = None
                        if need_t:
                            with Image.open(io.BytesIO(webp_b)) as tim:
                                tim.load()
                                thumb = tim.convert("RGB")
                                thumb.thumbnail((320, 320), Image.LANCZOS)
                                if chosen not in bucket_samples:
                                    b_thumb = thumb.copy()
                        helper_cap = f"[{chosen} | {geom['geom_summary']}, mp_hands={n_hands}] {cap_s}"[:1900]
                        if wr.add_encoded(
                            sample_id=f"v21_skel_{rid[:20]}",
                            source="megalith_cc0_skeleton_poses",
                            source_id=str(r.get("aesthetic_crop_id") or rid),
                            source_url=str(r.get("url") or ""),
                            license_tier="cc0_cdla",
                            license_str="CC0-1.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=0.01,
                            helper_caption=helper_cap,
                            gap_bucket=chosen,
                        ):
                            bucket_counts[chosen] += 1
                            shot_counts[geom["shot"]] += 1
                            if chosen not in bucket_samples and b_thumb is not None:
                                bucket_samples[chosen] = b_thumb

                    now = time.monotonic()
                    if now - last_log >= 90.0:
                        el = max(1.0, now - t_start)
                        filled_b = sum(1 for b, c in bucket_caps.items() if bucket_counts[b] >= c)
                        min_b = min(bucket_caps.keys(), key=lambda b: bucket_counts[b] / bucket_caps[b])
                        print(
                            f"[{ds}] {p_name} | new={wr.new_rows:,}/{rem_total:,} total={wr.total_rows:,} "
                            f"({wr.new_rows/el:.2f} img/s) | full_buckets={filled_b}/18 | "
                            f"rarest={min_b}:{bucket_counts[min_b]}/{bucket_caps[min_b]} | "
                            f"shots={dict(shot_counts)}",
                            flush=True,
                        )
                        if bucket_samples:
                            _write_bucket_audit_sheet(bucket_samples, wr.dst_dir / "_audit_sheet_buckets_18.png")
                        last_log = now
            del pf
            _safe_rm(lp)
            _release_mem()
            print(
                f"[{ds}] Finished {p_name} | new={wr.new_rows:,}/{rem_total:,} total={wr.total_rows:,} | "
                f"buckets={dict(bucket_counts)}",
                flush=True,
            )

    if bucket_samples:
        _write_bucket_audit_sheet(bucket_samples, wr.dst_dir / "_audit_sheet_buckets_18.png")
    bucket_deficits = {
        b: max(0, int(cap) - int(bucket_counts.get(b, 0)))
        for b, cap in bucket_caps.items()
    }
    meta_out = {
        "bucket_caps": bucket_caps,
        "bucket_counts": dict(bucket_counts),
        "bucket_deficits": bucket_deficits,
        "shot_counts": dict(shot_counts),
        "rejected": dict(rejected),
        "min_aesthetic": float(min_aesthetic),
        "parts_order": parts,
    }
    if wr.total_rows >= int(quota * 0.85):
        return wr.finalize("v21", meta_out)
    wr.flush()
    wr._write_audit_sheet_if_ready()
    (wr.dst_dir / "_PROGRESS.json").write_text(json.dumps({"total_rows": wr.total_rows, **meta_out}, indent=2), encoding="utf-8")
    return {"total_rows": wr.total_rows, **meta_out}


# --------------------------------------------------------------------------- Quick Self-Test (Pure Geometry, Zero Network)

def _run_selftest() -> int:
    def _base_front() -> np.ndarray:
        lm = np.zeros((33, 4), dtype=np.float32)
        lm[:, 3] = 0.95
        # Upright front-facing adult (sh_l.x > sh_r.x in image space)
        lm[0, :2] = [0.50, 0.14]  # nose
        lm[2, :2] = [0.52, 0.12]; lm[5, :2] = [0.48, 0.12]
        lm[11, :2] = [0.60, 0.26]; lm[12, :2] = [0.40, 0.26]  # shoulders (w=0.20, torso=0.28)
        lm[13, :2] = [0.62, 0.40]; lm[14, :2] = [0.38, 0.40]  # elbows
        lm[15, :2] = [0.62, 0.54]; lm[16, :2] = [0.38, 0.54]  # wrists down
        lm[23, :2] = [0.56, 0.54]; lm[24, :2] = [0.44, 0.54]  # hips
        lm[25, :2] = [0.56, 0.72]; lm[26, :2] = [0.44, 0.72]  # knees
        lm[27, :2] = [0.56, 0.90]; lm[28, :2] = [0.44, 0.90]  # ankles
        return lm

    # 1. Static front pose must be REJECTED (None)
    assert classify_skeleton_geometry(_base_front(), None) is None, "Static upright front pose should be rejected"

    # 2. One arm raised -> arm_one_raised
    lm1 = _base_front()
    lm1[13, :2] = [0.66, 0.18]; lm1[15, :2] = [0.68, 0.08]
    g1 = classify_skeleton_geometry(lm1, None)
    assert g1 and "arm_one_raised" in g1["candidates"], f"Expected arm_one_raised, got {g1}"

    # 3. Both arms raised -> arm_both_raised
    lm2 = lm1.copy()
    lm2[14, :2] = [0.34, 0.18]; lm2[16, :2] = [0.32, 0.08]
    g2 = classify_skeleton_geometry(lm2, None)
    assert g2 and "arm_both_raised" in g2["candidates"], f"Expected arm_both_raised, got {g2}"

    # 4. Back view (shoulders flipped + nose occluded) -> view_back_or_ots
    lm3 = _base_front()
    lm3[0, 3] = 0.05; lm3[2, 3] = 0.05; lm3[5, 3] = 0.05
    lm3[11, :2] = [0.40, 0.26]; lm3[12, :2] = [0.60, 0.26]
    g3 = classify_skeleton_geometry(lm3, None)
    assert g3 and "view_back_or_ots" in g3["candidates"], f"Expected view_back_or_ots, got {g3}"

    # 5. Profile 90 deg -> view_profile_90
    lm4 = _base_front()
    lm4[11, :2] = [0.51, 0.26]; lm4[12, :2] = [0.49, 0.26]
    lm4[23, :2] = [0.51, 0.54]; lm4[24, :2] = [0.49, 0.54]
    g4 = classify_skeleton_geometry(lm4, None)
    assert g4 and "view_profile_90" in g4["candidates"], f"Expected view_profile_90, got {g4}"

    # 6. Crouch/squat -> leg_crouch_squat
    lm5 = _base_front()
    lm5[23, :2] = [0.56, 0.64]; lm5[24, :2] = [0.44, 0.64]
    lm5[25, :2] = [0.64, 0.66]; lm5[26, :2] = [0.36, 0.66]
    lm5[27, :2] = [0.56, 0.86]; lm5[28, :2] = [0.44, 0.86]
    g5 = classify_skeleton_geometry(lm5, None)
    assert g5 and "leg_crouch_squat" in g5["candidates"], f"Expected leg_crouch_squat, got {g5}"

    # 7. Reclining -> leg_reclining_lying (with valid reclining caption cue)
    lm6 = _base_front()
    lm6[11, :2] = [0.25, 0.50]; lm6[12, :2] = [0.25, 0.42]
    lm6[23, :2] = [0.58, 0.56]; lm6[24, :2] = [0.58, 0.48]
    g6 = classify_skeleton_geometry(lm6, None, caption="woman reclining on sofa")
    assert g6 and "leg_reclining_lying" in g6["candidates"], f"Expected leg_reclining_lying, got {g6}"

    # 8. 3D forward reach -> arm_forward_or_reaching
    lm7 = _base_front()
    w3d = np.zeros((33, 4), dtype=np.float32)
    w3d[11, 2] = 0.0; w3d[15, 2] = -0.40
    g7 = classify_skeleton_geometry(lm7, w3d)
    assert g7 and "arm_forward_or_reaching" in g7["candidates"], f"Expected arm_forward_or_reaching, got {g7}"

    # 9. Seated floor -> leg_seated_floor_or_cross
    lm8 = _base_front()
    lm8[23, :2] = [0.56, 0.66]; lm8[24, :2] = [0.44, 0.66]
    lm8[25, :2] = [0.68, 0.70]; lm8[26, :2] = [0.32, 0.70]
    lm8[27, :2] = [0.54, 0.75]; lm8[28, :2] = [0.46, 0.75]
    g8 = classify_skeleton_geometry(lm8, None)
    assert g8 and "leg_seated_floor_or_cross" in g8["candidates"], f"Expected leg_seated_floor_or_cross, got {g8}"

    print("[SELFTEST OK] All 9 geometric skeleton assertions passed! Weight sum =", round(sum(SKELETON_BUCKET_WEIGHTS.values()), 4))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dst-root", default="/workspace/datasets/core_v2_1_traits")
    ap.add_argument("--core-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-root", default="/tmp/cc0_skeleton_miner")
    ap.add_argument("--quota", type=int, default=12000)
    ap.add_argument("--min-aesthetic", type=float, default=6.8)
    ap.add_argument("--start-part", type=int, default=3)
    ap.add_argument("--end-part", type=int, default=8)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--stop-file", default="/tmp/stop_skeleton_miner")
    args = ap.parse_args()

    if args.selftest:
        return _run_selftest()

    res = mine_skeleton_buckets(
        dst_root=Path(args.dst_root),
        core_v2_dir=Path(args.core_v2_dir),
        tmp_root=Path(args.tmp_root),
        quota=int(args.quota),
        min_aesthetic=float(args.min_aesthetic),
        start_part=int(args.start_part),
        end_part=int(args.end_part),
        workers=int(args.workers),
        stop_file=Path(args.stop_file),
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
