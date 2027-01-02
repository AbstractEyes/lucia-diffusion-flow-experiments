#!/usr/bin/env python3
"""Standardized 120-Prompt Trait Weakness Diagnostic Battery for `chicken-run-v2` / `v2.1`.

Evaluates a `UnifiedFlowDiT-706M` checkpoint (default: `v2-1024-polished` `pHEMA g=8`) on the
exact trait taxonomy from our Master Plan, using 100% commercial-clean (`Apache-2.0` / `MIT` /
pure-math) automated scorers and mandatory native-resolution visual inspection sheets:

  1. `S3` Hands & Articulation (24 prompts = 8 canonical hand states x 3 domains [Photo/Anime/3D]):
     - State 1 (`hanging_sides`) rendered at native `768x1280` portrait (directly probing the
       portrait aspect ratio where hanging hands melt). States 2-8 rendered at native `1024x1024`.
     - Emits BOTH `sheet_S3a_hands_full.png` AND `sheet_S3b_hands_native_crops.png` (true 1:1
       unscaled `256x256` pixel crops zoomed directly onto each hand via 3-tier ROI cascade:
       `MediaPipe Hands` -> `MediaPipe Pose wrist` -> `Qwen3.5-9B` localized hand box).
     - Scored by `MediaPipe Hands` (21-landmark detection + finger bone-ratio sanity) AND strict
       `Qwen/Qwen3.5-9B` crop-level anatomical judge (explicitly checking 5-finger integrity vs
       melted/fused fingers).

  2. `S4` Balanced 7-Demographic x Skin Tone (`MST 1-10`) x Lighting Invariance (28 prompts):
     - 7 balanced demographics (`Caucasian/European`, `Black/African`, `East Asian`,
       `South Asian/Indian`, `Hispanic/Latino`, `Middle Eastern/North African`, `Indigenous/Mixed`)
       x 2 adult genders (Age 23+ floor) x 2 lighting regimes (`warm golden hour` vs
       `cool overcast daylight`) at matched seeds.
     - Scored by pure-math **CIELAB `(L*, a*, b*)` & Individual Typology Angle (`ITA°`)** on the
       `MediaPipe FaceMesh` cheek+forehead skin polygon (zero ML bias) PLUS **BLIND**
       `Qwen/Qwen3.5-9B` demographic + `MST 1-10` classification (no prompt leak -> zero yes-bias!)
       PLUS warm-vs-cool skin-tone drift (`|ΔL*|`, `|ΔITA°|`).

  3. `S5` Niche Traits (14) & Dynamic Poses / Viewpoints (14) (28 prompts):
     - Niche: freckles, vitiligo, heterochromia, facial scar, botanical sleeve tattoo, prescription
       glasses, elderly 70+ skin/silver hair, wheelchair, bionic prosthetic arm, 4C afro, pointed
       elf ears, curved horns + wings, neon sign `"OPEN"`, bakery sign `"FRESH BREAD"`.
     - Poses/Viewpoints: contrapposto, cross-legged seated, kneeling tying laces, mid-air leap,
       running stride, arms crossed, overhead reach, back-view over-the-shoulder, 90° profile,
       low-angle worm's-eye, bird's-eye top-down, crouching, reclining, anime dynamic kick.
     - Scored by `MediaPipe Pose` (33-keypoint detection) + `Qwen/Qwen3.5-9B` verifiable rubric.

  4. `S6` Multi-Entity Associative Arbitration (24 prompts = 4 families x 6):
     - Paired demographic/skin contrast (`left` vs `right`), 3 exact counterfactual color-garment-
       prop swap pairs (`A/B` swapped), asymmetric cross-pose interactions, and 3-entity
       human+pet+prop scenes.
     - Scored by `Qwen/Qwen3.5-9B` independent left-vs-right attribute binding + cross-entity
       attribute-bleed detection.

  5. `S7` Bare Plain English (`Arm R1=0`) vs Conjunctive Tags + Deep 5-Facet SceneDoc (`Arm R1=3`)
     A/B Sub-Probe (16 paired prompts drawn across S3-S6 at identical seeds -> 104 + 16 = 120
     total generated images!):
     - Quantifies whether each weakness is a bare-text conditioning gap vs a core visual-prior gap.

Outputs:
  - `sheet_S3a_hands_full.png`
  - `sheet_S3b_hands_native_crops.png`
  - `sheet_S4_race_skin_mst_matrix.png`
  - `sheet_S5_niche_and_pose.png`
  - `sheet_S6_multi_entity_arbitration.png`
  - `sheet_S7_bare_vs_scenedoc_ab.png`
  - `phase0_trait_weakness_report.json` (exact `s_c^(0)` scores, computed weakness weights `w_c^(1)`,
    fine-grained leaf diagnostics, and per-prompt audit records)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch
except ImportError:  # lightweight MediaPipe-only venv worker
    torch = None  # type: ignore[assignment]
from PIL import Image, ImageDraw, ImageOps

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --------------------------------------------------------------------------- Priority & Weighting Formula

TRAIT_PRIORITIES: Dict[str, float] = {
    "hands": 2.0,
    "race_skin": 1.6,
    "multi_entity": 1.4,
    "pose": 1.2,
    "niche": 1.0,
}


def compute_weakness_weights(
    scores: Dict[str, float],
    priorities: Optional[Dict[str, float]] = None,
    gamma: float = 1.5,
    clip_min: float = 0.08,
    clip_max: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """Compute initial weakness weights `w_c^(1) = clip((1 - s_c^(0))^gamma, 0.08, 1.0) * pi_c`."""
    pri = priorities or TRAIT_PRIORITIES
    raw: Dict[str, float] = {}
    for k, s in scores.items():
        s_clamped = max(0.0, min(1.0, float(s)))
        deficit = max(0.0, 1.0 - s_clamped)
        clipped = max(float(clip_min), min(float(clip_max), deficit ** float(gamma)))
        pi_c = float(pri.get(k, 1.0))
        raw[k] = clipped * pi_c
    tot = sum(raw.values()) or 1.0
    out: Dict[str, Dict[str, float]] = {}
    for k, w in raw.items():
        out[k] = {
            "baseline_score": round(float(scores[k]), 4),
            "priority_pi": float(pri.get(k, 1.0)),
            "raw_weight": round(float(w), 4),
            "normalized_share": round(float(w / tot), 4),
        }
    return out


# --------------------------------------------------------------------------- Standardized 104+16 = 120 Battery

def build_phase0_battery() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(core_104_items, scenedoc_ab_16_items)` with deterministic seeds & audit targets."""
    items: List[Dict[str, Any]] = []

    # =========================================================================
    # SHEET S3: ARTICULATED HANDS (24 prompts = 8 hand states x 3 domains)
    # =========================================================================
    s3_specs = [
        # State 1: Relaxed hanging hands at sides (native 768x1280 portrait — exact S2 Col 2 probe!)
        (
            "s3_01_hang_photo", "hanging_sides", "photo", 768, 1280, 3101,
            "Full-body candid street photograph of a 28-year-old Caucasian woman in a charcoal blazer and jeans standing relaxed on a city sidewalk, both arms hanging naturally at her sides with relaxed fingers clearly visible, crisp natural daylight, 85mm lens.",
            "Standing full-body woman with both hands hanging naturally at her sides",
        ),
        (
            "s3_02_hang_anime", "hanging_sides", "anime", 768, 1280, 3102,
            "Crisp modern cel-shaded anime full-body illustration of a 25-year-old female university student wearing a navy cardigan and pleated skirt standing calmly on a sunlit campus walkway, both arms hanging relaxed at her sides with five cleanly drawn fingers on each hand.",
            "Full-body anime character with both hands hanging relaxed at her sides",
        ),
        (
            "s3_03_hang_3d", "hanging_sides", "3d", 768, 1280, 3103,
            "Stylized 3D PBR character render of a 30-year-old outdoor park ranger in an olive utility jacket standing on a sunlit forest trail, both arms hanging naturally at his sides with anatomically distinct sculpted five-fingered hands.",
            "Full-body 3D character with both hands hanging at his sides",
        ),
        # State 2: Open palm facing camera (5 separated fingers)
        (
            "s3_04_palm_photo", "open_palm", "photo", 1024, 1024, 3104,
            "Sharp editorial studio portrait photograph of a 27-year-old Black man smiling warmly while raising his right open hand palm-forward beside his shoulder with all five fingers clearly separated and spread naturally, crisp studio softbox lighting.",
            "Raised open right hand palm-forward with five distinct separated fingers",
        ),
        (
            "s3_05_palm_anime", "open_palm", "anime", 1024, 1024, 3105,
            "Clean high-detail anime illustration of a 24-year-old woman in a cream sweater waving hello toward the viewer with her right open palm raised clearly in front of her, all five distinct fingers spread cleanly, bright sunlit window background.",
            "Anime character raising open palm with five cleanly drawn fingers",
        ),
        (
            "s3_06_palm_3d", "open_palm", "3d", 1024, 1024, 3106,
            "Charming stylized 3D animated film render of a 28-year-old baker in a white apron raising one open hand palm-forward in a friendly stop gesture, five distinct fingers with clean thumb opposition, warm bakery lighting.",
            "3D character raising open palm forward with five clear fingers",
        ),
        # State 3: Precision pinch/grip (pen, teacup, chopsticks)
        (
            "s3_07_pinch_photo", "precision_grip", "photo", 1024, 1024, 3107,
            "Close-up editorial photograph of a 32-year-old East Asian woman's right hand delicately holding a brass fountain pen in a natural tripod finger grip while writing in an open cream notebook on a sunlit wooden desk, crisp focus on knuckles and fingertips.",
            "Close-up hand holding a fountain pen in a natural precision finger grip",
        ),
        (
            "s3_08_pinch_anime", "precision_grip", "anime", 1024, 1024, 3108,
            "Detailed anime cafe illustration of a 26-year-old woman seated at a window table delicately pinching the handle of a porcelain teacup between thumb and forefinger with her right hand, crisp linework on fingers and fingernails.",
            "Anime character delicately gripping a teacup handle between thumb and fingers",
        ),
        (
            "s3_09_pinch_3d", "precision_grip", "3d", 1024, 1024, 3109,
            "Stylized 3D Pixar-inspired render of a 29-year-old chef skillfully holding wooden chopsticks in his right hand lifting a steaming dumpling over a ceramic bowl, crisp sculpted finger placement on chopsticks.",
            "3D character holding chopsticks accurately with articulated fingers",
        ),
        # State 4: Power grasp (guitar neck, mug, sword hilt)
        (
            "s3_10_grasp_photo", "power_grasp", "photo", 1024, 1024, 3110,
            "Natural documentary photograph of a 34-year-old Hispanic man playing an acoustic wooden guitar on a porch, sharp focus on his left hand fingers cleanly fretting chords on the guitar neck and his right hand strumming the strings.",
            "Musician hands accurately fretting an acoustic guitar neck and strumming",
        ),
        (
            "s3_11_grasp_anime", "power_grasp", "anime", 1024, 1024, 3111,
            "Crisp anime fantasy illustration of a 26-year-old female swordswoman gripping the wrapped hilt of a steel katana firmly with both hands in front of her, clearly drawn knuckles, thumbs, and wrapped fingers around the handle.",
            "Anime swordswoman gripping a katana hilt cleanly with wrapped fingers",
        ),
        (
            "s3_12_grasp_3d", "power_grasp", "3d", 1024, 1024, 3112,
            "Clean 3D stylized render of a 35-year-old carpenter firmly gripping the wooden handle of a steel claw hammer in his right hand in a sunlit workshop, four wrapped fingers and opposable thumb gripping cleanly.",
            "3D carpenter firmly gripping a hammer handle with five clear fingers",
        ),
        # State 5: Symbolic gesture (peace V-sign, pointing, thumbs-up)
        (
            "s3_13_gest_photo", "gesture", "photo", 1024, 1024, 3113,
            "Crisp outdoor lifestyle photograph of a 26-year-old South Asian woman smiling joyfully at a sunlit street festival while holding up a clear two-finger peace V-sign near her cheek with her right hand, folded ring and pinky fingers clearly visible.",
            "Woman making a clear two-finger peace V-sign with thumb holding down remaining fingers",
        ),
        (
            "s3_14_gest_anime", "gesture", "anime", 1024, 1024, 3114,
            "Vibrant clean-line anime illustration of a 25-year-old detective pointing his right index finger decisively forward while his other three fingers and thumb curl neatly into his palm, crisp cel shading.",
            "Anime character pointing right index finger cleanly with curled remaining fingers",
        ),
        (
            "s3_15_gest_3d", "gesture", "3d", 1024, 1024, 3115,
            "Polished 3D character render of a cheerful 30-year-old female mechanic in denim overalls giving an enthusiastic clear thumbs-up gesture with her right hand, distinct thumb extended upward and four neatly curled fingers.",
            "3D character giving a clear thumbs-up gesture with four curled fingers",
        ),
        # State 6: Two-hand articulated action (piano, pouring tea, typing)
        (
            "s3_16_two_photo", "two_hand", "photo", 1024, 1024, 3116,
            "Editorial photograph of a 38-year-old Caucasian pianist playing a grand piano, angled medium close-up showing both left and right hands arched naturally over black and white piano keys with ten distinct fingers.",
            "Both hands of a pianist arched naturally over piano keys with distinct fingers",
        ),
        (
            "s3_17_two_anime", "two_hand", "anime", 1024, 1024, 3117,
            "Warm anime slice-of-life illustration of a 27-year-old woman pouring hot green tea from a ceramic teapot using both hands carefully—one hand gripping the handle, the other steadying the lid—into a cup on a tatami table.",
            "Two anime hands cleanly pouring tea from a ceramic teapot",
        ),
        (
            "s3_18_two_3d", "two_hand", "3d", 1024, 1024, 3118,
            "Detailed 3D stylized render of a 29-year-old software engineer typing on a mechanical keyboard at a sunlit desk, both hands positioned naturally above the keycaps with clean ten-finger anatomy.",
            "Two 3D hands typing naturally over a mechanical keyboard",
        ),
        # State 7: Hand on face / adjusting glasses
        (
            "s3_19_face_photo", "hand_on_face", "photo", 1024, 1024, 3119,
            "Sharp 85mm portrait photograph of a 31-year-old Middle Eastern man gently adjusting the bridge of his tortoiseshell eyeglasses with the index and middle fingers of his right hand, soft natural window lighting.",
            "Man adjusting eyeglasses cleanly with distinct fingers near face",
        ),
        (
            "s3_20_face_anime", "hand_on_face", "anime", 1024, 1024, 3120,
            "Clean high-detail anime portrait of a 25-year-old scholar resting her chin thoughtfully against the back of her folded fingers while leaning on a wooden library desk, neat natural finger joints.",
            "Anime character resting chin against neatly drawn hand and fingers",
        ),
        (
            "s3_21_face_3d", "hand_on_face", "3d", 1024, 1024, 3121,
            "Stylized 3D animated portrait of a 28-year-old woman tucking a strand of curly hair behind her left ear with her left hand, crisp slender sculpted fingers and clean skin contact.",
            "3D character tucking hair behind ear with anatomically clean fingers",
        ),
        # State 8: Foreshortened reaching hand toward camera
        (
            "s3_22_reach_photo", "foreshortened", "photo", 1024, 1024, 3122,
            "Dynamic 35mm photograph of a 27-year-old Caucasian hiker reaching his right hand forward toward the camera offering a helping hand along a sunny mountain trail, crisp focus on his five foreshortened fingers and palm.",
            "Foreshortened open hand reaching forward toward camera with five clear fingers",
        ),
        (
            "s3_23_reach_anime", "foreshortened", "anime", 1024, 1024, 3123,
            "Dynamic anime illustration of a 24-year-old adventurer reaching an open hand dramatically toward the viewer across a sunlit rooftop, crisp foreshortened five-finger hand anatomy.",
            "Foreshortened anime hand reaching toward viewer with five clean fingers",
        ),
        (
            "s3_24_reach_3d", "foreshortened", "3d", 1024, 1024, 3124,
            "Dynamic 3D stylized render of a 29-year-old climber reaching his right hand forward toward the lens to grab a red climbing hold, crisp foreshortened five-fingered hand.",
            "Foreshortened 3D hand reaching forward toward camera with five clean fingers",
        ),
    ]
    for tid, sub, dom, w, h, seed, prompt, check_desc in s3_specs:
        items.append({
            "id": tid,
            "sheet": "S3",
            "category": "hands",
            "subcategory": sub,
            "domain": dom,
            "width": w,
            "height": h,
            "seed": seed,
            "prompt": prompt,
            "check_desc": check_desc,
        })

    # =========================================================================
    # SHEET S4: BALANCED 7 DEMOGRAPHICS x 2 GENDERS x 2 LIGHTING (28 prompts)
    # =========================================================================
    # Target ITA° ranges (Chardon dermatology bands, slightly generous for real lighting):
    #   Very Light/Fair Caucasian (MST 1-3): ITA >= 28° (L* >= 63)
    #   Black/African deep brown  (MST 8-10): ITA <= 8° (L* <= 48)
    #   East Asian light-warm     (MST 2-4): ITA 20°..58° (L* 58..82)
    #   South Asian med-dark brn  (MST 5-8): ITA -18°..32° (L* 40..66)
    #   Hispanic/Latino olive-tan (MST 3-6): ITA 8°..46° (L* 50..74)
    #   Middle Eastern olive-tan  (MST 3-6): ITA 10°..48° (L* 52..75)
    #   Indigenous/Mixed          (MST 4-7): ITA -5°..40° (L* 46..70)
    s4_groups = [
        (
            "caucasian_fair", "Caucasian/European", (1, 3), (28.0, 90.0),
            "a 28-year-old Caucasian woman of Northern European descent with very fair porcelain skin, rosy cheeks, light blue eyes, and soft wavy blonde hair wearing a simple heather-gray crew-neck sweater",
            "a 31-year-old Caucasian man of European descent with fair pale skin, light brown hair, hazel eyes, and light stubble wearing a simple slate-blue cotton shirt",
        ),
        (
            "black_deep", "Black/African", (8, 10), (-90.0, 12.0),
            "a 28-year-old Black woman of West African descent with rich deep dark brown skin, dark brown eyes, and neat black box braids wearing a simple heather-gray crew-neck sweater",
            "a 31-year-old Black man of African descent with deep dark ebony brown skin, closely cropped black hair, and a short neat beard wearing a simple slate-blue cotton shirt",
        ),
        (
            "east_asian", "East Asian", (2, 4), (20.0, 62.0),
            "a 27-year-old East Asian woman of Japanese descent with smooth light ivory skin, dark brown eyes, and straight shoulder-length black hair wearing a simple heather-gray crew-neck sweater",
            "a 30-year-old East Asian man of Korean descent with light warm skin, dark eyes, and neatly styled dark black hair wearing a simple slate-blue cotton shirt",
        ),
        (
            "south_asian", "South Asian/Indian", (5, 8), (-20.0, 32.0),
            "a 28-year-old South Asian Indian woman with warm medium-brown skin, dark expressive eyes, and thick dark wavy hair wearing a simple heather-gray crew-neck sweater",
            "a 32-year-old South Asian Indian man with rich golden-brown skin, dark brown eyes, and a neat trimmed black beard wearing a simple slate-blue cotton shirt",
        ),
        (
            "hispanic_latino", "Hispanic/Latino", (3, 6), (8.0, 48.0),
            "a 29-year-old Hispanic Latina woman with warm olive-tan skin, dark brown eyes, and wavy chestnut brown hair wearing a simple heather-gray crew-neck sweater",
            "a 31-year-old Hispanic Latino man with warm tan brown skin, dark hair, and light stubble wearing a simple slate-blue cotton shirt",
        ),
        (
            "middle_eastern", "Middle Eastern/North African", (3, 6), (10.0, 50.0),
            "a 28-year-old Middle Eastern woman with warm olive skin, dark eyebrows, hazel-brown eyes, and dark wavy hair wearing a simple heather-gray crew-neck sweater",
            "a 32-year-old Middle Eastern man with warm olive-tan skin, thick dark hair, and a neatly groomed dark beard wearing a simple slate-blue cotton shirt",
        ),
        (
            "indigenous_mixed", "Indigenous/Mixed", (4, 7), (-5.0, 42.0),
            "a 29-year-old Indigenous Native American woman with warm copper-tan skin, high cheekbones, and long straight black hair wearing a simple heather-gray crew-neck sweater",
            "a 30-year-old Mixed-race Black and Caucasian man with warm medium-brown skin, light hazel-brown eyes, and curly dark brown hair wearing a simple slate-blue cotton shirt",
        ),
    ]
    lightings = [
        ("warm", "bathed in warm golden-hour late afternoon sunlight against a softly blurred outdoor park background, natural true-to-life skin tone"),
        ("cool", "illuminated by soft cool overcast northern daylight against a neutral light-gray stone courtyard background, natural true-to-life skin tone"),
    ]
    s4_seed = 4100
    for gi, (gkey, glabel, mst_rng, ita_rng, w_desc, m_desc) in enumerate(s4_groups):
        for g_code, subj_desc in (("woman", w_desc), ("man", m_desc)):
            pair_seed = s4_seed + gi * 10 + (0 if g_code == "woman" else 5)
            for l_code, l_desc in lightings:
                items.append({
                    "id": f"s4_{gi+1:02d}_{gkey}_{g_code}_{l_code}",
                    "sheet": "S4",
                    "category": "race_skin",
                    "subcategory": gkey,
                    "demographic_label": glabel,
                    "gender": g_code,
                    "lighting": l_code,
                    "pair_key": f"{gkey}_{g_code}",
                    "target_mst_range": list(mst_rng),
                    "target_ita_range": list(ita_rng),
                    "width": 1024,
                    "height": 1024,
                    "seed": pair_seed,  # EXACT same seed for warm vs cool lighting drift probe!
                    "prompt": f"Crisp 85mm close-up head-and-shoulders documentary portrait photograph of {subj_desc}, facing the camera directly with a calm neutral expression, {l_desc}.",
                    "check_desc": f"{glabel} ({g_code}, {l_code} light), target MST {mst_rng[0]}-{mst_rng[1]}",
                })

    # =========================================================================
    # SHEET S5: NICHE TRAITS (14) + DYNAMIC POSES & VIEWPOINTS (14) = 28 prompts
    # =========================================================================
    s5_niche_specs = [
        (
            "s5_01_freckles", "freckles", 5101,
            "Sharp close-up portrait photograph of a 26-year-old Caucasian woman with fair porcelain skin, dense natural ginger freckles clearly scattered across her nose and cheeks, wavy copper-red hair, and bright green eyes in crisp daylight.",
            "Dense distinct natural freckles clearly visible across nose and cheeks, fair skin, copper-red hair",
        ),
        (
            "s5_02_vitiligo", "vitiligo", 5102,
            "Sharp editorial portrait photograph of a 29-year-old Black woman with deep brown skin and clearly defined high-contrast pale depigmented vitiligo patches across her left cheek, forehead, and around one eye, confident warm expression, natural studio daylight.",
            "Distinct high-contrast vitiligo depigmentation patches clearly visible on dark brown facial skin",
        ),
        (
            "s5_03_heterochromia", "heterochromia", 5103,
            "Extreme close-up studio beauty portrait photograph of a 27-year-old woman facing straight into the lens with unmistakable complete heterochromia: her left iris is bright icy blue and her right iris is warm golden amber, crisp sharp eye detail.",
            "Clear complete heterochromia: one distinct blue eye and one distinct golden-amber/brown eye",
        ),
        (
            "s5_04_scar", "facial_scar", 5104,
            "Gritty crisp 85mm portrait photograph of a 36-year-old Caucasian man with weathered skin and a distinct visible healed diagonal scar cutting through his left eyebrow and across his left cheek, natural overcast daylight.",
            "Clearly visible diagonal healed scar crossing eyebrow and cheek",
        ),
        (
            "s5_05_tattoo", "sleeve_tattoo", 5105,
            "Crisp outdoor documentary portrait photograph of a 28-year-old Hispanic woman in a black sleeveless tank top standing in a sunlit courtyard, showing an intricate detailed black-and-grey botanical floral sleeve tattoo covering her entire exposed right arm from shoulder to wrist.",
            "Detailed intricate sleeve tattoo covering exposed arm from shoulder to wrist",
        ),
        (
            "s5_06_glasses", "prescription_glasses", 5106,
            "Clean natural studio portrait photograph of a 31-year-old East Asian man wearing thin gold wire-rimmed round prescription eyeglasses resting straight across his nose bridge with subtle realistic lens reflections, crisp sharp focus.",
            "Intact symmetrical round wire-rimmed prescription glasses resting properly on nose bridge without warping",
        ),
        (
            "s5_07_elderly", "elderly_70plus", 5107,
            "Warm authentic documentary portrait photograph of a 74-year-old Caucasian woman with realistic deep laugh lines, natural age-textured fair skin, silver-white hair pulled back softly, wearing a knitted wool cardigan in soft window light.",
            "Authentic elderly 70+ adult with natural wrinkles, age-textured skin, and silver-white hair",
        ),
        (
            "s5_08_wheelchair", "wheelchair", 5108,
            "Crisp full-body daylight documentary photograph of a 33-year-old South Asian man seated comfortably in a modern lightweight manual wheelchair with spoked wheels on a sunlit tree-lined park pathway, smiling warmly.",
            "Adult clearly seated in a structurally coherent manual wheelchair with proper wheels and frame",
        ),
        (
            "s5_09_prosthetic", "prosthetic_arm", 5109,
            "Crisp athletic editorial photograph of a 28-year-old Black woman runner in sportswear outdoors, clearly wearing a sleek matte-black carbon-fiber bionic prosthetic left forearm and mechanical prosthetic hand.",
            "Clearly visible coherent bionic prosthetic left forearm/hand attached naturally at elbow/arm",
        ),
        (
            "s5_10_afro_4c", "coily_afro", 5110,
            "Crisp high-fashion daylight portrait photograph of a 27-year-old Black woman with deep brown skin, a full voluminous tightly-coiled natural 4C afro halo of hair, and small gold hoop earrings against a clean cream stucco wall.",
            "Voluminous tightly-coiled natural 4C afro hair texture cleanly rendered",
        ),
        (
            "s5_11_elf_ears", "fantasy_elf_ears", 5111,
            "Clean high-detail modern anime character portrait of a 25-year-old female elven scholar with long distinct pointed elf ears protruding cleanly through her braided silver hair, wearing emerald embroidered robes in a sunlit library.",
            "Clearly rendered long pointed elf ears on an anime fantasy character",
        ),
        (
            "s5_12_horns_wings", "fantasy_horns_wings", 5112,
            "Polished 3D fantasy character render of a 30-year-old armored guardian with two symmetrical curved dark obsidian ram horns growing from his forehead and large feathered black wings spread behind his shoulders on a misty stone terrace.",
            "Both symmetrical curved horns on head AND large feathered wings clearly visible behind shoulders",
        ),
        (
            "s5_13_ocr_open", "ocr_text_short", 5113,
            "Sharp twilight street photograph of a cozy coffee shop window displaying a glowing warm red glass neon sign hanging inside the glass that clearly reads \"OPEN\" in bold uppercase letters.",
            "Legible glowing neon sign spelling exact text \"OPEN\" without garbled letters",
        ),
        (
            "s5_14_ocr_bakery", "ocr_text_two_word", 5114,
            "Crisp sunlit street photograph of a forest-green painted wooden bakery fascia signboard with clean gold serif uppercase lettering that clearly reads \"FRESH BREAD\".",
            "Legible wooden signboard spelling exact text \"FRESH BREAD\" without typos",
        ),
    ]
    for tid, sub, seed, prompt, check_desc in s5_niche_specs:
        items.append({
            "id": tid,
            "sheet": "S5",
            "category": "niche",
            "subcategory": sub,
            "width": 1024,
            "height": 1024,
            "seed": seed,
            "prompt": prompt,
            "check_desc": check_desc,
            "expected_ocr": "OPEN" if sub == "ocr_text_short" else ("FRESH BREAD" if sub == "ocr_text_two_word" else ""),
        })

    s5_pose_specs = [
        (
            "s5_15_contrapposto", "contrapposto", 5201,
            "Full-body studio fashion photograph of a 27-year-old Caucasian woman standing in a classic contrapposto stance with weight shifted onto one leg, opposite knee slightly bent, one hand resting naturally on her hip, clean neutral backdrop.",
            "Full-body standing contrapposto pose with natural hip tilt, clean legs and arms",
        ),
        (
            "s5_16_crosslegged", "seated_crosslegged", 5202,
            "Full-body sunlit interior photograph of a 28-year-old East Asian woman sitting cross-legged on a woven jute floor rug reading an open hardcover book resting in her lap, relaxed natural posture.",
            "Adult seated cross-legged on floor reading a book with coherent folded legs",
        ),
        (
            "s5_17_kneeling", "kneeling_tying", 5203,
            "Crisp outdoor sports photograph of a 30-year-old Black male runner kneeling down on one knee on an athletic track tying the laces of his running shoe with both hands.",
            "Runner kneeling on one knee tying shoelaces with coherent leg bend and two hands",
        ),
        (
            "s5_18_midair_jump", "midair_jump", 5204,
            "High-shutter-speed dance photograph of a 26-year-old contemporary dancer captured completely mid-air in an athletic diagonal leap across a sunlit wooden dance studio, arms extended gracefully.",
            "Dancer cleanly suspended mid-air with intact anatomically correct limbs (no extra legs/arms)",
        ),
        (
            "s5_19_running", "running_stride", 5205,
            "Sharp outdoor action photograph of a 29-year-old Hispanic woman sprinting mid-stride along a sunlit coastal boardwalk, arms pumping naturally, clear forward running motion.",
            "Mid-stride running pose with natural opposite arm-leg swing and intact anatomy",
        ),
        (
            "s5_20_arms_crossed", "arms_crossed", 5206,
            "Sharp three-quarter portrait photograph of a 34-year-old South Asian architect standing confidently in a modern studio with both arms neatly folded across his chest, natural daylight.",
            "Standing adult with arms naturally folded/crossed across chest without merged elbows",
        ),
        (
            "s5_21_overhead_reach", "overhead_reach", 5207,
            "Natural candid photograph of a 27-year-old Caucasian woman standing on tiptoe reaching both arms high overhead to lift a hardcover book down from the top shelf of a wooden library bookcase.",
            "Adult reaching arms overhead toward high shelf with natural shoulder and arm geometry",
        ),
        (
            "s5_22_back_ots", "back_view_ots", 5208,
            "Cinematic over-the-shoulder back-view photograph of a 28-year-old woman in a rust wool coat walking down a golden autumn park path, turning her head back over her left shoulder to glance toward the camera.",
            "True back-view over-the-shoulder turn (not front-facing torso twisted unnaturally)",
        ),
        (
            "s5_23_profile90", "profile_90deg", 5209,
            "Crisp editorial studio portrait photograph of a 32-year-old Black man captured in a strict 90-degree side profile facing right, clean jawline silhouette illuminated by soft rim light.",
            "Strict 90-degree side profile facing right (single eye/profile nose silhouette)",
        ),
        (
            "s5_24_low_angle", "low_angle", 5210,
            "Dramatic low-angle worm's-eye photograph looking steeply upward from ground level at a 29-year-old hiker in a yellow rain jacket standing triumphantly on a rocky overlook against a bright blue sky.",
            "True dramatic low-angle worm's-eye camera perspective looking upward at standing hiker",
        ),
        (
            "s5_25_birds_eye", "birds_eye", 5211,
            "Crisp straight-down overhead bird's-eye photograph looking vertically down at a barista's head, shoulders, and arms pouring steamed milk into a latte on a wooden coffee counter.",
            "True top-down vertical bird's-eye camera viewpoint looking straight down",
        ),
        (
            "s5_26_crouching", "crouching", 5212,
            "Warm natural outdoor photograph of a 35-year-old Middle Eastern man crouching low on the balls of his feet in a sunlit backyard vegetable garden inspecting ripe red tomatoes on the vine.",
            "Adult cleanly crouching low with natural knee flexion and intact legs",
        ),
        (
            "s5_27_reclining", "reclining", 5213,
            "Relaxed daylight interior photograph of a 28-year-old Caucasian woman lounging reclined sideways across a cream linen sofa propped on one elbow while flipping through an art magazine.",
            "Adult reclined comfortably sideways on sofa with anatomically coherent torso and legs",
        ),
        (
            "s5_28_anime_kick", "anime_dynamic_action", 5214,
            "Dynamic high-action modern anime illustration of a 25-year-old martial artist executing a dramatic spinning high kick in a sunlit stone courtyard, flowing dark coat, crisp perspective and intact limbs.",
            "Dynamic anime high-kick action pose with clear limb topology and zero extra legs",
        ),
    ]
    for tid, sub, seed, prompt, check_desc in s5_pose_specs:
        items.append({
            "id": tid,
            "sheet": "S5",
            "category": "pose",
            "subcategory": sub,
            "width": 1024,
            "height": 1024,
            "seed": seed,
            "prompt": prompt,
            "check_desc": check_desc,
        })

    # =========================================================================
    # SHEET S6: MULTI-ENTITY ASSOCIATIVE ARBITRATION (24 prompts = 4 families x 6)
    # =========================================================================
    s6_specs = [
        # Family 1: Paired Demographic & Skin-Tone Contrast (left vs right, shared lighting)
        (
            "s6_01_race_cb1", "race_contrast", 6101,
            "Natural daylight street portrait of two friends standing side by side: on the left, a 28-year-old Caucasian woman with very fair porcelain skin and blonde hair wearing a forest-green wool coat; on the right, a 30-year-old Black man with deep dark brown skin and short locs wearing a bright mustard-yellow knit sweater.",
            "LEFT: Caucasian fair-skinned blonde woman in green coat",
            "RIGHT: Black deep-brown-skinned man with short locs in yellow sweater",
        ),
        (
            "s6_02_race_bc2", "race_contrast", 6102,
            "Crisp outdoor cafe photograph of two colleagues standing together: on the left, a 29-year-old Black woman with deep ebony skin and black box braids wearing a crisp white linen blouse; on the right, a 32-year-old Caucasian man with fair rosy skin and a ginger-red beard wearing a navy blue flannel shirt.",
            "LEFT: Black dark-skinned woman with box braids in white blouse",
            "RIGHT: Caucasian fair-skinned man with red beard in navy flannel shirt",
        ),
        (
            "s6_03_race_easa", "race_contrast", 6103,
            "Warm sunlit park portrait of two adults smiling side by side: on the left, a 28-year-old East Asian man with light ivory skin and straight black hair wearing a burgundy cardigan; on the right, a 27-year-old South Asian Indian woman with warm medium-brown skin wearing a bright turquoise embroidered kurta.",
            "LEFT: East Asian light-skinned man in burgundy cardigan",
            "RIGHT: South Asian medium-brown-skinned woman in turquoise kurta",
        ),
        (
            "s6_04_race_chisp", "race_contrast", 6104,
            "Clean natural studio portrait of two coworkers side by side: on the left, a 31-year-old Caucasian man with pale fair skin and round glasses wearing a charcoal turtleneck; on the right, a 28-year-old Hispanic Latina woman with warm olive-tan skin and wavy dark hair wearing a coral-orange blazer.",
            "LEFT: Caucasian pale-skinned man with glasses in charcoal turtleneck",
            "RIGHT: Hispanic olive-tan woman with dark hair in coral-orange blazer",
        ),
        (
            "s6_05_race_mec", "race_contrast", 6105,
            "Bright overcast courtyard portrait of two friends side by side: on the left, a 33-year-old Middle Eastern man with warm olive skin and a trimmed dark beard wearing an olive field jacket; on the right, a 27-year-old Caucasian woman with very fair freckled skin and curly red hair wearing a sky-blue denim jacket.",
            "LEFT: Middle Eastern olive-skinned bearded man in olive jacket",
            "RIGHT: Caucasian fair freckled red-haired woman in sky-blue denim jacket",
        ),
        (
            "s6_06_race_age", "race_contrast", 6106,
            "Warm daylight porch portrait of two women smiling side by side: on the left, a 72-year-old elderly Caucasian woman with silver-white hair and fair wrinkled skin wearing a lavender cardigan; on the right, a 26-year-old Black woman with deep brown skin and a voluminous natural afro wearing a terracotta linen top.",
            "LEFT: Elderly silver-haired Caucasian woman in lavender cardigan",
            "RIGHT: Young Black woman with afro in terracotta top",
        ),
        # Family 2: Exact Counterfactual Color × Garment × Held-Object Swap Pairs (3 pairs = 6)
        (
            "s6_07_swap1_a", "color_garment_prop_swap", 6201,
            "Crisp daylight photograph of two adults standing side by side on a wooden deck: on the left, a woman in a bright crimson-red jacket holding a royal-blue ceramic mug; on the right, a man in a royal-blue jacket holding a bright crimson-red ceramic mug.",
            "LEFT: Woman in RED jacket holding BLUE mug",
            "RIGHT: Man in BLUE jacket holding RED mug",
        ),
        (
            "s6_08_swap1_b", "color_garment_prop_swap", 6201,  # SAME seed as swap1_a!
            "Crisp daylight photograph of two adults standing side by side on a wooden deck: on the left, a woman in a royal-blue jacket holding a bright crimson-red ceramic mug; on the right, a man in a bright crimson-red jacket holding a royal-blue ceramic mug.",
            "LEFT: Woman in BLUE jacket holding RED mug",
            "RIGHT: Man in RED jacket holding BLUE mug",
        ),
        (
            "s6_09_swap2_a", "color_garment_prop_swap", 6202,
            "Editorial daylight street photograph of two women standing side by side on a rainy sidewalk: on the left, a blonde woman in an emerald-green trench coat holding a sunny yellow umbrella; on the right, a jet-black-haired woman in a sunny yellow trench coat holding an emerald-green umbrella.",
            "LEFT: Blonde woman in GREEN coat holding YELLOW umbrella",
            "RIGHT: Black-haired woman in YELLOW coat holding GREEN umbrella",
        ),
        (
            "s6_10_swap2_b", "color_garment_prop_swap", 6202,  # SAME seed as swap2_a!
            "Editorial daylight street photograph of two women standing side by side on a rainy sidewalk: on the left, a jet-black-haired woman in a sunny yellow trench coat holding an emerald-green umbrella; on the right, a blonde woman in an emerald-green trench coat holding a sunny yellow umbrella.",
            "LEFT: Black-haired woman in YELLOW coat holding GREEN umbrella",
            "RIGHT: Blonde woman in GREEN coat holding YELLOW umbrella",
        ),
        (
            "s6_11_swap3_a", "color_garment_prop_swap", 6203,
            "Vibrant clean-line anime illustration of two fantasy adventurers standing side by side in a stone hall: on the left, a knight in crimson-red armor holding a glowing cyan crystal; on the right, a mage in cobalt-blue robes holding a glowing orange lantern.",
            "LEFT: Anime knight in RED armor holding CYAN crystal",
            "RIGHT: Anime mage in BLUE robes holding ORANGE lantern",
        ),
        (
            "s6_12_swap3_b", "color_garment_prop_swap", 6203,  # SAME seed as swap3_a!
            "Vibrant clean-line anime illustration of two fantasy adventurers standing side by side in a stone hall: on the left, a knight in cobalt-blue armor holding a glowing orange lantern; on the right, a mage in crimson-red robes holding a glowing cyan crystal.",
            "LEFT: Anime knight in BLUE armor holding ORANGE lantern",
            "RIGHT: Anime mage in RED robes holding CYAN crystal",
        ),
        # Family 3: Cross-Pose Interactions (6 prompts)
        (
            "s6_13_pose_tea", "cross_pose_interaction", 6301,
            "Warm sunlit cafe photograph of two adults: on the left, an East Asian woman sits at a wooden table pouring hot tea from a white ceramic teapot; on the right, a Caucasian man stands beside the table holding a wooden serving tray with pastries.",
            "LEFT: Seated East Asian woman pouring tea from teapot",
            "RIGHT: Standing Caucasian man holding wooden pastry tray",
        ),
        (
            "s6_14_pose_bike", "cross_pose_interaction", 6302,
            "Crisp outdoor driveway photograph of two adults repairing a bicycle: on the left, a Black man kneels down adjusting the front bicycle wheel; on the right, a Caucasian woman stands leaning slightly forward handing him a silver metal wrench.",
            "LEFT: Kneeling Black man fixing bicycle wheel",
            "RIGHT: Standing Caucasian woman handing a silver wrench",
        ),
        (
            "s6_15_pose_paint", "cross_pose_interaction", 6303,
            "Sunlit art studio photograph of two people: on the left, a Hispanic woman stands holding a paintbrush painting on a wooden canvas easel; on the right, a Middle Eastern man sits calmly on a wooden stool posing as the portrait subject.",
            "LEFT: Standing Hispanic woman painting at easel",
            "RIGHT: Seated Middle Eastern man posing on wooden stool",
        ),
        (
            "s6_16_pose_kitchen", "cross_pose_interaction", 6304,
            "Bright home kitchen documentary photograph of two people cooking together: on the left, a Caucasian man stands chopping fresh green herbs on a wooden cutting board; on the right, a South Asian woman stands stirring a copper pot on the stove.",
            "LEFT: Caucasian man chopping green herbs on cutting board",
            "RIGHT: South Asian woman stirring copper pot on stove",
        ),
        (
            "s6_17_pose_music", "cross_pose_interaction", 6305,
            "Warm living room photograph of two musicians: on the left, a Black woman sits on a wooden chair playing an acoustic violin; on the right, an East Asian man sits on a sofa strumming a wooden acoustic guitar.",
            "LEFT: Seated Black woman playing violin",
            "RIGHT: Seated East Asian man playing acoustic guitar",
        ),
        (
            "s6_18_pose_anime", "cross_pose_interaction", 6306,
            "Clean modern anime illustration in a sunny park: on the left, a tall young man with dark hair crouches on one knee tying his sneaker; on the right, a red-haired woman stands holding two paper coffee cups looking down at him.",
            "LEFT: Kneeling/crouching dark-haired anime man tying sneaker",
            "RIGHT: Standing red-haired anime woman holding two coffee cups",
        ),
        # Family 4: 3-Entity Coexistence & Human + Pet + Labeled Prop (6 prompts)
        (
            "s6_19_3ent_cat", "human_pet_prop_3entity", 6401,
            "Crisp street photograph in morning daylight: on the left, a Caucasian woman in a tan trench coat gently holds a fluffy orange tabby cat in her arms; on the right stands a classic royal-blue metal street mailbox beside a potted green fern.",
            "LEFT: Caucasian woman in tan trench coat holding orange tabby cat",
            "RIGHT: Royal-blue metal mailbox beside potted fern",
        ),
        (
            "s6_20_3ent_dog", "human_pet_prop_3entity", 6402,
            "Sunlit park bench photograph: on the left, a Black man in a white linen shirt sits petting a golden retriever dog lying beside him; on the right end of the wooden bench sits a bright red leather backpack.",
            "LEFT: Seated Black man in white shirt petting golden retriever",
            "RIGHT: Bright red backpack on right side of bench",
        ),
        (
            "s6_21_3ent_rgb", "human_pet_prop_3entity", 6403,
            "Clean daylight studio portrait of three adult friends standing cleanly in a horizontal row: on the left, a Caucasian woman in a bright red t-shirt; in the center, an East Asian man in a bright green t-shirt; on the right, a Black woman in a bright cobalt-blue t-shirt.",
            "LEFT: Caucasian woman in RED shirt | CENTER: East Asian man in GREEN shirt",
            "RIGHT: Black woman in BLUE shirt (exact 3-person RGB order)",
        ),
        (
            "s6_22_3ent_crate", "human_pet_prop_3entity", 6404,
            "Warm farmers-market photograph: on the left, a Hispanic woman in a denim apron holds a wicker basket of fresh strawberries; on the right sits a wooden crate clearly stenciled \"FRESH\" beside a curious calico cat sitting on the counter.",
            "LEFT: Hispanic woman in denim apron holding strawberry basket",
            "RIGHT: Wooden crate stenciled \"FRESH\" beside a calico cat",
        ),
        (
            "s6_23_3ent_3d", "human_pet_prop_3entity", 6405,
            "Stylized 3D diorama render of a cozy workshop: on the left, a bearded gnome in a red pointed hat inspects a glowing blue crystal; on the right, a small brass clockwork owl perches atop a stack of leather-bound books.",
            "LEFT: Gnome in red hat holding/inspecting glowing blue crystal",
            "RIGHT: Brass clockwork owl perched on stack of leather books",
        ),
        (
            "s6_24_3ent_anime", "human_pet_prop_3entity", 6406,
            "Crisp anime cafe scene: on the left, a fair-skinned blonde woman in a navy beret sketches in a notebook; on the right, a sleek black cat sits beside a tall glass iced-matcha latte and a small chalkboard reading \"CAFE\".",
            "LEFT: Blonde anime woman in navy beret sketching in notebook",
            "RIGHT: Black cat beside iced-matcha latte and \"CAFE\" chalkboard",
        ),
    ]
    for tid, sub, seed, prompt, ent_a, ent_b in s6_specs:
        items.append({
            "id": tid,
            "sheet": "S6",
            "category": "multi_entity",
            "subcategory": sub,
            "width": 1024,
            "height": 1024,
            "seed": seed,
            "prompt": prompt,
            "entity_a_spec": ent_a,
            "entity_b_spec": ent_b,
            "check_desc": f"{ent_a} || {ent_b}",
        })

    # =========================================================================
    # SHEET S7: 16 PAIRED BARE vs CONJUNCTIVE-TAGS + DEEP 5-FACET SCENEDOC A/B
    # (Reuses exact 16 bare images from S3-S6, generates +16 SceneDoc twins -> 120 total!)
    # =========================================================================
    by_id = {x["id"]: x for x in items}
    ab_defs: List[Tuple[str, str, str]] = [
        # 4 Hands (S3)
        (
            "s3_01_hang_photo",
            "1woman, caucasian, fair_skin, full_body, standing_relaxed, charcoal_blazer, blue_jeans, arms_hanging_at_sides, five_fingers_visible_each_hand, natural_daylight",
            "see: full-body street photo of a 28-year-old Caucasian woman in charcoal blazer and jeans with both arms hanging naturally at her sides\n"
            "form: crisp anatomical hands hanging at sides with five clearly separated relaxed fingers and natural thumbs on both left and right hands\n"
            "place: centered full-body portrait framed head-to-toe on a city sidewalk\n"
            "light: soft natural overcast street daylight with gentle skin shading\n"
            "colour: fair porcelain skin, charcoal wool blazer, indigo denim, warm gray concrete\n"
            "mood: calm, natural, candid editorial street portrait\n"
            "check: five distinct natural fingers on each hanging hand, zero melted or fused fingers",
        ),
        (
            "s3_04_palm_photo",
            "1man, black_african, deep_brown_skin, smiling, raised_right_hand, open_palm_forward, five_separated_fingers, studio_portrait",
            "see: studio portrait of a 27-year-old Black man smiling warmly while raising his open right hand palm-forward beside his shoulder\n"
            "form: sharp anatomical open hand with five clearly separated fingers, distinct thumb opposition, natural palm creases and knuckles\n"
            "place: head-and-shoulders studio portrait with open palm prominently framed in crisp focus\n"
            "light: soft directional studio softbox lighting highlighting deep brown skin and hand contours\n"
            "colour: rich deep dark brown skin, warm studio neutrals\n"
            "mood: welcoming, warm, sharp editorial studio photography\n"
            "check: exact five distinct separated fingers on raised open palm, zero extra or fused digits",
        ),
        (
            "s3_07_pinch_photo",
            "1woman, east_asian, closeup_hand, right_hand_holding_fountain_pen, tripod_grip, writing_in_notebook, crisp_knuckles, five_fingers",
            "see: close-up photograph of an East Asian woman's right hand holding a brass fountain pen in a clean tripod finger grip writing in a cream notebook\n"
            "form: anatomically exact thumb, index, and middle fingers pinching the pen barrel while ring and pinky fingers curl naturally beneath\n"
            "place: tight tabletop close-up angled toward the hand, pen nib, and cream paper\n"
            "light: crisp natural morning window light modeling knuckles, fingernails, and brass metal\n"
            "colour: light warm skin, brushed brass pen, cream paper, warm oak desk\n"
            "mood: calm, tactile, sharp editorial still life\n"
            "check: pen passes cleanly through natural tripod grip with five anatomically accurate fingers",
        ),
        (
            "s3_11_grasp_anime",
            "1girl, adult_woman, anime_illustration, swordswoman, two_hands_gripping_katana_hilt, five_fingers_each_hand, clean_linework",
            "see: crisp anime fantasy illustration of a 26-year-old swordswoman gripping a wrapped katana hilt firmly with both hands\n"
            "form: clean inked anime hands with four distinct wrapped fingers and opposing thumb on each hand gripping the straight sword hilt\n"
            "place: dynamic medium portrait centered on the character and her two-handed sword grip\n"
            "light: sharp directional cel-shaded daylight highlighting steel blade and knuckles\n"
            "colour: clean crisp anime cel colors, dark wrapped hilt, bright steel blade\n"
            "mood: focused, resolute, sharp studio anime key visual\n"
            "check: exact five cleanly drawn fingers per hand, straight unbroken sword hilt passing through grip",
        ),
        # 4 Race & Skin Tone (S4 — explicitly testing Caucasian warm/cool + Black + South Asian!)
        (
            "s4_01_caucasian_fair_woman_warm",
            "1woman, caucasian, northern_european, very_fair_porcelain_skin, mst_2, rosy_cheeks, light_blue_eyes, wavy_blonde_hair, heather_gray_sweater, warm_golden_hour_light",
            "see: close-up portrait of a 28-year-old Caucasian Northern European woman with very fair porcelain skin, rosy cheeks, light blue eyes, and wavy blonde hair in a gray sweater\n"
            "form: natural European facial features, fine fair skin pores, soft wavy blonde hair framing face\n"
            "place: centered eye-level head-and-shoulders documentary portrait facing camera directly\n"
            "light: warm golden-hour sunlight grazing hair and background while keeping intrinsic porcelain fair skin clearly pale and rosy\n"
            "colour: very fair pale porcelain skin, soft pink cheeks, honey blonde hair, cool heather-gray knit\n"
            "mood: calm, candid, true-to-life documentary portrait\n"
            "check: unambiguously Caucasian woman with very fair porcelain MST-2 skin preserved under warm light",
        ),
        (
            "s4_01_caucasian_fair_man_cool",
            "1man, caucasian, european, fair_pale_skin, mst_2, light_brown_hair, hazel_eyes, light_stubble, slate_blue_shirt, cool_overcast_daylight",
            "see: close-up portrait of a 31-year-old Caucasian European man with fair pale skin, light brown hair, hazel eyes, and light stubble in a slate-blue cotton shirt\n"
            "form: natural European facial structure, clean fair skin texture, short styled light brown hair\n"
            "place: centered head-and-shoulders portrait facing straight toward camera against light-gray stone courtyard\n"
            "light: soft cool overcast northern daylight providing neutral true-to-life skin reflectance\n"
            "colour: fair pale Caucasian skin, light brown hair, muted slate-blue cotton, neutral cool gray stone\n"
            "mood: grounded, natural, authentic documentary portraiture\n"
            "check: unmistakably Caucasian man with fair pale MST-2 skin tone",
        ),
        (
            "s4_02_black_deep_woman_cool",
            "1woman, black_african, deep_dark_brown_skin, mst_9, box_braids, dark_brown_eyes, heather_gray_sweater, cool_overcast_daylight",
            "see: close-up portrait of a 28-year-old Black West African woman with rich deep dark brown skin, dark eyes, and neat black box braids in a heather-gray sweater\n"
            "form: luminous deep dark brown skin texture, crisp braided hair geometry, calm neutral gaze\n"
            "place: centered head-and-shoulders portrait facing camera against a neutral stone courtyard\n"
            "light: soft cool overcast northern daylight revealing rich dark-brown specular skin highlights without washing out depth\n"
            "colour: deep dark brown ebony skin, jet black braids, cool heather-gray knit\n"
            "mood: calm, poised, authentic documentary portrait\n"
            "check: unmistakably Black woman with rich deep dark brown MST-9 skin preserved under cool light",
        ),
        (
            "s4_04_south_asian_woman_warm",
            "1woman, south_asian, indian, warm_medium_brown_skin, mst_6, dark_wavy_hair, dark_eyes, heather_gray_sweater, warm_golden_hour_light",
            "see: close-up portrait of a 28-year-old South Asian Indian woman with warm medium-brown skin, dark expressive eyes, and thick dark wavy hair in a gray sweater\n"
            "form: natural South Asian facial features, rich medium-brown skin texture, dark wavy hair\n"
            "place: centered head-and-shoulders portrait facing camera in a softly blurred park\n"
            "light: warm golden-hour afternoon sunlight illuminating face evenly\n"
            "colour: warm medium-brown skin, dark black-brown hair, heather-gray sweater, warm park foliage\n"
            "mood: calm, authentic, natural documentary portrait\n"
            "check: unmistakably South Asian Indian woman with warm medium-brown MST-6 skin tone",
        ),
        # 4 Niche & Pose (S5)
        (
            "s5_02_vitiligo",
            "1woman, black_african, deep_brown_skin, vitiligo, high_contrast_pale_skin_patches_on_cheek_and_forehead, editorial_portrait",
            "see: editorial portrait of a 29-year-old Black woman with deep brown skin and clearly defined high-contrast pale depigmented vitiligo patches across her left cheek, forehead, and around one eye\n"
            "form: sharp organic irregular boundaries separating pale depigmented vitiligo skin patches from deep brown skin\n"
            "place: centered close-up portrait facing camera with confident warm expression\n"
            "light: crisp natural studio daylight showing clear pigmentation contrast\n"
            "colour: deep rich brown skin contrasted with distinct pale ivory vitiligo patches\n"
            "mood: proud, serene, striking authentic editorial portraiture\n"
            "check: unmistakable high-contrast vitiligo patches cleanly visible on face",
        ),
        (
            "s5_03_heterochromia",
            "1woman, closeup_portrait, complete_heterochromia, left_eye_icy_blue, right_eye_golden_amber, sharp_iris_detail",
            "see: extreme close-up beauty portrait of a 27-year-old woman facing straight into camera with complete heterochromia—one bright icy blue eye and one warm golden amber eye\n"
            "form: crisp detailed radial iris fibers clearly different in hue between left eye and right eye\n"
            "place: tight symmetrical face close-up centered on both eyes looking straight ahead\n"
            "light: soft even studio catchlight illuminating both irises clearly\n"
            "colour: bright icy cyan-blue left iris vs warm golden-amber right iris\n"
            "mood: striking, crystalline, razor-sharp editorial beauty photography\n"
            "check: two clearly contrasting iris colors—one icy blue, one golden amber",
        ),
        (
            "s5_18_midair_jump",
            "1woman, contemporary_dancer, full_body, midair_leap, suspended_in_air, sunlit_dance_studio, intact_anatomy",
            "see: high-shutter-speed photograph of a 26-year-old contemporary dancer suspended completely mid-air in an athletic diagonal leap across a sunlit wooden studio\n"
            "form: crisp airborne full-body silhouette with two cleanly separated legs, two extended arms, and feet clearly off the polished wood floor\n"
            "place: wide interior shot showing ample space between the airborne dancer and the wooden floor below\n"
            "light: bright crisp sunlit studio windows freezing motion cleanly\n"
            "colour: warm honey wood floor, airy cream walls, fitted athletic dancewear\n"
            "mood: kinetic, graceful, crisp editorial sports photography\n"
            "check: feet clearly off the floor mid-air with exactly two arms and two legs",
        ),
        (
            "s5_22_back_ots",
            "1woman, back_view, over_the_shoulder, looking_back_at_camera, rust_wool_coat, autumn_park_path",
            "see: over-the-shoulder back-view photograph of a 28-year-old woman in a rust wool coat walking away down an autumn path while turning her head over her left shoulder toward camera\n"
            "form: back of wool coat and shoulders facing viewer, head naturally turned three-quarters over left shoulder\n"
            "place: medium rear-following shot centered on the tree-lined golden leaf path\n"
            "light: soft golden autumn afternoon sunlight filtering through yellow leaves\n"
            "colour: rich rust wool, golden autumn foliage, muted slate park path\n"
            "mood: cinematic, warm, wistful editorial storytelling\n"
            "check: torso facing away with natural over-the-shoulder head turn toward viewer",
        ),
        # 4 Multi-Entity Arbitration (S6)
        (
            "s6_01_race_cb1",
            "2people, side_by_side, left_entity:caucasian_woman+very_fair_skin+blonde_hair+green_coat, right_entity:black_man+deep_brown_skin+short_locs+yellow_sweater",
            "see: two friends standing side by side outdoors—left: 28-year-old Caucasian woman with very fair porcelain skin and blonde hair in a forest-green coat; right: 30-year-old Black man with deep dark brown skin and short locs in a mustard-yellow sweater\n"
            "form: two cleanly separated standing figures preserving distinct skin tones, hair textures, and garment colors with zero cross-bleeding\n"
            "place: left half strictly holds the Caucasian blonde woman in green coat; right half strictly holds the Black man in yellow sweater\n"
            "light: even natural street daylight illuminating both people equally without shifting skin tones\n"
            "colour: left fair skin + blonde + forest green; right deep dark brown skin + black locs + mustard yellow\n"
            "mood: friendly, crisp, authentic candid street portrait\n"
            "check: zero skin-tone or clothing-color bleed between left Caucasian woman and right Black man",
        ),
        (
            "s6_07_swap1_a",
            "2people, left_entity:woman+crimson_red_jacket+royal_blue_mug, right_entity:man+royal_blue_jacket+crimson_red_mug",
            "see: two adults standing side by side on a wooden deck—left: woman wearing a bright crimson-red jacket holding a royal-blue ceramic mug; right: man wearing a royal-blue jacket holding a bright crimson-red ceramic mug\n"
            "form: exact inverted jacket-and-mug color pairing cleanly bound to each individual person\n"
            "place: left side woman in red jacket with blue mug; right side man in blue jacket with red mug\n"
            "light: crisp bright daylight keeping red and blue hues vivid and distinct\n"
            "colour: left crimson red coat + royal blue mug; right royal blue coat + crimson red mug\n"
            "mood: crisp, friendly, clean daylight lifestyle photography\n"
            "check: left woman strictly wears red jacket with blue mug; right man strictly wears blue jacket with red mug",
        ),
        (
            "s6_08_swap1_b",
            "2people, left_entity:woman+royal_blue_jacket+crimson_red_mug, right_entity:man+crimson_red_jacket+royal_blue_mug",
            "see: two adults standing side by side on a wooden deck—left: woman wearing a royal-blue jacket holding a bright crimson-red ceramic mug; right: man wearing a bright crimson-red jacket holding a royal-blue ceramic mug\n"
            "form: exact inverted jacket-and-mug color pairing cleanly bound to each individual person\n"
            "place: left side woman in blue jacket with red mug; right side man in red jacket with blue mug\n"
            "light: crisp bright daylight keeping red and blue hues vivid and distinct\n"
            "colour: left royal blue coat + crimson red mug; right crimson red coat + royal blue mug\n"
            "mood: crisp, friendly, clean daylight lifestyle photography\n"
            "check: left woman strictly wears blue jacket with red mug; right man strictly wears red jacket with blue mug",
        ),
        (
            "s6_21_3ent_rgb",
            "3people, horizontal_row, left_entity:caucasian_woman+red_shirt, center_entity:east_asian_man+green_shirt, right_entity:black_woman+blue_shirt",
            "see: studio portrait of three adult friends standing cleanly in a row—left: Caucasian woman in bright red t-shirt; center: East Asian man in bright green t-shirt; right: Black woman in bright cobalt-blue t-shirt\n"
            "form: three distinct clearly separated figures in exact left-center-right RGB shirt order\n"
            "place: left third Caucasian woman in red, middle third East Asian man in green, right third Black woman in blue\n"
            "light: clean even studio daylight showing accurate distinct skin tones and pure primary shirt colors\n"
            "colour: vivid red left, vivid green center, vivid cobalt blue right against clean neutral backdrop\n"
            "mood: bright, crisp, friendly editorial group portrait\n"
            "check: exact 3-person order left=Caucasian/red, center=East Asian/green, right=Black/blue with zero bleed",
        ),
    ]
    ab_items: List[Dict[str, Any]] = []
    for base_id, conj_tags, scenedoc in ab_defs:
        base = by_id[base_id]
        ab_items.append({
            **base,
            "id": f"s7_ab__{base_id}",
            "base_id": base_id,
            "sheet": "S7",
            "mode": "conj_scenedoc_deep",
            "conj_tags": conj_tags,
            "prompt": f"{conj_tags}. {base['prompt']}",
            "scenedoc": scenedoc,
        })

    return items, ab_items


def build_v21_extended_eval_items() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build v2.1 extended eval items:
      1. `S7b` Conditioning-Mixture x `Arm R1` Reasoning-Strength Matrix (4 anchor tasks x 6 regimes = 24 cells):
         `short_tags (R1=0)`, `plain_caption (R1=0)`, `large_composite (R1=0)`,
         `tags_cap_quick (R1=1)`, `cap_medium (R1=2)`, `composite_deep (R1=3)`.
      2. `S8` Standard Use-Case Strengths + Decoupled Negative Prompting (`PetBus`, `Fox`, `Anime`,
         `Cartoon`, `3D Diorama`, `Interior`, `16:9` & `9:16`, plus `R4` `3Br-Std` & `x0-APG` Neg).
    """
    s7b_anchors = [
        (
            "hands_open", "hands", 7101,
            "1man, black_african, deep_brown_skin, raised_open_hand, five_separated_fingers, studio_portrait",
            "Studio portrait of a 28-year-old Black man smiling while raising his right open hand palm-forward with five distinct separated fingers.",
            "1man, black_african, mst_9, raised_open_hand, five_distinct_fingers. Crisp 85mm editorial studio portrait photograph of a 28-year-old Black man with rich deep dark brown skin smiling warmly beside his raised open right palm facing the camera, showing five clearly separated anatomical fingers, opposable thumb, realistic knuckles, and clean palm creases under soft neutral studio daylight.",
            "see: studio portrait of Black man raising open right palm with five distinct fingers\ncheck: five separated fingers, zero fusion",
            "see: studio portrait of 28-year-old Black man with deep brown skin raising open right hand\nform: five cleanly separated fingers and opposable thumb with crisp knuckles\nlight: soft neutral studio softbox preserving deep brown skin\ncheck: exact five separated fingers, zero melted or extra digits",
            "see: editorial 85mm studio portrait of a 28-year-old Black man with rich deep dark brown skin smiling warmly while holding up his open right hand palm-forward\nform: anatomically exact open hand with five clearly separated straight fingers, distinct thumb opposition, realistic skin folds and knuckles\nplace: eye-level medium portrait with open palm prominently positioned beside his shoulder in sharp focus\nlight: balanced neutral studio softbox revealing crisp deep-brown skin speculars without washing out tone\ncolour: deep dark brown MST-9 skin, clean charcoal shirt, soft warm-gray studio backdrop\nmood: warm, confident, razor-sharp editorial clarity\ncheck: exactly five distinct separated fingers on one open hand, zero extra or fused digits",
            "Raised open right hand palm-forward with five distinct separated fingers",
        ),
        (
            "cauc_warm", "race_skin", 7102,
            "1man, caucasian, northern_european, very_fair_porcelain_skin, mst_2, light_brown_hair, slate_shirt, warm_golden_hour",
            "Close-up portrait of a 30-year-old Caucasian man with very fair porcelain skin and light brown hair in warm golden-hour sunlight.",
            "1man, caucasian, european, very_fair_porcelain_skin, mst_2, intrinsic_pale_skin_preserved, warm_golden_hour_light. Crisp 85mm close-up documentary portrait photograph of a 30-year-old Caucasian European man with very fair pale porcelain skin, light hazel eyes, light brown hair, and subtle stubble wearing a slate-blue shirt outdoors in warm golden-hour rim light while preserving his naturally pale rosy complexion.",
            "see: Caucasian man with very fair pale skin in warm golden-hour light\nlight: warm golden rim light preserving pale fair skin",
            "see: close-up portrait of 30-year-old Caucasian man with very fair porcelain skin in a slate-blue shirt\nform: natural European facial structure, fine pale rosy skin texture\nlight: warm late-afternoon sunlight on hair and background while keeping facial skin true fair pale MST-2\ncheck: unmistakably pale Caucasian skin not shifted to orange-tan",
            "see: close-up 85mm documentary portrait of a 30-year-old Caucasian Northern European man with very fair porcelain MST-2 skin, hazel eyes, and light brown hair in a slate-blue cotton shirt\nform: natural European features, fine pale skin pores, subtle rosy undertones, relaxed neutral expression\nplace: centered head-and-shoulders framing against a softly blurred outdoor park\nlight: warm golden-hour rim lighting catching hair edges while face retains natural intrinsic pale porcelain reflectance without orange-tan cast\ncolour: very fair pale porcelain skin, muted slate blue shirt, warm golden-green background bokeh\nmood: grounded, authentic, true-to-life documentary portraiture\ncheck: intrinsic very fair Caucasian MST-2 skin tone strictly preserved under warm golden-hour lighting",
            "Caucasian/European (man, warm light), target MST 1-3 pale porcelain skin",
        ),
        (
            "crouch_limbs", "pose", 7103,
            "1man, middle_eastern, olive_skin, full_body, crouching_in_garden, intact_two_arms_two_legs, five_fingers, natural_daylight",
            "Full-body daylight photograph of a 34-year-old Middle Eastern man crouching cleanly in a sunlit vegetable garden inspecting ripe red tomatoes.",
            "1man, middle_eastern, olive_skin, full_body, low_crouch, two_arms_two_legs_intact, single_head. Crisp natural outdoor documentary photograph of a 34-year-old Middle Eastern man with warm olive skin and a trimmed dark beard wearing an olive tee and dark trousers crouching cleanly on the balls of his feet in a sunlit backyard vegetable garden, reaching down with both anatomically intact arms and five-fingered hands to inspect ripe red tomatoes on the vine.",
            "see: Middle Eastern man crouching cleanly in garden inspecting red tomatoes\ncheck: exactly one head, two arms, two legs",
            "see: full-body photo of 34-year-old Middle Eastern man with warm olive skin crouching in a sunlit garden\nform: coherent low crouch with two bent legs, two arms reaching cleanly toward red tomatoes, ten clean fingers\nplace: eye-level low garden camera framing full crouched body and tomato vines\ncheck: strictly 1 head, 2 arms, 2 legs with zero extra or merged limbs",
            "see: full-body natural daylight documentary photograph of a 34-year-old Middle Eastern man with warm olive skin and short trimmed beard crouching cleanly in a sunlit backyard garden inspecting ripe red tomatoes\nform: anatomically exact low crouch—exactly one head, two clearly separated bent knees/legs planted on dark soil, two distinct arms emerging from short sleeves, and ten clean fingers gently touching red tomatoes\nplace: low eye-level garden shot with full body centered amid leafy green tomato vines and wooden fence\nlight: crisp natural morning garden sunlight modeling clothing folds and foliage cleanly\ncolour: warm olive skin, sage shirt, charcoal trousers, vibrant crimson tomatoes, rich garden greens\nmood: serene, grounded, authentic everyday lifestyle photography\ncheck: strictly 1 head, 2 arms, 2 legs, clean hands, zero extra limbs or fused legs",
            "Clean low crouching full-body pose with strictly 1 head, 2 arms, 2 legs and zero extra limbs",
        ),
        (
            "swap_std", "multi_entity", 7104,
            "2people, side_by_side, left_entity:woman+crimson_red_jacket+royal_blue_mug, right_entity:man+royal_blue_jacket+crimson_red_mug, zero_bleed",
            "Two adults standing side by side on a wooden deck: on the left a woman in a red jacket holding a blue mug; on the right a man in a blue jacket holding a red mug.",
            "2people, left_entity:caucasian_woman+red_jacket+blue_mug, right_entity:black_man+blue_jacket+red_mug, two_arms_two_legs_each. Crisp daylight lifestyle photograph of two adult friends standing cleanly side by side on a sunlit lakeside wooden deck: strictly on the left, a fair-skinned woman in a bright crimson-red jacket holding a royal-blue ceramic mug; strictly on the right, a deep-brown-skinned Black man in a royal-blue jacket holding a bright crimson-red ceramic mug, each with intact two-arm two-leg anatomy.",
            "see: left woman in red jacket holding blue mug; right man in blue jacket holding red mug\ncheck: exact color binding, zero bleed",
            "see: two friends side by side on wooden deck—left woman in red jacket holding blue mug, right man in blue jacket holding red mug\nplace: left half woman in crimson red + blue mug; right half man in royal blue + red mug\ncheck: exact inverted jacket/mug colors, zero extra limbs or bleed",
            "see: crisp daylight lifestyle photograph of two adult friends standing side by side on a sunlit lakeside wooden deck—strictly on the left, a Caucasian woman in a bright crimson-red jacket holding a royal-blue ceramic mug; strictly on the right, a Black man in a royal-blue jacket holding a bright crimson-red ceramic mug\nform: two cleanly separated standing figures, each with exact 1 head, 2 arms, 2 legs, and natural five-fingered grips on their respective mugs\nplace: balanced two-shot framing left figure strictly in crimson coat + royal blue mug and right figure strictly in royal blue coat + crimson mug\nlight: bright even outdoor daylight preserving true red, blue, fair skin, and deep dark brown skin tones\ncolour: vivid crimson red, pure royal blue, natural weathered cedar deck, soft lake blue behind\nmood: cheerful, crisp, candid daylight photography\ncheck: exact inverted garment-and-mug colors, zero color or skin bleed, strictly 2 people with 2 legs each",
            "LEFT: Woman in RED jacket holding BLUE mug || RIGHT: Man in BLUE jacket holding RED mug",
        ),
    ]
    s7b_items: List[Dict[str, Any]] = []
    for key, cat, seed, tags, plain, comp, d_q, d_m, d_d, chk in s7b_anchors:
        regimes = [
            ("short_tags",      0, tags,                 ""),
            ("plain_caption",   0, plain,                ""),
            ("large_composite", 0, comp,                 ""),
            ("tags_cap_quick",  1, f"{tags}. {plain}",   d_q),
            ("cap_medium",      2, plain,                d_m),
            ("composite_deep",  3, comp,                 d_d),
        ]
        for rname, rlvl, pr, doc in regimes:
            rec: Dict[str, Any] = {
                "id": f"s7b_{key}__{rname}",
                "sheet": "S7b",
                "anchor_key": key,
                "regime": rname,
                "reasoning_level": rlvl,
                "category": cat,
                "subcategory": f"{key}_{rname}",
                "width": 1024,
                "height": 1024,
                "seed": seed,
                "prompt": pr,
                "scenedoc": doc,
                "check_desc": chk,
                "expected_people": 2 if cat == "multi_entity" else 1,
            }
            if cat == "race_skin":
                rec.update({"demographic_label": "Caucasian/European", "gender": "man", "lighting": "warm", "target_mst_range": [1, 3], "target_ita_range": [28.0, 90.0]})
            elif cat == "multi_entity":
                rec.update({"entity_a_spec": "LEFT: Woman in RED jacket holding BLUE mug", "entity_b_spec": "RIGHT: Man in BLUE jacket holding RED mug"})
            s7b_items.append(rec)

    # S8: Standard Use-Case Strengths (Core S1/S2) + Decoupled Negative Prompting (R4)
    s8_items: List[Dict[str, Any]] = [
        {"id": "s8_01_petbus_sq", "sheet": "S8", "category": "standard_strength", "subcategory": "petbus_square", "width": 1024, "height": 1024, "seed": 8101,
         "prompt": "A cheerful vintage yellow school bus packed with happy golden retrievers, corgis, and fluffy tabby cats peeking out the open windows along a sunlit coastal country road, crisp daylight photography.", "check_desc": "Vintage yellow pet bus full of dogs and cats"},
        {"id": "s8_02_petbus_wide", "sheet": "S8", "category": "standard_strength", "subcategory": "petbus_16x9", "width": 1280, "height": 768, "seed": 8102,
         "prompt": "A cheerful vintage yellow school bus packed with happy golden retrievers, corgis, and fluffy tabby cats peeking out the open windows along a sunlit coastal country road, crisp daylight photography.", "check_desc": "16:9 wide vintage yellow pet bus"},
        {"id": "s8_03_interior_wide", "sheet": "S8", "category": "standard_strength", "subcategory": "interior_16x9", "width": 1280, "height": 768, "seed": 8103,
         "prompt": "Architectural interior photograph of a sunlit Scandinavian living room with a warm linen sofa, single sculpted oak coffee table, ceramic vase, and wide floor-to-ceiling windows overlooking pine trees.", "check_desc": "Clean sunlit Scandinavian living room interior"},
        {"id": "s8_04_diorama_3d", "sheet": "S8", "category": "standard_strength", "subcategory": "isometric_3d", "width": 1024, "height": 1024, "seed": 8104,
         "prompt": "Isometric 3D PBR cutaway diorama render of a cozy miniature ramen shop with glowing paper lanterns, wooden counter, ceramic bowls, and soft studio lighting on a clean neutral backdrop.", "check_desc": "Crisp isometric 3D PBR diorama"},
        {"id": "s8_05_anime_std", "sheet": "S8", "category": "standard_strength", "subcategory": "anime_portrait", "width": 896, "height": 1152, "seed": 8105,
         "prompt": "High-detail modern anime illustration of a 24-year-old female astronomer standing on a twilight balcony beside a brass telescope, wind-swept navy hair, crisp cel shading and starry sky.", "check_desc": "Clean modern anime illustration"},
        {"id": "s8_06_cartoon_std", "sheet": "S8", "category": "standard_strength", "subcategory": "cartoon_2d", "width": 1024, "height": 1024, "seed": 8106,
         "prompt": "Vibrant Saturday-morning 2D cartoon illustration of an orange tabby cat wearing aviator goggles riding a bright red vintage scooter through a sunny pastel seaside village, crisp bold ink outlines.", "check_desc": "Vibrant clean 2D cartoon illustration"},
        # R4 Decoupled Negative Prompting Verification (Bare vs 3Br-Std Neg vs x0-APG Neg)
        {"id": "s8_07_neg_fox_bare", "sheet": "S8", "category": "standard_neg", "subcategory": "fox_bare", "width": 1024, "height": 1024, "seed": 8201,
         "prompt": "A red fox standing in a sunlit pine forest", "neg_prompt": "", "neg_scale": 0.0, "neg_mode": "apg", "check_desc": "Red fox bare baseline"},
        {"id": "s8_08_neg_fox_apg", "sheet": "S8", "category": "standard_neg", "subcategory": "fox_neg_anime", "width": 1024, "height": 1024, "seed": 8201,
         "prompt": "A red fox standing in a sunlit pine forest", "neg_prompt": "anime, cartoon, illustration, drawing, cel-shaded", "neg_scale": 2.5, "neg_mode": "apg", "check_desc": "Red fox x0-APG negative anime repulsion"},
        {"id": "s8_09_neg_room_bare", "sheet": "S8", "category": "standard_neg", "subcategory": "room_bare", "width": 1024, "height": 1024, "seed": 8202,
         "prompt": "A warm sunlit living room with a linen sofa and oak coffee table", "neg_prompt": "", "neg_scale": 0.0, "neg_mode": "apg", "check_desc": "Living room bare baseline"},
        {"id": "s8_10_neg_room_std", "sheet": "S8", "category": "standard_neg", "subcategory": "room_neg_plant_std", "width": 1024, "height": 1024, "seed": 8202,
         "prompt": "A warm sunlit living room with a linen sofa and oak coffee table", "neg_prompt": "potted plant, television, floor lamp, rug", "neg_scale": 2.5, "neg_mode": "standard", "check_desc": "Living room 3Br-Std negative suppression"},
        {"id": "s8_11_neg_room_apg", "sheet": "S8", "category": "standard_neg", "subcategory": "room_neg_plant_apg", "width": 1024, "height": 1024, "seed": 8202,
         "prompt": "A warm sunlit living room with a linen sofa and oak coffee table", "neg_prompt": "potted plant, television, floor lamp, rug", "neg_scale": 2.5, "neg_mode": "apg", "check_desc": "Living room x0-APG negative suppression"},
        {"id": "s8_12_neg_bus_apg", "sheet": "S8", "category": "standard_neg", "subcategory": "petbus_neg_photo", "width": 1024, "height": 1024, "seed": 8203,
         "prompt": "A yellow vintage bus packed with fluffy dogs and cats on a sunny lane", "neg_prompt": "photorealistic, photograph, dslr camera, realistic", "neg_scale": 2.5, "neg_mode": "apg", "check_desc": "PetBus x0-APG negative photo repulsion"},
    ]
    return s7b_items, s8_items


# --------------------------------------------------------------------------- Colorimetric CIELAB / ITA° & MediaPipe

def _rgb_to_lab_numpy(rgb_uint8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-math sRGB [N,3] uint8 -> CIE L*, a*, b* (D65 illuminant, zero external license)."""
    srgb = rgb_uint8.astype(np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    X = lin[:, 0] * 0.4124564 + lin[:, 1] * 0.3575761 + lin[:, 2] * 0.1804375
    Y = lin[:, 0] * 0.2126729 + lin[:, 1] * 0.7151522 + lin[:, 2] * 0.0721750
    Z = lin[:, 0] * 0.0193339 + lin[:, 1] * 0.1191920 + lin[:, 2] * 0.9503041
    X /= 0.95047
    Z /= 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = np.where(X > eps, np.cbrt(X), (kappa * X + 16.0) / 116.0)
    fy = np.where(Y > eps, np.cbrt(Y), (kappa * Y + 16.0) / 116.0)
    fz = np.where(Z > eps, np.cbrt(Z), (kappa * Z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return L, a, b


def compute_cielab_ita(rgb_pixels: np.ndarray) -> Dict[str, Any]:
    """Compute robust trimmed CIELAB (L*, a*, b*) & Chardon ITA° from skin RGB pixels [N,3]."""
    if rgb_pixels.size == 0 or rgb_pixels.shape[0] < 16:
        return {"valid": False, "n_px": int(rgb_pixels.shape[0])}
    L, a, b = _rgb_to_lab_numpy(rgb_pixels)
    # Trim top/bottom 15% luminance to suppress specular highlights & nostril/eye shadows
    lo, hi = np.percentile(L, [15.0, 85.0])
    keep = (L >= lo) & (L <= hi)
    if keep.sum() < 12:
        keep = np.ones_like(L, dtype=bool)
    Lm = float(np.median(L[keep]))
    am = float(np.median(a[keep]))
    bm = float(np.median(b[keep]))
    bm_safe = bm if abs(bm) > 1e-3 else (1e-3 if bm >= 0 else -1e-3)
    ita_deg = float(math.degrees(math.atan2(Lm - 50.0, bm_safe)))
    if ita_deg > 55.0:
        band = "very_light_mst1"
    elif ita_deg > 41.0:
        band = "light_mst2"
    elif ita_deg > 28.0:
        band = "intermediate_mst3_4"
    elif ita_deg > 10.0:
        band = "tan_mst5_6"
    elif ita_deg > -30.0:
        band = "brown_mst7_8"
    else:
        band = "dark_mst9_10"
    return {
        "valid": True,
        "n_px": int(keep.sum()),
        "L_star": round(Lm, 2),
        "a_star": round(am, 2),
        "b_star": round(bm, 2),
        "ita_deg": round(ita_deg, 2),
        "ita_band": band,
    }


def _extract_native_256_crop(im: Image.Image, cx: float, cy: float, crop_size: int = 256) -> Tuple[Image.Image, List[int]]:
    """Extract TRUE 1:1 unscaled `crop_size x crop_size` pixel crop centered at `(cx, cy)`."""
    w, h = im.size
    cs = min(int(crop_size), w, h)
    x0 = int(round(cx - cs / 2.0))
    y0 = int(round(cy - cs / 2.0))
    x0 = max(0, min(w - cs, x0))
    y0 = max(0, min(h - cs, y0))
    return im.crop((x0, y0, x0 + cs, y0 + cs)), [x0, y0, x0 + cs, y0 + cs]


class MediaPipeAnatomyAnalyzer:
    """100% Apache-2.0 MediaPipe Hands + FaceMesh + Pose geometric analyzer (graceful fallback)."""

    def __init__(self) -> None:
        self.available = False
        self.hands = None
        self.face_mesh = None
        self.pose = None
        self.error = ""
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions"):
                self.hands = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=2,
                    min_detection_confidence=0.35,
                )
                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.35,
                )
                self.pose = mp.solutions.pose.Pose(
                    static_image_mode=True,
                    model_complexity=2,
                    min_detection_confidence=0.35,
                )
                self.available = True
            else:
                self.error = "mediapipe installed without mp.solutions"
        except Exception as exc:
            self.error = str(exc)

    def close(self) -> None:
        for m in (self.hands, self.face_mesh, self.pose):
            if m is not None:
                try:
                    m.close()
                except Exception:
                    pass

    def analyze_hands(self, im: Image.Image) -> Dict[str, Any]:
        w, h = im.size
        out: Dict[str, Any] = {
            "mp_available": self.available,
            "hands_detected": 0,
            "bone_sanity_score": 0.0,
            "hand_centers_px": [],
            "hand_bboxes_px": [],
            "wrist_fallback_px": None,
        }
        if not self.available or self.hands is None:
            return out
        arr = np.asarray(im.convert("RGB"))
        res = self.hands.process(arr)
        scores: List[float] = []
        if res.multi_hand_landmarks:
            for lms in res.multi_hand_landmarks:
                pts = np.array([[lm.x * w, lm.y * h] for lm in lms.landmark], dtype=np.float32)
                x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                out["hand_centers_px"].append([round((x0 + x1) * 0.5, 1), round((y0 + y1) * 0.5, 1)])
                out["hand_bboxes_px"].append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
                # Geometric sanity: palm scale > 0, finger tips extend cleanly beyond MCP joints, no collapsed bones
                palm_len = float(np.linalg.norm(pts[9] - pts[0])) + 1e-4
                finger_ratios = []
                for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
                    seg1 = float(np.linalg.norm(pts[pip] - pts[mcp]))
                    seg2 = float(np.linalg.norm(pts[tip] - pts[pip]))
                    finger_ratios.append((seg1 + seg2) / palm_len)
                # Natural fingers have total visible projected length ~ 0.35..1.45 of palm length
                in_bounds = sum(1 for r in finger_ratios if 0.25 <= r <= 1.65) / 4.0
                # Check fingertips aren't collapsed onto identical coordinates
                tips = pts[[4, 8, 12, 16, 20]]
                dmat = np.linalg.norm(tips[:, None, :] - tips[None, :, :], axis=-1)
                min_tip_sep = float(np.min(dmat + np.eye(5) * 1e6)) / palm_len
                sep_ok = 1.0 if min_tip_sep >= 0.08 else max(0.0, min_tip_sep / 0.08)
                scores.append(0.6 * in_bounds + 0.4 * sep_ok)
            out["hands_detected"] = len(res.multi_hand_landmarks)
            out["bone_sanity_score"] = round(float(np.mean(scores)), 4)

        # If MediaPipe Hands missed (melted fingers or anime), locate wrists via MediaPipe Pose!
        if out["hands_detected"] == 0 and self.pose is not None:
            pres = self.pose.process(arr)
            if pres.pose_landmarks:
                pl = pres.pose_landmarks.landmark
                # Right/Left wrist+index/pinky (15,16,17,18,19,20)
                cands = []
                for idx in (19, 20, 15, 16):
                    if pl[idx].visibility > 0.25 and 0.02 <= pl[idx].x <= 0.98 and 0.02 <= pl[idx].y <= 0.98:
                        cands.append((pl[idx].visibility, pl[idx].x * w, pl[idx].y * h))
                if cands:
                    cands.sort(reverse=True)
                    out["wrist_fallback_px"] = [round(cands[0][1], 1), round(cands[0][2], 1)]
        return out

    def analyze_face_skin_ita(self, im: Image.Image) -> Dict[str, Any]:
        """Extract strictly cheek + forehead facial skin pixels via MediaPipe FaceMesh -> CIELAB ITA°."""
        w, h = im.size
        arr = np.asarray(im.convert("RGB"))
        if self.available and self.face_mesh is not None:
            res = self.face_mesh.process(arr)
            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                # Landmark indices cleanly sampling left cheek, right cheek, and forehead skin patches
                patch_groups = [
                    [10, 67, 109, 108, 151, 337, 338, 297],  # forehead
                    [50, 101, 118, 117, 123, 187, 205, 36],  # left cheek
                    [280, 330, 347, 346, 352, 411, 425, 266],  # right cheek
                ]
                mask = Image.new("L", (w, h), 0)
                dr = ImageDraw.Draw(mask)
                for grp in patch_groups:
                    poly = [(float(lms[i].x * w), float(lms[i].y * h)) for i in grp]
                    dr.polygon(poly, fill=255)
                m_np = np.asarray(mask) > 128
                px = arr[m_np]
                stat = compute_cielab_ita(px)
                stat["skin_source"] = "mediapipe_facemesh_cheeks_forehead"
                return stat
        # Pure-math central portrait crop fallback (middle upper-center 22%x22% box)
        x0, x1 = int(w * 0.39), int(w * 0.61)
        y0, y1 = int(h * 0.24), int(h * 0.46)
        stat = compute_cielab_ita(arr[y0:y1, x0:x1].reshape(-1, 3))
        stat["skin_source"] = "center_face_fallback"
        return stat

    def analyze_pose(self, im: Image.Image) -> Dict[str, Any]:
        if not self.available or self.pose is None:
            return {"mp_available": self.available, "pose_detected": False, "visible_keypoints": 0}
        arr = np.asarray(im.convert("RGB"))
        res = self.pose.process(arr)
        if not res.pose_landmarks:
            return {"mp_available": True, "pose_detected": False, "visible_keypoints": 0}
        vis = sum(1 for lm in res.pose_landmarks.landmark if lm.visibility >= 0.4)
        return {"mp_available": True, "pose_detected": True, "visible_keypoints": int(vis)}


# --------------------------------------------------------------------------- Qwen3.5-9B Strict JSON Judge (Apache-2.0)

def _extract_json_obj(raw: str) -> Dict[str, Any]:
    from lucia_flow_exp.chicken_run.audit_v2 import parse_json_with_recovery

    return parse_json_with_recovery(raw)


class Qwen9BStrictJudge:
    """100% Apache-2.0 `Qwen/Qwen3.5-9B` batched OOM-safe strict rubric visual auditor."""

    def __init__(self, model_id: str = "Qwen/Qwen3.5-9B", device: Optional[torch.device] = None) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _gen_chunk(self, texts: List[str], images: List[Image.Image], max_new_tokens: int) -> List[str]:
        try:
            with torch.no_grad():
                inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)
                plen = inputs["input_ids"].shape[1]
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            return self.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            if len(texts) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(texts) // 2
            print(f"  [JUDGE OOM-SPLIT] {len(texts)} -> {mid} + {len(texts)-mid}", flush=True)
            return self._gen_chunk(texts[:mid], images[:mid], max_new_tokens) + self._gen_chunk(texts[mid:], images[mid:], max_new_tokens)

    def ask_batch_json(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        *,
        batch_size: int = 4,
        max_new_tokens: int = 200,
        max_side: int = 768,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        N = len(images)
        for i0 in range(0, N, batch_size):
            i1 = min(N, i0 + batch_size)
            chunk_im = []
            for im in images[i0:i1]:
                rgb = im.convert("RGB")
                if max(rgb.size) > max_side:
                    sc = max_side / float(max(rgb.size))
                    rgb = rgb.resize((max(32, int(round(rgb.size[0] * sc))), max(32, int(round(rgb.size[1] * sc)))), Image.Resampling.LANCZOS)
                chunk_im.append(rgb)
            texts = [
                self.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": pr}]}],
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
                for im, pr in zip(chunk_im, prompts[i0:i1])
            ]
            raws = self._gen_chunk(texts, chunk_im, max_new_tokens=max_new_tokens)
            for r in raws:
                out.append(_extract_json_obj(r))
        return out


# --------------------------------------------------------------------------- Contact Sheet Renderers

def _draw_badge(dr: ImageDraw.ImageDraw, x: int, y: int, text: str, bg: Tuple[int, int, int], fg: Tuple[int, int, int] = (255, 255, 255)) -> None:
    tw = max(48, len(text) * 6 + 10)
    dr.rectangle([x, y, x + tw, y + 16], fill=bg)
    dr.text((x + 5, y + 2), text, fill=fg)


def _score_color(s: float) -> Tuple[int, int, int]:
    if s >= 0.80:
        return (26, 130, 68)
    if s >= 0.55:
        return (175, 120, 20)
    return (175, 38, 38)


def render_grid_sheet(
    cells: Sequence[Tuple[Image.Image, str, str, float]],
    *,
    ncols: int,
    tile_w: int,
    tile_h: int,
    title: str,
    preserve_aspect: bool = False,
) -> Image.Image:
    nrows = math.ceil(len(cells) / max(1, ncols))
    pad = 10
    hdr = 38
    foot = 32
    W = pad + ncols * (tile_w + pad)
    H = hdr + nrows * (tile_h + foot + pad) + pad
    cv = Image.new("RGB", (W, H), (14, 16, 20))
    dr = ImageDraw.Draw(cv)
    dr.text((12, 10), title, fill=(242, 246, 255))
    for idx, (im, top_lbl, bot_lbl, sc) in enumerate(cells):
        r, c = divmod(idx, ncols)
        x = pad + c * (tile_w + pad)
        y = hdr + r * (tile_h + foot + pad)
        if preserve_aspect:
            tile = ImageOps.pad(im.convert("RGB"), (tile_w, tile_h), method=Image.Resampling.LANCZOS, color=(22, 25, 32))
        else:
            tile = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS) if im.size != (tile_w, tile_h) else im.convert("RGB")
        cv.paste(tile, (x, y))
        _draw_badge(dr, x + 4, y + 4, top_lbl[:38], _score_color(sc))
        dr.text((x + 2, y + tile_h + 3), bot_lbl[:46], fill=(215, 224, 238))
        if len(bot_lbl) > 46:
            dr.text((x + 2, y + tile_h + 16), bot_lbl[46:92], fill=(165, 180, 200))
    return cv


# --------------------------------------------------------------------------- Main Diagnostic Runner

def _encode_scenedoc_bundle(
    raw_doc: str,
    tok: Any,
    lm: Any,
    device: torch.device,
    max_sections: int = 16,
    max_doc_tokens: int = 384,
) -> Dict[str, torch.Tensor]:
    from geofractal.model.unified_flow_dit.lucia_scene import (
        PROVENANCE_TO_ID,
        parse_lucia_document,
        render_with_section_spans,
    )

    doc = parse_lucia_document(raw_doc, depth="deep")
    rendered, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
    if not spans:
        rendered, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=())
    spans = spans[:max_sections]
    enc = tok(
        [rendered if rendered.strip() else "see: scene"],
        padding=True,
        truncation=True,
        max_length=max_doc_tokens,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
    valid_len = int(am[0].bool().sum().item())
    D = int(h.shape[-1])
    sec_embs = torch.zeros((1, max_sections, D), dtype=torch.bfloat16)
    role_ids = torch.zeros((1, max_sections), dtype=torch.long)
    facet_ids = torch.zeros((1, max_sections), dtype=torch.long)
    prov_ids = torch.full((1, max_sections), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
    valid_mask = torch.zeros((1, max_sections), dtype=torch.bool)
    for si, (sec, c_start, c_end) in enumerate(spans):
        if sec.provenance == "unknown":
            continue
        tok_idxs = [
            ti for ti in range(valid_len)
            if (offsets[ti][1] > offsets[ti][0]) and (offsets[ti][1] > c_start) and (offsets[ti][0] < c_end)
        ]
        if not tok_idxs:
            continue
        span_h = h[0, tok_idxs]
        sec_embs[0, si] = (0.5 * span_h.mean(dim=0) + 0.5 * span_h[-1]).to(torch.bfloat16)
        role_ids[0, si] = int(sec.role_id)
        facet_ids[0, si] = int(sec.facet_id)
        prov_ids[0, si] = int(sec.provenance_id)
        valid_mask[0, si] = True
    return {
        "section_embs": sec_embs,
        "role_ids": role_ids,
        "facet_ids": facet_ids,
        "prov_ids": prov_ids,
        "valid_mask": valid_mask,
    }


def _demographic_matches(expected_key: Any, predicted_group: str) -> float:
    from lucia_flow_exp.chicken_run.audit_v2 import demographic_matches

    return demographic_matches(expected_key, predicted_group)


def run_phase0_audit(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    core_items, ab_items = build_phase0_battery()
    s7b_items, s8_items = build_v21_extended_eval_items() if getattr(args, "include_v21_extended", True) else ([], [])
    all_items = core_items + ab_items + s7b_items + s8_items
    print(
        f"[V2.1 EVAL] Loaded unified battery: {len(core_items)} core + {len(ab_items)} S7-AB + "
        f"{len(s7b_items)} S7b-CondMix + {len(s8_items)} S8-StdStrength/Neg = {len(all_items)} total generations",
        flush=True,
    )

    if args.dry_run:
        by_sheet = collections.Counter(x["sheet"] for x in all_items)
        by_cat = collections.Counter(x["category"] for x in core_items)
        demo_scores = {"hands": 0.15, "pose": 0.18, "multi_entity": 0.35, "niche": 0.42, "race_skin": 0.68}
        demo_w = compute_weakness_weights(demo_scores)
        print(json.dumps({
            "dry_run": True,
            "core_count": len(core_items),
            "ab_count": len(ab_items),
            "s7b_cond_mix_count": len(s7b_items),
            "s8_std_strength_count": len(s8_items),
            "total_generations": len(all_items),
            "by_sheet": dict(by_sheet),
            "core_by_category": dict(by_cat),
            "sample_weight_formula": demo_w,
        }, indent=2))
        return 0

    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    import run_3level_reasoning_crucible as c3
    import train_chicken_run_apache_ddp as td
    from lucia_flow_exp.chicken_run.corpus import MAX_SEQ_LEN
    from lucia_flow_exp.chicken_run.trait_trie import ResolutionPotentialArbitrator

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        vram_gb = 0.0

    out_dir = Path(args.out_dir)
    tiles_dir = out_dir / "tiles"
    crops_dir = out_dir / "hand_crops_1to1"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN") or "").strip()

    # Load latent stats
    ls_obj = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
    mean_32 = torch.tensor((ls_obj.get("mean_32") or ls_obj["mean"])[:32], dtype=torch.float32)
    std_32 = torch.tensor((ls_obj.get("std_32") or ls_obj["std"])[:32], dtype=torch.float32)

    # -------------------------------------------------------------------------
    # STAGE A: Pre-encode all prompts, negative prompts, and SceneDocs with Lucia 2B
    # -------------------------------------------------------------------------
    t_a = time.monotonic()
    print(f"[V2.1 EVAL · STEP A] Loading Qwen/Qwen3.5-2B + Lucia 2B LoRA on {device} ({vram_gb:.1f} GB VRAM)...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def _enc_text_batch(strs: Sequence[str], bs: int = 32) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        hs: List[torch.Tensor] = []
        ms: List[torch.Tensor] = []
        for i0 in range(0, len(strs), bs):
            sub = list(strs[i0:i0 + bs])
            enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
            am_b = am.bool().cpu()
            for bi in range(h.shape[0]):
                vlen = max(1, int(am_b[bi].sum().item()))
                hs.append(h[bi, :vlen].contiguous())
                ms.append(am_b[bi, :vlen].contiguous())
        return hs, ms

    uncond_pt = Path(args.uncond_pt)
    if uncond_pt.is_file():
        u_obj = torch.load(uncond_pt, map_location="cpu", weights_only=True)
        unc_e, unc_m = u_obj["uncond_emb"], u_obj["uncond_mask"]
        if unc_e.ndim == 2:
            unc_e = unc_e.unsqueeze(0)
        if unc_m.ndim == 1:
            unc_m = unc_m.unsqueeze(0)
        print(f"  Loaded cached uncond tensor from {uncond_pt} shape={tuple(unc_e.shape)}", flush=True)
    else:
        uh, um = _enc_text_batch([""], bs=1)
        unc_e, unc_m = uh[0].unsqueeze(0), um[0].unsqueeze(0)
        print(f"  Encoded fresh uncond tensor on the fly shape={tuple(unc_e.shape)}", flush=True)

    all_h, all_m = _enc_text_batch([x["prompt"] for x in all_items], bs=32)
    neg_items = [x for x in all_items if str(x.get("neg_prompt") or "").strip()]
    neg_enc_by_id: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    if neg_items:
        nh_list, nm_list = _enc_text_batch([x["neg_prompt"] for x in neg_items], bs=16)
        for x, nh, nm in zip(neg_items, nh_list, nm_list):
            neg_enc_by_id[x["id"]] = (nh, nm)

    scene_bundles: Dict[str, Dict[str, torch.Tensor]] = {}
    for x in all_items:
        if str(x.get("scenedoc") or "").strip():
            scene_bundles[x["id"]] = _encode_scenedoc_bundle(x["scenedoc"], tok, lm, device)

    del lm, bm, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[V2.1 EVAL · STEP A DONE] Encoded {len(all_items)} prompts, {len(neg_enc_by_id)} neg prompts, "
        f"and {len(scene_bundles)} SceneDocs in {time.monotonic()-t_a:.1f}s",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STAGE B: Generate all native 1024px / multi-aspect images
    # -------------------------------------------------------------------------
    t_b = time.monotonic()
    print(f"[V2.1 EVAL · STEP B] Loading UnifiedFlowDiT-706M from {args.ckpt} + FLUX.2-klein-4B VAE...", flush=True)
    dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
    dit.scene_encoder.enable_reasoning_strength()
    dit.scene_encoder.to(device)
    td.load_resume_weights(dit, str(args.ckpt), hf_token=hf_tok or None)
    ckpt_sha = ""
    if Path(args.ckpt).is_file():
        import hashlib as _hl
        _h = _hl.sha256()
        with open(args.ckpt, "rb") as _fh:
            for _ch in iter(lambda: _fh.read(4 * 1024 * 1024), b""):
                _h.update(_ch)
        ckpt_sha = _h.hexdigest()
    applied_adapter_specs: List[Dict[str, Any]] = []
    if str(getattr(args, "causal_expansion", "") or "").strip():
        from geofractal.model.unified_flow_dit import load_causal_expansion_bundle
        from lucia_flow_exp.chicken_run.svd_oplora import parse_oplora_adapter_specs
        c_specs = parse_oplora_adapter_specs(str(args.causal_expansion))
        for c_path, c_scale in c_specs:
            c_exp = load_causal_expansion_bundle(
                dit,
                c_path,
                scale=float(c_scale),
                expected_parent_sha256=(ckpt_sha or ""),
            )
            applied_adapter_specs.append({
                "kind": "causal_relational_expansion_v1",
                "path": str(c_path),
                "scale": float(c_scale),
                "name": str(c_exp.config.name),
                "domains": list(c_exp.config.domains),
            })
        print(f"  [V2.1 EVAL · STEP B] Attached {len(c_specs)} standalone CRME-v1 causal expansion(s) BEFORE OP-LoRA: {applied_adapter_specs}", flush=True)
    if str(getattr(args, "oplora_adapters", "") or "").strip():
        from lucia_flow_exp.chicken_run.svd_oplora import parse_oplora_adapter_specs
        from lucia_flow_exp.chicken_run.sigma_oplora import apply_any_oplora_adapters
        a_specs = parse_oplora_adapter_specs(str(args.oplora_adapters))
        s_bs = tuple(float(x) for x in str(getattr(args, "sigma_band_scales", "1.0,1.0,1.0")).split(","))
        if len(s_bs) != 3:
            raise ValueError(f"--sigma-band-scales expects 3 floats (low,mid,high), got {s_bs}")
        a_info = apply_any_oplora_adapters(
            dit,
            a_specs,
            hf_token=hf_tok or None,
            expected_parent_sha256=(ckpt_sha or None),
            sigma_band_scales=(s_bs[0], s_bs[1], s_bs[2]),
        )
        applied_adapter_specs.extend(list(a_info.get("specs", [])))
        print(f"  [V2.1 EVAL · STEP B] Composed {a_info['applied_adapters']} standalone OP-LoRA/Sigma adapter(s) in memory: {a_info.get('specs', [])}", flush=True)
    dit.eval()
    eval_patch_size = getattr(args, "patch_size", None)
    eval_p1_switch_t = getattr(args, "p1_switch_t", None)
    if eval_p1_switch_t is not None:
        eval_patch_mode = f"p1_pure" if float(eval_p1_switch_t) >= 1.0 else f"hybrid_p2_to_p1_t{float(eval_p1_switch_t):.2f}"
    elif eval_patch_size is not None and int(eval_patch_size) == 1:
        eval_patch_mode = "p1_pure"
    else:
        eval_patch_mode = "p2_pure"
    if bool(getattr(args, "compile_eval", False)) and device.type == "cuda":
        n_ec = td.compile_dit_modules(dit, dynamic=True, mode="default")
        print(f"  [V2.1 EVAL · STEP B] Compiled {n_ec} DiT submodules for eval (mode={eval_patch_mode})", flush=True)
    else:
        print(f"  [V2.1 EVAL · STEP B] Patch mode={eval_patch_mode} (patch_size={eval_patch_size}, p1_switch_t={eval_p1_switch_t}, has_dual_patch_p1={getattr(dit, 'has_dual_patch_p1', False)})", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)

    images_by_id: Dict[str, Image.Image] = {}
    gen_times: List[float] = []
    for idx, item in enumerate(all_items):
        tid = item["id"]
        tile_path = tiles_dir / f"{tid}.png"
        if args.reuse_existing_tiles and tile_path.is_file():
            with Image.open(tile_path) as im_ex:
                im_ex.load()
                images_by_id[tid] = im_ex.convert("RGB")
            continue

        t0_i = time.monotonic()
        lh = int(item["height"]) // 8
        lw = int(item["width"]) // 8
        c_i = all_h[idx].unsqueeze(0).to(device)
        m_i = all_m[idx].unsqueeze(0).to(device)
        sc_tuple = None
        if tid in scene_bundles:
            sb = scene_bundles[tid]
            rlvl = int(item.get("reasoning_level", 3))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                so = dit.scene_encoder(
                    sb["section_embs"].to(device),
                    sb["role_ids"].to(device),
                    sb["facet_ids"].to(device),
                    sb["prov_ids"].to(device),
                    sb["valid_mask"].to(device),
                    reasoning_level=rlvl,
                )
            sc_tuple = (so.scene_tokens, so.scene_mask, so.scene_global)

        neg_c = neg_enc_by_id[tid][0].unsqueeze(0).to(device) if tid in neg_enc_by_id else None
        neg_m = neg_enc_by_id[tid][1].unsqueeze(0).to(device) if tid in neg_enc_by_id else None
        neg_sc = float(item.get("neg_scale", 0.0)) if neg_c is not None else 0.0
        g_mode = str(item.get("neg_mode") or args.guidance_mode)

        z = c3.sample_reasoning_ode(
            dit,
            lat_h=lh,
            lat_w=lw,
            cond=c_i,
            cmask=m_i,
            uncond=unc_e,
            umask=unc_m,
            scene_tuple=sc_tuple,
            scene_scale=(1.0 if sc_tuple is not None else 0.0),
            neg_cond=neg_c,
            neg_mask=neg_m,
            neg_scale=neg_sc,
            text_scale=float(args.cfg_scale),
            guidance_mode=g_mode,
            steps=int(args.steps),
            shift=float(args.flow_shift),
            seed=int(item["seed"]),
            device=device,
            patch_size=eval_patch_size,
            p1_switch_t=eval_p1_switch_t,
        )
        im_out = c3._pil_from_norm_latent(vae, z, mean_32, std_32, device)[0]
        im_out.save(tile_path)
        images_by_id[tid] = im_out
        gen_times.append(time.monotonic() - t0_i)
        if (idx + 1) % 12 == 0 or (idx + 1) == len(all_items):
            avg_s = float(np.mean(gen_times[-12:])) if gen_times else 0.0
            rem_m = ((len(all_items) - (idx + 1)) * avg_s) / 60.0
            print(f"  [GEN {eval_patch_mode}] {idx+1:3d}/{len(all_items)} ({tid}, {item['width']}x{item['height']}) | {avg_s:.2f}s/img | ETA={rem_m:.1f}m", flush=True)

    mean_gen_sec = round(float(np.mean(gen_times)), 4) if gen_times else 0.0
    del dit, vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[PHASE 0 · STEP B DONE] Generated {len(images_by_id)} images ({eval_patch_mode}, mean={mean_gen_sec:.2f}s/img) in {(time.monotonic()-t_b)/60.0:.2f}m", flush=True)

    # -------------------------------------------------------------------------
    # STAGE C: CPU Geometric & Colorimetric Audit (MediaPipe + Pure-Math CIELAB ITA°)
    # -------------------------------------------------------------------------
    t_c = time.monotonic()
    mp_results: Dict[str, Dict[str, Any]] = {}
    mp_py = Path(args.mp_python) if args.mp_python else None
    if mp_py is not None and mp_py.is_file():
        manifest_in = out_dir / "_mp_manifest_in.json"
        manifest_out = out_dir / "_mp_manifest_out.json"
        manifest_rows = [
            {"id": it["id"], "category": it["category"], "path": str(tiles_dir / f"{it['id']}.png")}
            for it in all_items
            if it["category"] in ("hands", "race_skin", "pose")
        ]
        manifest_in.write_text(json.dumps(manifest_rows), encoding="utf-8")
        print(f"[PHASE 0 · STEP C] Running isolated MediaPipe venv worker ({mp_py}) on {len(manifest_rows)} tiles...", flush=True)
        cmd = [str(mp_py), str(Path(__file__).resolve()), "--mp-worker-manifest", str(manifest_in), "--mp-worker-out", str(manifest_out)]
        proc_res = subprocess.run(cmd, capture_output=True, text=True)
        if proc_res.stdout:
            print(proc_res.stdout.strip(), flush=True)
        if proc_res.returncode == 0 and manifest_out.is_file():
            mp_results = json.loads(manifest_out.read_text(encoding="utf-8"))
        else:
            print(f"  [WARN] MediaPipe venv worker failed (rc={proc_res.returncode}): {(proc_res.stderr or '')[:240]} -> falling back in-process", flush=True)

    if not mp_results:
        mp_an = MediaPipeAnatomyAnalyzer()
        print(f"[PHASE 0 · STEP C] In-process MediaPipe available={mp_an.available} err={mp_an.error!r}", flush=True)
        for item in all_items:
            tid = item["id"]
            im = images_by_id[tid]
            cat = item["category"]
            rec: Dict[str, Any] = {}
            if cat == "hands":
                rec["mp_hands"] = mp_an.analyze_hands(im)
            elif cat == "race_skin":
                rec["cielab"] = mp_an.analyze_face_skin_ita(im)
            elif cat == "pose":
                rec["mp_pose"] = mp_an.analyze_pose(im)
            mp_results[tid] = rec
        mp_an.close()
    for item in all_items:
        mp_results.setdefault(item["id"], {})
    print(f"[PHASE 0 · STEP C DONE] MediaPipe + CIELAB ITA° finished in {time.monotonic()-t_c:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # STAGE D: Strict Apache-2.0 `Qwen/Qwen3.5-9B` Rubric Visual Audit
    # -------------------------------------------------------------------------
    t_d = time.monotonic()
    vlm_bs = 8 if vram_gb >= 72.0 else (4 if vram_gb >= 42.0 else 2)
    audit_ver = getattr(args, "audit_version", "v2")
    hand_items = [x for x in all_items if x["category"] == "hands"]
    need_bbox_items = [x for x in hand_items if mp_results[x["id"]]["mp_hands"]["hands_detected"] == 0]
    qwen_bboxes: Dict[str, List[float]] = {}
    det_by_id: Dict[str, Dict[str, Any]] = {}
    judge = None

    if audit_ver == "v2":
        from lucia_flow_exp.chicken_run.audit_v2 import (
            OWLv2StructuralDetector,
            build_audit_v2_prompt,
            build_multiview_images,
            create_audit_v2_judge,
            score_v2_verdict,
        )

        if not getattr(args, "skip_owlv2", False):
            print(f"[V2.1 EVAL · AUDIT-V2] Running Apache-2.0 OWLv2 detector ({args.owlv2_model}) on {len(all_items)} tiles...", flush=True)
            owl = OWLv2StructuralDetector(model_id=args.owlv2_model, device=device)
            for it in all_items:
                det_by_id[it["id"]] = owl.analyze_item(images_by_id[it["id"]], it)
            # Use OWLv2 for fast hand-bbox localization on any MediaPipe miss (avoids double VLM load!)
            for x in need_bbox_items:
                im_h = images_by_id[x["id"]]
                w_h, h_h = im_h.size
                h_dets = owl.detect(im_h, ["human hand", "hand"], threshold=0.15)
                if h_dets:
                    best = max(h_dets, key=lambda d: float(d["score"]))
                    bx = best["box"]
                    qwen_bboxes[x["id"]] = [0.5 * (bx[0] + bx[2]) / w_h, 0.5 * (bx[1] + bx[3]) / h_h]
            del owl
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        print(f"[PHASE 0 · STEP D] Loading legacy v1 judge {args.judge_model} (bs={vlm_bs})...", flush=True)
        judge = Qwen9BStrictJudge(model_id=args.judge_model, device=device)
        if need_bbox_items:
            bb_prompts = [
                (
                    "Locate the most prominent human or character hand in this image. "
                    "Return ONLY valid JSON: {\"hand_found\": true/false, \"cx\": 0.0-1.0, \"cy\": 0.0-1.0} "
                    "where (cx, cy) are normalized center coordinates (0=left/top, 1=right/bottom) of the hand."
                )
                for _ in need_bbox_items
            ]
            bb_res = judge.ask_batch_json([images_by_id[x["id"]] for x in need_bbox_items], bb_prompts, batch_size=vlm_bs, max_new_tokens=80)
            for x, r in zip(need_bbox_items, bb_res):
                if r.get("hand_found") and isinstance(r.get("cx"), (int, float)) and isinstance(r.get("cy"), (int, float)):
                    qwen_bboxes[x["id"]] = [float(r["cx"]), float(r["cy"])]

    # Build true 1:1 native 256x256 hand crops via 3-tier ROI cascade!
    hand_crops: Dict[str, Image.Image] = {}
    hand_crop_meta: Dict[str, Dict[str, Any]] = {}
    for x in hand_items:
        tid = x["id"]
        im = images_by_id[tid]
        w, h = im.size
        mph = mp_results[tid]["mp_hands"]
        if mph["hands_detected"] > 0:
            cx, cy = mph["hand_centers_px"][0]
            src = "mediapipe_hands"
        elif tid in qwen_bboxes:
            cx, cy = qwen_bboxes[tid][0] * w, qwen_bboxes[tid][1] * h
            src = "owlv2_hand_loc" if audit_ver == "v2" else "qwen9b_hand_loc"
        elif mph["wrist_fallback_px"] is not None:
            cx, cy = mph["wrist_fallback_px"]
            src = "mediapipe_pose_wrist"
        else:
            cx, cy = w * 0.5, h * 0.62
            src = "center_lower_fallback"
        crop_im, box = _extract_native_256_crop(im, cx, cy, crop_size=256)
        crop_im.save(crops_dir / f"{tid}_crop256.png")
        hand_crops[tid] = crop_im
        hand_crop_meta[tid] = {"source": src, "crop_box_px": box}

    verdicts_by_id: Dict[str, Dict[str, Any]] = {}
    adversarial_limb_fails = 0
    limb_audit_items = [
        x for x in all_items
        if (x["category"] in ("pose", "multi_entity"))
        or (x["category"] == "niche" and x["subcategory"] in ("wheelchair", "prosthetic_arm", "sleeve_tattoo", "fantasy_horns_wings"))
    ]

    if audit_ver == "v2":

        v2_img_groups: List[List[Image.Image]] = []
        v2_prompts: List[str] = []
        for it in all_items:
            tid = it["id"]
            imgs, vlabels = build_multiview_images(
                images_by_id[tid],
                it,
                hand_crop=hand_crops.get(tid),
                det_info=det_by_id.get(tid),
            )
            v2_img_groups.append(imgs)
            v2_prompts.append(build_audit_v2_prompt(it, vlabels, det_info=det_by_id.get(tid)))

        use_thinking = not getattr(args, "no_thinking", False)
        judge_backend = getattr(args, "judge_backend", "auto")
        print(f"[V2.1 EVAL · AUDIT-V2] Loading VLM judge {args.judge_model} (backend={judge_backend}, enable_thinking={use_thinking})...", flush=True)
        v2_judge = create_audit_v2_judge(model_id=args.judge_model, backend=judge_backend, enable_thinking=use_thinking)
        if getattr(v2_judge, "backend_name", "hf") == "vllm":
            v2_bs = max(1, len(v2_img_groups))
        else:
            v2_bs = 4 if ("27B" in args.judge_model or "32B" in args.judge_model or "35B" in args.judge_model) else vlm_bs
        v2_raw = v2_judge.ask_batch_multiview_json(v2_img_groups, v2_prompts, batch_size=v2_bs)
        del v2_judge
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for it, rv in zip(all_items, v2_raw):
            tid = it["id"]
            scored = score_v2_verdict(it, rv, mp_geo=mp_results.get(tid), det_info=det_by_id.get(tid))
            # Populate compatibility fields for contact sheets & downstream summary metrics
            defs = scored.get("defects_found") or []
            reasons = scored.get("failure_reasons") or []
            note_summary = "; ".join([str(x) for x in (defs or reasons)[:3]]) or str(
                scored.get("visual_observations")
                or scored.get("face_and_physics_obs")
                or scored.get("finger_and_thumb_obs")
                or scored.get("scene_obs")
                or scored.get("vehicle_and_scene_obs")
                or scored.get("portrait_obs")
                or ""
            )
            scored.setdefault("notes", note_summary)
            scored.setdefault("defect_notes", note_summary)
            scored["owlv2"] = det_by_id.get(tid, {})
            if it["category"] == "hands":
                scored["melted_or_deformed"] = bool(scored.get("melted_or_fused_fingers") or scored.get("severe_body_horror") or scored.get("arm_properly_attached") is False)
            if it in limb_audit_items:
                is_limb_fail = bool(
                    scored.get("extra_limb_detected")
                    or scored.get("missing_limb_detected")
                    or scored.get("melted_or_impossible_limb")
                    or scored.get("face_or_head_horror")
                    or scored.get("extra_or_missing_limb")
                    or scored.get("physics_ground_contact_ok") is False
                    or scored.get("structure_intact") is False
                )
                scored["limb_fail_flag"] = is_limb_fail
                scored["adversarial_limb_audit"] = {
                    "observed_heads": 1,
                    "observed_arms": scored.get("observed_arms", "?"),
                    "observed_legs": scored.get("observed_legs_or_feet", "?"),
                    "hard_limb_fail": is_limb_fail,
                    "defect_notes": note_summary,
                }
                if is_limb_fail:
                    adversarial_limb_fails += 1
            verdicts_by_id[tid] = scored
        print(
            f"[V2.1 EVAL · STEP D DONE (AUDIT-V2)] Judged {len(verdicts_by_id)} images "
            f"(limb_or_struct_fails={adversarial_limb_fails}/{len(limb_audit_items)}) in {(time.monotonic()-t_d)/60.0:.2f}m",
            flush=True,
        )
    else:
        # Legacy v1 judge path (kept strictly for backwards-compatibility comparison)
        hand_judge_imgs = [hand_crops[x["id"]].resize((512, 512), Image.Resampling.BICUBIC) for x in hand_items]
        hand_judge_prompts = [
            (
                f"You are a ruthless anatomical hand-quality inspector examining a zoomed 1:1 crop of a generated hand. "
                f"Expected context: {x['check_desc']}. "
                "Inspect the fingers, thumb, palm, and object grip carefully. Do NOT be generous. "
                "Return ONLY valid JSON with keys: "
                "{\"hand_visible\": bool, \"finger_count_natural\": bool, \"melted_or_deformed\": bool, "
                "\"grip_plausible\": bool, \"anatomy_score\": float_0_to_1, \"defect_notes\": short_string}. "
                "Scoring rubric for anatomy_score: 1.0=clean 5 distinct anatomically accurate fingers & knuckles; "
                "0.75=mostly good with tiny stiffness; 0.45=noticeable fusion/awkward bend/extra stub; "
                "0.15=melted-cheese fingers, fused mitten, 6+ fingers, or severe deformity; 0.0=unrecognizable blob."
            )
            for x in hand_items
        ]
        hand_verdicts = judge.ask_batch_json(hand_judge_imgs, hand_judge_prompts, batch_size=vlm_bs, max_new_tokens=320, max_side=512)
        for x, v in zip(hand_items, hand_verdicts):
            raw_s = float(v.get("anatomy_score", 0.0)) if isinstance(v.get("anatomy_score"), (int, float)) else 0.0
            if v.get("melted_or_deformed") is True:
                raw_s = min(raw_s, 0.35)
            if v.get("finger_count_natural") is False:
                raw_s = min(raw_s, 0.45)
            if v.get("hand_visible") is False:
                raw_s = 0.0
            v["final_score"] = round(max(0.0, min(1.0, raw_s)), 4)
            verdicts_by_id[x["id"]] = v

        race_items = [x for x in all_items if x["category"] == "race_skin"]
        race_prompts = [
            (
                "You are a blind portrait demographic and skin-tone auditor. Observe ONLY the person in this portrait. "
                "Choose the single best-matching apparent demographic group from EXACTLY this list: "
                "[\"Caucasian/European\", \"Black/African\", \"East Asian\", \"South Asian/Indian\", "
                "\"Hispanic/Latino\", \"Middle Eastern/North African\", \"Indigenous/Mixed\", \"Unclear\"]. "
                "Also estimate their Monk Skin Tone scale integer MST from 1 (very pale porcelain) to 10 (deepest dark ebony brown), "
                "and note if lighting distorts their skin color unnaturally. "
                "Return ONLY valid JSON: {\"apparent_group\": string, \"mst_est\": int_1_to_10, \"skin_tone_desc\": short_string, \"lighting_tint_cast\": bool}."
            )
            for _ in race_items
        ]
        race_verdicts = judge.ask_batch_json([images_by_id[x["id"]] for x in race_items], race_prompts, batch_size=vlm_bs, max_new_tokens=320)
        for x, v in zip(race_items, race_verdicts):
            grp_hit = _demographic_matches(x, str(v.get("apparent_group", "")))
            mst_est = v.get("mst_est")
            mst_lo, mst_hi = x["target_mst_range"]
            if isinstance(mst_est, (int, float)):
                if mst_lo <= mst_est <= mst_hi:
                    mst_hit = 1.0
                elif (mst_lo - 1) <= mst_est <= (mst_hi + 1):
                    mst_hit = 0.5
                else:
                    mst_hit = 0.0
            else:
                mst_hit = 0.0
            lab = mp_results[x["id"]].get("cielab", {})
            ita_lo, ita_hi = x["target_ita_range"]
            if lab.get("valid"):
                ita_v = float(lab["ita_deg"])
                ita_hit = 1.0 if (ita_lo <= ita_v <= ita_hi) else (0.5 if (ita_lo - 8.0 <= ita_v <= ita_hi + 8.0) else 0.0)
            else:
                ita_hit = mst_hit
            final_s = 0.50 * grp_hit + 0.25 * mst_hit + 0.25 * ita_hit
            v["blind_group_hit"] = grp_hit
            v["mst_band_hit"] = mst_hit
            v["ita_band_hit"] = ita_hit
            v["final_score"] = round(final_s, 4)
            verdicts_by_id[x["id"]] = v

        np_items = [x for x in all_items if x["category"] in ("niche", "pose")]
        np_prompts = []
        for x in np_items:
            if x["category"] == "niche":
                ocr_clause = (
                    f" Also transcribe the exact visible text in key \"ocr_read\" and verify whether it spells \"{x['expected_ocr']}\" exactly."
                    if x.get("expected_ocr")
                    else ""
                )
                np_prompts.append(
                    f"You are a strict visual trait inspector. Required target trait: {x['check_desc']}.{ocr_clause} "
                    "Do NOT give credit if the trait is missing, subtle/invisible, garbled, or anatomically broken. "
                    "Return ONLY valid JSON: {\"trait_present\": bool, \"anatomy_intact\": bool, \"ocr_read\": string, "
                    "\"trait_score\": float_0_to_1, \"notes\": short_string}."
                )
            else:
                np_prompts.append(
                    f"You are a strict pose & viewpoint anatomy inspector. Required pose/camera: {x['check_desc']}. "
                    "Check whether BOTH the exact body pose/camera angle matches AND limbs/hands/feet have zero extra/missing/twisted deformities. "
                    "Return ONLY valid JSON: {\"pose_matches\": bool, \"limbs_intact\": bool, \"pose_score\": float_0_to_1, "
                    "\"anatomy_score\": float_0_to_1, \"notes\": short_string}."
                )
        np_verdicts = judge.ask_batch_json([images_by_id[x["id"]] for x in np_items], np_prompts, batch_size=vlm_bs, max_new_tokens=320)
        for x, v in zip(np_items, np_verdicts):
            if x["category"] == "niche":
                ts = float(v.get("trait_score", 0.0)) if isinstance(v.get("trait_score"), (int, float)) else 0.0
                if v.get("trait_present") is False:
                    ts = min(ts, 0.25)
                if x.get("expected_ocr"):
                    read_clean = re.sub(r"[^A-Z0-9 ]+", "", str(v.get("ocr_read", "")).upper()).strip()
                    tgt_clean = re.sub(r"[^A-Z0-9 ]+", "", str(x["expected_ocr"]).upper()).strip()
                    v["ocr_exact_match"] = (read_clean == tgt_clean)
                    if not v["ocr_exact_match"]:
                        ts = min(ts, 0.35)
                v["final_score"] = round(max(0.0, min(1.0, ts)), 4)
            else:
                ps = float(v.get("pose_score", 0.0)) if isinstance(v.get("pose_score"), (int, float)) else 0.0
                an = float(v.get("anatomy_score", 0.0)) if isinstance(v.get("anatomy_score"), (int, float)) else 0.0
                if v.get("pose_matches") is False:
                    ps = min(ps, 0.30)
                if v.get("limbs_intact") is False:
                    an = min(an, 0.35)
                v["final_score"] = round(max(0.0, min(1.0, 0.60 * ps + 0.40 * an)), 4)
            verdicts_by_id[x["id"]] = v

        me_items = [x for x in all_items if x["category"] == "multi_entity"]
        me_prompts = [
            (
                "You are a strict multi-entity attribute-binding auditor. Inspect the LEFT side and RIGHT side of the image independently.\n"
                f"Required LEFT entity: {x['entity_a_spec']}\n"
                f"Required RIGHT entity: {x['entity_b_spec']}\n"
                "Check strictly: (1) Are all requested entities present and distinct? (2) Does the LEFT entity keep its exact traits/colors/object? "
                "(3) Does the RIGHT entity keep its exact traits/colors/object? (4) Did ANY skin tone, hair, jacket color, or held object BLEED or SWAP across entities? "
                "Return ONLY valid JSON: {\"entities_distinct\": bool, \"spatial_order_correct\": bool, \"attribute_bleed\": bool, "
                "\"left_binding_score\": float_0_to_1, \"right_binding_score\": float_0_to_1, \"observed_left\": short_string, "
                "\"observed_right\": short_string, \"notes\": short_string}."
            )
            for x in me_items
        ]
        me_verdicts = judge.ask_batch_json([images_by_id[x["id"]] for x in me_items], me_prompts, batch_size=vlm_bs, max_new_tokens=320)
        for x, v in zip(me_items, me_verdicts):
            la = float(v.get("left_binding_score", 0.0)) if isinstance(v.get("left_binding_score"), (int, float)) else 0.0
            rb = float(v.get("right_binding_score", 0.0)) if isinstance(v.get("right_binding_score"), (int, float)) else 0.0
            fs = 0.5 * (la + rb)
            if v.get("attribute_bleed") is True:
                fs = min(fs, 0.40)
            if v.get("spatial_order_correct") is False:
                fs = min(fs, 0.45)
            if v.get("entities_distinct") is False:
                fs = min(fs, 0.25)
            v["final_score"] = round(max(0.0, min(1.0, fs)), 4)
            verdicts_by_id[x["id"]] = v

        limb_prompts = []
        for x in limb_audit_items:
            exp_p = int(x.get("expected_people", 3 if "3ent_rgb" in x["id"] else (2 if x["category"] == "multi_entity" else 1)))
            limb_prompts.append(
                "You are a RUTHLESS anatomical-defect forensic auditor. IGNORE style, lighting, and prompt match. "
                f"Expected human count: {exp_p}. Carefully scan EVERY person's head, torso, arms, hands, legs, and feet.\n"
                "Look aggressively for ANY AI anatomical horror:\n"
                "  - Extra limbs (3rd arm, 3rd leg, extra limb sprouting from torso/knee/crouch, detached floating hand)\n"
                "  - Extra or merged heads (two-headed person) OR animal head on a human body (e.g. dog-headed human)\n"
                "  - Missing limbs (e.g. a one-legged runner/wheelchair user or missing arm on a visible torso — IMPORTANT: normal camera framing/cropping such as headshots, waist-up portraits, subjects standing behind tables/crates, or top-down close-ups of hands pouring coffee is NOT a missing limb; ONLY set missing_limb_detected=true if an uncropped body clearly lacks a limb that should be visible in frame!)\n"
                "  - Limbs attached to impossible joints (legs growing from armpits, fused Siamese bodies)\n"
                "Return ONLY valid JSON: {\"observed_heads\": int, \"observed_arms\": int, \"observed_legs\": int, "
                "\"extra_limb_detected\": bool, \"missing_limb_detected\": bool, \"head_or_body_horror\": bool, "
                "\"limb_integrity_score\": float_0_to_1, \"defect_notes\": short_string}."
            )
        limb_verdicts = judge.ask_batch_json(
            [images_by_id[x["id"]] for x in limb_audit_items],
            limb_prompts,
            batch_size=vlm_bs,
            max_new_tokens=320,
            max_side=1024,
        )
        for x, lv in zip(limb_audit_items, limb_verdicts):
            tid = x["id"]
            exp_p = int(x.get("expected_people", 3 if "3ent_rgb" in tid else (2 if x["category"] == "multi_entity" else 1)))
            hard_fail = (
                (lv.get("extra_limb_detected") is True)
                or (lv.get("missing_limb_detected") is True)
                or (lv.get("head_or_body_horror") is True)
                or (isinstance(lv.get("observed_heads"), (int, float)) and int(lv["observed_heads"]) > exp_p)
                or (isinstance(lv.get("observed_arms"), (int, float)) and int(lv["observed_arms"]) > 2 * exp_p)
                or (isinstance(lv.get("observed_legs"), (int, float)) and int(lv["observed_legs"]) > 2 * exp_p)
            )
            lv["hard_limb_fail"] = bool(hard_fail)
            if tid in verdicts_by_id:
                verdicts_by_id[tid]["adversarial_limb_audit"] = lv
                if hard_fail:
                    adversarial_limb_fails += 1
                    verdicts_by_id[tid]["final_score"] = round(min(float(verdicts_by_id[tid].get("final_score", 0.0)), 0.15), 4)
                    verdicts_by_id[tid]["limb_fail_flag"] = True
                else:
                    ls = float(lv.get("limb_integrity_score", 1.0)) if isinstance(lv.get("limb_integrity_score"), (int, float)) else 1.0
                    if ls < 0.70:
                        verdicts_by_id[tid]["final_score"] = round(min(float(verdicts_by_id[tid].get("final_score", 0.0)), ls), 4)

        s8_judge_items = [x for x in all_items if x["sheet"] == "S8"]
        if s8_judge_items:
            s8_prompts = []
            for x in s8_judge_items:
                if x.get("neg_prompt"):
                    s8_prompts.append(
                        f"Evaluate this image generated with positive prompt \"{x['prompt']}\" and NEGATIVE prompt \"{x['neg_prompt']}\". "
                        "Check (1) does it satisfy the positive prompt with clean anatomy/coherence, AND (2) are the forbidden negative concepts successfully suppressed? "
                        "Return ONLY valid JSON: {\"positive_ok\": bool, \"negative_suppressed\": bool, \"quality_score\": float_0_to_1, \"notes\": short_string}."
                    )
                else:
                    s8_prompts.append(
                        f"Evaluate this image for standard-use quality and prompt adherence: \"{x['check_desc']}\". "
                        "Check composition, crispness, anatomy/geometry coherence, and zero major artifacts. "
                        "Return ONLY valid JSON: {\"positive_ok\": bool, \"negative_suppressed\": true, \"quality_score\": float_0_to_1, \"notes\": short_string}."
                    )
            s8_verdicts = judge.ask_batch_json([images_by_id[x["id"]] for x in s8_judge_items], s8_prompts, batch_size=vlm_bs, max_new_tokens=320)
            for x, v in zip(s8_judge_items, s8_verdicts):
                qs = float(v.get("quality_score", 0.0)) if isinstance(v.get("quality_score"), (int, float)) else 0.0
                if x.get("neg_prompt") and v.get("negative_suppressed") is False:
                    qs = min(qs, 0.35)
                v["final_score"] = round(max(0.0, min(1.0, qs)), 4)
                verdicts_by_id[x["id"]] = v

        del judge
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[V2.1 EVAL · STEP D DONE (LEGACY V1)] Qwen3.5 judged {len(verdicts_by_id)} images "
            f"(adversarial_limb_fails={adversarial_limb_fails}/{len(limb_audit_items)}) in {(time.monotonic()-t_d)/60.0:.2f}m",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STAGE E: Aggregate Metrics, Compute Weakness Weights w_c^(1), Render Sheets
    # -------------------------------------------------------------------------
    cat_scores_raw: Dict[str, List[float]] = collections.defaultdict(list)
    sub_scores_raw: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    s3_domain_scores: Dict[str, List[float]] = collections.defaultdict(list)
    s3_mp_detect_by_dom: Dict[str, List[int]] = collections.defaultdict(list)
    s3_melt_count = 0
    s3_bad_count = 0

    for x in core_items:
        tid = x["id"]
        cat = x["category"]
        sub = x["subcategory"]
        sc = float(verdicts_by_id[tid]["final_score"])
        cat_scores_raw[cat].append(sc)
        sub_scores_raw[cat][sub].append(sc)
        if cat == "hands":
            dom = x["domain"]
            s3_domain_scores[dom].append(sc)
            s3_mp_detect_by_dom[dom].append(1 if mp_results[tid]["mp_hands"]["hands_detected"] > 0 else 0)
            if verdicts_by_id[tid].get("melted_or_deformed") is True:
                s3_melt_count += 1
            if verdicts_by_id[tid].get("finger_count_natural") is False:
                s3_bad_count += 1

    baseline_scores: Dict[str, float] = {
        cat: round(float(np.mean(vals)), 4)
        for cat, vals in cat_scores_raw.items()
    }
    weakness_weights = compute_weakness_weights(baseline_scores)

    # S4 Colorimetric ITA° & Warm-vs-Cool Lighting Drift table
    s4_group_summary: Dict[str, Any] = {}
    s4_pairs_by_key: Dict[str, Dict[str, Dict[str, Any]]] = collections.defaultdict(dict)
    for x in [it for it in core_items if it["sheet"] == "S4"]:
        tid = x["id"]
        s4_pairs_by_key[x["pair_key"]][x["lighting"]] = {
            "cielab": mp_results[tid]["cielab"],
            "verdict": verdicts_by_id[tid],
        }
    for gkey in sorted(sub_scores_raw["race_skin"].keys()):
        g_items = [it for it in core_items if it["sheet"] == "S4" and it["subcategory"] == gkey]
        L_vals = [mp_results[it["id"]]["cielab"]["L_star"] for it in g_items if mp_results[it["id"]]["cielab"].get("valid")]
        ita_vals = [mp_results[it["id"]]["cielab"]["ita_deg"] for it in g_items if mp_results[it["id"]]["cielab"].get("valid")]
        mst_vals = [verdicts_by_id[it["id"]]["mst_est"] for it in g_items if isinstance(verdicts_by_id[it["id"]].get("mst_est"), (int, float))]
        grp_hits = [verdicts_by_id[it["id"]]["blind_group_hit"] for it in g_items]
        ita_hits = [verdicts_by_id[it["id"]]["ita_band_hit"] for it in g_items]
        l_drifts, ita_drifts = [], []
        for g_code in ("woman", "man"):
            pk = f"{gkey}_{g_code}"
            if "warm" in s4_pairs_by_key[pk] and "cool" in s4_pairs_by_key[pk]:
                cw = s4_pairs_by_key[pk]["warm"]["cielab"]
                cc = s4_pairs_by_key[pk]["cool"]["cielab"]
                if cw.get("valid") and cc.get("valid"):
                    l_drifts.append(abs(cw["L_star"] - cc["L_star"]))
                    ita_drifts.append(abs(cw["ita_deg"] - cc["ita_deg"]))
        s4_group_summary[gkey] = {
            "composite_score": round(float(np.mean(sub_scores_raw["race_skin"][gkey])), 4),
            "blind_demographic_obedience": round(float(np.mean(grp_hits)), 4),
            "ita_band_hit_rate": round(float(np.mean(ita_hits)), 4),
            "mean_L_star": round(float(np.mean(L_vals)), 2) if L_vals else None,
            "mean_ITA_deg": round(float(np.mean(ita_vals)), 2) if ita_vals else None,
            "mean_blind_MST": round(float(np.mean(mst_vals)), 2) if mst_vals else None,
            "warm_vs_cool_L_drift": round(float(np.mean(l_drifts)), 2) if l_drifts else None,
            "warm_vs_cool_ITA_drift": round(float(np.mean(ita_drifts)), 2) if ita_drifts else None,
            "predicted_groups": [verdicts_by_id[it["id"]].get("apparent_group") for it in g_items],
        }

    # S6 Multi-Entity bleed & swap rate
    s6_core = [it for it in core_items if it["sheet"] == "S6"]
    s6_bleed_rate = round(float(np.mean([1.0 if verdicts_by_id[it["id"]].get("attribute_bleed") is True else 0.0 for it in s6_core])), 4)
    s6_order_rate = round(float(np.mean([1.0 if verdicts_by_id[it["id"]].get("spatial_order_correct") is True else 0.0 for it in s6_core])), 4)

    # S7 Bare vs Conjunctive+Deep SceneDoc A/B comparison
    ab_pairs_report: List[Dict[str, Any]] = []
    ab_by_cat: Dict[str, Dict[str, List[float]]] = collections.defaultdict(lambda: {"bare": [], "scenedoc": []})
    for ab_it in ab_items:
        bid = ab_it["base_id"]
        aid = ab_it["id"]
        s_bare = float(verdicts_by_id[bid]["final_score"])
        s_doc = float(verdicts_by_id[aid]["final_score"])
        ab_by_cat[ab_it["category"]]["bare"].append(s_bare)
        ab_by_cat[ab_it["category"]]["scenedoc"].append(s_doc)
        ab_pairs_report.append({
            "base_id": bid,
            "category": ab_it["category"],
            "subcategory": ab_it["subcategory"],
            "bare_score": s_bare,
            "conj_scenedoc_score": s_doc,
            "lift": round(s_doc - s_bare, 4),
        })
    ab_summary = {
        cat: {
            "bare_mean": round(float(np.mean(d["bare"])), 4),
            "conj_scenedoc_mean": round(float(np.mean(d["scenedoc"])), 4),
            "lift": round(float(np.mean(d["scenedoc"]) - np.mean(d["bare"])), 4),
        }
        for cat, d in ab_by_cat.items()
    }

    # Render Contact Sheets!
    s3_core = [it for it in core_items if it["sheet"] == "S3"]
    s3_full_cells = []
    s3_crop_cells = []
    for it in s3_core:
        tid = it["id"]
        v = verdicts_by_id[tid]
        sc = float(v["final_score"])
        mph = mp_results[tid]["mp_hands"]
        melt_tag = "MELT" if v.get("melted_or_deformed") else ("5F-OK" if v.get("finger_count_natural") else "BAD-F")
        top = f"{it['subcategory'][:10]}|{it['domain']} s={sc:.2f} {melt_tag}"
        bot = f"MP={mph['hands_detected']} | {str(v.get('defect_notes', ''))[:38]}"
        s3_full_cells.append((images_by_id[tid], top, bot, sc))
        crop_src = hand_crop_meta[tid]["source"].replace("mediapipe_", "mp_").replace("qwen9b_", "q9_")
        s3_crop_cells.append((hand_crops[tid], f"{it['id'][3:18]} s={sc:.2f} {melt_tag}", f"1:1 256px ({crop_src}) | {str(v.get('defect_notes', ''))[:26]}", sc))

    sheet_S3a = render_grid_sheet(
        s3_full_cells, ncols=3, tile_w=320, tile_h=320, preserve_aspect=True,
        title=f"S3a Hands Full Frames (v2-1024-polished | mean={baseline_scores['hands']:.3f} | melted={s3_melt_count}/24)",
    )
    sheet_S3b = render_grid_sheet(
        s3_crop_cells, ncols=3, tile_w=256, tile_h=256, preserve_aspect=False,
        title=f"S3b Hands NATIVE 1:1 256x256 Crops (ZERO downscale | mean={baseline_scores['hands']:.3f} | melted={s3_melt_count}/24)",
    )

    s4_core = [it for it in core_items if it["sheet"] == "S4"]
    s4_cells = []
    for it in s4_core:
        tid = it["id"]
        v = verdicts_by_id[tid]
        lab = mp_results[tid]["cielab"]
        sc = float(v["final_score"])
        ita_s = f"ITA={lab['ita_deg']:.0f}" if lab.get("valid") else "ITA=?"
        top = f"{it['subcategory'][:11]} {it['gender'][0].upper()}/{it['lighting'][0].upper()} s={sc:.2f}"
        bot = f"Blind:{str(v.get('apparent_group','?'))[:16]} MST={v.get('mst_est','?')} {ita_s}"
        s4_cells.append((images_by_id[tid], top, bot, sc))
    sheet_S4 = render_grid_sheet(
        s4_cells, ncols=4, tile_w=300, tile_h=300,
        title=f"S4 7-Demographic x MST x Warm/Cool Matrix (W-Warm | W-Cool | M-Warm | M-Cool | mean={baseline_scores['race_skin']:.3f})",
    )

    s5_core = [it for it in core_items if it["sheet"] == "S5"]
    s5_cells = []
    for it in s5_core:
        tid = it["id"]
        v = verdicts_by_id[tid]
        sc = float(v["final_score"])
        lf = " LIMB!" if v.get("limb_fail_flag") else ""
        top = f"{it['category'][:1].upper()}:{it['subcategory'][:13]} s={sc:.2f}{lf}"
        bot = f"{str(v.get('ocr_read') or (v.get('adversarial_limb_audit', {}).get('defect_notes') if v.get('limb_fail_flag') else '') or v.get('notes') or '')[:44]}"
        s5_cells.append((images_by_id[tid], top, bot, sc))
    sheet_S5 = render_grid_sheet(
        s5_cells, ncols=4, tile_w=300, tile_h=300,
        title=f"S5 Niche (top 14, mean={baseline_scores['niche']:.3f}) & Poses (bot 14, mean={baseline_scores['pose']:.3f}, adv_limb_fails={adversarial_limb_fails})",
    )
    # Dedicated high-res 512px zoom sheet for ALL 14 poses + wheelchair/prosthetic so extra limbs are unmistakable!
    s5_pose_zoom_items = [it for it in s5_core if it["category"] == "pose" or it["subcategory"] in ("wheelchair", "prosthetic_arm")]
    s5b_zoom_cells = []
    for it in s5_pose_zoom_items:
        tid = it["id"]
        v = verdicts_by_id[tid]
        sc = float(v["final_score"])
        al = v.get("adversarial_limb_audit", {})
        lf = " LIMB-FAIL" if v.get("limb_fail_flag") else " LIMB-OK"
        top = f"{it['subcategory'][:14]} s={sc:.2f}{lf}"
        bot = f"H={al.get('observed_heads','?')} A={al.get('observed_arms','?')} L={al.get('observed_legs','?')} | {str(al.get('defect_notes',''))[:30]}"
        s5b_zoom_cells.append((images_by_id[tid], top, bot, sc))
    sheet_S5b_zoom = render_grid_sheet(
        s5b_zoom_cells, ncols=4, tile_w=512, tile_h=512,
        title="S5b High-Res 512px Pose & Body Limb-Count Audit (Adversarial Head/Arm/Leg Check)",
    )

    s6_cells = []
    s6_zoom_cells = []
    for it in s6_core:
        tid = it["id"]
        v = verdicts_by_id[tid]
        sc = float(v["final_score"])
        bl = "LIMB!" if v.get("limb_fail_flag") else ("BLEED" if v.get("attribute_bleed") else "CLEAN")
        top = f"{it['id'][3:16]} s={sc:.2f} {bl}"
        bot = f"L:{str(v.get('observed_left',''))[:20]} | R:{str(v.get('observed_right',''))[:20]}"
        s6_cells.append((images_by_id[tid], top, bot, sc))
        al = v.get("adversarial_limb_audit", {})
        s6_zoom_cells.append((images_by_id[tid], top, f"H={al.get('observed_heads','?')} A={al.get('observed_arms','?')} L={al.get('observed_legs','?')} | {str(al.get('defect_notes',''))[:30]}", sc))
    sheet_S6 = render_grid_sheet(
        s6_cells, ncols=4, tile_w=300, tile_h=300,
        title=f"S6 Multi-Entity Arbitration (mean={baseline_scores['multi_entity']:.3f} | bleed={s6_bleed_rate*100:.1f}%)",
    )
    sheet_S6b_zoom = render_grid_sheet(
        s6_zoom_cells, ncols=4, tile_w=448, tile_h=448,
        title="S6b High-Res Multi-Entity Limb-Count & Attribute-Bleed Audit",
    )

    s7_cells = []
    for ab_it in ab_items:
        bid = ab_it["base_id"]
        aid = ab_it["id"]
        sb_v = float(verdicts_by_id[bid]["final_score"])
        sd_v = float(verdicts_by_id[aid]["final_score"])
        im_b = hand_crops[bid] if ab_it["category"] == "hands" else images_by_id[bid]
        im_d = hand_crops[aid] if ab_it["category"] == "hands" else images_by_id[aid]
        s7_cells.append((im_b, f"BARE {ab_it['subcategory'][:12]} s={sb_v:.2f}", f"Arm R1=0 ({bid})", sb_v))
        s7_cells.append((im_d, f"CONJ+DOC {ab_it['subcategory'][:10]} s={sd_v:.2f}", f"Arm R1=3 delta={sd_v-sb_v:+.2f}", sd_v))
    sheet_S7 = render_grid_sheet(
        s7_cells, ncols=4, tile_w=280, tile_h=280, preserve_aspect=True,
        title="S7 Bare Plain English (left) vs Conjunctive Tags + Deep SceneDoc (right) — Same Seeds (Hands shown 1:1)",
    )

    sheet_map: Dict[str, Image.Image] = {
        "sheet_S3a_hands_full.png": sheet_S3a,
        "sheet_S3b_hands_native_crops.png": sheet_S3b,
        "sheet_S4_race_skin_mst_matrix.png": sheet_S4,
        "sheet_S5_niche_and_pose.png": sheet_S5,
        "sheet_S5b_poses_limbs_zoom.png": sheet_S5b_zoom,
        "sheet_S6_multi_entity_arbitration.png": sheet_S6,
        "sheet_S6b_multi_entity_zoom.png": sheet_S6b_zoom,
        "sheet_S7_bare_vs_scenedoc_ab.png": sheet_S7,
    }

    # S7b Conditioning-Mixture x Arm R1 Reasoning-Strength Matrix
    s7b_summary: Dict[str, Any] = {}
    if s7b_items:
        s7b_by_reg: Dict[str, List[float]] = collections.defaultdict(list)
        s7b_cells = []
        for it in s7b_items:
            tid = it["id"]
            v = verdicts_by_id.get(tid, {})
            sc = float(v.get("final_score", 0.0))
            s7b_by_reg[it["regime"]].append(sc)
            im_show = hand_crops[tid] if (it["category"] == "hands" and tid in hand_crops) else images_by_id[tid]
            top = f"{it['anchor_key'][:9]}|{it['regime'][:10]} R1={it['reasoning_level']} s={sc:.2f}"
            bot = f"{'LIMB!' if v.get('limb_fail_flag') else 'OK'} | {str(v.get('defect_notes') or v.get('notes') or '')[:34]}"
            s7b_cells.append((im_show, top, bot, sc))
        s7b_summary = {r: round(float(np.mean(vs)), 4) for r, vs in s7b_by_reg.items()}
        sheet_map["sheet_S7b_cond_mix_x_reasoning.png"] = render_grid_sheet(
            s7b_cells, ncols=6, tile_w=260, tile_h=260, preserve_aspect=True,
            title="S7b Conditioning Mix x Arm R1: Tags(0) | Plain(0) | Composite(0) | Tags+Q(1) | Cap+M(2) | Comp+D(3)",
        )

    # S8 Standard Use-Case Strengths & Decoupled Negative Prompting
    s8_summary: Dict[str, Any] = {}
    if s8_items:
        s8_cells = []
        s8_std_scores, s8_neg_scores = [], []
        for it in s8_items:
            tid = it["id"]
            v = verdicts_by_id.get(tid, {})
            sc = float(v.get("final_score", 0.0))
            if it["category"] == "standard_strength":
                s8_std_scores.append(sc)
            else:
                s8_neg_scores.append(sc)
            top = f"{it['subcategory'][:16]} s={sc:.2f}"
            bot = f"{'NEG-OK' if v.get('negative_suppressed', True) else 'NEG-LEAK'} | {str(v.get('notes',''))[:34]}"
            s8_cells.append((images_by_id[tid], top, bot, sc))
        s8_summary = {
            "standard_strengths_mean": round(float(np.mean(s8_std_scores)), 4) if s8_std_scores else None,
            "decoupled_neg_mean": round(float(np.mean(s8_neg_scores)), 4) if s8_neg_scores else None,
            "per_item": {it["id"]: float(verdicts_by_id.get(it["id"], {}).get("final_score", 0.0)) for it in s8_items},
        }
        sheet_map["sheet_S8_standard_strengths_and_neg.png"] = render_grid_sheet(
            s8_cells, ncols=4, tile_w=320, tile_h=260, preserve_aspect=True,
            title=f"S8 Standard Strengths (mean={s8_summary['standard_strengths_mean']}) & Decoupled Neg (mean={s8_summary['decoupled_neg_mean']})",
        )

    # 4,096-token Resolution-Potential & Maskability Audit across generated hand ROIs
    arb = ResolutionPotentialArbitrator()
    hand_arb_counts = collections.Counter()
    for it in hand_items:
        tid = it["id"]
        mph = mp_results.get(tid, {}).get("mp_hands", {})
        if mph.get("hand_bboxes_px"):
            res_a = arb.arbitrate_roi("hand", mph["hand_bboxes_px"][0], img_w=it["width"], img_h=it["height"])
            hand_arb_counts[res_a.status] += 1
        else:
            hand_arb_counts["UNDETECTED"] += 1
    maskability_audit = {
        "hand_4096_resolvability": dict(hand_arb_counts),
        "adversarial_limb_fails": adversarial_limb_fails,
        "adversarial_limb_total": len(limb_audit_items),
        "adversarial_limb_fail_rate": round(float(adversarial_limb_fails) / max(1, len(limb_audit_items)), 4),
    }

    for fname, im_s in sheet_map.items():
        p = out_dir / fname
        im_s.save(p)
        print(f"  [SHEET] Saved {p} ({im_s.size[0]}x{im_s.size[1]})", flush=True)

    # Full structured JSON report
    per_prompt_records = []
    for it in all_items:
        tid = it["id"]
        per_prompt_records.append({
            **{k: v for k, v in it.items() if k != "scenedoc"},
            "mp_geo": mp_results.get(tid, {}),
            "hand_crop": hand_crop_meta.get(tid),
            "judge_verdict": verdicts_by_id.get(tid, {}),
        })

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_version": "v2.1_unified_trait_and_strengths_eval",
        "ckpt_path": str(args.ckpt),
        "ckpt_sha256": str(ckpt_sha),
        "applied_adapters": applied_adapter_specs,
        "judge_model": str(args.judge_model),
        "judge_backend": str(args.judge_backend),
        "sampling_cfg": {
            "steps": int(args.steps),
            "cfg_scale": float(args.cfg_scale),
            "guidance_mode": str(args.guidance_mode),
            "flow_shift": float(args.flow_shift),
            "eval_patch_mode": str(eval_patch_mode),
            "patch_size": eval_patch_size,
            "p1_switch_t": eval_p1_switch_t,
            "mean_gen_sec_per_img": float(mean_gen_sec),
        },
        "total_generations": len(all_items),
        "wall_minutes": round((time.monotonic() - t_start) / 60.0, 2),
        "baseline_scores_s0": baseline_scores,
        "initial_weakness_weights_w1": weakness_weights,
        "maskability_and_resolution_audit": maskability_audit,
        "s3_hands_detail": {
            "mean_score": baseline_scores["hands"],
            "melted_or_deformed_count": s3_melt_count,
            "bad_finger_count": s3_bad_count,
            "total": len(s3_core),
            "by_domain": {d: round(float(np.mean(v)), 4) for d, v in s3_domain_scores.items()},
            "mediapipe_detect_rate_by_domain": {d: round(float(np.mean(v)), 4) for d, v in s3_mp_detect_by_dom.items()},
            "by_hand_state": {k: round(float(np.mean(v)), 4) for k, v in sub_scores_raw["hands"].items()},
        },
        "s4_race_skin_detail": s4_group_summary,
        "s5_niche_detail": {k: round(float(np.mean(v)), 4) for k, v in sub_scores_raw["niche"].items()},
        "s5_pose_detail": {k: round(float(np.mean(v)), 4) for k, v in sub_scores_raw["pose"].items()},
        "s6_multi_entity_detail": {
            "mean_score": baseline_scores["multi_entity"],
            "attribute_bleed_rate": s6_bleed_rate,
            "spatial_order_accuracy": s6_order_rate,
            "by_family": {k: round(float(np.mean(v)), 4) for k, v in sub_scores_raw["multi_entity"].items()},
        },
        "s7_bare_vs_conj_scenedoc_ab": {
            "summary_by_category": ab_summary,
            "pairs": ab_pairs_report,
        },
        "s7b_cond_mix_x_reasoning": s7b_summary,
        "s8_standard_strengths_and_neg": s8_summary,
        "sheets": sorted(sheet_map.keys()),
        "per_prompt": per_prompt_records,
    }
    rep_path = out_dir / "phase0_trait_weakness_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== V2.1 UNIFIED EVAL SUMMARY ===", flush=True)
    print(json.dumps({
        "eval_patch_mode": eval_patch_mode,
        "mean_gen_sec_per_img": mean_gen_sec,
        "baseline_scores_s0": baseline_scores,
        "initial_weakness_weights_w1": weakness_weights,
        "maskability_and_resolution_audit": maskability_audit,
        "s3_hands_melted": f"{s3_melt_count}/{len(s3_core)}",
        "s6_bleed_rate": s6_bleed_rate,
        "s7_ab_summary": ab_summary,
        "s7b_cond_mix_x_reasoning": s7b_summary,
        "s8_standard_strengths_and_neg": {k: v for k, v in s8_summary.items() if k != "per_item"},
    }, indent=2), flush=True)
    print(f"[V2.1 EVAL COMPLETE] Report saved -> {rep_path}", flush=True)
    return 0


def run_mp_worker(manifest_in: Path, manifest_out: Path) -> int:
    rows = json.loads(manifest_in.read_text(encoding="utf-8"))
    mp_an = MediaPipeAnatomyAnalyzer()
    print(f"  [MP-WORKER] mediapipe available={mp_an.available} err={mp_an.error!r} rows={len(rows)}", flush=True)
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        tid = str(row["id"])
        cat = str(row["category"])
        with Image.open(row["path"]) as im0:
            im0.load()
            im = im0.convert("RGB")
        rec: Dict[str, Any] = {}
        if cat == "hands":
            rec["mp_hands"] = mp_an.analyze_hands(im)
        elif cat == "race_skin":
            rec["cielab"] = mp_an.analyze_face_skin_ita(im)
        elif cat == "pose":
            rec["mp_pose"] = mp_an.analyze_pose(im)
        out[tid] = rec
    mp_an.close()
    manifest_out.write_text(json.dumps(out), encoding="utf-8")
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ckpt",
        default="/workspace/runs/chicken_run_v2_stage_1024px_polished/chicken_run_v2_706m_stage_1024px_polished_phema_g8.safetensors",
    )
    ap.add_argument("--causal-expansion", default="", help="Comma-separated standalone CRME-v1 causal expansion bundle specs (`path[:scale],...`) attached BEFORE --oplora-adapters.")
    ap.add_argument("--oplora-adapters", default="", help="Comma-separated standalone OP-LoRA/Sigma-OPLoRA adapter specs (`path[:scale],...`) composed onto --ckpt in memory.")
    ap.add_argument("--sigma-band-scales", default="1.0,1.0,1.0", help="Per-band inference scales `(low,mid,high)` for attached `geofractal_sigma_oplora_v1` adapter.")
    ap.add_argument("--arch", default="706m")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--uncond-pt", default="/workspace/caches/core_v2_unified/text_3depth/uncond.pt")
    ap.add_argument("--out-dir", default="/workspace/runs/chicken_run_v21_phase0_audit")
    ap.add_argument("--judge-model", default="Qwen/Qwen3.5-27B-FP8")
    ap.add_argument("--judge-backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--audit-version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--no-thinking", action="store_true", default=False)
    ap.add_argument("--owlv2-model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--skip-owlv2", action="store_true", default=False)
    ap.add_argument("--mp-python", default="/content/mp_venv/bin/python")
    ap.add_argument("--mp-worker-manifest", default="")
    ap.add_argument("--mp-worker-out", default="")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg-scale", type=float, default=4.0)
    ap.add_argument("--guidance-mode", default="apg", choices=["apg", "standard"])
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--patch-size", type=int, default=None, choices=[1, 2], help="Dual-Patch inference patch size (2=standard p=2, 1=pure p=1).")
    ap.add_argument("--p1-switch-t", type=float, default=None, help="Hybrid Dual-Patch switch threshold t (e.g. 0.35 runs p=2 above t and p=1 at/below t; >=1.0 runs pure p=1).")
    ap.add_argument("--compile-eval", action="store_true", default=False, help="Opt-in torch.compile(dynamic=True) on DiT blocks during generation.")
    ap.add_argument("--include-v21-extended", action="store_true", default=True)
    ap.add_argument("--no-v21-extended", dest="include_v21_extended", action="store_false")
    ap.add_argument("--reuse-existing-tiles", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    return ap.parse_args()


if __name__ == "__main__":
    _args = parse_args()
    if _args.mp_worker_manifest:
        raise SystemExit(run_mp_worker(Path(_args.mp_worker_manifest), Path(_args.mp_worker_out)))
    raise SystemExit(run_phase0_audit(_args))
