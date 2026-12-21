#!/usr/bin/env python3
"""Wave 7 Pure-Apache High-Utility Base Harvester & Content-Aware Edit Blueprint Builder.

Harvests high-resolution (`min_side >= 768px`), 100% commercial-clean (`Apache-2.0 / MIT / CC0-1.0`)
base images with ZERO `val-0000` leakage across two complementary tiers:
  - Tier A (~60%): BRAND-NEW UNSEEN pure-Apache/CC0 bases NEVER used in `train-768`
      * `Spawning/pd12m-full` unused modern-color tars (`00200.tar`–`00239.tar`, CC0/PD)
      * `TIGER-Lab/OmniEdit-Filtered-1.2M` unused high-res shards (`00010..00517`, MIT)
      * `AbstractPhil/sdxl-qwen-phase0` unused shards (`Apache-2.0`, 1024px)
      * `AbstractPowered/lucia-9b-synth-scene-pretrain :: cc0_museum_art/train-0000` (CC0-1.0, already Lucia-9B captioned!)
  - Tier B (~40%): HIGH-UTILITY ALREADY-LUCIA-9B-CAPTIONED in-corpus bases (`apache_mit_cc0_t2i/train-*` ONLY!)
      * Zero base-captioning cost; directly strengthens pre-edit <-> post-edit alignment across real photos,
        tabletops/still-life, adult portraits/fashion, 3D objects, animals/vehicles, and anime/storybook.

Emits clean, natural-English, zero-slug edit blueprints balanced across ALL high-priority edit knobs:
  1. Hero Foreground Object Removal (`spatial_remove`) + Clean `spatial_add` (exact GT reverse removal!)
  2. 24-Archetype 9-Axis Style & Tactile 3D Craft (`style9_medium`: heavy Polymer Claymation, 2D Cel Anime,
     Storybook Gouache, Needle-Felted Wool, Layered Papercut, Ukiyo-e, Strict 100% 35mm Tri-X B&W)
  3. 5D Camera Orbits (`camera_angle`: exact `log(dist)` 5D vectors + natural English + Booru angle tags)
  4. Surgical Portrait Grooming / Outfit / Face Swap / Strictly One-Way Hand Repair (`repair_to_base`)
  5. Spatial Swap, 3D Body Mobility, Object Alignment / Horizon Leveling, & Global Optics Relighting.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import os
import random
import re
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

# Canonical Qwen-Image-Edit-2511 1MP aspect buckets (exact multiples of 64)
ASPECT_BUCKETS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "16:9": (1280, 768),
    "9:16": (768, 1280),
}

# Guaranteed UNUSED Tier-A shards (zero overlap with train-768 or val-0000!)
TIER_A_PD12M_TARS: Tuple[str, ...] = tuple(f"{i:05d}.tar" for i in range(200, 240))
TIER_A_OMNIEDIT_SHARDS: Tuple[str, ...] = (
    # Balanced across all 5 structural task blocks, strictly unused (>00007, >00145, >00216, >00434, >00501)
    *[f"data/train-{i:05d}-of-00571.parquet" for i in range(10, 18)],
    *[f"data/train-{i:05d}-of-00571.parquet" for i in range(150, 158)],
    *[f"data/train-{i:05d}-of-00571.parquet" for i in range(220, 228)],
    *[f"data/train-{i:05d}-of-00571.parquet" for i in range(440, 448)],
    *[f"data/train-{i:05d}-of-00571.parquet" for i in range(510, 518)],
)
TIER_A_PHASE0_SHARDS: Tuple[str, ...] = (
    "data/train-00001-of-00010.parquet",
    "data/train-00002-of-00010.parquet",
    "data/train-00003-of-00010.parquet",
    "data/train-00004-of-00010.parquet",
    "data/train-00006-of-00010.parquet",
    "data/train-00007-of-00010.parquet",
    "data/train-00008-of-00010.parquet",
    "data/train-00009-of-00010.parquet",
)

# Age-23+ / SFW safety regex (matches commercial_highres_specs strict policy)
_UNSAFE_RE = re.compile(
    r"\b(nude|naked|nsfw|lingerie|bikini|underwear|bra|panties|cleavage|erotic|porn|sexy|topless|nipple|"
    r"child|children|kid|kids|toddler|baby|infant|minor|teen|teenager|boy|girl|schoolgirl|schoolboy|"
    r"gore|blood|corpse|murder|weapon|gun|rifle|suicide|self[- ]harm)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Curated High-Precision Edit Pools (Zero Internal Slugs, Pure Natural English + Booru Tags!)
# ---------------------------------------------------------------------------

# 1. Exact 5D Camera Orbit Matrix (wraparound-free [sin_az, cos_az, sin_el, cos_el, log(dist)])
CAMERA_ORBIT_POOL: Tuple[Dict[str, Any], ...] = (
    {"slug": "az045_el00_med",  "az": 45,  "el": 0,   "dist": 1.0, "sks": "<sks> front-right quarter view eye-level shot medium shot", "plain": "three-quarter view from front-right at eye level, medium shot", "booru": "three-quarter view, from front-right, eye-level, medium shot"},
    {"slug": "az315_el00_med",  "az": 315, "el": 0,   "dist": 1.0, "sks": "<sks> front-left quarter view eye-level shot medium shot",  "plain": "three-quarter view from front-left at eye level, medium shot",  "booru": "three-quarter view, from front-left, eye-level, medium shot"},
    {"slug": "az090_el00_med",  "az": 90,  "el": 0,   "dist": 1.0, "sks": "<sks> right side view eye-level shot medium shot",          "plain": "right side profile view at eye level, medium shot",            "booru": "from side, right side, profile, eye-level, medium shot"},
    {"slug": "az270_el00_med",  "az": 270, "el": 0,   "dist": 1.0, "sks": "<sks> left side view eye-level shot medium shot",           "plain": "left side profile view at eye level, medium shot",             "booru": "from side, left side, profile, eye-level, medium shot"},
    {"slug": "az180_el00_med",  "az": 180, "el": 0,   "dist": 1.0, "sks": "<sks> back view eye-level shot medium shot",                "plain": "view from directly behind at eye level, medium shot",          "booru": "from behind, back view, eye-level, medium shot"},
    {"slug": "az045_el30_med",  "az": 45,  "el": 30,  "dist": 1.0, "sks": "<sks> front-right quarter view elevated shot medium shot",  "plain": "angled from above from right side, elevated medium shot",      "booru": "from above, high angle, angled from above from right side, three-quarter view"},
    {"slug": "az315_el30_med",  "az": 315, "el": 30,  "dist": 1.0, "sks": "<sks> front-left quarter view elevated shot medium shot",   "plain": "angled from above from left side, elevated medium shot",       "booru": "from above, high angle, angled from above from left side, three-quarter view"},
    {"slug": "az000_el60_wide", "az": 0,   "el": 60,  "dist": 1.8, "sks": "<sks> front view high-angle shot wide shot",                "plain": "steep high-angle bird's-eye view from above, wide shot",       "booru": "from above, high angle, bird's-eye view, wide shot"},
    {"slug": "az000_el-30_med", "az": 0,   "el": -30, "dist": 1.0, "sks": "<sks> front view low-angle shot medium shot",               "plain": "dramatic low-angle view looking upward from below, medium shot", "booru": "from below, low angle, front view, medium shot"},
    {"slug": "az045_el-30_med", "az": 45,  "el": -30, "dist": 1.0, "sks": "<sks> front-right quarter view low-angle shot medium shot", "plain": "low-angle view from below on the right side, medium shot",     "booru": "from below, low angle, angled from below from right side"},
    {"slug": "az000_el00_close","az": 0,   "el": 0,   "dist": 0.6, "sks": "<sks> front view eye-level shot close-up",                  "plain": "tight close-up shot from the front at eye level",              "booru": "front view, from front, close-up, eye-level"},
    {"slug": "az135_el30_wide", "az": 135, "el": 30,  "dist": 1.8, "sks": "<sks> back-right quarter view elevated shot wide shot",     "plain": "elevated three-quarter view from behind right, wide shot",     "booru": "from behind, from above, high angle, back-right quarter view, wide shot"},
)

# 2. High-Impact 9-Axis Style & Tactile 3D Craft Pool (heavily weighted toward Polymer Claymation, Cel Anime, Gouache, Tri-X B&W!)
STYLE9_MEDIUM_POOL: Tuple[Dict[str, Any], ...] = (
    # Polymer Claymation gets 3 distinct tactile variants (3x natural share inside style9_medium!)
    {
        "slug": "s9_polymer_claymation_studio",
        "weight": 3,
        "name": "handcrafted stop-motion 3D polymer claymation miniature diorama",
        "instruction": (
            "Keep the exact composition, every subject, object position, and 3D layout completely locked. "
            "Transform the entire scene into a handcrafted stop-motion 3D polymer claymation miniature diorama "
            "sculpted from matte oven-bake modeling clay with subtle fingerprint texture, rounded hand-molded edges, "
            "real miniature stage props, and warm tabletop studio macro lighting."
        ),
        "booru": "claymation, polymer clay, stop-motion, miniature, diorama, tactile 3d craft",
    },
    {
        "slug": "s9_polymer_claymation_storybook",
        "weight": 2,
        "name": "colorful tactile claymation figurine set",
        "instruction": (
            "Keep the exact layout, subject pose, and camera framing completely locked. "
            "Render the entire scene as a vibrant handmade stop-motion claymation set with sculpted plasticine characters "
            "and props, matte clay surfaces, soft studio rim light, and gentle shallow miniature depth of field."
        ),
        "booru": "claymation, plasticine, miniature diorama, stop-motion animation",
    },
    {
        "slug": "s9_theatrical_2d_cel_anime",
        "weight": 2,
        "name": "crisp modern theatrical 2D cel-shaded anime key visual",
        "instruction": (
            "Keep every subject, pose, object position, and camera framing completely locked. "
            "Render the entire image as a crisp modern theatrical 2D cel-shaded anime illustration with clean dark ink "
            "linework, crisp two-tone cel shadows, luminous painted background lighting, and zero 3D photoreal texture."
        ),
        "booru": "anime style, 2d illustration, cel shading, crisp lineart, theatrical anime",
    },
    {
        "slug": "s9_pure_trix_bw_monochrome",
        "weight": 2,
        "name": "pure 100% black-and-white 35mm Tri-X silver-gelatin monochrome film",
        "instruction": (
            "Keep every subject, object, position, and camera angle completely locked. "
            "Render the entire image strictly in pure 100% black-and-white 35mm Tri-X silver-gelatin monochrome analog film "
            "with rich deep blacks, crisp silver grain, luminous highlights, and absolutely zero color saturation anywhere in the frame."
        ),
        "booru": "monochrome, greyscale, black and white, 35mm film, film grain, no color",
    },
    {
        "slug": "s9_storybook_gouache",
        "weight": 2,
        "name": "warm hand-painted storybook gouache and ink illustration",
        "instruction": (
            "Keep every subject, object, placement, and camera framing completely locked. "
            "Transform the entire image into a charming hand-painted children's storybook gouache illustration with "
            "warm matte opaque brushwork, delicate sepia ink outlines, and visible cold-press cotton paper texture."
        ),
        "booru": "storybook illustration, gouache, traditional media, ink outlines, watercolor paper",
    },
    {
        "slug": "s9_needle_felted_wool",
        "weight": 1,
        "name": "handcrafted needle-felted wool miniature diorama",
        "instruction": (
            "Keep the exact scene layout, subjects, and camera angle completely locked. "
            "Transform the entire scene into a handcrafted needle-felted wool miniature diorama with fuzzy merino wool fibers, "
            "stitched felt textures, and warm cozy tabletop macro lighting."
        ),
        "booru": "needle felt, wool craft, felt miniature, tactile diorama, stop-motion",
    },
    {
        "slug": "s9_layered_papercut_diorama",
        "weight": 1,
        "name": "multi-layered illuminated architectural papercut shadowbox",
        "instruction": (
            "Keep every subject silhouette, depth layer, and camera framing completely locked. "
            "Re-render the entire scene as an intricate multi-layered cut-paper shadowbox diorama crafted from matte textured "
            "cardstock with crisp layered drop shadows and warm backlit depth."
        ),
        "booru": "papercut, paper craft, shadowbox, layered diorama, cardstock",
    },
    {
        "slug": "s9_ukiyoe_woodblock",
        "weight": 1,
        "name": "traditional Japanese ukiyo-e woodblock print",
        "instruction": (
            "Keep the exact composition, every subject, and camera angle completely locked. "
            "Render the entire image as a traditional Edo-period Japanese ukiyo-e woodblock print with bold sumi ink keylines, "
            "flat mineral pigment washes, subtle woodgrain registration, and warm aged washi paper texture."
        ),
        "booru": "ukiyo-e, woodblock print, traditional japanese art, sumi ink, washi paper",
    },
    {
        "slug": "s9_impasto_oil_painting",
        "weight": 1,
        "name": "expressive plein-air impasto oil painting on linen canvas",
        "instruction": (
            "Keep every subject, position, and camera framing completely locked. "
            "Transform the entire image into an expressive gallery oil painting on woven linen canvas with thick visible "
            "palette-knife impasto brushstrokes, rich painterly pigments, and crisp edge lighting."
        ),
        "booru": "oil painting, impasto, brushwork, traditional media, canvas texture",
    },
    {
        "slug": "s9_isometric_voxel_toy",
        "weight": 1,
        "name": "hand-painted wooden miniature toy diorama",
        "instruction": (
            "Keep every subject, object position, and camera framing completely locked. "
            "Transform the entire scene into a hand-carved and hand-painted basswood miniature wooden toy diorama "
            "with subtle carved chisel facets, matte acrylic paint finish, and warm studio light."
        ),
        "booru": "wooden toy, carved wood miniature, diorama, tactile craft",
    },
)

# 3. Global Optics / Relighting Pool (strictly depth-locked!)
OPTICS_LIGHT_POOL: Tuple[Dict[str, Any], ...] = (
    {
        "slug": "opt_midnight_rainy_neon",
        "instruction": "Keep every subject, object, material, position, and camera framing completely locked. Relight the entire scene into dark rainy midnight blue-hour neon reflections with moody cyan and magenta highlights on wet surfaces.",
        "booru": "night, rainy, neon lights, cyan and magenta lighting, wet reflections",
    },
    {
        "slug": "opt_golden_sunset_raking",
        "instruction": "Keep every subject, object, position, and camera framing completely locked. Shift ONLY the lighting into warm low-angle golden-hour sunset sunlight raking diagonally from the left with long crisp shadows and glowing amber rim highlights.",
        "booru": "golden hour, sunset, warm sunlight, long shadows, rim lighting",
    },
    {
        "slug": "opt_candlelight_amber_night",
        "instruction": "Keep every subject, object, position, and camera framing completely locked. Transform ONLY the lighting into deep late-evening darkness illuminated by warm 2400K flickering candlelight from the foreground with rich velvety shadows.",
        "booru": "night, candlelight, warm amber glow, low-key lighting, chiaroscuro",
    },
    {
        "slug": "opt_silvery_moonlight_mist",
        "instruction": "Keep every subject, object, position, and camera framing completely locked. Shift ONLY the lighting into cool silvery-blue full moonlight with crisp lunar shadows and gentle nocturnal mist in the distant background.",
        "booru": "night, moonlight, cool blue lighting, nocturnal atmosphere",
    },
    {
        "slug": "opt_overcast_softbox_daylight",
        "instruction": "Keep every subject, object, position, and camera framing completely locked. Shift ONLY the lighting into clean, balanced, soft diffused overcast daylight with natural true-to-life colors and gentle ambient contact shadows.",
        "booru": "overcast, soft daylight, natural lighting, diffused light",
    },
)

# 4. Surgical Portrait Grooming & Outfit Edits (human/portrait/character scenes ONLY!)
PORTRAIT_GROOMING_POOL: Tuple[Dict[str, Any], ...] = (
    {"slug": "groom_copper_red_hair", "op_type": "style_spectrum", "entity": "hair color", "instruction": "Keep the exact same adult person, identical face, pose, clothing, background, and lighting completely locked. Change ONLY their hair color to vibrant natural copper-red auburn.", "booru": "red hair, auburn hair, hair color change"},
    {"slug": "groom_silver_platinum_hair", "op_type": "style_spectrum", "entity": "hair color", "instruction": "Keep the exact same adult person, identical face, pose, clothing, background, and lighting completely locked. Change ONLY their hair color to luminous silver-white platinum.", "booru": "silver hair, white hair, hair color change"},
    {"slug": "groom_jet_black_hair", "op_type": "style_spectrum", "entity": "hair color", "instruction": "Keep the exact same adult person, identical face, pose, clothing, background, and lighting completely locked. Change ONLY their hair color to glossy jet-black.", "booru": "black hair, hair color change"},
    {"slug": "groom_round_gold_glasses", "op_type": "style_spectrum", "entity": "eyeglasses", "instruction": "Keep the exact same adult person, identical face, hair, clothing, pose, background, and lighting completely locked. Add ONLY thin round vintage gold wire-frame eyeglasses resting naturally on the bridge of their nose with realistic lens reflections.", "booru": "glasses, round eyewear, gold frames"},
    {"slug": "groom_tortoiseshell_glasses", "op_type": "style_spectrum", "entity": "eyeglasses", "instruction": "Keep the exact same adult person, identical face, hair, clothing, pose, background, and lighting completely locked. Add ONLY stylish classic dark tortoiseshell rectangular eyeglasses resting naturally on their nose.", "booru": "glasses, tortoiseshell frames, eyewear"},
    {"slug": "groom_trimmed_beard", "op_type": "style_spectrum", "entity": "facial hair", "instruction": "Keep the exact same adult person, pose, clothing, hair, background, and lighting completely locked. Add ONLY a neatly trimmed short dark beard and mustache naturally integrated along the jawline and upper lip.", "booru": "beard, mustache, facial hair"},
    {"slug": "groom_clean_shaven", "op_type": "style_spectrum", "entity": "facial hair", "instruction": "Keep the exact same adult person, pose, clothing, hair, background, and lighting completely locked. Make their lower face cleanly shaven with natural smooth skin texture and zero facial hair.", "booru": "clean shaven, no beard"},
    {"slug": "groom_burgundy_velvet_outfit", "op_type": "style_spectrum", "entity": "outer garment", "instruction": "Keep the exact same adult person, identical face, hair, pose, background, and lighting completely locked. Change ONLY their main outer garment into rich deep burgundy velvet with natural plush fabric folds.", "booru": "red clothes, burgundy velvet, outfit swap"},
    {"slug": "groom_emerald_wool_outfit", "op_type": "style_spectrum", "entity": "outer garment", "instruction": "Keep the exact same adult person, identical face, hair, pose, background, and lighting completely locked. Change ONLY their main outer garment into tailored deep emerald-green brushed wool.", "booru": "green clothes, emerald wool, outfit swap"},
    {"slug": "groom_indigo_denim_outfit", "op_type": "style_spectrum", "entity": "outer garment", "instruction": "Keep the exact same adult person, identical face, hair, pose, background, and lighting completely locked. Change ONLY their main outer garment into structured faded medium-indigo selvedge denim with brass buttons.", "booru": "blue clothes, denim jacket, outfit swap"},
    {"slug": "groom_cream_knit_sweater", "op_type": "style_spectrum", "entity": "outer garment", "instruction": "Keep the exact same adult person, identical face, hair, pose, background, and lighting completely locked. Change ONLY their main upper garment into a cozy chunky cable-knit cream wool sweater.", "booru": "white clothes, cable knit sweater, outfit swap"},
    {"slug": "groom_gold_earrings_necklace", "op_type": "style_spectrum", "entity": "jewelry", "instruction": "Keep the exact same adult person, identical face, hair, clothing, pose, background, and lighting completely locked. Add ONLY delicate small gold hoop earrings and a slender gold pendant necklace.", "booru": "jewelry, gold earrings, necklace"},
)

# 5. Face Swap & 3D Body Mobility & One-Way Hand Repair (human/portrait scenes!)
PORTRAIT_PRECISION_POOL: Tuple[Dict[str, Any], ...] = (
    {
        "slug": "faceswap_east_asian_adult",
        "op_type": "face_swap",
        "entity": "facial identity",
        "instruction": "Keep the exact body pose, clothing, hairstyle silhouette, lighting, and entire background completely locked. Swap ONLY the facial identity to a calm 34-year-old East Asian adult matching the exact head angle, neck seam, and ambient light.",
        "booru": "face swap, identity swap, pose locked",
    },
    {
        "slug": "faceswap_west_african_adult",
        "op_type": "face_swap",
        "entity": "facial identity",
        "instruction": "Keep the exact body pose, clothing, hairstyle silhouette, lighting, and entire background completely locked. Swap ONLY the facial identity to a confident 36-year-old West African adult with natural skin texture matching the exact head angle and ambient light.",
        "booru": "face swap, identity swap, pose locked",
    },
    {
        "slug": "faceswap_south_asian_adult",
        "op_type": "face_swap",
        "entity": "facial identity",
        "instruction": "Keep the exact body pose, clothing, hairstyle silhouette, lighting, and entire background completely locked. Swap ONLY the facial identity to a warm 32-year-old South Asian adult matching the exact head angle and ambient light.",
        "booru": "face swap, identity swap, pose locked",
    },
    {
        "slug": "faceswap_silver_older_adult",
        "op_type": "face_swap",
        "entity": "facial identity",
        "instruction": "Keep the exact body pose, clothing, lighting, and entire background completely locked. Swap ONLY the facial identity to a distinguished 58-year-old adult with natural laugh lines and warm expression matching the exact head angle and lighting.",
        "booru": "face swap, identity swap, older adult, pose locked",
    },
    {
        "slug": "mob_hold_coffee_mug",
        "op_type": "mobility_3d",
        "entity": "arms and hands posture",
        "instruction": "Keep the exact same adult person, identical face, hair, clothing, background, and lighting completely locked. Articulate their arms naturally so they hold a white ceramic coffee mug comfortably at chest height with anatomically accurate five-fingered hands and a warm gentle smile.",
        "booru": "holding cup, coffee mug, five fingers, smile, pose edit",
    },
    {
        "slug": "mob_turn_three_quarter",
        "op_type": "mobility_3d",
        "entity": "body posture",
        "instruction": "Keep the exact same adult person, identical face, hair, complete outfit, background, and lighting completely locked. Turn their shoulders and torso gently into a relaxed three-quarter angle toward the right while looking calmly toward the camera.",
        "booru": "three-quarter posture, turned torso, pose edit",
    },
    {
        "slug": "mob_hold_open_book",
        "op_type": "mobility_3d",
        "entity": "arms and hands posture",
        "instruction": "Keep the exact same adult person, identical face, hair, complete outfit, background, and lighting completely locked. Pose them holding an open linen-bound book calmly with both five-fingered hands at chest height.",
        "booru": "holding book, reading, five fingers, pose edit",
    },
)

# 6. Spatial Add Props (Every verified spatial_add ALSO gives a mathematically-exact reverse spatial_remove pair!!)
SPATIAL_ADD_PROPS: Tuple[Dict[str, str], ...] = (
    {"slug": "add_red_apple",       "entity": "single glossy red apple",         "region": "foreground_left",   "instruction": "Keep the entire existing scene, primary subjects, background, camera angle, and lighting completely locked. Place a single glossy red apple resting naturally in the lower-left foreground with a realistic grounded contact shadow."},
    {"slug": "add_ceramic_mug",     "entity": "matte cream ceramic coffee mug",  "region": "foreground_right",  "instruction": "Keep the entire existing scene, primary subjects, background, camera angle, and lighting completely locked. Place a matte cream ceramic coffee mug resting naturally in the lower-right foreground with a realistic grounded contact shadow."},
    {"slug": "add_woven_basket",    "entity": "small woven wicker bread basket", "region": "foreground_left",   "instruction": "Keep the entire existing scene, primary subjects, background, camera angle, and lighting completely locked. Place a small woven wicker basket holding fresh golden bread rolls naturally in the lower-left foreground with matching ambient shadows."},
    {"slug": "add_brass_lantern",   "entity": "vintage brass glass lantern",     "region": "foreground_right",  "instruction": "Keep the entire existing scene, primary subjects, background, camera angle, and lighting completely locked. Place an antique weathered brass glass lantern standing naturally in the lower-right foreground casting a matching grounded contact shadow."},
    {"slug": "add_terracotta_pot",  "entity": "small terracotta potted plant",   "region": "foreground_left",   "instruction": "Keep the entire existing scene, primary subjects, background, camera angle, and lighting completely locked. Place a small matte terracotta pot with a lush green houseplant resting naturally in the lower-left foreground with realistic contact shadows."},
    {"slug": "add_leather_book",    "entity": "closed dark leather hardcover book", "region": "foreground_right","instruction": "Keep the entire existing scene, primary subjects, background, camera angle, and lighting completely locked. Place a closed dark brown leather-bound hardcover book resting flat in the lower-right foreground with realistic contact shadows."},
)

# 7. Spatial Swap & Object Alignment & Horizon Ops
SPATIAL_SWAP_OPS: Tuple[Dict[str, str], ...] = (
    {"slug": "swap_cobalt_teapot",  "entity": "main foreground object", "instruction": "Keep the entire background, surface, camera framing, and lighting completely locked. Replace ONLY the main foreground prop with a speckled cobalt-blue stoneware teapot of the exact same scale, position, and contact shadow."},
    {"slug": "swap_brass_compass",  "entity": "main foreground object", "instruction": "Keep the entire background, surface, camera framing, and lighting completely locked. Replace ONLY the main foreground object with an ornate antique brass pocket compass and amber glass bottle in the exact same footprint and lighting."},
    {"slug": "swap_wood_violin",    "entity": "secondary foreground prop", "instruction": "Keep the entire background, camera angle, and lighting completely locked. Replace ONLY a secondary foreground prop with a varnished wooden acoustic violin resting naturally in the exact same footprint and shadows."},
    {"slug": "align_tidy_symmetry", "op_type": "object_align", "entity": "foreground object alignment", "instruction": "Keep every exact object, material, background, and lighting completely locked. Neatly straighten and align the foreground objects upright and parallel to the camera plane with clean balanced spacing and grounded contact shadows."},
    {"slug": "horizon_level_clean", "op_type": "horizon_align", "entity": "camera horizon and verticals", "instruction": "Keep every subject, object, material, and lighting completely locked. Perfectly level the horizon line and straighten all vertical edges so the framing is cleanly upright and geometrically true."},
)


def camera_pose_to_5d_log(az_deg: float, el_deg: float, dist_factor: float) -> List[float]:
    """Exact bit-for-bit match to camera_booru_taxonomy.camera_pose_to_3d_vec."""
    az_r = math.radians(float(az_deg) % 360.0)
    el_r = math.radians(float(el_deg))
    d = max(0.2, float(dist_factor))
    return [
        round(math.sin(az_r), 5),
        round(math.cos(az_r), 5),
        round(math.sin(el_r), 5),
        round(math.cos(el_r), 5),
        round(math.log(d), 5),
    ]


def assign_qwen_aspect_bucket(w: int, h: int) -> Tuple[str, Tuple[int, int]]:
    ar = float(w) / max(float(h), 1.0)
    best_k, best_wh, best_err = "1:1", (1024, 1024), 1e9
    for k, (bw, bh) in ASPECT_BUCKETS.items():
        err = abs(math.log(ar / (bw / float(bh))))
        if err < best_err:
            best_err, best_k, best_wh = err, k, (bw, bh)
    return best_k, best_wh


def classify_scene_domain(text: str, dataset: str) -> str:
    """Classify base scene into 5 clean edit-routing domains so every edit makes physical sense."""
    low = f"{dataset} {text}".lower()
    if dataset in ("qwen_deepfashion_fused", "qwen_synth_characters_fused", "omniedit_humans_w3"):
        if any(w in low for w in ("full body", "full-body", "standing", "walking", "trousers", "jeans", "boots", "shoes", "skirt", "dress")):
            return "human_fullbody"
        return "human_portrait"
    # Only route generic datasets to human_portrait/fullbody when clearly a foreground person (NOT crowd/factory/landscape/statue!)
    is_non_portrait_scene = any(
        w in low for w in (
            "statue", "sculpture", "painting", "doll", "mannequin", "crowd", "factory", "warehouse",
            "aerial", "bird's-eye", "landscape", "cityscape", "mountain", "street view", "building",
            "specimen", "taxidermy", "herbarium", "still life", "interior room", "living room",
        )
    )
    is_explicit_person = bool(
        re.search(
            r"\b(portrait of|headshot|close-up of a (?:woman|man|person)|"
            r"(?:a|one)\s+(?:young\s+|older\s+|smiling\s+)?(?:woman|man|lady|gentleman|model)\s+(?:standing|sitting|wearing|smiling|looking|posing|holding))\b",
            low,
        )
    )
    if is_explicit_person and not is_non_portrait_scene:
        if any(w in low for w in ("standing", "walking", "full-body", "full body", "shoes", "boots", "pants")):
            return "human_fullbody"
        return "human_portrait"
    if any(w in low for w in ("table", "tabletop", "desk", "counter", "plate", "bowl", "cup", "mug", "vase", "teapot", "apple", "fruit", "bottle", "still life", "book", "flower", "food", "bread", "coffee")):
        return "stilllife_object"
    if any(w in low for w in ("cat", "dog", "puppy", "kitten", "bird", "bear", "rabbit", "bunny", "animal", "horse", "car", "bus", "train", "bicycle", "boat", "anime", "cartoon", "illustration", "storybook")):
        return "animal_vehicle_storybook"
    return "architecture_scene"


def extract_hero_noun_for_removal(text: str, domain: str) -> str:
    """Extract a concrete, prominent foreground entity phrase from caption/SceneDoc for hero removal."""
    low = (text or "").strip()
    see_line = ""
    for ln in low.splitlines():
        if ln.strip().lower().startswith("see:"):
            see_line = ln.split(":", 1)[1].strip()
            break
    src = see_line or low
    prop_patterns = [
        r"\b((?:red|green|yellow|blue|white|black|wooden|ceramic|glass|brass|metal|vintage|small|large)\s+(?:apple|mug|cup|bowl|vase|teapot|bottle|lamp|chair|stool|bench|bag|basket|hat|book|clock|car|bicycle|boat|sign|umbrella|plant|pot|flowerpot|box|suitcase|dog|cat|bird))\b",
        r"\b(a\s+[a-z-]+\s+(?:mug|cup|bowl|vase|teapot|bottle|lamp|chair|bench|bag|basket|hat|book|umbrella|bicycle|sign|apple|orange|lemon|plant|pot|dog|cat|bird|car|boat|statue))\b",
        r"\b(the\s+(?:mug|cup|bowl|vase|teapot|bottle|lamp|chair|bench|bag|basket|hat|book|umbrella|bicycle|sign|apple|plant|dog|cat|bird|car|boat))\b",
    ]
    for pat in prop_patterns:
        m = re.search(pat, src, flags=re.I)
        if m:
            cand = re.sub(r"^(?:a|an|the)\s+", "", m.group(1).strip(), flags=re.I)
            if 3 <= len(cand) <= 40:
                return f"the {cand}"
    defaults = {
        "stilllife_object": "the most prominent foreground prop on the tabletop",
        "human_portrait": "any handheld accessory or distracting background clutter behind the subject",
        "human_fullbody": "the nearest foreground prop or distracting object beside the subject",
        "animal_vehicle_storybook": "the smallest secondary foreground prop beside the main subject",
        "architecture_scene": "the most prominent foreground object, vehicle, or street sign in the lower frame",
    }
    return defaults.get(domain, "the most prominent foreground object")


def _weighted_choice(rng: random.Random, pool: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ws = [float(x.get("weight", 1.0)) for x in pool]
    return rng.choices(list(pool), weights=ws, k=1)[0]


def build_4_edits_for_base(
    *,
    scene_key: str,
    domain: str,
    caption_hint: str,
    rng: random.Random,
    edits_per_scene: int = 4,
) -> List[Dict[str, Any]]:
    """Build 4 diverse, physically grounded, zero-slug edits per base scene hitting target Wave 7 mix!"""
    edits: List[Dict[str, Any]] = []

    # --- SLOT 1: Hero Foreground Removal (60%) OR Clean Spatial Add (40% -> exact GT reverse removal!) ---
    if rng.random() < 0.60:
        hero = extract_hero_noun_for_removal(caption_hint, domain)
        edits.append({
            "op_id": "w7_hero_remove",
            "op_type": "spatial_remove",
            "pass_group": "general",
            "tier": "tier1_atomic",
            "facet": "PLACE",
            "target_entity": hero,
            "expected_region": "center",
            "instruction": (
                f"Keep the entire surrounding scene, background architecture, surface texture, camera framing, and lighting "
                f"completely locked. Cleanly and completely remove ONLY {hero}, reconstructing the continuous underlying "
                f"surface, natural wood/ground/background texture, and soft ambient light with zero ghost outline left behind."
            ),
            "booru_tags_str": "object removal, clean surface, inpainting",
            "plain_english_primary": f"Cleanly remove {hero} while locking the surrounding scene",
            "is_camera_orbit": False,
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "PLACE", "field": "hero_object_remove", "entity": hero, "to": "removed"},
        })
    else:
        prop = rng.choice(SPATIAL_ADD_PROPS)
        edits.append({
            "op_id": f"w7_{prop['slug']}",
            "op_type": "spatial_add",
            "pass_group": "general",
            "tier": "tier1_atomic",
            "facet": "PLACE",
            "target_entity": prop["entity"],
            "expected_region": prop["region"],
            "instruction": prop["instruction"],
            "booru_tags_str": f"object addition, {prop['entity']}",
            "plain_english_primary": f"Place {prop['entity']} naturally in the foreground",
            "is_camera_orbit": False,
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "PLACE", "field": "object_add", "entity": prop["entity"], "from": "empty", "to": prop["region"]},
        })

    # --- SLOT 2: 9-Axis Tactile Style / Claymation / Cel Anime / Tri-X B&W (72%) OR Optics Shift (28%) ---
    if rng.random() < 0.72:
        s9 = _weighted_choice(rng, STYLE9_MEDIUM_POOL)
        edits.append({
            "op_id": f"w7_{s9['slug']}",
            "op_type": "optics_shift",
            "pass_group": "general",
            "tier": "tier2_style9",
            "facet": "FEEL",
            "target_entity": "rendering medium and surface style",
            "expected_region": "global",
            "instruction": s9["instruction"],
            "booru_tags_str": s9["booru"],
            "plain_english_primary": f"Render the exact scene as {s9['name']}",
            "is_camera_orbit": False,
            "scenedoc_delta": {"tier": "tier2_style9", "facet": "FEEL", "field": "style9_medium", "to": s9["name"]},
        })
    else:
        opt = rng.choice(OPTICS_LIGHT_POOL)
        edits.append({
            "op_id": f"w7_{opt['slug']}",
            "op_type": "optics_shift",
            "pass_group": "general",
            "tier": "tier2_facet",
            "facet": "LIGHT",
            "target_entity": "scene lighting and atmosphere",
            "expected_region": "global",
            "instruction": opt["instruction"],
            "booru_tags_str": opt["booru"],
            "plain_english_primary": opt["instruction"][:140],
            "is_camera_orbit": False,
            "scenedoc_delta": {"tier": "tier2_facet", "facet": "LIGHT", "field": "relighting", "to": opt["slug"]},
        })

    # --- SLOT 3: Domain-Specific High-Utility Surgical Edit ---
    if domain in ("human_portrait", "human_fullbody"):
        r_h = rng.random()
        if r_h < 0.58:
            g = rng.choice(PORTRAIT_GROOMING_POOL)
            edits.append({
                "op_id": f"w7_{g['slug']}",
                "op_type": g["op_type"],
                "pass_group": "general",
                "tier": "tier1_atomic",
                "facet": "HOLD",
                "target_entity": g["entity"],
                "expected_region": "full_subject",
                "instruction": g["instruction"],
                "booru_tags_str": g["booru"],
                "plain_english_primary": g["instruction"][:140],
                "is_camera_orbit": False,
                "scenedoc_delta": {"tier": "tier1_atomic", "facet": "HOLD", "field": g["slug"], "entity": g["entity"]},
            })
        elif r_h < 0.88:
            p = rng.choice(PORTRAIT_PRECISION_POOL)
            edits.append({
                "op_id": f"w7_{p['slug']}",
                "op_type": p["op_type"],
                "pass_group": "general",
                "tier": "tier1_atomic" if p["op_type"] == "face_swap" else "tier2_facet",
                "facet": "SEE",
                "target_entity": p["entity"],
                "expected_region": "full_subject",
                "instruction": p["instruction"],
                "booru_tags_str": p["booru"],
                "plain_english_primary": p["instruction"][:140],
                "is_camera_orbit": False,
                "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": p["op_type"], "entity": p["entity"]},
            })
        else:
            edits.append({
                "op_id": "w7_hand_degrade_for_repair",
                "op_type": "hand_repair",
                "pass_group": "general",
                "direction_policy": "reverse_only_to_base",
                "tier": "tier1_atomic",
                "facet": "SEE",
                "target_entity": "hands and fingers",
                "expected_region": "full_subject",
                "instruction": (
                    "Keep the exact person, face, clothing, background, and lighting completely locked. "
                    "Slightly blur and softly distort ONLY the fingers on the hands so they appear slightly fused or malformed."
                ),
                "repair_instruction": (
                    "Keep the exact same adult person, face, hair, clothing, background, and lighting completely locked. "
                    "Cleanly repair ONLY the hands into natural, crisp, anatomically accurate five-fingered hands with realistic skin texture and joints."
                ),
                "booru_tags_str": "hand repair, five fingers, clean anatomy",
                "plain_english_primary": "Cleanly repair malformed fingers into anatomically accurate five-fingered hands",
                "is_camera_orbit": False,
                "scenedoc_delta": {
                    "tier": "tier1_atomic",
                    "facet": "SEE",
                    "field": "hand_repair",
                    "direction_policy": "reverse_only_to_base",
                    "repair_instruction": "Keep the exact same adult person, face, hair, clothing, background, and lighting completely locked. Cleanly repair ONLY the hands into natural, crisp, anatomically accurate five-fingered hands with realistic skin texture and joints.",
                },
            })
    else:
        if rng.random() < 0.65:
            sw = rng.choice(SPATIAL_SWAP_OPS)
            otype = sw.get("op_type", "spatial_swap")
            edits.append({
                "op_id": f"w7_{sw['slug']}",
                "op_type": otype,
                "pass_group": "general",
                "tier": "tier1_atomic" if otype == "spatial_swap" else "tier2_facet",
                "facet": "PLACE",
                "target_entity": sw["entity"],
                "expected_region": "center",
                "instruction": sw["instruction"],
                "booru_tags_str": f"{otype.replace('_', ' ')}, {sw['entity']}",
                "plain_english_primary": sw["instruction"][:140],
                "is_camera_orbit": False,
                "scenedoc_delta": {"tier": "tier1_atomic", "facet": "PLACE", "field": sw["slug"], "entity": sw["entity"]},
            })
        else:
            opt = rng.choice(OPTICS_LIGHT_POOL)
            edits.append({
                "op_id": f"w7_{opt['slug']}_alt",
                "op_type": "optics_shift",
                "pass_group": "general",
                "tier": "tier2_facet",
                "facet": "LIGHT",
                "target_entity": "scene lighting and atmosphere",
                "expected_region": "global",
                "instruction": opt["instruction"],
                "booru_tags_str": opt["booru"],
                "plain_english_primary": opt["instruction"][:140],
                "is_camera_orbit": False,
                "scenedoc_delta": {"tier": "tier2_facet", "facet": "LIGHT", "field": "relighting", "to": opt["slug"]},
            })

    # --- SLOT 4: Clean 5D Camera Orbit (prevent wide zoom-out hallucinations on tight portraits!) ---
    cam_pool = [c for c in CAMERA_ORBIT_POOL if c["dist"] <= 1.0] if domain == "human_portrait" else list(CAMERA_ORBIT_POOL)
    cam = rng.choice(cam_pool)
    cvec = camera_pose_to_5d_log(cam["az"], cam["el"], cam["dist"])
    edits.append({
        "op_id": f"w7_cam_{cam['slug']}",
        "op_type": "camera_angle",
        "pass_group": "camera_orbit",
        "tier": "tier2_facet",
        "facet": "PLACE",
        "target_entity": "3D camera viewpoint",
        "expected_region": "global",
        "instruction": cam["sks"],
        "booru_tags_str": cam["booru"],
        "plain_english_primary": cam["plain"],
        "is_camera_orbit": True,
        "camera_3d_pose": {
            "azimuth_deg": cam["az"],
            "elevation_deg": cam["el"],
            "distance_factor": cam["dist"],
            "camera_3d_vec": cvec,
        },
        "scenedoc_delta": {
            "tier": "tier2_facet",
            "facet": "PLACE",
            "field": "camera_angle",
            "azimuth_deg": cam["az"],
            "elevation_deg": cam["el"],
            "distance_factor": cam["dist"],
            "camera_3d_vec": cvec,
        },
    })

    for ed in edits:
        fam, sub = classify_edit_taxonomy(
            ed.get("op_type", ""),
            scenedoc_delta=ed.get("scenedoc_delta"),
            tier=str(ed.get("tier") or ""),
            op_id=str(ed.get("op_id") or ""),
        )
        ed["edit_family"] = fam
        ed["edit_subtask"] = sub
        ed["avoid_terms"] = derive_avoid_terms(
            ed.get("op_type", ""),
            target_entity=str(ed.get("target_entity") or ""),
            scenedoc_delta=ed.get("scenedoc_delta"),
            instruction=str(ed.get("instruction") or ""),
            op_id=str(ed.get("op_id") or ""),
            tier=str(ed.get("tier") or ""),
            direction_policy=str(ed.get("direction_policy") or "bidirectional"),
        )
    return edits[: int(edits_per_scene)]


_W7_GENERIC_AVOID = frozenset({
    "",
    "object",
    "foreground object",
    "main foreground object",
    "main foreground prop",
    "secondary foreground prop",
    "edited region",
    "rendering medium and surface style",
    "scene lighting and atmosphere",
    "3d camera viewpoint",
})
_W7_LEAD_ART_RE = re.compile(r"^(?:only\s+)?(?:the|a|an|single|one|small|large|nearest|most\s+prominent)\s+", re.I)


def classify_edit_taxonomy(
    op_type: str,
    *,
    scenedoc_delta: Optional[Dict[str, Any]] = None,
    tier: str = "",
    op_id: str = "",
) -> Tuple[str, str]:
    op = str(op_type or "").strip().lower()
    delta = scenedoc_delta if isinstance(scenedoc_delta, dict) else {}
    field = str(delta.get("field") or "").strip().lower()
    tier_l = str(tier or delta.get("tier") or "").strip().lower()
    oid_l = str(op_id or "").strip().lower()
    if op in ("spatial_remove", "spatial_add", "spatial_swap", "occlusion_flip", "object_align"):
        return "spatial", op
    if op == "style_spectrum":
        if "groom_" in oid_l:
            return "style", "portrait_grooming"
        return "style", "material_style"
    if op == "optics_shift":
        if "style9" in tier_l or "style9" in field or "s9_" in oid_l or str(delta.get("facet") or "").upper() == "FEEL":
            return "style", "style9_medium"
        return "optics", "optics_relight"
    if op == "camera_angle":
        return "camera", "camera_angle"
    if op == "mobility_3d":
        return "mobility", "mobility_3d"
    if op in ("hand_repair", "face_swap", "grounding_physics", "horizon_align", "text_edit"):
        return "precision", op
    return "other", op or "unknown"


def _clean_avoid_phrase(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip()).strip(" .,;:\"'")
    while True:
        s2 = _W7_LEAD_ART_RE.sub("", s).strip(" .,;:\"'")
        if s2 == s:
            break
        s = s2
    return s


def derive_avoid_terms(
    op_type: str,
    *,
    target_entity: str = "",
    scenedoc_delta: Optional[Dict[str, Any]] = None,
    instruction: str = "",
    op_id: str = "",
    tier: str = "",
    direction_policy: str = "bidirectional",
) -> List[str]:
    """Derive verified-absent `avoid_terms` for negative-prompting supervision."""
    op = str(op_type or "").strip().lower()
    delta = scenedoc_delta if isinstance(scenedoc_delta, dict) else {}
    fam, sub = classify_edit_taxonomy(op, scenedoc_delta=delta, tier=tier, op_id=op_id)

    if op == "spatial_remove":
        raw = _clean_avoid_phrase(target_entity or str(delta.get("entity") or ""))
        low = raw.lower()
        if not raw or low in _W7_GENERIC_AVOID or any(b in low for b in ("most prominent", "distracting", "any handheld", "foreground prop", "foreground object")):
            return []
        out = [raw]
        words = raw.split()
        if len(words) >= 3:
            tail2 = " ".join(words[-2:])
            if tail2 not in out and tail2.lower() not in _W7_GENERIC_AVOID:
                out.append(tail2)
        return out

    if sub == "style9_medium":
        blob = f"{op_id} {delta.get('to', '')} {instruction[:260]}".lower()
        terms: List[str] = []
        if any(k in blob for k in ("black-and-white", "monochrome", "greyscale", "tri-x", "zero color")):
            terms.extend(["color", "colorful", "vivid colors", "chromatic saturation"])
        elif any(k in blob for k in ("cel-shaded", "2d cel", "anime")):
            terms.extend(["photorealistic", "photograph", "3d render", "live action"])
        elif any(k in blob for k in ("claymation", "polymer clay", "plasticine")):
            terms.extend(["2d flat illustration", "anime lineart", "photorealistic skin"])
        elif any(k in blob for k in ("gouache", "ukiyo-e", "woodblock", "papercut", "shadowbox")):
            terms.extend(["photorealistic", "photograph", "3d cgi render"])
        elif any(k in blob for k in ("oil painting", "impasto")):
            terms.extend(["photograph", "photorealistic", "flat vector art"])
        elif any(k in blob for k in ("needle-felted", "wool", "wooden toy", "voxel")):
            terms.extend(["photorealistic photograph", "2d anime lineart"])
        return list(dict.fromkeys(terms))[:6]

    low_all = f"{op_id} {instruction}".lower()
    if "clean_shaven" in low_all or "zero facial hair" in low_all:
        return ["beard", "mustache", "facial hair", "stubble"]
    if op == "hand_repair" and str(direction_policy).lower() == "reverse_only_to_base":
        return ["extra fingers", "fused fingers", "malformed hands", "mutated hands"]
    return []



# ---------------------------------------------------------------------------
# Fast Parallel Image Harvester (Tier A Unseen + Tier B High-Utility Lucia-9B Bases)
# ---------------------------------------------------------------------------

def passes_modern_color_gate(im: Image.Image, caption: str = "") -> bool:
    """Fast modern color photo filter (rejects B&W/sepia/vintage scans & museum specimen cards)."""
    if re.search(
        r"\b(18\d\d|19[0-6]\d|engraving|etching|woodcut|daguerreotype|sepia|monochrome|black and white|"
        r"postcard|newspaper|manuscript|map of|specimen|taxidermy|herbarium|catalog card|archive|museum tag)\b",
        caption or "",
        re.I,
    ):
        return False
    thumb = im.convert("RGB").resize((64, 64), Image.BILINEAR)
    arr = np.asarray(thumb, dtype=np.float32) / 255.0
    sat = arr.max(axis=-1) - arr.min(axis=-1)
    if float(sat.mean()) < 0.065:
        return False
    # Reject flat white border scans
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    if float((border.mean(axis=-1) > 0.96).mean()) > 0.72:
        return False
    return True


def _decode_pil_bytes(raw: Any) -> Optional[Image.Image]:
    b = raw.get("bytes") if isinstance(raw, dict) else raw
    if not b or not isinstance(b, (bytes, bytearray)):
        return None
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
        return im.convert("RGB")
    except Exception:
        return None


def _fit_to_qwen_bucket(im: Image.Image) -> Tuple[Image.Image, str, Tuple[int, int]]:
    w, h = im.size
    asp, (bw, bh) = assign_qwen_aspect_bucket(w, h)
    fitted = ImageOps.fit(im.convert("RGB"), (bw, bh), method=Image.Resampling.LANCZOS)
    return fitted, asp, (bw, bh)


def _get_ds_cache_dir(worker_idx: int) -> Optional[str]:
    """Use RAM-speed /dev/shm for ephemeral multi-GB dataset tar/parquet shards whenever >=40GB free!"""
    try:
        import shutil as _sh
        shm_free = _sh.disk_usage("/dev/shm").free / (1024 ** 3)
        if shm_free >= 40.0:
            p = Path(f"/dev/shm/w7_ds_cache_w{worker_idx:02d}")
            p.mkdir(parents=True, exist_ok=True)
            return str(p)
    except Exception:
        pass
    return None


def _unlink_hf_blob(lp: str) -> None:
    """Delete BOTH the HF cache symlink AND its underlying multi-GB blob file immediately!"""
    try:
        p = Path(lp)
        real = p.resolve()
        if real.is_file() and real != p:
            real.unlink(missing_ok=True)
        p.unlink(missing_ok=True)
    except Exception:
        pass


def harvest_tier_a_unseen_bases(
    *,
    out_img_dir: Path,
    worker_idx: int,
    num_workers: int,
    n_pd12m: int,
    n_omniedit: int,
    n_phase0: int,
    n_cc0_art: int,
    hf_token: Optional[str],
    seed: int = 20261220,
) -> List[Dict[str, Any]]:
    """Harvest Tier-A BRAND-NEW UNSEEN pure-Apache/CC0 1024px bases (disjoint shards per worker!)."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    ds_cache = _get_ds_cache_dir(worker_idx)
    rng = random.Random(seed + worker_idx * 997)
    bases: List[Dict[str, Any]] = []

    # 1. Unused PD12M modern color tars (CC0/PD) — shard round-robin across workers!
    my_tars = [t for i, t in enumerate(TIER_A_PD12M_TARS) if i % max(1, num_workers) == worker_idx]
    got_pd = 0
    for tar_rel in my_tars:
        if got_pd >= n_pd12m:
            break
        try:
            lp = hf_hub_download("Spawning/pd12m-full", tar_rel, repo_type="dataset", cache_dir=ds_cache, token=hf_token or None)
        except Exception as e:
            print(f"  [TierA PD12M WARN] {tar_rel}: {e}", flush=True)
            continue
        pending_img: Dict[str, bytes] = {}
        pending_txt: Dict[str, str] = {}
        try:
            with tarfile.open(lp, mode="r:*") as tf:
                for member in tf:
                    if got_pd >= n_pd12m:
                        break
                    if not member.isfile():
                        continue
                    bn = os.path.basename(member.name)
                    stem, ext = os.path.splitext(bn)
                    ext_l = ext.lower()
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    if ext_l in (".jpg", ".jpeg", ".png", ".webp"):
                        pending_img[stem] = data
                    elif ext_l == ".txt":
                        pending_txt[stem] = data.decode("utf-8", errors="replace").strip()
                    if stem in pending_img and stem in pending_txt:
                        raw_b = pending_img.pop(stem)
                        cap = pending_txt.pop(stem)
                        if _UNSAFE_RE.search(cap or ""):
                            continue
                        im0 = _decode_pil_bytes(raw_b)
                        if im0 is None or min(im0.size) < 768:
                            continue
                        ar = max(im0.size) / max(1, min(im0.size))
                        if ar > 1.85 or not passes_modern_color_gate(im0, cap):
                            continue
                        fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                        skey = f"w7a_pd12m_{stem}"
                        rel = f"{skey}__base.webp"
                        fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                        dom = classify_scene_domain(cap, "pd12m_unseen_w7")
                        bases.append({
                            "scene_key": skey,
                            "tier_source": "tier_a_unseen",
                            "needs_base_caption_9b": True,
                            "source_dataset": "pd12m_unseen_w7",
                            "source_sample_id": f"pd12m-{stem}",
                            "license": "CC0-1.0",
                            "license_tier": "cc0_cdla",
                            "domain_mirror": f"w7_unseen_pd12m_{dom}",
                            "domain_class": dom,
                            "aspect": asp,
                            "width": bw,
                            "height": bh,
                            "base_local_path": str(out_img_dir / rel),
                            "base_prompt": cap[:450],
                            "base_scenedoc": "",
                            "image_spec_json": json.dumps({"kind": "wds_tar_member", "repo": "Spawning/pd12m-full", "path": tar_rel, "member": f"{stem}.jpg"}),
                        })
                        got_pd += 1
        except Exception as e:
            print(f"  [TierA PD12M TAR ERR] {tar_rel}: {e}", flush=True)
        _unlink_hf_blob(lp)
    print(f"  [w{worker_idx} TierA] Harvested {got_pd}/{n_pd12m} UNSEEN PD12M modern photos", flush=True)

    # 2. Unused OmniEdit shards (MIT) — high-res src_img ONLY!
    my_oe = [s for i, s in enumerate(TIER_A_OMNIEDIT_SHARDS) if i % max(1, num_workers) == worker_idx]
    got_oe = 0
    for oe_rel in my_oe:
        if got_oe >= n_omniedit:
            break
        try:
            lp = hf_hub_download("TIGER-Lab/OmniEdit-Filtered-1.2M", oe_rel, repo_type="dataset", cache_dir=ds_cache, token=hf_token or None)
        except Exception as e:
            print(f"  [TierA OmniEdit WARN] {oe_rel}: {e}", flush=True)
            continue
        try:
            pf = pq.ParquetFile(lp)
            cols = [c for c in ("omni_edit_id", "task", "src_img", "edited_prompt_list", "o_score", "pq_score") if c in pf.schema_arrow.names]
            for rg in range(pf.num_row_groups):
                if got_oe >= n_omniedit:
                    break
                for r in pf.read_row_group(rg, columns=cols).to_pylist():
                    if got_oe >= n_omniedit:
                        break
                    if float(r.get("o_score") or 0.0) < 8.0 or float(r.get("pq_score") or 0.0) < 8.0:
                        continue
                    plist = r.get("edited_prompt_list") or []
                    hint = str(plist[0] if isinstance(plist, list) and plist else plist)
                    if _UNSAFE_RE.search(hint):
                        continue
                    im0 = _decode_pil_bytes(r.get("src_img"))
                    if im0 is None or min(im0.size) < 768:
                        continue
                    if max(im0.size) / max(1, min(im0.size)) > 1.85:
                        continue
                    oid_raw = re.sub(r"[^a-zA-Z0-9_-]", "", str(r.get("omni_edit_id") or f"{got_oe}"))[:32]
                    fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                    skey = f"w7a_oe_{worker_idx}_{oid_raw}_{got_oe:05d}"
                    rel = f"{skey}__base.webp"
                    fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                    dom = classify_scene_domain(hint, "omniedit_unseen_w7")
                    bases.append({
                        "scene_key": skey,
                        "tier_source": "tier_a_unseen",
                        "needs_base_caption_9b": True,
                        "source_dataset": "omniedit_unseen_w7",
                        "source_sample_id": f"omniedit-{oid_raw}-src",
                        "license": "MIT",
                        "license_tier": "mit",
                        "domain_mirror": f"w7_unseen_omniedit_{dom}",
                        "domain_class": dom,
                        "aspect": asp,
                        "width": bw,
                        "height": bh,
                        "base_local_path": str(out_img_dir / rel),
                        "base_prompt": hint[:300],
                        "base_scenedoc": "",
                        "image_spec_json": json.dumps({"kind": "hf_parquet", "repo": "TIGER-Lab/OmniEdit-Filtered-1.2M", "path": oe_rel, "omni_edit_id": oid_raw}),
                    })
                    got_oe += 1
        except Exception as e:
            print(f"  [TierA OmniEdit ERR] {oe_rel}: {e}", flush=True)
        _unlink_hf_blob(lp)
    print(f"  [w{worker_idx} TierA] Harvested {got_oe}/{n_omniedit} UNSEEN OmniEdit high-res bases", flush=True)

    # 3. Unused sdxl-qwen-phase0 shards (Apache-2.0, 1024px anime/storybook/objects/scenes)
    my_ph = [s for i, s in enumerate(TIER_A_PHASE0_SHARDS) if i % max(1, num_workers) == worker_idx]
    if not my_ph and TIER_A_PHASE0_SHARDS:
        my_ph = [TIER_A_PHASE0_SHARDS[worker_idx % len(TIER_A_PHASE0_SHARDS)]]
    got_ph = 0
    for ph_rel in my_ph:
        if got_ph >= n_phase0:
            break
        try:
            lp = hf_hub_download("AbstractPhil/sdxl-qwen-phase0", ph_rel, repo_type="dataset", cache_dir=ds_cache, token=hf_token or None)
        except Exception as e:
            print(f"  [TierA Phase0 WARN] {ph_rel}: {e}", flush=True)
            continue
        try:
            pf = pq.ParquetFile(lp)
            img_col = "image" if "image" in pf.schema_arrow.names else next((c for c in pf.schema_arrow.names if "img" in c.lower()), None)
            txt_col = next((c for c in ("prompt", "caption", "text") if c in pf.schema_arrow.names), None)
            if not img_col:
                continue
            cols = [c for c in (img_col, txt_col) if c]
            row_i = 0
            for rg in range(pf.num_row_groups):
                if got_ph >= n_phase0:
                    break
                for r in pf.read_row_group(rg, columns=cols).to_pylist():
                    row_i += 1
                    if got_ph >= n_phase0:
                        break
                    if (row_i % max(1, num_workers)) != (worker_idx % max(1, num_workers)) and len(TIER_A_PHASE0_SHARDS) < num_workers:
                        continue
                    cap = str(r.get(txt_col) or "") if txt_col else ""
                    if _UNSAFE_RE.search(cap):
                        continue
                    im0 = _decode_pil_bytes(r.get(img_col))
                    if im0 is None or min(im0.size) < 768:
                        continue
                    fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                    h8 = hashlib.sha1(f"{ph_rel}:{row_i}".encode()).hexdigest()[:10]
                    skey = f"w7a_ph0_{h8}"
                    rel = f"{skey}__base.webp"
                    fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                    dom = classify_scene_domain(cap, "sdxl_qwen_phase0_unseen_w7")
                    bases.append({
                        "scene_key": skey,
                        "tier_source": "tier_a_unseen",
                        "needs_base_caption_9b": True,
                        "source_dataset": "sdxl_qwen_phase0_unseen_w7",
                        "source_sample_id": f"sqp0-{h8}",
                        "license": "Apache-2.0",
                        "license_tier": "apache_2_0",
                        "domain_mirror": f"w7_unseen_phase0_{dom}",
                        "domain_class": dom,
                        "aspect": asp,
                        "width": bw,
                        "height": bh,
                        "base_local_path": str(out_img_dir / rel),
                        "base_prompt": cap[:450],
                        "base_scenedoc": "",
                        "image_spec_json": json.dumps({"kind": "hf_parquet", "repo": "AbstractPhil/sdxl-qwen-phase0", "path": ph_rel, "row_index": row_i - 1}),
                    })
                    got_ph += 1
        except Exception as e:
            print(f"  [TierA Phase0 ERR] {ph_rel}: {e}", flush=True)
        _unlink_hf_blob(lp)
    print(f"  [w{worker_idx} TierA] Harvested {got_ph}/{n_phase0} UNSEEN sdxl-qwen-phase0 1024px bases", flush=True)

    # 4. Already-Lucia-9B-captioned UNSEEN cc0_museum_art (CC0-1.0, ZERO base captioning cost!)
    got_art = 0
    if n_cc0_art > 0:
        try:
            lp_art = hf_hub_download("AbstractPowered/lucia-9b-synth-scene-pretrain", "data/cc0_museum_art/train-0000.parquet", repo_type="dataset", cache_dir=ds_cache, token=hf_token or None)
            t_art = pq.read_table(lp_art, columns=["sample_id", "dataset", "prompt", "lucia_scenedoc", "image_spec_json"]).to_pylist()
            rng.shuffle(t_art)
            cands = [r for i, r in enumerate(t_art) if i % max(1, num_workers) == worker_idx][: int(n_cc0_art * 2.5)]

            def _fetch_url_art(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                try:
                    sp = json.loads(row.get("image_spec_json") or "{}")
                    urls = sp.get("urls") or []
                    for u in urls[:2]:
                        req = urllib.request.Request(u, headers={"User-Agent": "AbstractPowered-Wave7/1.0"})
                        with urllib.request.urlopen(req, timeout=12) as resp:
                            raw_b = resp.read()
                        im0 = _decode_pil_bytes(raw_b)
                        if im0 is not None and min(im0.size) >= 640 and max(im0.size) / max(1, min(im0.size)) <= 1.85:
                            return {"row": row, "im": im0}
                except Exception:
                    return None
                return None

            with ThreadPoolExecutor(max_workers=12) as ex:
                for res in ex.map(_fetch_url_art, cands):
                    if got_art >= n_cc0_art:
                        break
                    if res is None:
                        continue
                    row, im0 = res["row"], res["im"]
                    if _UNSAFE_RE.search(f"{row.get('prompt','')} {row.get('lucia_scenedoc','')}"):
                        continue
                    fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                    sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(row["sample_id"]))
                    skey = f"w7a_cc0art_{sid}"
                    rel = f"{skey}__base.webp"
                    fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                    dom = classify_scene_domain(row.get("lucia_scenedoc") or row.get("prompt") or "", "cc0_museum_art")
                    bases.append({
                        "scene_key": skey,
                        "tier_source": "tier_a_unseen_captioned",
                        "needs_base_caption_9b": False,
                        "source_dataset": f"cc0_art_{row['dataset']}",
                        "source_sample_id": row["sample_id"],
                        "license": "CC0-1.0",
                        "license_tier": "cc0_cdla",
                        "domain_mirror": f"w7_unseen_cc0art_{dom}",
                        "domain_class": dom,
                        "aspect": asp,
                        "width": bw,
                        "height": bh,
                        "base_local_path": str(out_img_dir / rel),
                        "base_prompt": str(row.get("prompt") or "")[:450],
                        "base_scenedoc": str(row.get("lucia_scenedoc") or ""),
                        "image_spec_json": str(row.get("image_spec_json") or "{}"),
                    })
                    got_art += 1
        except Exception as e:
            print(f"  [TierA CC0 Art WARN]: {e}", flush=True)
    print(f"  [w{worker_idx} TierA] Harvested {got_art}/{n_cc0_art} UNSEEN CC0 Museum Art (already Lucia-9B captioned!)", flush=True)
    return bases


def harvest_tier_b_captioned_in_corpus_bases(
    *,
    out_img_dir: Path,
    worker_idx: int,
    num_workers: int,
    quotas: Dict[str, int],
    hf_token: Optional[str],
    seed: int = 20261220,
) -> List[Dict[str, Any]]:
    """Harvest Tier-B HIGH-UTILITY ALREADY-LUCIA-9B-CAPTIONED Apache bases (`train-*` ONLY, ZERO `val-0000`!)."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    ds_cache = _get_ds_cache_dir(worker_idx)
    rng = random.Random(seed + 5000 + worker_idx * 997)

    by_ds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for sub in ("train-0000.parquet", "train-0001.parquet", "train-0002.parquet"):
        lp = hf_hub_download("AbstractPowered/lucia-9b-synth-scene-pretrain", f"data/apache_mit_cc0_t2i/{sub}", repo_type="dataset", cache_dir=ds_cache, token=hf_token or None)
        t = pq.read_table(lp, columns=["sample_id", "dataset", "license", "license_tier", "prompt", "lucia_scenedoc", "width", "height", "image_spec_json"]).to_pylist()
        for r in t:
            ds = str(r["dataset"])
            if ds not in quotas or quotas[ds] <= 0:
                continue
            if min(int(r["width"] or 0), int(r["height"] or 0)) < 768:
                continue
            if not (r.get("lucia_scenedoc") or "").strip():
                continue
            if _UNSAFE_RE.search(f"{r.get('prompt','')} {r.get('lucia_scenedoc','')}"):
                continue
            by_ds[ds].append(r)

    selected_by_file: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for ds, q_want in quotas.items():
        pool = by_ds.get(ds, [])
        if not pool:
            continue
        by_path: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in pool:
            try:
                sp = json.loads(r["image_spec_json"])
                by_path[str(sp.get("path") or "")].append(r)
            except Exception:
                continue
        paths_sorted = sorted(by_path.keys())
        my_paths = [p for i, p in enumerate(paths_sorted) if i % max(1, num_workers) == worker_idx]
        if not my_paths and paths_sorted:
            my_paths = [paths_sorted[worker_idx % len(paths_sorted)]]
        picked: List[Dict[str, Any]] = []
        for p in my_paths:
            rows_p = list(by_path[p])
            rng.shuffle(rows_p)
            for r in rows_p:
                if len(picked) >= q_want:
                    break
                sp = json.loads(r["image_spec_json"])
                selected_by_file[(sp["kind"], sp["repo"], sp["path"])].append(r)
                picked.append(r)
            if len(picked) >= q_want:
                break

    bases: List[Dict[str, Any]] = []
    for (kind, repo, fpath), rows_f in selected_by_file.items():
        try:
            lp = hf_hub_download(repo, fpath, repo_type="dataset", cache_dir=ds_cache, token=hf_token or None)
        except Exception as e:
            print(f"  [TierB FETCH WARN] {repo}:{fpath}: {e}", flush=True)
            continue
        try:
            if kind == "hf_parquet":
                want_idx = {int(json.loads(r["image_spec_json"])["row_index"]): r for r in rows_f}
                col_name = json.loads(rows_f[0]["image_spec_json"]).get("column", "image")
                pf = pq.ParquetFile(lp)
                row_off = 0
                for rg in range(pf.num_row_groups):
                    rg_len = pf.metadata.row_group(rg).num_rows
                    if any(row_off <= wi < row_off + rg_len for wi in want_idx):
                        col_vals = pf.read_row_group(rg, columns=[col_name])[col_name].to_pylist()
                        for li, val in enumerate(col_vals):
                            gi = row_off + li
                            if gi in want_idx:
                                row = want_idx[gi]
                                im0 = _decode_pil_bytes(val)
                                if im0 is None or min(im0.size) < 640:
                                    continue
                                fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                                sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(row["sample_id"]))[:40]
                                skey = f"w7b_{sid}"
                                rel = f"{skey}__base.webp"
                                fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                                dom = classify_scene_domain(row["lucia_scenedoc"], row["dataset"])
                                bases.append({
                                    "scene_key": skey,
                                    "tier_source": "tier_b_captioned_in_corpus",
                                    "needs_base_caption_9b": False,
                                    "source_dataset": row["dataset"],
                                    "source_sample_id": row["sample_id"],
                                    "license": row["license"],
                                    "license_tier": row["license_tier"],
                                    "domain_mirror": f"w7_incorpus_{row['dataset']}_{dom}",
                                    "domain_class": dom,
                                    "aspect": asp,
                                    "width": bw,
                                    "height": bh,
                                    "base_local_path": str(out_img_dir / rel),
                                    "base_prompt": str(row["prompt"] or "")[:450],
                                    "base_scenedoc": str(row["lucia_scenedoc"]),
                                    "image_spec_json": str(row["image_spec_json"]),
                                })
                    row_off += rg_len
            elif kind == "wds_tar_member":
                want_mem = {os.path.basename(json.loads(r["image_spec_json"])["member"]): r for r in rows_f}
                with tarfile.open(lp, mode="r:*") as tf:
                    for member in tf:
                        bn = os.path.basename(member.name)
                        if bn in want_mem:
                            row = want_mem.pop(bn)
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            im0 = _decode_pil_bytes(fobj.read())
                            if im0 is None or min(im0.size) < 640:
                                continue
                            if "pd12m" in str(row.get("dataset") or "") and not passes_modern_color_gate(im0, str(row.get("lucia_scenedoc") or row.get("prompt") or "")):
                                continue
                            fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                            sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(row["sample_id"]))[:40]
                            skey = f"w7b_{sid}"
                            rel = f"{skey}__base.webp"
                            fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                            dom = classify_scene_domain(row["lucia_scenedoc"], row["dataset"])
                            bases.append({
                                "scene_key": skey,
                                "tier_source": "tier_b_captioned_in_corpus",
                                "needs_base_caption_9b": False,
                                "source_dataset": row["dataset"],
                                "source_sample_id": row["sample_id"],
                                "license": row["license"],
                                "license_tier": row["license_tier"],
                                "domain_mirror": f"w7_incorpus_{row['dataset']}_{dom}",
                                "domain_class": dom,
                                "aspect": asp,
                                "width": bw,
                                "height": bh,
                                "base_local_path": str(out_img_dir / rel),
                                "base_prompt": str(row["prompt"] or "")[:450],
                                "base_scenedoc": str(row["lucia_scenedoc"]),
                                "image_spec_json": str(row["image_spec_json"]),
                            })
                            if not want_mem:
                                break
            elif kind == "zip_member":
                want_mem = {json.loads(r["image_spec_json"])["member"]: r for r in rows_f}
                with zipfile.ZipFile(lp) as zf:
                    for mem, row in want_mem.items():
                        try:
                            raw_b = zf.read(mem)
                        except KeyError:
                            continue
                        im0 = _decode_pil_bytes(raw_b)
                        if im0 is None or min(im0.size) < 640:
                            continue
                        fitted, asp, (bw, bh) = _fit_to_qwen_bucket(im0)
                        sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(row["sample_id"]))[:40]
                        skey = f"w7b_{sid}"
                        rel = f"{skey}__base.webp"
                        fitted.save(out_img_dir / rel, format="WEBP", quality=93, method=4)
                        dom = classify_scene_domain(row["lucia_scenedoc"], row["dataset"])
                        bases.append({
                            "scene_key": skey,
                            "tier_source": "tier_b_captioned_in_corpus",
                            "needs_base_caption_9b": False,
                            "source_dataset": row["dataset"],
                            "source_sample_id": row["sample_id"],
                            "license": row["license"],
                            "license_tier": row["license_tier"],
                            "domain_mirror": f"w7_incorpus_{row['dataset']}_{dom}",
                            "domain_class": dom,
                            "aspect": asp,
                            "width": bw,
                            "height": bh,
                            "base_local_path": str(out_img_dir / rel),
                            "base_prompt": str(row["prompt"] or "")[:450],
                            "base_scenedoc": str(row["lucia_scenedoc"]),
                            "image_spec_json": str(row["image_spec_json"]),
                        })
        except Exception as e:
            print(f"  [TierB PARSE ERR] {repo}:{fpath}: {e}", flush=True)
        _unlink_hf_blob(lp)
    print(f"  [w{worker_idx} TierB] Harvested {len(bases)} HIGH-UTILITY already-Lucia-9B-captioned bases!", flush=True)
    return bases


def build_worker_blueprints(
    *,
    work_dir: Path,
    worker_idx: int,
    num_workers: int,
    total_scenes_this_worker: int,
    edits_per_scene: int = 4,
    hf_token: Optional[str] = None,
    seed: int = 20261220,
) -> List[Dict[str, Any]]:
    """Harvest ~60% Tier-A UNSEEN + ~40% Tier-B High-Utility Captioned bases and attach 4 edits/scene."""
    img_dir = work_dir / "base_images"
    n_tot = int(total_scenes_this_worker)
    # 60% Tier A unseen (PD12M 26%, OmniEdit 18%, Phase0 11%, CC0 Art 5%)
    n_pd12m = max(1, int(round(n_tot * 0.26)))
    n_oe = max(1, int(round(n_tot * 0.18)))
    n_ph0 = max(1, int(round(n_tot * 0.11)))
    n_art = max(0, int(round(n_tot * 0.05))) if n_tot >= 20 else 0

    # 40% Tier B high-utility already-Lucia-9B captioned bases (train split ONLY; strictly modern color!)
    n_b = max(1, n_tot - (n_pd12m + n_oe + n_ph0 + n_art))
    tier_b_quotas = {
        "pd12m_modern_w2": max(1, int(round(n_b * 0.28))),
        "flickr2k_apache": max(0, int(round(n_b * 0.10))),
        "qwen_deepfashion_fused": max(1, int(round(n_b * 0.19))),
        "qwen_synth_characters_fused": max(1, int(round(n_b * 0.15))),
        "omniedit_humans_w3": max(0, int(round(n_b * 0.08))),
        "omniedit_3d": max(1, int(round(n_b * 0.10))),
        "sdxl_qwen_phase0": max(1, int(round(n_b * 0.10))),
    }

    bases_a = harvest_tier_a_unseen_bases(
        out_img_dir=img_dir,
        worker_idx=worker_idx,
        num_workers=num_workers,
        n_pd12m=n_pd12m,
        n_omniedit=n_oe,
        n_phase0=n_ph0,
        n_cc0_art=n_art,
        hf_token=hf_token,
        seed=seed,
    )
    bases_b = harvest_tier_b_captioned_in_corpus_bases(
        out_img_dir=img_dir,
        worker_idx=worker_idx,
        num_workers=num_workers,
        quotas=tier_b_quotas,
        hf_token=hf_token,
        seed=seed,
    )
    all_bases = bases_a + bases_b
    rng = random.Random(seed + worker_idx * 31337)
    rng.shuffle(all_bases)
    all_bases = all_bases[:n_tot]

    for b in all_bases:
        hint = b["base_scenedoc"] or b["base_prompt"]
        b["edits"] = build_4_edits_for_base(
            scene_key=b["scene_key"],
            domain=b["domain_class"],
            caption_hint=hint,
            rng=rng,
            edits_per_scene=edits_per_scene,
        )
    return all_bases
