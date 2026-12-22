#!/usr/bin/env python3
"""Build, validate, and push Wave 10 pure-Apache Colab backlog (24 triplets = 72 runs, 8,640 images)
into `AbstractPhil/qwen-image-edit-extractions-prep` (`runs/queue_relational_edit_v1.json`).

Interleaves 4 high-leverage flagship pillars designed directly for `AbstractPhil/synth-edit` & `AbstractPhil/synth-image`:
  - Pillar A (8 triplets = 24 runs): Thin-Task Precision Boosters (`hand_repair`, `face_swap`, `text_edit`,
    `occlusion_flip`, `grounding_physics`, `object_align`, `horizon_align`) with exact Wave-6 `canonical_op_type`
    and `direction_policy="reverse_only_to_base"` where required.
  - Pillar B (8 triplets = 24 runs): Scrubbed COCO 2017 Lucia 9B SceneDoc-translated `Qwen-Image-2512`
    multi-aspect bases + 8-edit relational stars (`ZERO` COCO/Flickr pixels).
  - Pillar C (4 triplets = 12 runs): Scrubbed Wave 7 Quarantined Replacement SceneDocs (`OmniEdit` non-style
    + `Flickr2K` concepts only; `ZERO` source pixels, `ZERO` CosXL-Edit) -> `Qwen-Image-2512` bases + 8-edit stars.
  - Pillar D (4 triplets = 12 runs): Concise Simple-Prompt T2I scenes (`simple_prompt_t2i`) across everyday
    photography, animals/nature, claymation/3D craft, illustration/anime/cartoon, and architecture + 8-edit stars.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from huggingface_hub import HfApi, hf_hub_download

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_THIS_DIR), str(_SCRIPTS_DIR), str(_ROOT_DIR / "src"), "/home/antigravity/AbstractEyes/geofractal/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from synth_flagship.synth_scenedoc_translate import load_translation_plan
from synth_flagship.taxonomy import build_simple_prompt_bank

REPO = "AbstractPhil/qwen-image-edit-extractions-prep"
STAGE_DIR = Path("/tmp/wave10_colab_stage")

VALID_OP_TYPES = {
    "spatial_swap",
    "spatial_remove",
    "spatial_add",
    "style_spectrum",
    "mobility_3d",
    "optics_shift",
    "camera_angle",
}

VALID_REGIONS = {
    "center",
    "foreground_left",
    "foreground_center",
    "foreground_right",
    "midground_left",
    "midground_center",
    "midground_right",
    "tabletop_left",
    "tabletop_center",
    "tabletop_right",
    "upper_center",
    "full_subject",
    "global",
}

STRICT_SAFETY_RE = re.compile(
    r"\b("
    r"child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"classroom|playground|kindergarten|newborn|youth|minor|minors|adolescent|"
    r"loli|shota|nude|naked|lingerie|bikini|underwear|bra|panties|nsfw|erotic|"
    r"topless|cleavage|swimsuit|bathing suit|breast|breasts"
    r")\b",
    re.I,
)
SLUG_RE = re.compile(r"\b[a-z0-9]+_[a-z0-9]+_[a-z0-9_]+\b")

OPTICS_SHIFTS = [
    ("optics_golden_hour", "warm golden-hour late afternoon sunlight slanting low from the left with long soft shadows and glowing amber rim highlights", ["golden hour", "warm lighting", "sunset"]),
    ("optics_blue_hour_lanterns", "deep twilight blue-hour atmosphere with glowing warm tungsten practical lights and cool indigo ambient shadows", ["twilight", "blue hour", "night", "warm lighting"]),
    ("optics_rainy_overcast", "moody overcast rainy afternoon lighting with soft diffused cool skylight, wet glossy surface reflections, and fine falling rain", ["rain", "overcast", "wet", "reflections"]),
    ("optics_crisp_winter_snow", "bright crisp winter daylight with cool pale-blue snow bounce light, frosted edges, and delicate drifting snowfall", ["winter", "snow", "cold lighting", "daylight"]),
    ("optics_morning_sunbeams", "fresh clear early morning sunlight streaming diagonally through airy mist with bright lifted shadows and dewy highlights", ["morning", "sunlight", "sunbeams"]),
    ("optics_candlelit_evening", "cozy dim evening ambiance lit primarily by warm flickering amber lantern glow with deep velvety shadows", ["candlelight", "warm lighting", "evening"]),
]


def load_canonical_assets() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    p_cam = hf_hub_download(REPO, "compound/camera_96_taxonomy.json", repo_type="dataset")
    cam_data = json.load(open(p_cam, encoding="utf-8"))
    if isinstance(cam_data, dict):
        cam_entries = cam_data.get("entries") or cam_data.get("angles") or cam_data.get("taxonomy") or list(cam_data.values())
        if isinstance(cam_entries, dict):
            cam_entries = list(cam_entries.values())
    else:
        cam_entries = cam_data

    style9_map: Dict[str, Dict[str, Any]] = {}
    for bp_path in (
        "blueprints/wave5_style9_spectrum_01_portraits_hands.json",
        "blueprints/wave5_style9_spectrum_02_storybook_petbus.json",
        "blueprints/wave5_style9_spectrum_03_scenes_arch.json",
    ):
        p = hf_hub_download(REPO, bp_path, repo_type="dataset")
        for sc in json.load(open(p, encoding="utf-8")):
            for ed in sc.get("edits", []):
                sd = ed.get("scenedoc_delta") or {}
                sid = sd.get("style_id") or ed.get("op_id")
                if sd.get("tier") == "tier2_style9" and sid not in style9_map:
                    style9_map[sid] = ed
    return cam_entries, list(style9_map.values())


def make_camera_edit(entry: Dict[str, Any]) -> Dict[str, Any]:
    az = float(entry.get("azimuth_deg", 0))
    el = float(entry.get("elevation_deg", 0))
    dist_name = str(entry.get("distance") or entry.get("distance_label") or "medium shot")
    dist_mult = float(entry.get("distance_mult") or entry.get("dist_mult") or (0.6 if "close" in dist_name.lower() else (1.8 if "wide" in dist_name.lower() else 1.0)))
    az_r, el_r = math.radians(az), math.radians(el)
    c5d = [round(math.sin(az_r), 5), round(math.cos(az_r), 5), round(math.sin(el_r), 5), round(math.cos(el_r), 5), round(math.log(max(dist_mult, 1e-4)), 5)]
    sks = str(entry.get("sks_prompt") or entry.get("instruction") or f"<sks> front view eye-level shot {dist_name}")
    if not sks.startswith("<sks>"):
        sks = "<sks> " + sks
    op_id = str(entry.get("op_id") or entry.get("angle_id") or f"cam_az{int(az):03d}_el{int(el):+03d}_{dist_name.split()[0]}")
    booru = list(entry.get("booru_tags") or entry.get("tags") or ["front view", "eye-level", dist_name])
    to_txt = str(entry.get("plain_english") or entry.get("description") or sks.replace("<sks>", "").strip())
    place_line = str(entry.get("scenedoc_place_line") or f"place: camera azimuth {int(az)}deg, elevation {int(el):+d}deg, {dist_name} (dist x{dist_mult:.1f})")
    return {
        "op_id": op_id,
        "op_type": "camera_angle",
        "target_entity": "camera_viewpoint",
        "expected_region": "global",
        "instruction": sks,
        "scenedoc_delta": {
            "tier": "tier2_facet",
            "facet": "PLACE",
            "field": "camera_angle",
            "to": to_txt,
            "booru_tags": booru,
            "controller_5d": c5d,
            "scenedoc_place_line": place_line,
            "azimuth_deg": int(az),
            "elevation_deg": int(el),
            "distance": dist_name,
        },
    }


def make_optics_edit(idx: int, suffix: str = "") -> Dict[str, Any]:
    oid, desc, tags = OPTICS_SHIFTS[idx % len(OPTICS_SHIFTS)]
    return {
        "op_id": f"{oid}{suffix}",
        "op_type": "optics_shift",
        "target_entity": "scene lighting",
        "expected_region": "global",
        "instruction": (
            "Keep the exact same composition, subject identities, geometry, object positions, artistic medium, "
            f"and camera framing completely locked. Relight the entire scene with {desc}."
        ),
        "scenedoc_delta": {"tier": "tier2_facet", "facet": "LIGHT", "field": "optics_lighting", "to": desc, "booru_tags": tags},
    }


def build_star_style9(primary: List[Dict[str, Any]], style9_edits: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 101)
    out = []
    for idx, sc in enumerate(primary):
        st_ed = json.loads(json.dumps(style9_edits[(idx + rng.randint(0, 3)) % len(style9_edits)]))
        st_ed["op_id"] = f"st9_{st_ed.get('scenedoc_delta', {}).get('style_id', f's{idx:03d}')}"
        op_ed = make_optics_edit(idx + seed, suffix=f"_{idx:03d}")
        out.append({k: v for k, v in sc.items() if k != "edits"} | {"edits": [st_ed, op_ed]})
    return out


def build_star_angles(primary: List[Dict[str, Any]], cam_entries: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 202)
    out = []
    n_c = len(cam_entries)
    for idx, sc in enumerate(primary):
        picks = []
        seen_ids = set()
        step = max(1, n_c // 3)
        base_i = (idx * 7 + rng.randint(0, n_c - 1)) % n_c
        for j in range(3):
            c = cam_entries[(base_i + j * step) % n_c]
            ed = make_camera_edit(c)
            if ed["op_id"] in seen_ids:
                ed["op_id"] = f"{ed['op_id']}_v{j}"
            seen_ids.add(ed["op_id"])
            picks.append(ed)
        out.append({k: v for k, v in sc.items() if k != "edits"} | {"edits": picks})
    return out


# ---------------------------------------------------------------------------
# Pillar A: 8 Thin-Task Precision Booster Triplets (40 unique scenes each)
# ---------------------------------------------------------------------------

def build_hand_repair_scenes(run_tag: str, domain: str, actions: Sequence[Tuple[str, str, str, str]], seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    lightings = [
        "warm directional afternoon window sunlight casting crisp skin micro-highlights",
        "clean soft north-facing studio daylight with gentle sculptural shadows",
        "golden late-afternoon workshop light illuminating dust motes and grain",
        "crisp overcast natural light with balanced tonal detail across knuckles and nails",
    ]
    aspects = ["4:3", "1:1", "3:4", "16:9"]
    out = []
    for idx in range(40):
        act, vessel, mat_from, mat_to = actions[idx % len(actions)]
        lt = lightings[idx % len(lightings)]
        variant_num = idx // len(actions)
        extra_env = [
            "on a sunlit solid oak studio workbench",
            "beside linen cloth and hand tools on a weathered maple table",
            "in a tidy warm artisan workshop with ceramic shelves softly blurred behind",
            "over a matte slate counter with natural morning light",
        ][variant_num % 4]
        skey = f"w10_{run_tag}_{idx:03d}"
        bp = (
            f"Close-up editorial photograph of two natural, anatomically accurate five-fingered adult human hands "
            f"{act} with {vessel} crafted from {mat_from}, {extra_env}. "
            f"Illuminated by {lt}. Lifelike skin texture, clean natural fingernails, physically accurate finger joints, "
            "zero extra fingers, zero watermarks, zero random text."
        )
        sdoc = (
            f"see: two anatomically accurate five-fingered adult human hands {act} with {vessel} {extra_env}\n"
            f"hold: {mat_from}, realistic adult skin texture and crisp natural fingernails\n"
            f"place: close-up centered on the two hands and {vessel}\n"
            f"light: {lt}\n"
            f"feel: crisp editorial craft photography with razor-sharp hand anatomy"
        )
        edits = [
            {
                "op_id": f"hr_fused_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": "human hands and fingers",
                "expected_region": "global",
                "instruction": (
                    "Keep the entire person, clothing, held object, workbench, background, and lighting 100% identical. "
                    "Introduce a subtle localized anatomy artifact ONLY on the foreground human hand: add an extra sixth "
                    "awkwardly fused finger and slightly misaligned extra knuckle."
                ),
                "scenedoc_delta": {
                    "tier": "tier1_atomic",
                    "facet": "SEE",
                    "field": "hand_anatomy_repair",
                    "canonical_op_type": "hand_repair",
                    "direction_policy": "reverse_only_to_base",
                    "repair_instruction": (
                        "Keep the entire scene, clothing, held object, background, and lighting completely locked. "
                        "Repair ONLY the malformed extra and fused fingers into natural, anatomically accurate "
                        "five-fingered human hands with crisp joints, clean fingernails, and realistic grip geometry."
                    ),
                    "repair_booru_tags": ["five fingers", "anatomically correct hands", "hand repair", "clean fingers", "natural grip"],
                    "to": "clean five-fingered human hands",
                },
            },
            {
                "op_id": f"hr_webbed_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": "human hands and fingers",
                "expected_region": "global",
                "instruction": (
                    "Keep the entire scene, clothing, held object, workbench, background, and lighting 100% identical. "
                    "Introduce a subtle localized artifact ONLY on the human hand: merge and blur two adjacent fingers "
                    "together into a soft webbed waxy shape with mushy indistinct fingertips."
                ),
                "scenedoc_delta": {
                    "tier": "tier1_atomic",
                    "facet": "SEE",
                    "field": "hand_anatomy_repair",
                    "canonical_op_type": "hand_repair",
                    "direction_policy": "reverse_only_to_base",
                    "repair_instruction": (
                        "Keep the entire scene, clothing, held object, background, and lighting completely locked. "
                        "Repair ONLY the blurred, webbed, and merged fingers into crisp, cleanly separated "
                        "five-fingered human hands with realistic skin texture and distinct fingernails."
                    ),
                    "repair_booru_tags": ["five fingers", "anatomically correct hands", "hand repair", "clean fingers"],
                    "to": "clean five-fingered human hands",
                },
            },
            {
                "op_id": f"craft_mat_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": vessel,
                "expected_region": "center",
                "instruction": (
                    f"Keep the exact same five-fingered adult hands, grip posture, background, lighting, and framing 100% locked. "
                    f"Change ONLY the surface material of {vessel} from {mat_from} into {mat_to}, preserving exact shape and contact."
                ),
                "scenedoc_delta": {"tier": "tier1_atomic", "facet": "HOLD", "field": "object_material", "from": mat_from, "to": mat_to},
            },
        ]
        out.append({
            "scene_key": skey, "domain_mirror": domain, "source_sample_id": skey,
            "source_dataset": f"wave10_apache_{domain}", "source_license_tier": "apache_2_0",
            "aspect": aspects[idx % len(aspects)], "base_prompt": bp, "base_scenedoc": sdoc, "edits": edits,
        })
    return out


def build_face_swap_scenes(run_tag: str, domain: str, is_anime: bool, seed: int) -> List[Dict[str, Any]]:
    identities = [
        ("a poised West African adult woman in her early thirties with warm deep brown skin, expressive dark eyes, and high cheekbones", "west african adult woman"),
        ("a calm East Asian adult man in his thirties with clean-shaven jawline, dark almond eyes, and relaxed confident expression", "east asian adult man"),
        ("a warm South Asian adult woman in her late twenties with hazel-brown eyes, defined brows, and gentle natural smile", "south asian adult woman"),
        ("a friendly Mediterranean adult man in his late thirties with olive skin, warm brown eyes, and natural weathered smile lines", "mediterranean adult man"),
        ("a serene Nordic adult woman in her early thirties with light blue-grey eyes, subtle freckles, and poised calm gaze", "nordic adult woman"),
        ("a composed Latin American adult man in his thirties with warm tan skin, dark eyes, and friendly expression", "latin american adult man"),
        ("a sharp Middle Eastern adult woman in her thirties with rich amber-brown eyes, sculpted brows, and warm expression", "middle eastern adult woman"),
        ("a cheerful East African adult man in his late twenties with bright eyes, wide genuine smile, and clean features", "east african adult man"),
    ]
    outfits = [
        "wearing a tailored charcoal wool blazer over a cream knit turtleneck",
        "wearing a forest-green linen overshirt and brass watch",
        "wearing an indigo denim chore jacket with terracotta scarf",
        "wearing a warm camel trench coat with crisp collared shirt",
        "wearing a textured slate cardigan over a white cotton shirt",
        "wearing a deep burgundy corduroy jacket with brass buttons",
        "wearing an olive field jacket with canvas backpack straps",
        "wearing a crisp navy peacoat with silver lapel pin",
        "wearing a soft ochre knit sweater with subtle woven ribs",
        "wearing a tailored espresso-brown suede jacket",
    ]
    settings = [
        "standing beside a sunlit stone arcade with soft bokeh greenery",
        "seated near a rain-beaded café window in warm evening light",
        "standing on a quiet harbor promenade during crisp golden hour",
        "inside a bright botanical conservatory surrounded by leafy palms",
    ]
    grooming_ops = [
        ("add sleek round tortoiseshell reading glasses", "tortoiseshell glasses"),
        ("add thin gold wire-framed spectacles", "gold wire spectacles"),
        ("style the hair cleanly into a neat wavy shoulder-length cut", "wavy shoulder-length hair"),
        ("change the collar scarf or shirt color to rich cobalt blue", "cobalt blue collar accent"),
    ]
    style_prefix = (
        "Crisp theatrical 2D cel-shaded anime character portrait with clean ink linework, expressive hand-painted anime shading, and luminous detailed eyes"
        if is_anime else
        "85mm editorial medium close-up DSLR photograph with natural skin pores, crisp catchlights, and creamy authentic optical bokeh"
    )
    aspects = ["3:4", "1:1", "4:3"]
    out = []
    for idx in range(40):
        base_id, base_short = identities[idx % len(identities)]
        swap1_id, swap1_short = identities[(idx + 3) % len(identities)]
        swap2_id, swap2_short = identities[(idx + 5) % len(identities)]
        outfit = outfits[idx % len(outfits)]
        sett = settings[(idx // 10) % len(settings)]
        g_instr, g_short = grooming_ops[idx % len(grooming_ops)]
        skey = f"w10_{run_tag}_{idx:03d}"
        bp = (
            f"{style_prefix} of {base_id}, {outfit}, {sett}. "
            "Natural balanced framing, crisp silhouette, clean background separation, zero watermarks, zero text."
        )
        sdoc = (
            f"see: portrait of {base_short} {outfit} {sett}\n"
            f"hold: {style_prefix}\n"
            f"place: centered head-and-shoulders framing {sett}\n"
            f"light: clean directional portrait lighting with clear facial catchlights\n"
            f"feel: expressive adult character portrait"
        )
        edits = [
            {
                "op_id": f"fs_a_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": "subject facial identity",
                "expected_region": "global",
                "instruction": (
                    "Keep the exact body pose, shoulders, clothing, background, artistic medium, camera angle, and scene lighting 100% locked. "
                    f"Swap ONLY the subject's facial identity to {swap1_id}, matching the exact head pose, gaze direction, and lighting cleanly."
                ),
                "scenedoc_delta": {
                    "tier": "tier1_atomic", "facet": "SEE", "field": "face_identity_swap",
                    "canonical_op_type": "face_swap", "to": swap1_id, "booru_tags": ["face swap", swap1_short],
                },
            },
            {
                "op_id": f"fs_b_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": "subject facial identity",
                "expected_region": "global",
                "instruction": (
                    "Keep the exact body pose, shoulders, clothing, background, artistic medium, camera angle, and scene lighting 100% locked. "
                    f"Swap ONLY the subject's facial identity to {swap2_id}, matching the exact head pose, gaze direction, and lighting cleanly."
                ),
                "scenedoc_delta": {
                    "tier": "tier1_atomic", "facet": "SEE", "field": "face_identity_swap",
                    "canonical_op_type": "face_swap", "to": swap2_id, "booru_tags": ["face swap", swap2_short],
                },
            },
            {
                "op_id": f"groom_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": "portrait styling",
                "expected_region": "upper_center",
                "instruction": (
                    "Keep the exact same facial identity, pose, clothing, background, artistic medium, and lighting completely locked. "
                    f"Only {g_instr} naturally matching the scene perspective and illumination."
                ),
                "scenedoc_delta": {"tier": "tier1_atomic", "facet": "HOLD", "field": "portrait_grooming", "to": g_short},
            },
        ]
        out.append({
            "scene_key": skey, "domain_mirror": domain, "source_sample_id": skey,
            "source_dataset": f"wave10_apache_{domain}", "source_license_tier": "apache_2_0",
            "aspect": aspects[idx % len(aspects)], "base_prompt": bp, "base_scenedoc": sdoc, "edits": edits,
        })
    return out


def build_text_edit_scenes(run_tag: str, domain: str, is_poster: bool, seed: int) -> List[Dict[str, Any]]:
    pairs = [
        ("OPEN DAILY", "CLOSED NOW", "FRESH BREAD"),
        ("COFFEE BAR", "TEA HOUSE", "HOT ESPRESSO"),
        ("BOOK SHOP", "PRINT LAB", "RARE MAPS"),
        ("FLOWER CO", "GARDEN HUB", "WILD BLOOMS"),
        ("NIGHT MARKET", "STREET FOOD", "WARM NOODLES"),
        ("HARBOR CAFE", "BEACH BAKERY", "SEA SALT"),
        ("POTTERY LAB", "CLAY STUDIO", "HAND MADE"),
        ("CINEMA CLUB", "JAZZ LOUNGE", "LIVE MUSIC"),
        ("MOUNTAIN INN", "PINE LODGE", "TRAIL HEAD"),
        ("BIKE REPAIR", "TOOL WORKS", "STEEL GEAR"),
    ]
    carriers = (
        [
            "a vintage lithograph travel poster mounted cleanly on a warm gallery wall",
            "a clothbound hardcover book resting flat on a sunlit oak desk beside brass spectacles",
            "a hand-painted weathered wooden hiking trail signpost overlooking misty hills",
            "a crisp black café A-frame chalkboard standing beside potted rosemary",
        ]
        if is_poster else
        [
            "a charming painted timber bakery storefront with a bold horizontal wooden signboard above the doorway",
            "a sunlit brick corner bookshop facade featuring crisp gold-leaf lettering across the main fascia sign",
            "a warm coastal coffee roastery awning with clean crisp block typography printed across the front valance",
            "a cozy twilight neighborhood bistro window illuminated by a clean warm backlit rectangular sign panel",
        ]
    )
    lightings = [
        "crisp morning sunlight raking gently across the lettering",
        "soft overcast afternoon daylight with sharp high-contrast legibility",
        "warm golden-hour side light casting subtle shadow relief",
        "cozy twilight blue-hour glow with warm practical lamp illumination",
    ]
    aspects = ["4:3", "1:1", "3:4", "16:9"]
    out = []
    for idx in range(40):
        t0, t1, t2 = pairs[idx % len(pairs)]
        carrier = carriers[(idx // 10) % len(carriers)]
        lt = lightings[idx % len(lightings)]
        skey = f"w10_{run_tag}_{idx:03d}"
        bp = (
            f"Sharp editorial 35mm photograph of {carrier}, displaying clean, perfectly spelled bold English lettering "
            f"that clearly reads '{t0}' centered prominently on the sign. "
            f"Illuminated by {lt}. Razor-sharp typography, authentic material grain, zero watermarks, zero extra garbled letters."
        )
        sdoc = (
            f"see: {carrier} with clear bold lettering reading '{t0}'\n"
            f"hold: sharp authentic signage typography and surface grain\n"
            f"place: sign lettering '{t0}' centered clearly in frame\n"
            f"light: {lt}\n"
            f"feel: crisp editorial photography with legible typography"
        )
        edits = [
            {
                "op_id": f"txt_a_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": f"sign text reading '{t0}'",
                "expected_region": "center",
                "instruction": (
                    "Keep the exact storefront, poster, background, surface material, perspective, and lighting 100% locked. "
                    f"Change ONLY the visible lettering from '{t0}' so it cleanly and accurately reads '{t1}' in the exact same typography style, color, and perspective."
                ),
                "scenedoc_delta": {
                    "tier": "tier1_atomic", "facet": "SEE", "field": "sign_text_edit",
                    "canonical_op_type": "text_edit", "from": t0, "to": t1, "booru_tags": ["text edit", "signage", "typography"],
                },
            },
            {
                "op_id": f"txt_b_{idx:03d}",
                "op_type": "style_spectrum",
                "target_entity": f"sign text reading '{t0}'",
                "expected_region": "center",
                "instruction": (
                    "Keep the exact storefront, poster, background, surface material, perspective, and lighting 100% locked. "
                    f"Change ONLY the visible lettering from '{t0}' so it cleanly and accurately reads '{t2}' in the exact same typography style, color, and perspective."
                ),
                "scenedoc_delta": {
                    "tier": "tier1_atomic", "facet": "SEE", "field": "sign_text_edit",
                    "canonical_op_type": "text_edit", "from": t0, "to": t2, "booru_tags": ["text edit", "signage", "typography"],
                },
            },
            make_optics_edit(idx + 2, suffix=f"_{idx:03d}"),
        ]
        out.append({
            "scene_key": skey, "domain_mirror": domain, "source_sample_id": skey,
            "source_dataset": f"wave10_apache_{domain}", "source_license_tier": "apache_2_0",
            "aspect": aspects[idx % len(aspects)], "base_prompt": bp, "base_scenedoc": sdoc, "edits": edits,
        })
    return out


def build_occlusion_grounding_scenes(run_tag: str, domain: str, mode: str, seed: int) -> List[Dict[str, Any]]:
    obj_pairs = [
        ("a glossy red ceramic teapot", "a tall brushed-brass candlestick"),
        ("a cobalt-blue glazed stoneware vase", "a wooden mortar and pestle"),
        ("a ripe green pear", "a vintage emerald glass apothecary bottle"),
        ("a small painted wooden toy train", "a stacked pair of cream linen hardcover books"),
        ("a terracotta potted succulent", "a copper French press coffee pot"),
        ("a matte black cast-iron kettle", "a striped ceramic sugar jar"),
        ("a carved wooden fox figurine", "a faceted amber glass lantern"),
        ("a speckled stoneware coffee mug", "a small brass tabletop globe"),
        ("a bright yellow enameled tin pitcher", "a woven wicker bread basket"),
        ("a polished jade bowl", "a weathered leather-bound field journal"),
    ]
    surfaces = [
        "on a sunlit oiled walnut dining table with soft linen backdrop",
        "on a warm pale travertine studio plinth against a matte plaster wall",
        "on a weathered oak workbench bathed in crisp window daylight",
        "on a clean pale birch kitchen counter with soft natural shadows",
    ]
    aspects = ["4:3", "1:1", "16:9", "3:4"]
    out = []
    for idx in range(40):
        obj_a, obj_b = obj_pairs[idx % len(obj_pairs)]
        surf = surfaces[(idx // 10) % len(surfaces)]
        skey = f"w10_{run_tag}_{idx:03d}"
        if mode == "occlusion_grounding":
            bp = (
                f"Crisp 50mm studio tabletop photograph showing {obj_a} resting squarely IN FRONT OF and partially overlapping "
                f"{obj_b} behind it {surf}. Crisp natural daylight with accurate physical contact shadows, zero watermarks, zero text."
            )
            sdoc = (
                f"see: {obj_a} positioned in front of and overlapping {obj_b} {surf}\n"
                f"hold: authentic studio materials and crisp contact shadows\n"
                f"place: {obj_a} in foreground center partially occluding {obj_b} behind\n"
                f"light: crisp directional natural daylight\n"
                f"feel: clean studio tabletop photography"
            )
            edits = [
                {
                    "op_id": f"occ_flip_{idx:03d}",
                    "op_type": "mobility_3d",
                    "target_entity": f"{obj_a} and {obj_b} depth order",
                    "expected_region": "global",
                    "instruction": (
                        "Keep the exact same objects, materials, tabletop surface, background, and lighting completely locked. "
                        f"Swap ONLY the front-to-back 3D depth occlusion order: move {obj_b} cleanly IN FRONT OF {obj_a} "
                        f"so {obj_b} naturally overlaps and partially hides {obj_a}, updating contact shadows accurately."
                    ),
                    "scenedoc_delta": {
                        "tier": "tier2_facet", "facet": "PLACE", "field": "depth_occlusion_flip",
                        "canonical_op_type": "occlusion_flip", "from": f"{obj_a} in front of {obj_b}", "to": f"{obj_b} in front of {obj_a}",
                        "booru_tags": ["depth order swap", "occlusion flip", "3d overlap"],
                    },
                },
                {
                    "op_id": f"occ_sep_{idx:03d}",
                    "op_type": "mobility_3d",
                    "target_entity": f"{obj_a} and {obj_b} separation",
                    "expected_region": "global",
                    "instruction": (
                        "Keep the exact same objects, materials, tabletop, background, and lighting locked. "
                        f"Slide {obj_a} neatly to the left and {obj_b} neatly to the right so both sit cleanly separated "
                        "side-by-side with zero overlap and crisp individual contact shadows."
                    ),
                    "scenedoc_delta": {
                        "tier": "tier2_facet", "facet": "PLACE", "field": "object_alignment",
                        "canonical_op_type": "object_align", "to": "clean side-by-side separation",
                        "booru_tags": ["object alignment", "side-by-side"],
                    },
                },
                {
                    "op_id": f"gnd_shadow_{idx:03d}",
                    "op_type": "optics_shift",
                    "target_entity": "contact shadows and surface grounding",
                    "expected_region": "global",
                    "instruction": (
                        "Keep the exact same objects, positions, materials, and background locked. "
                        "Strongly emphasize physical gravity grounding with crisp deep ambient-occlusion contact shadows "
                        "and realistic low-angle directional sunlight reflections directly beneath every object's base."
                    ),
                    "scenedoc_delta": {
                        "tier": "tier2_facet", "facet": "LIGHT", "field": "contact_shadow_grounding",
                        "canonical_op_type": "grounding_physics", "to": "crisp grounded contact shadows and reflections",
                        "booru_tags": ["grounding physics", "contact shadow"],
                    },
                },
            ]
        else:
            # object_align + horizon_align scenes
            bp = (
                f"Editorial architectural and tabletop photograph with a subtle 7-degree tilted Dutch camera horizon, "
                f"showing {obj_a} and {obj_b} placed casually slightly askew {surf} with clean architectural window frames behind. "
                "Natural daylight, sharp geometry, zero watermarks, zero text."
            )
            sdoc = (
                f"see: {obj_a} and {obj_b} placed slightly askew {surf} with a subtle 7-degree horizon tilt\n"
                f"hold: crisp architectural and studio material detail\n"
                f"place: objects slightly off-center with tilted background verticals\n"
                f"light: clean crisp natural daylight\n"
                f"feel: editorial tabletop and architectural photography"
            )
            edits = [
                {
                    "op_id": f"hor_lvl_{idx:03d}",
                    "op_type": "optics_shift",
                    "target_entity": "camera horizon level",
                    "expected_region": "global",
                    "instruction": (
                        "Keep every object, material, color, and lighting detail identical. "
                        "Level the camera horizon perfectly horizontal and straighten all vertical architectural lines with zero Dutch tilt."
                    ),
                    "scenedoc_delta": {
                        "tier": "tier2_facet", "facet": "PLACE", "field": "horizon_level",
                        "canonical_op_type": "horizon_align", "to": "perfectly horizontal level horizon",
                        "booru_tags": ["horizon align", "level camera"],
                    },
                },
                {
                    "op_id": f"align_neat_{idx:03d}",
                    "op_type": "mobility_3d",
                    "target_entity": f"{obj_a} and {obj_b}",
                    "expected_region": "global",
                    "instruction": (
                        "Keep the exact room, surface, lighting, and object designs identical. "
                        f"Neatly straighten and align {obj_a} and {obj_b} into a clean, symmetrical, evenly spaced horizontal row centered on the surface."
                    ),
                    "scenedoc_delta": {
                        "tier": "tier2_facet", "facet": "PLACE", "field": "object_alignment",
                        "canonical_op_type": "object_align", "to": "cleanly centered symmetrical alignment",
                        "booru_tags": ["object alignment", "symmetrical arrangement"],
                    },
                },
                {
                    "op_id": f"rm_obj_{idx:03d}",
                    "op_type": "spatial_remove",
                    "target_entity": obj_b,
                    "expected_region": "center",
                    "instruction": (
                        f"Keep {obj_a}, the surface, background, and lighting 100% locked. "
                        f"Cleanly remove ONLY {obj_b} and its cast shadow, smoothly reconstructing the tabletop and background behind it."
                    ),
                    "scenedoc_delta": {"tier": "tier1_atomic", "facet": "PLACE", "field": "object_remove", "from": obj_b, "to": "removed"},
                },
            ]
        out.append({
            "scene_key": skey, "domain_mirror": domain, "source_sample_id": skey,
            "source_dataset": f"wave10_apache_{domain}", "source_license_tier": "apache_2_0",
            "aspect": aspects[idx % len(aspects)], "base_prompt": bp, "base_scenedoc": sdoc, "edits": edits,
        })
    return out


# ---------------------------------------------------------------------------
# Pillars B, C, D: SceneDoc-Translated COCO / W7 Replacement / Simple-Prompt T2I
# ---------------------------------------------------------------------------

def build_translated_or_simple_scenes(
    *,
    run_tag: str,
    domain: str,
    source_dataset_tag: str,
    items: Sequence[Dict[str, Any]],
    seed: int,
) -> List[Dict[str, Any]]:
    add_props = [
        ("a small ceramic coffee mug", "foreground_left"),
        ("a woven wicker picnic basket", "foreground_right"),
        ("a warm brass tabletop lantern", "foreground_left"),
        ("a terracotta potted fern", "foreground_right"),
        ("a neatly folded linen scarf", "foreground_center"),
        ("a bright orange tabby cat sitting calmly", "foreground_right"),
    ]
    out: List[Dict[str, Any]] = []
    for idx, it in enumerate(items[:40]):
        skey = f"w10_{run_tag}_{idx:03d}"
        gp = str(it["generation_prompt"]).strip()
        sp = str(it.get("simple_prompt") or gp).strip()
        sdoc = str(it.get("source_scenedoc") or "").strip() or (
            f"see: {sp}\nhold: clean natural high-resolution photographic and material detail\n"
            f"place: balanced natural framing\nlight: authentic scene illumination\nfeel: crisp natural 1024px scene"
        )
        add_obj, add_reg = add_props[idx % len(add_props)]
        edits = [
            {
                "op_id": f"add_{idx:03d}",
                "op_type": "spatial_add",
                "target_entity": add_obj,
                "expected_region": add_reg,
                "instruction": (
                    "Keep the exact existing scene, main subjects, background, camera framing, and lighting 100% locked. "
                    f"Naturally add {add_obj} resting at the {add_reg.replace('_', ' ')} with accurate perspective, matching lighting, and grounded contact shadows."
                ),
                "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": "object_add", "from": "empty", "to": add_obj},
            },
            {
                "op_id": f"gnd_{idx:03d}" if idx % 2 == 0 else f"hor_{idx:03d}",
                "op_type": "optics_shift",
                "target_entity": "contact shadows" if idx % 2 == 0 else "horizon level",
                "expected_region": "global",
                "instruction": (
                    "Keep every subject, object, material, and composition 100% locked. "
                    "Deepen natural ambient-occlusion contact shadows and crisp directional surface reflections so every subject feels physically grounded."
                    if idx % 2 == 0 else
                    "Keep every subject, object, material, and color identical. "
                    "Straighten the horizon perfectly level and align vertical lines cleanly with zero tilt."
                ),
                "scenedoc_delta": (
                    {"tier": "tier2_facet", "facet": "LIGHT", "field": "contact_shadow_grounding", "canonical_op_type": "grounding_physics", "to": "grounded contact shadows"}
                    if idx % 2 == 0 else
                    {"tier": "tier2_facet", "facet": "PLACE", "field": "horizon_level", "canonical_op_type": "horizon_align", "to": "level horizon"}
                ),
            },
            make_optics_edit(idx + seed, suffix=f"_{idx:03d}"),
        ]
        out.append({
            "scene_key": skey,
            "domain_mirror": domain,
            "source_sample_id": str(it["sample_id"]),
            "source_dataset": source_dataset_tag,
            "source_license_tier": "apache_2_0",
            "aspect": str(it.get("aspect") or "4:3"),
            "base_prompt": gp,
            "base_scenedoc": sdoc,
            "edits": edits,
        })
    return out


def make_queue_entry(
    name: str,
    bp_hub_path: str,
    seed: int,
    *,
    max_edits: int = 3,
    waits: List[str] | None = None,
    reuse_base_from_tag: str | None = None,
    use_multi_angle_lora: bool = False,
    min_diff_area: float = 0.004,
    min_optics_depth_corr: float = 0.80,
    max_bg_l1_localized: float = 0.055,
) -> Dict[str, Any]:
    args: Dict[str, Any] = {
        "t2i_model_id": "Qwen/Qwen-Image-2512",
        "edit_model_id": "Qwen/Qwen-Image-Edit-2511",
        "depth_model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "out_repo": REPO,
        "repo_type": "dataset",
        "out_prefix": "extractions/relational_edit_v1",
        "webp_quality": 94,
        "do_ship": True,
        "seed_source": "hub_json",
        "blueprints_hub_path": bp_hub_path,
        "offset": 0,
        "limit": 40,
        "max_edits_per_scene": max_edits,
        "use_lightning": True,
        "t2i_steps": 8,
        "edit_steps": 8,
        "t2i_true_cfg": 1.0,
        "edit_true_cfg": 1.0,
        "min_diff_area": min_diff_area,
        "max_bg_l1_localized": max_bg_l1_localized,
        "min_optics_depth_corr": min_optics_depth_corr,
        "seed": seed,
    }
    if reuse_base_from_tag:
        args["reuse_base_from_tag"] = reuse_base_from_tag
    if use_multi_angle_lora:
        args["extra_edit_lora_repo"] = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
        args["extra_edit_lora_weight"] = "qwen-image-edit-2511-multiple-angles-lora.safetensors"
        args["extra_edit_lora_scale"] = 0.9
    entry: Dict[str, Any] = {
        "name": name,
        "kind": "tool",
        "needs": "0.1.92",
        "tool": {"module": "relational_edit_synth", "args": args},
    }
    if waits:
        entry["waits_for_runs"] = waits
    return entry


def validate_scenes(label: str, scenes: List[Dict[str, Any]], expected_edits: int) -> None:
    assert len(scenes) == 40, f"{label}: expected 40 scenes, got {len(scenes)}"
    for sc in scenes:
        for fn in ("base_prompt", "base_scenedoc"):
            txt = str(sc.get(fn) or "")
            m = STRICT_SAFETY_RE.search(txt)
            assert not m, f"SAFETY FAIL [{label}/{sc['scene_key']}/{fn}]: {m.group(0)!r}"
        assert not SLUG_RE.search(sc["base_prompt"]), f"SLUG LEAK [{label}/{sc['scene_key']}]: {sc['base_prompt'][:120]}"
        eds = sc.get("edits") or []
        assert len(eds) == expected_edits, f"{label}/{sc['scene_key']}: expected {expected_edits} edits, got {len(eds)}"
        seen = set()
        for ed in eds:
            assert ed["op_id"] not in seen
            seen.add(ed["op_id"])
            assert ed["op_type"] in VALID_OP_TYPES
            assert ed["expected_region"] in VALID_REGIONS
            instr = str(ed.get("instruction") or "")
            assert not STRICT_SAFETY_RE.search(instr), f"SAFETY FAIL [{label}/{sc['scene_key']}/{ed['op_id']}]"
            assert not SLUG_RE.search(instr), f"SLUG LEAK [{label}/{sc['scene_key']}/{ed['op_id']}]"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, validate, and push Wave 10 pure-Apache Colab backlog.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cam_entries, style9_edits = load_canonical_assets()
    print(f"[Wave10] Loaded cam_entries={len(cam_entries)} style9_templates={len(style9_edits)}")

    # Pull clean scrubbed plans for COCO 2017, Wave 7 replacements, and Simple-Prompt T2I
    coco_plan = load_translation_plan("coco2017", start_idx=0, limit=400, coco_val_first=False)
    w7rep_plan = load_translation_plan("w7_replacement", start_idx=0, limit=240)
    simple_plan = build_simple_prompt_bank(count=200, seed=20261223)

    # Filter out any prompt accidentally tripping strict slug or safety checks
    def _clean_items(items: Sequence[Dict[str, Any]], need: int) -> List[Dict[str, Any]]:
        res = []
        seen_p = set()
        for it in items:
            gp = str(it.get("generation_prompt") or "")
            sdoc = str(it.get("source_scenedoc") or "")
            if gp.lower() in seen_p:
                continue
            if STRICT_SAFETY_RE.search(gp) or STRICT_SAFETY_RE.search(sdoc) or SLUG_RE.search(gp):
                continue
            seen_p.add(gp.lower())
            res.append(it)
            if len(res) >= need:
                break
        assert len(res) == need, f"Only got {len(res)}/{need} clean items!"
        return res

    coco_320 = _clean_items(coco_plan, 320)
    w7rep_160 = _clean_items(w7rep_plan, 160)
    simple_160 = _clean_items(simple_plan, 160)

    hand_actions_1 = [
        ("shaping a wet terracotta bowl on a pottery wheel", "a wet clay stoneware bowl", "raw terracotta clay", "speckled matte cream stoneware"),
        ("kneading artisan sourdough dough dusted with flour", "a round sourdough loaf", "pale flour-dusted dough", "golden braided brioche dough"),
        ("pouring steaming green tea into a handmade cup", "a cast-iron teapot", "textured matte black iron", "glossy celadon glazed porcelain"),
        ("carving delicate leaf reliefs into a timber panel", "a sharp brass-ferrule wood chisel", "oiled walnut wood and brass", "polished ebony and brushed steel"),
        ("stitching thick botanical thread through linen cloth", "a wooden embroidery hoop", "natural beechwood and ivory linen", "stained dark walnut and sage linen"),
        ("writing calligraphy strokes across textured cotton paper", "a bamboo calligraphy dip pen", "warm amber bamboo", "faceted dark cobalt glass"),
        ("trimming fresh eucalyptus stems with garden shears", "forged steel florist shears", "dark forged carbon steel", "satin brushed brass"),
        ("folding crisp origami crane creases on a craft mat", "a square sheet of handmade paper", "vermilion red washi paper", "indigo gold-flecked washi paper"),
        ("measuring espresso beans into a portafilter basket", "a stainless steel coffee scoop", "mirror-polished stainless steel", "hammered antique copper"),
        ("glazing a ceramic vase with a wide bamboo brush", "a fluted stoneware vase", "raw bisque clay", "deep ocean-teal crackle glaze"),
    ]
    hand_actions_2 = [
        ("playing delicate chords across polished wooden strings", "a handcrafted spruce acoustic guitar", "warm honey-varnished spruce", "deep sunburst mahogany"),
        ("holding a horsehair bow over resonant violin strings", "a carved maple violin", "aged amber-varnished maple", "satin dark walnut wood"),
        ("adjusting tiny brass gears inside an open pocket watch", "a pair of fine watchmaker tweezers", "brushed stainless steel", "matte titanium"),
        ("slicing ripe heirloom tomatoes on an end-grain board", "a forged chef's knife", "damascus steel and walnut handle", "matte black carbon steel and pale oak"),
        ("arranging smooth river stones inside a shallow bonsai dish", "a glazed stoneware bonsai tray", "deep slate ceramic", "warm mossy terracotta"),
        ("tying braided linen twine around a brown paper parcel", "a spool of hemp craft twine", "natural golden hemp", "deep crimson cotton cord"),
        ("planting rosemary sprigs into rich dark potting soil", "a narrow copper garden trowel", "burnished hammered copper", "painted sage-green steel"),
        ("painting fine botanical petals on cold-press watercolor paper", "a round wooden watercolor brush", "crimson lacquered wood", "natural pale birch"),
        ("opening a vintage brass compass over a topographic map", "a hinged pocket compass", "aged antique brass", "brushed pewter silver"),
        ("pressing warm sealing wax onto an ivory envelope", "a carved brass wax stamp", "polished gold brass", "deep emerald jade and brass"),
    ]

    # Build 24 triplets grouped into 4 pillars, then interleave cleanly A -> B -> C -> D!
    pillar_a = [
        ("RE_wave10_p1_hand_repair_crafts_00", build_hand_repair_scenes("hr_crafts", "wave10_hand_repair_crafts", hand_actions_1, 41000), 41000),
        ("RE_wave10_p2_face_swap_real_00", build_face_swap_scenes("fs_real", "wave10_face_swap_real_portraits", False, 41100), 41100),
        ("RE_wave10_p3_text_edit_storefronts_00", build_text_edit_scenes("txt_store", "wave10_text_edit_storefronts", False, 41200), 41200),
        ("RE_wave10_p4_occlusion_grounding_00", build_occlusion_grounding_scenes("occ_gnd", "wave10_occlusion_grounding", "occlusion_grounding", 41300), 41300),
        ("RE_wave10_p1_hand_repair_tools_00", build_hand_repair_scenes("hr_tools", "wave10_hand_repair_tools_music", hand_actions_2, 41400), 41400),
        ("RE_wave10_p2_face_swap_anime_00", build_face_swap_scenes("fs_anime", "wave10_face_swap_anime_portraits", True, 41500), 41500),
        ("RE_wave10_p3_text_edit_posters_00", build_text_edit_scenes("txt_poster", "wave10_text_edit_posters_books", True, 41600), 41600),
        ("RE_wave10_p4_object_align_horizon_00", build_occlusion_grounding_scenes("align_hor", "wave10_object_align_horizon", "align_horizon", 41700), 41700),
    ]
    pillar_b = [
        (
            f"RE_wave10_coco_scenedoc_{k:02d}",
            build_translated_or_simple_scenes(
                run_tag=f"coco{k:02d}",
                domain=f"wave10_coco2017_scenedoc_translated_{k:02d}",
                source_dataset_tag="wave10_scenedoc_translated_coco2017",
                items=coco_320[k * 40 : (k + 1) * 40],
                seed=42000 + k * 100,
            ),
            42000 + k * 100,
        )
        for k in range(8)
    ]
    pillar_c = [
        (
            f"RE_wave10_w7rep_qwen_{k:02d}",
            build_translated_or_simple_scenes(
                run_tag=f"w7rep{k:02d}",
                domain=f"wave10_w7_replacement_qwen_{k:02d}",
                source_dataset_tag="wave10_scenedoc_translated_w7_replacement",
                items=w7rep_160[k * 40 : (k + 1) * 40],
                seed=43000 + k * 100,
            ),
            43000 + k * 100,
        )
        for k in range(4)
    ]
    pillar_d = [
        (
            f"RE_wave10_simple_t2i_{k:02d}",
            build_translated_or_simple_scenes(
                run_tag=f"simple{k:02d}",
                domain=f"wave10_simple_prompt_t2i_{k:02d}",
                source_dataset_tag="wave10_simple_prompt_t2i",
                items=simple_160[k * 40 : (k + 1) * 40],
                seed=44000 + k * 100,
            ),
            44000 + k * 100,
        )
        for k in range(4)
    ]

    # Interleave: Precision -> COCO -> W7Rep -> Simple-T2I -> Precision -> COCO -> ...
    ordered: List[Tuple[str, List[Dict[str, Any]], int]] = []
    for slot in range(8):
        ordered.append(pillar_a[slot])
        ordered.append(pillar_b[slot])
        if slot % 2 == 0:
            ordered.append(pillar_c[slot // 2])
        else:
            ordered.append(pillar_d[slot // 2])
    assert len(ordered) == 24

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    (STAGE_DIR / "blueprints").mkdir(parents=True)
    (STAGE_DIR / "runs").mkdir(parents=True)

    new_entries: List[Dict[str, Any]] = []
    all_keys: set[str] = set()
    for rname, primary, seed in ordered:
        validate_scenes(rname, primary, expected_edits=3)
        for sc in primary:
            assert sc["scene_key"] not in all_keys
            all_keys.add(sc["scene_key"])
        st9 = build_star_style9(primary, style9_edits, seed)
        validate_scenes(f"{rname}_star_style9_optics", st9, expected_edits=2)
        ang = build_star_angles(primary, cam_entries, seed)
        validate_scenes(f"{rname}_star_multi_angle_3d", ang, expected_edits=3)

        bp_root = f"blueprints/{rname}.json"
        bp_st9 = f"blueprints/expand_{rname}_style9_optics.json"
        bp_ang = f"blueprints/expand_{rname}_angles.json"
        (STAGE_DIR / bp_root).write_text(json.dumps(primary, indent=2), encoding="utf-8")
        (STAGE_DIR / bp_st9).write_text(json.dumps(st9, indent=2), encoding="utf-8")
        (STAGE_DIR / bp_ang).write_text(json.dumps(ang, indent=2), encoding="utf-8")

        new_entries.append(make_queue_entry(rname, bp_root, seed, max_edits=3))
        new_entries.append(make_queue_entry(f"{rname}_star_style9_optics", bp_st9, seed + 31, max_edits=2, waits=[rname], reuse_base_from_tag=rname, min_optics_depth_corr=0.45, max_bg_l1_localized=0.060))
        new_entries.append(make_queue_entry(f"{rname}_star_multi_angle_3d", bp_ang, seed + 61, max_edits=3, waits=[rname], reuse_base_from_tag=rname, use_multi_angle_lora=True, min_optics_depth_corr=0.45, max_bg_l1_localized=0.060))

    assert len(new_entries) == 72
    assert len(all_keys) == 960
    print(f"[Wave10] VALIDATED ALL GATES: 24 triplets = 72 runs | 960 unique Qwen-Image-2512 bases + 7,680 unique edits = 8,640 pure-Apache images!")

    if args.dry_run:
        print("[Wave10] DRY RUN OK — skipping HF Hub upload.")
        return 0

    api = HfApi()
    bp_c = api.upload_folder(
        folder_path=str(STAGE_DIR / "blueprints"),
        path_in_repo="blueprints",
        repo_id=REPO,
        repo_type="dataset",
        commit_message="Add Wave 10 pure-Apache SynthEdit/SynthImage blueprints: 72 files (24 triplets: Thin-Task Precision, COCO SceneDoc, W7 Replacement, Simple-T2I)",
    )
    print(f"[Wave10] Blueprints pushed -> {bp_c.commit_url}")

    p_live = hf_hub_download(REPO, "runs/queue_relational_edit_v1.json", repo_type="dataset", force_download=True)
    live_q = json.load(open(p_live, encoding="utf-8"))
    live_names = {e["name"] for e in live_q}
    collisions = [e["name"] for e in new_entries if e["name"] in live_names]
    assert not collisions, f"Queue collisions: {collisions}"
    merged = list(live_q) + new_entries
    q_out = STAGE_DIR / "runs/queue_relational_edit_v1.json"
    q_out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    q_c = api.upload_file(
        path_or_fileobj=str(q_out),
        path_in_repo="runs/queue_relational_edit_v1.json",
        repo_id=REPO,
        repo_type="dataset",
        commit_message=f"Queue Wave 10 pure-Apache SynthEdit/SynthImage backlog: +72 runs ({len(live_q)} -> {len(merged)} total; 8,640 images)",
    )
    print(f"[Wave10] Queue pushed ({len(live_q)} -> {len(merged)}) -> {q_c.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
