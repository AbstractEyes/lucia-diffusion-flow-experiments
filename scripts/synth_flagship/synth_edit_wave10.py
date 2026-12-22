"""Pure-Apache Wave 10 `SynthEdit` Blueprint Builder over `SynthImage` Bases.

Builds content-aware, zero-slug edit blueprints exclusively from pure Apache-2.0 `SynthImage`
bases (`scenedoc_translated_w7_replacement`, `simple_prompt_t2i_v1`, `scenedoc_translated_coco2017`,
`wave_d_z_text_scenes`, `v11_hands_anatomy`, `v11_diverse_portraits`) to:
  1. Replace the 18,259 quarantined Wave 7 OmniEdit/Flickr2K edit pairs with 100% pure Apache-2.0 pairs.
  2. Strengthen thin high-value `SynthEdit` task splits (`hand_repair`, `face_swap`, `text_edit`,
     `occlusion_flip`, `grounding_physics`, `object_align`, `horizon_align`) alongside core
     `spatial_remove`, `spatial_add`, `spatial_swap`, `camera_angle`, `style_medium`, and `optics_shift`.
"""
from __future__ import annotations

import hashlib
import io
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
from PIL import Image, ImageOps

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
for _p in (str(_SCRIPTS_DIR / "wave7_edit_factory"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave7_blueprint_builder as w7bp


THIN_TASK_PRECISION_OPS: Dict[str, Tuple[Dict[str, Any], ...]] = {
    "object_align": (
        {
            "op_id": "w10_align_neat_parallel",
            "op_type": "object_align",
            "tier": "tier2_facet",
            "facet": "PLACE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact scene, lighting, background, and every object identical in appearance. "
                "Neatly straighten and align the main foreground objects into a clean, evenly spaced parallel arrangement."
            ),
            "scenedoc_delta": {"tier": "tier2_facet", "facet": "PLACE", "field": "object_alignment", "to": "cleanly straightened parallel spacing"},
        },
        {
            "op_id": "w10_align_center_hero",
            "op_type": "object_align",
            "tier": "tier2_facet",
            "facet": "PLACE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact room, surface, lighting, and object design unchanged. "
                "Shift the primary foreground object neatly to the exact horizontal center of its supporting surface with balanced margins."
            ),
            "scenedoc_delta": {"tier": "tier2_facet", "facet": "PLACE", "field": "object_alignment", "to": "horizontally centered on supporting surface"},
        },
    ),
    "grounding_physics": (
        {
            "op_id": "w10_ground_contact_shadow",
            "op_type": "grounding_physics",
            "tier": "tier2_facet",
            "facet": "LIGHT",
            "pass_group": "general",
            "instruction": (
                "Keep the exact subject, objects, and composition locked. "
                "Firmly ground every foreground object onto the supporting surface with crisp ambient-occlusion contact shadows and physically accurate reflections matching the key light."
            ),
            "scenedoc_delta": {"tier": "tier2_facet", "facet": "LIGHT", "field": "contact_shadow_grounding", "to": "grounded with crisp contact shadows"},
        },
    ),
    "occlusion_flip": (
        {
            "op_id": "w10_occl_bring_front",
            "op_type": "occlusion_flip",
            "tier": "tier2_facet",
            "facet": "PLACE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact environment, lighting, and object identities unchanged. "
                "Move the secondary background object cleanly in front of the primary foreground object so it naturally occludes part of the foreground object with accurate depth shadows."
            ),
            "scenedoc_delta": {"tier": "tier2_facet", "facet": "PLACE", "field": "depth_order_flip", "to": "secondary entity brought cleanly in front"},
        },
    ),
    "horizon_align": (
        {
            "op_id": "w10_horizon_level",
            "op_type": "horizon_align",
            "tier": "tier2_facet",
            "facet": "PLACE",
            "pass_group": "general",
            "instruction": (
                "Keep every subject, building, color, and lighting detail identical. "
                "Level the camera horizon perfectly horizontal and straighten all vertical architectural lines with zero Dutch tilt."
            ),
            "scenedoc_delta": {"tier": "tier2_facet", "facet": "PLACE", "field": "horizon_level", "to": "perfectly level horizontal horizon"},
        },
    ),
    "face_swap": (
        {
            "op_id": "w10_face_swap_warm_adult_a",
            "op_type": "face_swap",
            "tier": "tier1_atomic",
            "facet": "SEE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact body posture, clothing, hair silhouette, background, and lighting completely unchanged. "
                "Replace only the adult subject's facial identity with a calm East Asian adult with warm dark brown eyes, natural eyebrows, and relaxed expression matching the exact head pose and lighting."
            ),
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": "facial_identity_swap", "to": "East Asian adult identity locked pose"},
        },
        {
            "op_id": "w10_face_swap_warm_adult_b",
            "op_type": "face_swap",
            "tier": "tier1_atomic",
            "facet": "SEE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact body posture, clothing, hair silhouette, background, and lighting completely unchanged. "
                "Replace only the adult subject's facial identity with a friendly South Asian adult with expressive hazel-brown eyes and warm smile matching the exact head pose and lighting."
            ),
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": "facial_identity_swap", "to": "South Asian adult identity locked pose"},
        },
        {
            "op_id": "w10_face_swap_warm_adult_c",
            "op_type": "face_swap",
            "tier": "tier1_atomic",
            "facet": "SEE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact body posture, clothing, hair silhouette, background, and lighting completely unchanged. "
                "Replace only the adult subject's facial identity with a poised Black adult with bright dark eyes, high cheekbones, and calm expression matching the exact head pose and lighting."
            ),
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": "facial_identity_swap", "to": "Black adult identity locked pose"},
        },
    ),
    "hand_repair": (
        {
            "op_id": "w10_hand_corrupt_repair_to_base",
            "op_type": "hand_repair",
            "tier": "tier3_counterfactual",
            "facet": "SEE",
            "pass_group": "general",
            "direction_policy": "reverse_only_to_base",
            "instruction": (
                "Keep the entire scene, face, clothing, lighting, and background completely identical. "
                "Slightly distort only the visible fingers of the subject's hand so two fingers appear awkwardly fused and bent unnaturally."
            ),
            "repair_instruction": (
                "Keep the entire scene, face, clothing, lighting, and background completely identical. "
                "Repair the subject's hand to have five anatomically natural, cleanly separated fingers with realistic knuckles and grip."
            ),
            "scenedoc_delta": {"tier": "tier3_counterfactual", "facet": "SEE", "field": "hand_anatomy_repair", "to": "five anatomically clean natural fingers"},
        },
    ),
    "text_edit": (
        {
            "op_id": "w10_text_replace_open",
            "op_type": "text_edit",
            "tier": "tier1_atomic",
            "facet": "SEE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact storefront, poster, background, surface texture, and lighting completely unchanged. "
                "Change only the main visible lettering to cleanly read 'OPEN DAILY' in crisp matching typography."
            ),
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": "sign_text_edit", "to": "OPEN DAILY"},
        },
        {
            "op_id": "w10_text_replace_coffee",
            "op_type": "text_edit",
            "tier": "tier1_atomic",
            "facet": "SEE",
            "pass_group": "general",
            "instruction": (
                "Keep the exact surface, colors, perspective, and lighting completely unchanged. "
                "Replace only the main headline text to cleanly read 'FRESH ROAST' in crisp matching painted lettering."
            ),
            "scenedoc_delta": {"tier": "tier1_atomic", "facet": "SEE", "field": "sign_text_edit", "to": "FRESH ROAST"},
        },
    ),
}


def build_wave10_blueprints_from_synth_image(
    *,
    synth_image_root: Path,
    split_names: Sequence[str],
    out_img_dir: Path,
    worker_idx: int = 0,
    num_workers: int = 1,
    total_scenes: int = 1000,
    edits_per_scene: int = 4,
    thin_task_boost: bool = True,
    seed: int = 20261222,
) -> List[Dict[str, Any]]:
    """Load pure Apache-2.0 `SynthImage` bases from volume shards and build Wave 10 replacement + thin-task blueprints."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + worker_idx * 4201)

    raw_rows: List[Tuple[str, Dict[str, Any]]] = []
    for sp in split_names:
        sp_dir = synth_image_root / sp
        pqs = sorted(sp_dir.glob("shard_*.parquet"))
        for pf in pqs:
            t = pq.read_table(pf)
            d = {c: t.column(c).to_pylist() for c in t.column_names}
            for i in range(t.num_rows):
                raw_rows.append((sp, {c: d[c][i] for c in d}))

    rng.shuffle(raw_rows)
    # Disjoint worker sharding
    my_rows = [r for idx, r in enumerate(raw_rows) if idx % max(1, num_workers) == worker_idx]
    my_rows = my_rows[:total_scenes]

    blueprints: List[Dict[str, Any]] = []
    for idx, (sp, row) in enumerate(my_rows):
        webp_b = row.get("webp_bytes")
        if not webp_b:
            continue
        im0 = Image.open(io.BytesIO(webp_b)).convert("RGB")
        fitted, asp, (bw, bh) = w7bp._fit_to_qwen_bucket(im0)
        sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(row.get("sample_id") or f"s{idx}"))[:38]
        skey = f"w10_{sp[:14]}_{sid}"
        rel = f"{skey}__base.webp"
        base_path = out_img_dir / rel
        fitted.save(base_path, format="WEBP", quality=93, method=4)

        sdoc = str(row.get("scenedoc") or "")
        prompt = str(row.get("prompt") or row.get("simple_prompt") or "")
        hint = sdoc or prompt
        dom = w7bp.classify_scene_domain(hint, sp)

        # Start with Wave 7's proven balanced 4-edit generator (spatial_remove/add/swap, style9, 5D camera, optics)
        edits = w7bp.build_4_edits_for_base(
            scene_key=skey,
            domain=dom,
            caption_hint=hint,
            rng=rng,
            edits_per_scene=edits_per_scene,
        )

        # Inject targeted thin-task precision ops so under-represented SynthEdit splits grow fast!
        if thin_task_boost and edits:
            low_hint = hint.lower()
            injected: Optional[Dict[str, Any]] = None
            if "text" in sp or any(k in low_hint for k in ("sign", "storefront", "poster", "book cover", "banner", "neon", "label")):
                injected = dict(rng.choice(THIN_TASK_PRECISION_OPS["text_edit"]))
            elif "hand" in sp or any(k in low_hint for k in ("hand", "fingers", "holding", "pouring", "kneading", "crafting", "writing")):
                injected = dict(rng.choice(THIN_TASK_PRECISION_OPS["hand_repair"]))
            elif dom in ("human_portrait", "human_fullbody") and rng.random() < 0.55:
                injected = dict(rng.choice(THIN_TASK_PRECISION_OPS["face_swap"]))
            elif dom == "stilllife_object":
                pick_k = rng.choice(("object_align", "grounding_physics", "occlusion_flip"))
                injected = dict(rng.choice(THIN_TASK_PRECISION_OPS[pick_k]))
            elif dom == "architecture_scene" and rng.random() < 0.45:
                injected = dict(rng.choice(THIN_TASK_PRECISION_OPS["horizon_align"]))

            if injected is not None:
                # Replace slot 0 (non-camera general pass) so camera pass stays untouched
                rep_slot = next((j for j, e in enumerate(edits) if e.get("pass_group") != "camera_orbit"), 0)
                injected["op_id"] = f"{injected['op_id']}_{idx:04d}"
                edits[rep_slot] = injected

        blueprints.append({
            "scene_key": skey,
            "tier_source": f"synth_image_{sp}",
            "needs_base_caption_9b": (not bool(sdoc.strip())),
            "source_dataset": f"synth_image:{sp}",
            "source_sample_id": str(row.get("sample_id") or skey),
            "license": "apache-2.0",
            "license_tier": "apache_2_0",
            "domain_mirror": f"w10_synthimg_{sp}_{dom}",
            "domain_class": dom,
            "aspect": asp,
            "width": bw,
            "height": bh,
            "base_local_path": str(base_path),
            "base_prompt": prompt[:450],
            "base_scenedoc": sdoc,
            "image_spec_json": "{}",
            "edits": edits,
        })

    return blueprints
