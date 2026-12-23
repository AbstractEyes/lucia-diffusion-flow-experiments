"""Canonical task splits, suggested masking specifications, SceneDoc translation sanitizer,
and simple-prompt T2I generator bank for `AbstractPhil/synth-edit` and `AbstractPhil/synth-image`.

Design invariants:
  1. 100% pure Apache-2.0 synthetic lineage (or explicitly marked public-domain CC0 PD12M base
     images edited by Apache-2.0 Qwen-Image-Edit-2511 inside `synth-edit`). ZERO OmniEdit real
     photos, ZERO Flickr2K real photos, ZERO CosXL-Edit outputs, ZERO KoalaAI unverified images.
  2. Every `synth-edit` task split carries an explicit, machine-readable `MaskingSpec`
     (`masking_strategy`, `mask_source`, `mask_dilation_frac`, `feather_px`, `loss_weight_inside`,
     `loss_weight_outside`, `bg_stability_target_l1`, `camera_3d_conditioned`, `suggested_masking_process`).
  3. Every `synth-image` row carries `has_source_pixels = False` and explicit provenance fields
     (`split_group`, `origin_dataset`, `prompt_type`, `simple_prompt`, `generation_prompt`,
     `scenedoc`, `generator_model`, `caption_model`, `translation_source_dataset`).
  4. SceneDoc translation strictly REFUSES any `CosXL-Edit` / `omniedit_style_*` origin (contractual
     output clause) and scrubs brands, watermarks, studios, living artists, franchises, and safety terms.
"""
from __future__ import annotations

import dataclasses
import hashlib
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# SynthEdit Task Taxonomy & Suggested Masking Processes
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class MaskingSpec:
    split_name: str
    task_group: str
    description: str
    masking_strategy: str
    mask_source: str
    mask_dilation_frac: float
    feather_px: int
    loss_weight_inside: float
    loss_weight_outside: float
    bg_stability_target_l1: Optional[float]
    camera_3d_conditioned: bool
    suggested_masking_process: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


MASKING_SPECS_BY_SPLIT: Dict[str, MaskingSpec] = {
    "camera_angle": MaskingSpec(
        split_name="camera_angle",
        task_group="geometry_3d",
        description="5D camera orbit / viewpoint changes (azimuth, elevation, distance) preserving 3D scene identity.",
        masking_strategy="global_geometry_warp",
        mask_source="none_global",
        mask_dilation_frac=0.0,
        feather_px=0,
        loss_weight_inside=1.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=None,
        camera_3d_conditioned=True,
        suggested_masking_process=(
            "Do NOT apply a static-background spatial crop mask: every pixel warps under camera orbit. "
            "Use uniform 1.0x flow-matching loss across the full canvas, paired with the 5D camera_3d_vec "
            "(sin/cos azimuth, sin/cos elevation, log distance) and depth/3D-undertone conditioning."
        ),
    ),
    "optics_shift": MaskingSpec(
        split_name="optics_shift",
        task_group="lighting_style",
        description="Lighting, time-of-day, weather, color temperature, and atmospheric shifts with locked geometry.",
        masking_strategy="global_lighting_preserve_structure",
        mask_source="none_global",
        mask_dilation_frac=0.0,
        feather_px=0,
        loss_weight_inside=1.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=None,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Apply uniform 1.0x full-frame flow supervision with zero hard spatial mask; optionally "
            "pair with depth/edge structure consistency (rows are QC-gated on depth_corr_global >= 0.85) "
            "so scene geometry remains rock-steady while global illumination and atmosphere transform."
        ),
    ),
    "style_medium": MaskingSpec(
        split_name="style_medium",
        task_group="lighting_style",
        description="9-axis rendering medium & aesthetic shifts (polymer claymation, cel anime, gouache, linocut, Tri-X B&W, wool felt, woodblock, papercut, etc.).",
        masking_strategy="global_style_structure_anchor",
        mask_source="none_global",
        mask_dilation_frac=0.0,
        feather_px=0,
        loss_weight_inside=1.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=None,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Supervise uniformly (1.0x) across the entire canvas so medium texture, brushwork, and shading "
            "convert coherently everywhere. Anchor layout via source image + 3D depth undertone rather than "
            "spatial pixel locks."
        ),
    ),
    "style_material": MaskingSpec(
        split_name="style_material",
        task_group="lighting_style",
        description="Garment, fabric, surface finish, texture, and material/color changes on a specific object or subject.",
        masking_strategy="local_object_mask_soft_feather",
        mask_source="diff_bbox_feathered",
        mask_dilation_frac=0.08,
        feather_px=16,
        loss_weight_inside=2.0,
        loss_weight_outside=0.75,
        bg_stability_target_l1=0.035,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Build a soft edit mask from diff_bbox_xyxy_norm (or morphological-closed |dst - src| > 0.07), "
            "dilate by +8% and Gaussian-feather 16px at 1024px. Weight flow loss 2.0x inside the target "
            "material region and 0.75x outside to prevent unintended background color cast."
        ),
    ),
    "style_grooming": MaskingSpec(
        split_name="style_grooming",
        task_group="lighting_style",
        description="Portrait hair, beard, mustache, eyewear/glasses, makeup, and jewelry edits preserving identity.",
        masking_strategy="local_face_head_mask_preserve_id",
        mask_source="diff_bbox_feathered",
        mask_dilation_frac=0.08,
        feather_px=14,
        loss_weight_inside=2.5,
        loss_weight_outside=0.9,
        bg_stability_target_l1=0.030,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Construct a soft head/accessory mask from diff_bbox_xyxy_norm (+8% dilation, 14px feather at 1024px). "
            "Supervise 2.5x inside the grooming zone and 0.9x outside so clothing, posture, background, and "
            "non-edited facial structure stay tightly locked."
        ),
    ),
    "spatial_remove": MaskingSpec(
        split_name="spatial_remove",
        task_group="spatial_object",
        description="Clean object, prop, or clutter removal with physically plausible background inpainting.",
        masking_strategy="dilated_object_removal_mask",
        mask_source="diff_bbox_feathered",
        mask_dilation_frac=0.10,
        feather_px=16,
        loss_weight_inside=3.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=0.030,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Start from diff_bbox_xyxy_norm (or thresholded |dst - src| > 0.08 with morphological close) to cover "
            "both the removed object and its cast shadow, dilate +10%, feather 16px at 1024px. Supervise 3.0x inside "
            "the removal footprint (strong clean-inpaint gradient) and 1.0x strict preservation outside."
        ),
    ),
    "spatial_add": MaskingSpec(
        split_name="spatial_add",
        task_group="spatial_object",
        description="Inserting new grounded subjects or objects with matching scene lighting, occlusion, and cast shadows.",
        masking_strategy="dilated_insertion_and_shadow_mask",
        mask_source="diff_bbox_dilated_shadow",
        mask_dilation_frac=0.15,
        feather_px=20,
        loss_weight_inside=2.5,
        loss_weight_outside=0.9,
        bg_stability_target_l1=0.032,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Dilate diff_bbox_xyxy_norm by +15% (biased slightly downward for contact shadow & reflection halo) "
            "with 20px Gaussian feather at 1024px. Supervise 2.5x inside the insertion+shadow footprint and 0.9x outside "
            "so inserted objects integrate naturally without disturbing the rest of the frame."
        ),
    ),
    "spatial_swap": MaskingSpec(
        split_name="spatial_swap",
        task_group="spatial_object",
        description="In-place entity replacement swapping one object or subject for another.",
        masking_strategy="soft_entity_replacement_mask",
        mask_source="diff_bbox_feathered",
        mask_dilation_frac=0.10,
        feather_px=16,
        loss_weight_inside=2.5,
        loss_weight_outside=0.9,
        bg_stability_target_l1=0.032,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Take the union footprint from diff_bbox_xyxy_norm (+10% dilation, 16px feather at 1024px) covering both "
            "the outgoing and incoming silhouettes. Supervise 2.5x inside the swap footprint and 0.9x outside."
        ),
    ),
    "mobility_3d": MaskingSpec(
        split_name="mobility_3d",
        task_group="geometry_3d",
        description="Articulated body pose, limb motion, head turn, or 3D object repositioning within a locked environment.",
        masking_strategy="articulated_subject_union_mask",
        mask_source="union_src_dst_silhouette",
        mask_dilation_frac=0.12,
        feather_px=20,
        loss_weight_inside=2.0,
        loss_weight_outside=0.95,
        bg_stability_target_l1=0.035,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Compute the union mask covering both source and destination poses from diff_bbox_xyxy_norm "
            "(or foreground segmentation union, +12% dilation, 20px feather). Weight 2.0x inside the motion union "
            "so disoccluded background is cleanly inpainted while keeping static environment locked at 0.95x."
        ),
    ),
    "hand_repair": MaskingSpec(
        split_name="hand_repair",
        task_group="precision_anatomy_text",
        description="Counterfactual malformed-hand -> anatomically accurate 5-finger hand repair (repair_to_base & forward).",
        masking_strategy="tight_hand_roi_high_weight_mask",
        mask_source="tight_roi_high_res",
        mask_dilation_frac=0.08,
        feather_px=10,
        loss_weight_inside=4.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=0.020,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Extract a tight hand ROI mask from diff_bbox_xyxy_norm (+8% dilation, 10px feather at 1024px) and "
            "apply high localized supervision (4.0x inside ROI, 1.0x lock outside). Keep background drift strictly "
            "penalized (target bg L1 <= 0.020) so only fingers, knuckles, and held prop contact change."
        ),
    ),
    "face_swap": MaskingSpec(
        split_name="face_swap",
        task_group="precision_anatomy_text",
        description="Identity / facial feature replacement preserving head pose, lighting, hair boundary, and scene.",
        masking_strategy="feathered_face_oval_mask",
        mask_source="tight_roi_high_res",
        mask_dilation_frac=0.08,
        feather_px=16,
        loss_weight_inside=3.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=0.022,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Apply an oval/soft-feathered mask around diff_bbox_xyxy_norm (+8% dilation, 16px feather at 1024px) "
            "with 3.0x loss inside the face/head region and 1.0x strict preservation across torso and background."
        ),
    ),
    "object_align": MaskingSpec(
        split_name="object_align",
        task_group="precision_anatomy_text",
        description="Spatial straightening, centering, spacing, and tidy alignment of objects on surfaces or scenes.",
        masking_strategy="local_workspace_region_mask",
        mask_source="union_src_dst_silhouette",
        mask_dilation_frac=0.10,
        feather_px=14,
        loss_weight_inside=2.5,
        loss_weight_outside=0.95,
        bg_stability_target_l1=0.028,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Mask the union of pre-alignment and post-alignment object footprints via diff_bbox_xyxy_norm "
            "(+10% dilation, 14px feather). Weight 2.5x inside the workspace region and 0.95x outside."
        ),
    ),
    "occlusion_flip": MaskingSpec(
        split_name="occlusion_flip",
        task_group="precision_anatomy_text",
        description="Foreground/background depth-order swap moving one entity cleanly behind or in front of another.",
        masking_strategy="depth_overlap_zone_mask",
        mask_source="union_src_dst_silhouette",
        mask_dilation_frac=0.10,
        feather_px=12,
        loss_weight_inside=3.0,
        loss_weight_outside=0.9,
        bg_stability_target_l1=0.028,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Focus mask on the two interacting subjects and their depth-overlap zone (diff_bbox_xyxy_norm +10%, "
            "12px feather). Pair 3.0x inside-mask flow loss with 3D depth-undertone supervision so occlusion boundaries "
            "invert cleanly without ghosting."
        ),
    ),
    "grounding_physics": MaskingSpec(
        split_name="grounding_physics",
        task_group="precision_anatomy_text",
        description="Fixing floating/ungrounded objects by anchoring contact points, gravity, reflections, and cast shadows.",
        masking_strategy="contact_surface_and_shadow_mask",
        mask_source="diff_bbox_dilated_shadow",
        mask_dilation_frac=0.15,
        feather_px=16,
        loss_weight_inside=3.0,
        loss_weight_outside=0.95,
        bg_stability_target_l1=0.028,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Dilate diff_bbox_xyxy_norm by +15% downward to cover both the object and its receiving contact surface "
            "+ cast shadow (16px feather). Supervise 3.0x inside the contact+shadow zone and 0.95x outside."
        ),
    ),
    "horizon_align": MaskingSpec(
        split_name="horizon_align",
        task_group="geometry_3d",
        description="Camera roll correction and horizon-level geometric straightening.",
        masking_strategy="global_affine_rectification",
        mask_source="none_global",
        mask_dilation_frac=0.0,
        feather_px=0,
        loss_weight_inside=1.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=None,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Full-frame rotation/rectification touches every pixel; apply uniform 1.0x global loss with zero "
            "static background mask (corner border synthesis is part of the target)."
        ),
    ),
    "text_edit": MaskingSpec(
        split_name="text_edit",
        task_group="precision_anatomy_text",
        description="Editing, replacing, or correcting rendered signage, poster headlines, or label typography in-scene.",
        masking_strategy="tight_text_box_high_weight_mask",
        mask_source="tight_roi_high_res",
        mask_dilation_frac=0.06,
        feather_px=8,
        loss_weight_inside=4.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=0.020,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Use a tight text-region mask from diff_bbox_xyxy_norm (+6% dilation, crisp 8px feather at 1024px) "
            "with 4.0x flow loss inside the sign/label ROI and 1.0x preservation outside so surrounding geometry "
            "and surface texture remain intact while glyphs sharpen."
        ),
    ),
    "cross_facet_camera": MaskingSpec(
        split_name="cross_facet_camera",
        task_group="cross_facet",
        description="Multi-facet compositional transitions combining a camera orbit with lighting, style, or spatial edits.",
        masking_strategy="global_multi_facet_warp",
        mask_source="none_global",
        mask_dilation_frac=0.0,
        feather_px=0,
        loss_weight_inside=1.0,
        loss_weight_outside=1.0,
        bg_stability_target_l1=None,
        camera_3d_conditioned=True,
        suggested_masking_process=(
            "Uniform 1.0x global flow loss with 5D camera_3d_vec conditioning; because camera viewpoint changes "
            "simultaneously with attribute/spatial edits, do not enforce a static-background pixel mask."
        ),
    ),
    "cross_facet_general": MaskingSpec(
        split_name="cross_facet_general",
        task_group="cross_facet",
        description="Multi-facet compositional transitions combining non-camera ops (e.g. spatial + optics, style + optics).",
        masking_strategy="adaptive_diff_mask",
        mask_source="adaptive_diff_threshold",
        mask_dilation_frac=0.10,
        feather_px=16,
        loss_weight_inside=2.0,
        loss_weight_outside=0.85,
        bg_stability_target_l1=None,
        camera_3d_conditioned=False,
        suggested_masking_process=(
            "Switch dynamically by diff_area_frac: when diff_area_frac < 0.35 (two localized edits), apply a "
            "feathered diff_bbox_xyxy_norm mask (+10%, 16px feather, 2.0x inside / 0.85x outside); when "
            "diff_area_frac >= 0.35 (includes global optics or medium transfer), fall back to uniform 1.0x global loss."
        ),
    ),
}

SYNTH_EDIT_SPLIT_ORDER: Tuple[str, ...] = tuple(MASKING_SPECS_BY_SPLIT.keys())

_GROOMING_KEYWORDS = (
    "beard", "mustache", "moustache", "facial hair", "stubble", "goatee",
    "glasses", "eyewear", "spectacles", "sunglasses",
    "hair", "hairstyle", "makeup", "lipstick", "eyeshadow", "jewelry", "earring", "necklace", "eye color",
)
_STYLE_MEDIUM_KEYWORDS = (
    "claymation", "polymer clay", "needle-felted", "felted wool", "papercut", "paper craft",
    "cel-shaded anime", "theatrical 2d anime", "storybook gouache", "ukiyo-e", "woodblock",
    "tri-x", "monochrome", "black-and-white", "linocut", "stained glass", "porcelain",
    "watercolor", "oil painting", "pixel art", "isometric diorama", "origami", "embroidery",
)


def route_synth_edit_split(row: Dict[str, Any]) -> str:
    """Deterministically assign any clean edit pair row to its canonical `SynthEdit` task split."""
    d = str(row.get("direction") or "forward").strip().lower()
    op = str(row.get("op_type") or "style_spectrum").strip().lower()
    if d == "cross_facet" or "->" in op:
        return "cross_facet_camera" if bool(row.get("is_camera_orbit", False)) or "camera_angle" in op else "cross_facet_general"
    if op in (
        "camera_angle", "spatial_remove", "spatial_add", "spatial_swap", "mobility_3d",
        "hand_repair", "face_swap", "object_align", "occlusion_flip",
        "grounding_physics", "horizon_align", "text_edit",
    ):
        return op
    pid = str(row.get("pair_id") or "").lower()
    txt = f"{row.get('instruction', '')} {row.get('plain_english_primary', '')} {row.get('booru_tags_str', '')}".lower()
    if "wave5_style9" in pid or "star_style9" in pid or "s9_" in pid or "t2_feel_" in pid or any(kw in txt for kw in _STYLE_MEDIUM_KEYWORDS):
        return "style_medium"
    if op == "style_spectrum":
        if any(kw in txt for kw in _GROOMING_KEYWORDS):
            return "style_grooming"
        return "style_material"
    if op == "optics_shift":
        return "optics_shift"
    return "style_material"


# ---------------------------------------------------------------------------
# SynthImage Split Registry (Grandfathered + Translated + Simple-Prompt T2I)
# ---------------------------------------------------------------------------

SYNTH_IMAGE_SPLIT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "edit_bases_scenedoc_qwen": {
        "split_group": "scenedoc_grandfathered",
        "origin_dataset": "relational_edit_v1_synthetic_bases",
        "prompt_type": "scenedoc",
        "generator_model": "Qwen/Qwen-Image / Qwen/Qwen-Image-2512 (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered synthetic Qwen-Image / Qwen-Image-2512 SceneDoc base scenes from Waves 1-6, 8, and 9 (strictly zero real photos).",
    },
    "v11_stilllife": {
        "split_group": "scenedoc_grandfathered",
        "origin_dataset": "apache_v11_stilllife",
        "prompt_type": "scenedoc",
        "generator_model": "Qwen/Qwen-Image-2512 (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Chicken-Run v1.1 high-detail still-life, studio craft, and material-optics SceneDoc T2I renders.",
    },
    "v11_anime_storybook": {
        "split_group": "scenedoc_grandfathered",
        "origin_dataset": "apache_v11_anime_storybook",
        "prompt_type": "scenedoc",
        "generator_model": "Qwen/Qwen-Image-2512 (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Chicken-Run v1.1 cel anime, gouache storybook, claymation, and illustrated SceneDoc T2I renders.",
    },
    "v11_hands_anatomy": {
        "split_group": "scenedoc_grandfathered",
        "origin_dataset": "apache_v11_hands_anatomy",
        "prompt_type": "scenedoc",
        "generator_model": "Qwen/Qwen-Image-2512 (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Chicken-Run v1.1 clean 5-finger hand-craft, holding, and articulated action SceneDoc T2I renders.",
    },
    "v11_diverse_portraits": {
        "split_group": "scenedoc_grandfathered",
        "origin_dataset": "apache_v11_diverse_portraits",
        "prompt_type": "scenedoc",
        "generator_model": "Qwen/Qwen-Image-2512 (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Chicken-Run v1.1 adult diverse portrait, expression, and lighting SceneDoc T2I renders.",
    },
    "wave_c_z_anime_distill8": {
        "split_group": "z_image_anime_cartoon",
        "origin_dataset": "z_anime_distill8_v2",
        "prompt_type": "booru_plus_english",
        "generator_model": "SeeSee21/Z-Anime (Apache-2.0; synthesized images only, no weights packed)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Wave C multi-aspect 1024px anime scenes generated with Z-Anime Distill-8 + Lucia 9B SceneDocs.",
    },
    "wave_c_z_anime_clear": {
        "split_group": "z_image_anime_cartoon",
        "origin_dataset": "z_anime_clear_v2",
        "prompt_type": "booru_plus_english",
        "generator_model": "easygoing0114/Z-Image_clear_anime (Apache-2.0; synthesized images only, no ESRGAN, no weights packed)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Wave C crisp multi-aspect 1024px anime scenes generated with Z-Image Clear Anime + Lucia 9B SceneDocs.",
    },
    "wave_c_z_cartoon_saturday": {
        "split_group": "z_image_anime_cartoon",
        "origin_dataset": "z_cartoon_saturday_v2",
        "prompt_type": "scenedoc",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo + renderartist/Saturday-Morning-Z-Image-Turbo (Apache-2.0; synthesized images only, no weights packed)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Wave C 1024px Western cel-animation / Saturday-morning cartoon scenes + Lucia 9B SceneDocs.",
    },
    "wave_d_z_text_scenes": {
        "split_group": "typography_synthetic",
        "origin_dataset": "z_text_scenes_v2",
        "prompt_type": "scenedoc",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Grandfathered Wave D OCR-verified in-scene typography, storefronts, posters, book covers, and signage + verbatim Lucia 9B SceneDocs.",
    },
    "wave_d_synth_glyph_cards": {
        "split_group": "typography_synthetic",
        "origin_dataset": "synth_glyph_cards_v2",
        "prompt_type": "programmatic_glyph",
        "generator_model": "Programmatic PIL + SIL OFL Open-Source Fonts (Apache-2.0 / OFL)",
        "caption_model": "Deterministic SceneDoc generator (verbatim text-verified)",
        "translation_source_dataset": "",
        "description": "Grandfathered Wave D clean programmatic typography cards across 10 graphic layouts for glyph fidelity.",
    },
    "scenedoc_translated_w7_replacement": {
        "split_group": "scenedoc_translated",
        "origin_dataset": "scenedoc_translated_w7_replacement",
        "prompt_type": "scenedoc_translated",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo / Qwen/Qwen-Image-2512 (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "Wave 7 quarantined OmniEdit non-style & Flickr2K Lucia 9B SceneDocs (scrubbed text concepts only; ZERO source pixels, ZERO CosXL-Edit)",
        "description": "Direct pure-Apache synthetic replacement images for the 799 quarantined Wave 7 bases, re-synthesized from scrubbed Lucia 9B SceneDocs with zero source pixels.",
    },
    "scenedoc_translated_omniedit": {
        "split_group": "scenedoc_translated",
        "origin_dataset": "scenedoc_translated_omniedit",
        "prompt_type": "scenedoc_translated",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "TIGER-Lab/OmniEdit-Filtered-1.2M non-style partitions (scrubbed Lucia 9B text concepts only; ZERO source pixels, strictly ZERO CosXL-Edit style shards)",
        "description": "SceneDoc-translated Apache-grade synthetic re-renders of scrubbed non-style OmniEdit scene concepts (zero source pixels).",
    },
    "scenedoc_translated_flickr2k": {
        "split_group": "scenedoc_translated",
        "origin_dataset": "scenedoc_translated_flickr2k",
        "prompt_type": "scenedoc_translated",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "yangtao9009/Flickr2K (scrubbed Lucia 9B text concepts only; ZERO source pixels)",
        "description": "SceneDoc-translated Apache-grade synthetic re-renders of scrubbed Flickr2K scenic & photographic concepts (zero source pixels).",
    },
    "scenedoc_translated_docci": {
        "split_group": "scenedoc_translated",
        "origin_dataset": "scenedoc_translated_docci",
        "prompt_type": "scenedoc_translated",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "google/docci (scrubbed Lucia 9B text concepts only; ZERO source pixels)",
        "description": "SceneDoc-translated Apache-grade synthetic re-renders of scrubbed DOCCI spatial-reasoning scene concepts (zero source pixels).",
    },
    "scenedoc_translated_coco2017": {
        "split_group": "scenedoc_translated",
        "origin_dataset": "scenedoc_translated_coco2017",
        "prompt_type": "scenedoc_translated",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "COCO 2017 Lucia 9B SceneDocs (scrubbed text concepts only; ZERO COCO/Flickr source pixels; native 1024px multi-aspect alternative to COCO)",
        "description": "Full high-resolution (1024px multi-aspect) Apache-2.0 synthetic COCO alternative synthesized strictly from scrubbed Lucia 9B SceneDocs with zero COCO/Flickr pixels, preserving COCO's train/val split discipline.",
    },
    "simple_prompt_t2i_v1": {
        "split_group": "simple_prompt_t2i",
        "origin_dataset": "simple_prompt_t2i_v1",
        "prompt_type": "simple_prompt",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo (Apache-2.0; synthesized images only)",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "description": "Brand-new Apache-2.0 T2I images generated directly from concise, natural simple user prompts, paired with grounded Lucia 9B SceneDocs.",
    },
}


# ---------------------------------------------------------------------------
# Strict SceneDoc Translation Sanitizer (Zero Source Pixels, Zero CosXL, Zero IP/Brands)
# ---------------------------------------------------------------------------

_FORBIDDEN_TRANSLATION_ORIGINS_RE = re.compile(
    r"(cosxl|omniedit_style_|oestyle_|style_cartoon|style_anime)",
    re.IGNORECASE,
)

_SAFETY_BLOCK_RE = re.compile(
    r"\b(child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"school uniform|kindergarten|newborn|youth|minor|minors|adolescent|loli|shota|"
    r"nude|naked|lingerie|bikini|underwear|bra|panties|nsfw|erotic|topless|genitals|"
    r"blood|gore|corpse|violence|weaponized)\b",
    re.IGNORECASE,
)

_IP_BRAND_WATERMARK_RE = re.compile(
    r"\b(disney|pixar|ghibli|miyazaki|simpsons|pokemon|pikachu|mario|nintendo|zelda|marvel|"
    r"dc comics|batman|superman|spider-?man|star wars|harry potter|lego|barbie|hello kitty|"
    r"coca-?cola|pepsi|starbucks|mcdonald'?s|nike|adidas|gucci|louis vuitton|chanel|prada|"
    r"apple logo|iphone|macbook|google|microsoft|tesla|ferrari|lamborghini|porsche|bmw|mercedes|"
    r"rolex|getty|shutterstock|istock|alamy|depositphotos|dreamstime|watermark|copyright|"
    r"greg rutkowski|artgerm|alphonse mucha|banksy|warhol|picasso|van gogh|monet|rembrandt|"
    r"celebrity|donald trump|joe biden|barack obama|elon musk|taylor swift)\b",
    re.IGNORECASE,
)

_LOW_VALUE_OR_PII_DOC_RE = re.compile(
    r"\b(medical\s+report|mri\s+scan|an\s+mri|x-?ray|radiograph|ct\s+scan|ultrasound|"
    r"patient\s+[A-Z][a-z]+|clinical\s+chart|lab\s+report|prescription\s+label|"
    r"passport|driver'?s\s+license|birth\s+certificate|social\s+security|"
    r"screenshot\s+of|spreadsheet|invoice\s+document|tax\s+form)\b",
    re.IGNORECASE,
)

_SECTION_TAG_RE = re.compile(r"^\s*\[([A-Z0-9_ -]+)\]\s*(.*)$")


def parse_scenedoc_sections(scenedoc: str) -> Dict[str, str]:
    """Extract clean section text map from a Lucia 9B SceneDoc (`SEE`, `PLACE`, `HOLD`, `LIGHT`, `FEEL`, etc.)."""
    sections: Dict[str, List[str]] = {}
    cur = "BODY"
    for raw_line in str(scenedoc or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SECTION_TAG_RE.match(line)
        if m:
            cur = m.group(1).strip().upper()
            rest = m.group(2).strip()
            sections.setdefault(cur, [])
            if rest:
                sections[cur].append(rest)
        else:
            # Handle `SEE: ...` or `LIGHT: ...` header forms too
            if ":" in line:
                head, tail = line.split(":", 1)
                h_clean = head.strip().upper()
                if h_clean in ("SEE", "NAME", "RELATE", "PLACE", "HOLD", "LIGHT", "FEEL", "SUBJECT", "SCENE", "STYLE", "CAMERA", "COMPOSITION", "MOOD", "TAGS"):
                    cur = h_clean
                    sections.setdefault(cur, [])
                    if tail.strip():
                        sections[cur].append(tail.strip())
                    continue
            sections.setdefault(cur, []).append(line)
    return {k: " ".join(v).strip() for k, v in sections.items() if v}


def _clean_concept_text(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    # Strip quoted proper-noun signs / watermarks / meta-captions
    s = re.sub(r"\b(?:photograph|image|picture)\s+(?:by|courtesy of|credit)\s+[^.,;]+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:watermark|stock photo|copyright notice)\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;")
    return s


def sanitize_scenedoc_for_translation(
    *,
    scenedoc: str,
    source_dataset: str,
    source_id: str = "",
    plain_prompt: str = "",
    max_gen_chars: int = 620,
    max_simple_chars: int = 180,
) -> Optional[Dict[str, str]]:
    """Sanitize a Lucia 9B SceneDoc into a clean, zero-IP, zero-source-pixel generation prompt + simple prompt.

    Returns `None` if the row fails safety/IP/CosXL checks or lacks usable visual content.
    Raises `ValueError` immediately if a `CosXL-Edit` / `omniedit_style_*` source is passed.
    """
    origin_blob = f"{source_dataset} {source_id}"
    if _FORBIDDEN_TRANSLATION_ORIGINS_RE.search(origin_blob):
        raise ValueError(
            f"HARD REFUSAL: CosXL-Edit / omniedit_style origin ({origin_blob!r}) must NEVER be translated "
            "due to contractual cosxl-nc-community output restrictions."
        )

    raw_blob = f"{scenedoc or ''} {plain_prompt or ''}"
    if _SAFETY_BLOCK_RE.search(raw_blob):
        return None
    if _IP_BRAND_WATERMARK_RE.search(raw_blob):
        return None
    if _LOW_VALUE_OR_PII_DOC_RE.search(raw_blob):
        return None

    secs = parse_scenedoc_sections(scenedoc)
    see = _clean_concept_text(secs.get("SEE") or secs.get("SUBJECT") or plain_prompt)
    name = _clean_concept_text(secs.get("NAME") or "")
    relate = _clean_concept_text(secs.get("RELATE") or "")
    place = _clean_concept_text(secs.get("PLACE") or secs.get("SCENE") or secs.get("COMPOSITION") or "")
    hold = _clean_concept_text(secs.get("HOLD") or "")
    light = _clean_concept_text(secs.get("LIGHT") or "")
    feel = _clean_concept_text(secs.get("FEEL") or secs.get("STYLE") or secs.get("MOOD") or "")

    # Fallback to body if SceneDoc uses flat prose without explicit section headers
    if not see:
        see = _clean_concept_text(secs.get("BODY") or plain_prompt)
    if len(see) < 24 and name:
        see = name
    if len(see) < 20:
        return None

    parts: List[str] = [see.rstrip(".") + "."]
    if name and name.lower() != see.lower():
        parts.append(name.rstrip(".") + ".")
    if relate:
        parts.append(relate.rstrip(".") + ".")
    if place:
        parts.append(place.rstrip(".") + ".")
    if hold:
        parts.append(hold.rstrip(".") + ".")
    if light:
        parts.append(light.rstrip(".") + ".")
    if feel:
        parts.append(feel.rstrip(".") + ".")

    gen_prompt = " ".join(parts)
    if len(gen_prompt) > max_gen_chars:
        cut = gen_prompt[:max_gen_chars]
        last_dot = cut.rfind(".")
        gen_prompt = cut[: last_dot + 1].strip() if last_dot > max_gen_chars // 2 else cut.rsplit(" ", 1)[0].strip() + "."

    # Derive a concise natural simple_prompt (first 1-2 sentences of SEE + optional LIGHT/FEEL cue)
    first_sent = see.split(".")[0].strip()
    if light and len(first_sent) + len(light.split(".")[0]) + 4 <= max_simple_chars:
        simple = f"{first_sent}, {light.split('.')[0].strip().lower()}."
    else:
        simple = first_sent.rstrip(".") + "."
    if len(simple) > max_simple_chars:
        simple = simple[:max_simple_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."

    # Final post-clean safety & IP gate
    final_blob = f"{gen_prompt} {simple}"
    if _SAFETY_BLOCK_RE.search(final_blob) or _IP_BRAND_WATERMARK_RE.search(final_blob):
        return None

    return {
        "generation_prompt": gen_prompt,
        "simple_prompt": simple,
    }


# ---------------------------------------------------------------------------
# Simple-Prompt T2I Bank (`simple_prompt_t2i_v1`) — Concise Natural User Prompts
# ---------------------------------------------------------------------------

_SIMPLE_DOMAINS: Dict[str, Dict[str, Sequence[str]]] = {
    "everyday_photo": {
        "subjects": (
            "a golden retriever resting by a sunlit café window",
            "a red vintage bicycle leaning against a weathered brick wall",
            "a ceramic pour-over coffee dripper steaming on a wooden counter",
            "an orange tabby cat curled up on a knit wool blanket",
            "a stack of worn hardcover books beside brass spectacles",
            "fresh sourdough bread and butter on a linen kitchen table",
            "a rain-beaded greenhouse filled with terracotta potted ferns",
            "a yellow commuter tram crossing a wet cobblestone street",
            "a wooden rowboat tied to a misty lake dock",
            "a craftsman's workbench neatly arranged with hand planes and wood shavings",
            "a brass telescope aimed toward a balcony horizon",
            "a bouquet of wildflowers in a clear ribbed glass vase",
            "an adult baker dusting flour onto artisan pastry dough",
            "an adult florist trimming eucalyptus stems at a wooden counter",
            "an adult ceramicist shaping wet stoneware clay on a pottery wheel",
            "an adult botanist inspecting green leaves with a brass loupe",
            "a weathered red barn standing beside tall golden meadow grass",
            "a bowl of steaming ramen with soft-boiled egg and scallions",
            "two enameled camp mugs next to a glowing iron lantern",
            "a vintage film camera resting on a folded canvas map",
        ),
        "settings": (
            "in soft morning window light",
            "during golden hour with long warm shadows",
            "under overcast rainy afternoon light",
            "in cozy warm evening tungsten glow",
            "at crisp blue-hour twilight",
            "with dappled sunlight filtering through leaves",
            "in clean natural studio daylight",
            "under misty dawn light",
        ),
        "cameras": (
            "35mm candid photograph",
            "50mm natural depth of field photo",
            "85mm crisp editorial photograph",
            "close-up documentary photo",
            "wide-angle architectural photograph",
        ),
    },
    "animals_nature": {
        "subjects": (
            "a red fox standing alert in fresh autumn frost",
            "a great horned owl perched on a mossy pine branch",
            "a pair of koi fish gliding through clear emerald pond water",
            "a woolly highland cow grazing in misty green hills",
            "a sea otter floating calmly in rippling kelp water",
            "a hummingbird hovering beside bright coral blossoms",
            "a white arctic hare sitting on wind-sculpted snow",
            "a monarch butterfly resting on dew-covered lavender",
            "a brown bear cub's adult mother salmon-fishing in a rocky river",
            "a sleek black border collie waiting on a stone trail",
            "a calico cat watching raindrops slide down a windowpane",
            "a tufted puffin perched on a dark basalt sea cliff",
            "a green tree frog clinging to a wet broad tropical leaf",
            "a herd of wild horses trotting across dusty sunlit plains",
            "a majestic stag silhouetted against foggy pine ridges",
        ),
        "settings": (
            "at sunrise with low valley mist",
            "in crisp midday alpine sunlight",
            "under moody storm-clearing sky",
            "in warm late-afternoon rim light",
            "after gentle rain with wet glistening textures",
        ),
        "cameras": (
            "telephoto wildlife photograph",
            "natural macro nature photo",
            "sharp National-style outdoor photograph",
            "eye-level candid wildlife shot",
        ),
    },
    "claymation_3d_craft": {
        "subjects": (
            "a tiny polymer clay bakery storefront with miniature croissants",
            "a handcrafted clay fox conductor driving a cheerful green toy bus",
            "a needle-felted wool hedgehog holding an acorn lantern",
            "an isometric 3D diorama of a cozy rooftop greenhouse",
            "a miniature painted wooden lighthouse on sculpted clay waves",
            "a whimsical claymation kitchen with copper pots and bubbling soup",
            "a stylized 3D toy workshop filled with painted gears and wooden trains",
            "a layered papercut shadowbox of a moonlit pine forest and cabin",
            "a stop-motion clay badger reading a tiny book in an armchair",
            "an isometric voxel-inspired seaside harbor with tiny sailboats",
            "a glazed ceramic miniature ramen stall glowing warmly at night",
            "a carved wooden mechanical owl perched on a brass clock stand",
            "a felt and wire diorama of a snowy mountain train station",
            "a playful claymation market cart piled with colorful fruit",
            "a 3D cutaway render of a sunlit artist loft with easel and plants",
        ),
        "settings": (
            "with soft tabletop macro studio lighting",
            "illuminated by tiny warm miniature practical lamps",
            "with shallow tilt-shift depth of field",
            "lit by crisp directional key light and soft bounce fill",
            "against a gentle twilight gradient backdrop",
        ),
        "cameras": (
            "stop-motion miniature photograph",
            "clean 3D studio render",
            "macro tabletop craft photo",
            "isometric three-quarter view render",
        ),
    },
    "illustration_anime_cartoon": {
        "subjects": (
            "a cel-shaded anime traveler holding a brass lantern on a misty stone bridge",
            "a storybook gouache cottage nestled beside glowing autumn maples",
            "a cheerful cartoon yellow bus packed with waving animal friends driving down a winding coast road",
            "a retro ligne-claire comic book street corner with flower boxes, striped awnings, and parked bicycles",
            "a crisp anime observatory dome overlooking a starry turquoise sea",
            "a watercolor and ink harbor town with terraced pastel houses",
            "an expressive cartoon chef juggling copper skillets in a lively kitchen",
            "a bold woodblock-style mountain waterfall framed by red maple branches",
            "an adult anime alchemist sorting glowing glass vials on a wooden desk",
            "a painterly storybook library with tall arched windows and floating dust motes",
            "a sleek cel-shaded mecha repair bay bathed in warm hangar light",
            "a stylized 2D animation courtyard with laundry lines fluttering in spring breeze",
            "a cozy illustrated train dining car passing snow-dusted pines",
            "an energetic cartoon skateboarding raccoon coasting down a sunny hill",
            "a serene anime tea pavilion surrounded by blooming wisteria",
        ),
        "settings": (
            "under warm sunset clouds",
            "during a crisp rainy evening with wet cobblestone reflections",
            "in bright clear spring afternoon light",
            "under cool silvery moonlight",
            "with vibrant golden morning sunbeams",
        ),
        "cameras": (
            "clean crisp illustration",
            "cinematic widescreen keyframe",
            "hand-painted storybook artwork",
            "theatrical 2D cel animation frame",
        ),
    },
    "architecture_vehicles_objects": {
        "subjects": (
            "a minimalist concrete courtyard house with a calm reflecting pool",
            "a classic dark-green steam locomotive resting at a stone platform",
            "a brushed-steel espresso machine beside white porcelain cups",
            "a sunlit glass conservatory dome with spiral iron staircases",
            "a vintage cream camper van parked overlooking dramatic coastal cliffs",
            "a brass astrolabe and leather compass on dark walnut wood",
            "a geometric sunlit staircase casting sharp diagonal shadows",
            "a sleek wooden sailboat heeled gently across deep blue water",
            "a polished stainless-steel vintage tram car resting beside an arched stone arcade at twilight",
            "a detailed mechanical wristwatch resting on slate stone",
            "a quiet Nordic timber cabin glowing warmly in fresh winter snow",
            "a suspension bridge towers emerging through thick golden coastal fog",
            "a neatly arranged flat-lay of fountain pens, ink bottles, and cream notebook",
            "a terracotta Moroccan courtyard fountain surrounded by tiled arches",
            "a yellow vintage seaplane moored beside a quiet pine island",
        ),
        "settings": (
            "in sharp golden-hour side light",
            "under dramatic moody dusk clouds",
            "in clean crisp daylight with crisp shadows",
            "in atmospheric morning mist",
            "under warm interior accent lighting",
        ),
        "cameras": (
            "editorial architectural photograph",
            "clean commercial product photo",
            "wide scenic 35mm photograph",
            "crisp studio detail shot",
        ),
    },
}

_SIMPLE_ASPECTS: Tuple[Tuple[str, int, int], ...] = (
    ("1:1", 1024, 1024),
    ("4:3", 1152, 896),
    ("3:4", 896, 1152),
    ("16:9", 1280, 768),
    ("9:16", 768, 1280),
)


_SIMPLE_DOMAINS_WAVE2: Dict[str, Dict[str, Sequence[str]]] = {
    "everyday_photo": {
        "subjects": (
            "a cast-iron skillet sizzling with charred peppers and rosemary on a gas stove",
            "an adult potter's clay-dusted hands trimming a stoneware mug on a wooden bat",
            "two ceramic bowls of homemade berry compote and thick yogurt on a sunny pine table",
            "an adult violinist tuning a varnished wooden violin beside tall arched windows",
            "a rainy city crosswalk reflecting amber headlights and red tail lights on wet asphalt",
            "a cozy reading nook with a mustard velvet armchair, floor lamp, and wool throw",
            "an adult cyclist adjusting a steel-frame road bike on a cobblestone alley",
            "a rustic wooden cutting board piled with heirloom tomatoes, basil, and olive oil",
            "an adult carpenter measuring dovetail joints with a brass try-square in a sunlit workshop",
            "a misty outdoor farmers market table overflowing with woven baskets of peaches and figs",
            "a glowing campfire surrounded by river stones beneath a deep starry twilight sky",
            "an adult chef plating seared scallops with herbs in a warm stainless kitchen",
            "a vintage dark-leather satchel resting on a worn oak bench in a quiet hallway",
            "a rain-streaked train window overlooking rolling emerald hills at dusk",
            "an adult runner striding along a wet seaside boardwalk at golden sunrise",
            "a stoneware teapot pouring amber oolong tea into two hand-thrown cups",
            "a sunlit laundry courtyard with crisp white linen sheets billowing in a coastal breeze",
            "an adult gardener harvesting purple eggplants into a wire basket",
            "a cozy timber-framed living room with a crackling brick fireplace and stacked birch logs",
            "a wooden sailboat deck coiled with hemp ropes against sparkling turquoise water",
        ),
        "settings": (
            "in crisp directional morning light",
            "during rich golden-hour sunset glow",
            "under soft moody overcast rain light",
            "in warm candlelit evening ambience",
            "at deep blue-hour twilight with glowing window reflections",
            "with bright dappled afternoon sun through foliage",
        ),
        "cameras": (
            "35mm natural candid photograph",
            "50mm editorial lifestyle photo",
            "85mm shallow-depth-of-field documentary shot",
            "wide-angle environmental photograph",
        ),
    },
    "animals_nature": {
        "subjects": (
            "a snow leopard resting calmly atop a granite ridge overlooking misty peaks",
            "a pair of emperor penguins standing side by side on shimmering blue sea ice",
            "a golden-mantled ground squirrel perched on weathered alpine driftwood",
            "a vibrant blue kingfisher poised on a reed above still pond reflections",
            "a pod of dolphins leaping through sunlit silver ocean swells",
            "a sleek grey wolf trotting quietly across fresh powder snow in a spruce forest",
            "a spotted fawn's adult doe grazing peacefully in a wildflower meadow",
            "a giant sea turtle gliding gracefully over colorful sunlit coral heads",
            "a fluffy red panda curled along a moss-draped cedar branch",
            "a flock of white snow geese rising from a golden marsh at dawn",
            "a sunlit dragonfly clinging to a beaded blade of tall marsh grass",
            "an adult barn owl gliding low over frost-silvered pasture grass",
            "a pair of playful harbor seals sunning on wet dark coastal rocks",
            "a curious meerkat standing upright on red desert sandstone",
            "a wild mustang galloping across a shallow silver mountain stream",
        ),
        "settings": (
            "at crisp golden sunrise with drifting mist",
            "in clear bright mountain daylight",
            "under dramatic silver-edged storm clouds",
            "in warm backlit late-afternoon haze",
            "after a spring shower with glistening wet detail",
        ),
        "cameras": (
            "telephoto wildlife photograph",
            "macro natural history photo",
            "wide scenic nature documentary shot",
            "eye-level candid outdoor photograph",
        ),
    },
    "claymation_3d_craft": {
        "subjects": (
            "a miniature sculpted clay greenhouse packed with tiny potted cacti and watering cans",
            "a handcrafted wool-felt mouse baker pulling tiny golden loaves from a brick oven",
            "an isometric 3D diorama of a snowy alpine ski lodge with glowing amber windows",
            "a whimsical polymer-clay submarine floating among felt kelp and glass-bead bubbles",
            "a stop-motion miniature clockmaker's bench covered in tiny brass gears and springs",
            "a layered origami paper mountain range illuminated by warm concealed dusk light",
            "a carved basswood fox rowing a miniature cedar canoe across resin ripples",
            "a stylized 3D cutaway render of a cozy sunken pottery studio with kiln and shelves",
            "a miniature glazed ceramic noodle bowl house tucked beneath sculpted bonsai branches",
            "a needle-felted owl librarian perching beside stacks of tiny cloth-bound volumes",
            "an isometric miniature botanical conservatory with brass arches and tiny glass panes",
            "a handcrafted clay lantern festival boat drifting on painted turquoise waves",
            "a playful stop-motion frog gardener pushing a tiny terracotta wheelbarrow",
            "a miniature painted tin train crossing a carved stone viaduct over cotton clouds",
            "a 3D studio render of a whimsical glass terrarium filled with glowing moss and tiny mushrooms",
        ),
        "settings": (
            "under warm miniature practical tungsten lighting",
            "with crisp tabletop macro studio light and gentle bokeh",
            "lit by soft cool moonlit rim light and warm interior glow",
            "with bright clean daylight bounce fill",
            "against a deep atmospheric dusk studio backdrop",
        ),
        "cameras": (
            "stop-motion miniature macro photo",
            "clean 3D stylized diorama render",
            "isometric three-quarter craft photograph",
            "tilt-shift tabletop studio shot",
        ),
    },
    "illustration_anime_cartoon": {
        "subjects": (
            "a painterly anime astronomer adjusting a brass refractor on a cliffside terrace",
            "a storybook gouache fishing village clinging to misty emerald sea cliffs",
            "a cheerful cartoon fox violinist playing beside a cozy stone bridge at autumn dusk",
            "a crisp ligne-claire illustrated tramway gliding past terracotta roofs and cypress trees",
            "a serene cel-shaded bathhouse courtyard steaming softly beneath falling cherry petals",
            "a watercolor and ink mountain tea house perched beside a cascading silver waterfall",
            "an expressive cartoon otter captain steering a wooden tugboat through calm harbor fog",
            "a dramatic woodblock-inspired coastal wave curling beneath a bright harvest moon",
            "an adult anime botanist sketching rare glowing orchids inside a glass conservatory",
            "a whimsical storybook bakery kitchen floating in warm golden flour dust",
            "a sleek cel-shaded airship moored to a sunlit stone clocktower dock",
            "a cozy 2D animation courtyard with warm paper lanterns strung between timber balconies",
            "a vibrant illustrated street flower stall overflowing with sunflowers and hydrangeas",
            "a stylized gouache lighthouse beaming across indigo twilight swells",
            "a tranquil anime riverside path lined with weeping willows and moored wooden skiffs",
        ),
        "settings": (
            "under glowing coral and violet sunset clouds",
            "during a soft rain shower with mirror-like puddles",
            "in clear radiant spring morning sunbeams",
            "under cool luminous silver moonlight",
            "bathed in warm amber evening lantern light",
        ),
        "cameras": (
            "crisp theatrical 2D animation keyframe",
            "hand-painted storybook gouache illustration",
            "clean cel-shaded widescreen artwork",
            "rich watercolor and ink editorial illustration",
        ),
    },
    "architecture_vehicles_objects": {
        "subjects": (
            "a sweeping curved cedar pavilion cantilevered above a misty basalt canyon",
            "a restored emerald-green vintage coupe parked along a rain-slicked mountain pass",
            "a sculptural travertine spiral staircase bathed in warm diagonal skylight",
            "a sleek stainless-steel passenger ferry cutting cleanly across deep fjord waters",
            "a weathered stone Roman aqueduct spanning a sunlit olive valley",
            "a hand-forged Japanese carbon-steel chef knife resting on dark charred cedar",
            "a minimalist whitewashed Aegean windmill overlooking deep sapphire sea",
            "a gleaming copper alembic still arranged inside a sunlit botanical workshop",
            "a cantilevered glass mountain refuge glowing warmly against snowy twilight cliffs",
            "a classic mahogany speedboat moored beside a quiet timber boathouse",
            "a pair of brushed-brass binoculars and leather field journal on mossy granite",
            "a dramatic vaulted concrete train concourse filled with crisp shafts of morning sun",
            "a handcrafted acoustic guitar leaning beside a woven rug and sunlit window",
            "a vintage red double-decker tram curving through historic stone colonnades",
            "a sleek matte-black espresso grinder paired with ceramic vessels on honed marble",
        ),
        "settings": (
            "in crisp raking golden-hour sunlight",
            "under moody silver-blue twilight clouds",
            "in bright architectural daylight with sharp shadows",
            "wrapped in delicate atmospheric morning mist",
            "illuminated by warm architectural interior glow",
        ),
        "cameras": (
            "editorial architectural photograph",
            "clean studio commercial detail photo",
            "wide scenic 35mm documentary photograph",
            "crisp medium-format design shot",
        ),
    },
}

_SIMPLE_WAVE2_MODIFIERS: Tuple[str, ...] = (
    "with rich tactile surface detail",
    "framed cleanly with gentle foreground depth",
    "captured from a composed three-quarter perspective",
    "with balanced natural color and crisp focus",
)


def build_simple_prompt_bank(count: int = 2000, seed: int = 20261222) -> List[Dict[str, Any]]:
    """Deterministically build a diverse, de-duplicated bank of concise simple user prompts."""
    rng = random.Random(seed)
    all_candidates: List[Dict[str, Any]] = []
    for domain, pools in sorted(_SIMPLE_DOMAINS.items()):
        for subj in pools["subjects"]:
            for sett in pools["settings"]:
                for cam in pools["cameras"]:
                    simple = f"{cam} of {subj}, {sett}."
                    simple = simple[0].upper() + simple[1:]
                    if _SAFETY_BLOCK_RE.search(simple) or _IP_BRAND_WATERMARK_RE.search(simple):
                        continue
                    all_candidates.append({
                        "domain": domain,
                        "simple_prompt": simple,
                        "generation_prompt": simple,
                    })
    rng.shuffle(all_candidates)
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def _append_items(cands: Sequence[Dict[str, Any]]) -> None:
        for item in cands:
            key = item["simple_prompt"].lower()
            if key in seen:
                continue
            seen.add(key)
            idx = len(out)
            asp_name, w, h = _SIMPLE_ASPECTS[idx % len(_SIMPLE_ASPECTS)]
            h_hex = hashlib.sha256(f"simple_t2i_v1:{idx}:{key}".encode("utf-8")).hexdigest()[:12]
            out.append({
                "sample_id": f"synthimg_simple_v1_{idx:06d}_{h_hex}",
                "domain": item["domain"],
                "simple_prompt": item["simple_prompt"],
                "generation_prompt": item["generation_prompt"],
                "aspect": asp_name,
                "width": w,
                "height": h,
                "seed": (seed + idx * 7919) & 0x7FFFFFFF,
            })
            if len(out) >= count:
                return

    _append_items(all_candidates)

    if len(out) < count:
        rng2 = random.Random(seed + 9973)
        w2_candidates: List[Dict[str, Any]] = []
        for domain, pools in sorted(_SIMPLE_DOMAINS_WAVE2.items()):
            for subj in pools["subjects"]:
                for sett in pools["settings"]:
                    for cam in pools["cameras"]:
                        for mod in _SIMPLE_WAVE2_MODIFIERS:
                            simple = f"{cam} of {subj}, {sett}, {mod}."
                            simple = simple[0].upper() + simple[1:]
                            if _SAFETY_BLOCK_RE.search(simple) or _IP_BRAND_WATERMARK_RE.search(simple):
                                continue
                            w2_candidates.append({
                                "domain": domain,
                                "simple_prompt": simple,
                                "generation_prompt": simple,
                            })
        rng2.shuffle(w2_candidates)
        _append_items(w2_candidates)
    return out
