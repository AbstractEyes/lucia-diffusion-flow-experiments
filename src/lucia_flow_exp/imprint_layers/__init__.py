"""Reusable Qwen Image 2.1 layered imprint, feathered mask, and geometric depth toolkit."""

from .vocabulary import (
    ADULT_SUBJECT_CATALOG,
    BANNED_DIRECT_WORDS,
    OBJECT_PLACEMENT_SPECS,
    assert_safe_prompt,
    build_object_placement_prompt,
    build_pass1_subject_prompt,
    build_pass2_bg_edit_prompt,
    build_seam_harmonize_prompt,
    extract_safe_pose_cues,
    lint_prompt,
)
from .masks import (
    PoseGeometry,
    compute_mask_iou,
    extract_pose_geometry,
    feathered_composite,
    make_mask_forms,
    make_object_placement_mask,
    save_comfy_rgb_mask,
)
from .geometry_depth import (
    GEOMETRIC_ARCHETYPES,
    GeometricSceneResult,
    compose_fg_bg_depth,
    compute_depth_alignment_metrics,
    render_geometric_background,
)
from .layer_stack import ImprintLayer, LayerStack
from .comfy_graphs import (
    TURBO_SIGMAS_8STEP,
    build_bg_removal_graph,
    build_object_placement_edit_graph,
    build_pass1_t2i_fun_control_graph,
    build_pass2_masked_depth_edit_graph,
    build_seam_harmonize_graph,
)

__all__ = [
    "ADULT_SUBJECT_CATALOG",
    "BANNED_DIRECT_WORDS",
    "GEOMETRIC_ARCHETYPES",
    "GeometricSceneResult",
    "ImprintLayer",
    "LayerStack",
    "OBJECT_PLACEMENT_SPECS",
    "PoseGeometry",
    "TURBO_SIGMAS_8STEP",
    "assert_safe_prompt",
    "build_bg_removal_graph",
    "build_object_placement_edit_graph",
    "build_object_placement_prompt",
    "build_pass1_subject_prompt",
    "build_pass1_t2i_fun_control_graph",
    "build_pass2_bg_edit_prompt",
    "build_pass2_masked_depth_edit_graph",
    "build_seam_harmonize_graph",
    "build_seam_harmonize_prompt",
    "compose_fg_bg_depth",
    "compute_depth_alignment_metrics",
    "compute_mask_iou",
    "extract_pose_geometry",
    "extract_safe_pose_cues",
    "feathered_composite",
    "lint_prompt",
    "make_mask_forms",
    "make_object_placement_mask",
    "render_geometric_background",
    "save_comfy_rgb_mask",
]
