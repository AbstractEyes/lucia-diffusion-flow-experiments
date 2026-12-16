"""Unit tests for the Qwen Image 2.1 layered imprint, mask, geometric depth, and prompt safety system."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lucia_flow_exp.imprint_layers import (
    ADULT_SUBJECT_CATALOG,
    GEOMETRIC_ARCHETYPES,
    OBJECT_PLACEMENT_SPECS,
    ImprintLayer,
    LayerStack,
    assert_safe_prompt,
    build_bg_removal_graph,
    build_object_placement_edit_graph,
    build_object_placement_prompt,
    build_pass1_subject_prompt,
    build_pass1_t2i_fun_control_graph,
    build_pass2_bg_edit_prompt,
    build_pass2_masked_depth_edit_graph,
    build_seam_harmonize_graph,
    build_seam_harmonize_prompt,
    compose_fg_bg_depth,
    compute_depth_alignment_metrics,
    compute_mask_iou,
    extract_pose_geometry,
    extract_safe_pose_cues,
    feathered_composite,
    lint_prompt,
    make_mask_forms,
    make_object_placement_mask,
    render_geometric_background,
    save_comfy_rgb_mask,
)


def test_vocabulary_linter_catches_all_banned_words() -> None:
    for bad_text in [
        "portrait of a girl standing",
        "a young boy in a room",
        "1girl, solo, standing",
        "school uniform in classroom",
        "teenager smiling",
        "plastic mannequin standing",
        "nude figure",
    ]:
        found = lint_prompt(bad_text)
        assert len(found) > 0, f"Expected violation for: {bad_text}"
        with pytest.raises(ValueError):
            assert_safe_prompt(bad_text)

    # Compounds like cowboy hat should not trigger direct 'boy' ban
    assert lint_prompt("a 30-year-old adult woman wearing a denim jacket and cowboy boots") == []


def test_all_catalog_and_generated_prompts_pass_safety_linter() -> None:
    assert len(ADULT_SUBJECT_CATALOG) >= 25
    for subj in ADULT_SUBJECT_CATALOG:
        assert subj.age >= 25
        p1_rgba = build_pass1_subject_prompt(subj, "standing upright, full-length body", transparent_rgba=True)
        p1_rgb = build_pass1_subject_prompt(subj, "standing upright, full-length body", transparent_rgba=False)
        assert "alpha channel" in p1_rgba
        assert lint_prompt(p1_rgba) == []
        assert lint_prompt(p1_rgb) == []

    for arch in GEOMETRIC_ARCHETYPES:
        res = render_geometric_background(128, 128, arch.name)
        ep, cap = build_pass2_bg_edit_prompt(
            ADULT_SUBJECT_CATALOG[0], "standing upright", res.scene_description, res.camera_angle_desc
        )
        assert "<image1>" in ep
        assert lint_prompt(ep) == []
        assert lint_prompt(cap) == []

    for spec in OBJECT_PLACEMENT_SPECS:
        ep, cap = build_object_placement_prompt(spec)
        assert "<image1>" in ep
        assert lint_prompt(ep) == []
        assert lint_prompt(cap) == []

    hp = build_seam_harmonize_prompt("a 29-year-old adult woman", "a warm limestone staircase")
    assert lint_prompt(hp) == []


def test_extract_safe_pose_cues_strips_unsafe_booru_tags() -> None:
    raw = "3D, 1girl, solo, short hair, simple background, shirt, brown hair, standing, full body, from behind, barefoot, skirt"
    cues = extract_safe_pose_cues(raw)
    assert cues["view"] == "back"
    assert cues["posture"] == "standing"
    assert cues["framing"] == "full_body"
    assert lint_prompt(str(cues["pose_phrase"])) == []
    assert "girl" not in str(cues["pose_phrase"]).lower()
    assert "barefoot" not in str(cues["pose_phrase"]).lower()


def test_mask_forms_feather_invert_and_comfy_rgb_export(tmp_path: Path) -> None:
    h, w = 256, 256
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:230, 96:160] = 255

    geom = extract_pose_geometry(mask)
    assert geom.framing == "full_body"
    assert 0.85 <= geom.ground_y_norm <= 0.92
    assert 0.15 <= geom.fg_area_frac <= 0.25

    forms = make_mask_forms(mask, grow_px=10, core_erode_px=6, feather_px=12)
    # Core interior must be strictly 0.0 in bg_feathered_inv (100% protected!)
    core = forms["fg_core"] > 127
    assert core.any()
    assert float(forms["bg_feathered_inv"][core].max()) == 0.0
    # Far background must be 1.0 in bg_feathered_inv
    assert float(forms["bg_feathered_inv"][5, 5]) == 1.0
    # Seam band must be non-empty and bounded in [0, 1]
    assert 0.0 < float(forms["seam_band"].mean()) < 0.5

    # ComfyUI LoadImageMask safety: saved mask MUST be 3-channel RGB PNG
    out_p = save_comfy_rgb_mask(forms["bg_feathered_inv"], tmp_path / "mask.png")
    loaded = Image.open(out_p)
    assert loaded.mode == "RGB"
    assert loaded.size == (w, h)

    # Feathered composite preserves fg_core with 0.0 MAE while allowing bg repaint
    fg = np.full((h, w, 3), 200, dtype=np.uint8)
    ed = np.full((h, w, 3), 50, dtype=np.uint8)
    comp, metrics = feathered_composite(fg, ed, forms["fg_protect_alpha"], forms["fg_core"])
    assert metrics["composited_fg_core_mae_255"] == 0.0
    assert metrics["raw_fg_core_mae_255"] == 150.0
    assert metrics["bg_repaint_mae_255"] == 150.0
    assert np.array_equal(comp[120, 128], np.array([200, 200, 200], dtype=np.uint8))
    assert np.array_equal(comp[5, 5], np.array([50, 50, 50], dtype=np.uint8))


def test_all_eight_geometric_archetypes_and_depth_fusion() -> None:
    assert len(GEOMETRIC_ARCHETYPES) == 8
    h, w = 192, 192
    fg_mask = np.zeros((h, w), dtype=np.float32)
    fg_mask[40:175, 72:120] = 1.0
    fg_depth = np.where(fg_mask > 0.5, 0.8, 0.0).astype(np.float32)

    for arch in GEOMETRIC_ARCHETYPES:
        res = render_geometric_background(h, w, arch.name)
        assert res.depth_f32.shape == (h, w)
        assert res.normals_u8.shape == (h, w, 3)
        assert float(res.depth_f32.min()) >= 0.0
        assert float(res.depth_f32.max()) <= 1.0
        assert float(res.depth_f32.std()) > 0.04, f"Degenerate depth in {arch.name}"
        # Floor near bottom should be closer (higher disparity) than far upper region
        assert float(res.depth_f32[-10:, :].mean()) > float(res.depth_f32[:20, :].mean()) - 0.15

        comp_d = compose_fg_bg_depth(fg_depth, fg_mask, res.depth_f32, ground_y_norm=175 / 191.0)
        assert float(comp_d[fg_mask > 0.5].mean()) > float(comp_d[fg_mask < 0.5].mean())

    # Depth alignment metric sanity
    m = np.ones((h, w), dtype=np.float32)
    perfect = compute_depth_alignment_metrics(res.depth_f32, res.depth_f32, m)
    assert perfect["pearson_r"] > 0.999
    assert perfect["spearman_rho"] > 0.999
    assert perfect["si_rmse"] < 1e-3


def test_object_placement_mask_and_layer_stack_roundtrip(tmp_path: Path) -> None:
    hard, soft, bump = make_object_placement_mask(256, 256, "apple", 0.5, 0.6, 0.1, 0.1)
    assert hard.shape == (256, 256)
    assert (hard > 127).any()
    assert float(soft.max()) >= 0.99
    assert float(bump[hard > 127].mean()) > 0.3

    bg_rgba = np.full((256, 256, 4), 220, dtype=np.uint8)
    bg_depth = np.linspace(0.1, 0.6, 256, dtype=np.float32)[:, None] * np.ones((1, 256), dtype=np.float32)
    bg_layer = ImprintLayer("bg_table", "background", bg_rgba, bg_depth, z_order=0, depth_band=(0.05, 0.65))

    fg_rgba = np.zeros((160, 120, 4), dtype=np.uint8)
    fg_rgba[20:140, 30:90, :3] = [180, 60, 60]
    fg_rgba[20:140, 30:90, 3] = 255
    fg_depth = np.full((160, 120), 0.8, dtype=np.float32)
    fg_layer = ImprintLayer(
        "apple_imprint", "object_prop", fg_rgba, fg_depth, z_order=2, anchor_xy_norm=(0.5, 0.72), scale=0.28, depth_band=(0.72, 0.92)
    )

    fg_layer.save(tmp_path / "bank")
    reloaded = ImprintLayer.load(tmp_path / "bank", "apple_imprint")
    assert reloaded.name == "apple_imprint"
    assert np.array_equal(reloaded.rgba, fg_layer.rgba)

    stack = LayerStack([bg_layer, reloaded])
    out = stack.compose(256, 256)
    assert out["composite_rgb"].shape == (256, 256, 3)
    assert (out["layer_id_map"] == 1).any()
    assert (out["fg_union_mask"] > 127).any()
    assert float(out["composite_depth"][out["layer_id_map"] == 1].mean()) > float(out["composite_depth"][out["layer_id_map"] == 0].mean())
    assert compute_mask_iou(out["fg_union_mask"], out["fg_union_mask"]) == 1.0


def test_comfy_graph_builders_schema() -> None:
    g1 = build_pass1_t2i_fun_control_graph("prompt", "depth.png", seed=42, keep_alpha=True)
    assert g1["7"]["class_type"] == "ZImageFunControlnet"
    assert g1["8"]["class_type"] == "TextEncodeQwenImage21"
    assert "images.image_1" not in g1["8"]["inputs"]
    assert g1["15"]["class_type"] == "SaveImage"

    g_rm = build_bg_removal_graph("in.png", seed=7)
    assert g_rm["8"]["inputs"]["images.image_1"] == ["6", 0]

    g2 = build_pass2_masked_depth_edit_graph("edit <image1>", "ref.png", "depth.png", "mask_rgb.png", seed=99, use_latent_noise_mask=True)
    assert g2["8"]["class_type"] == "LoadImageMask"
    assert g2["8"]["inputs"]["channel"] == "red"
    assert g2["9"]["class_type"] == "ZImageFunControlnet"
    assert g2["9"]["inputs"]["inpaint_image"] == ["6", 0]
    assert g2["9"]["inputs"]["mask"] == ["8", 0]
    assert g2["10"]["inputs"]["images.image_1"] == ["6", 0]
    assert g2["16"]["class_type"] == "SetLatentNoiseMask"

    g2_no_lnm = build_pass2_masked_depth_edit_graph("edit <image1>", "ref.png", "depth.png", "mask_rgb.png", seed=99, use_latent_noise_mask=False)
    assert "16" not in g2_no_lnm
    assert g2_no_lnm["17"]["inputs"]["latent_image"] == ["10", 2]

    g_obj = build_object_placement_edit_graph("place <image1>", "table.png", "d.png", "m.png", seed=12)
    assert g_obj["19"]["class_type"] == "SplitImageWithAlpha"

    g_harm = build_seam_harmonize_graph("harm <image1>", "comp.png", "d.png", "seam.png", seed=13)
    assert g_harm["13"]["inputs"]["sigmas"].startswith("0.89508")
