"""Unit & contract tests for flagship `AbstractPhil/synth-edit` and `AbstractPhil/synth-image` pipelines."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "scripts"), str(_ROOT / "scripts" / "synth_flagship"), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from publish_synth_edit import _build_atomic_arrow_table, _classify_base_origin
from publish_synth_image import build_synth_image_arrow_table
from synth_flagship.taxonomy import (
    MASKING_SPECS_BY_SPLIT,
    SYNTH_EDIT_SPLIT_ORDER,
    SYNTH_IMAGE_SPLIT_REGISTRY,
    build_simple_prompt_bank,
    route_synth_edit_split,
    sanitize_scenedoc_for_translation,
)
from synth_scenedoc_translate import map_dims_to_1024_bucket


def _tiny_webp_bytes() -> bytes:
    im = Image.new("RGB", (64, 64), (120, 180, 90))
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=90)
    return buf.getvalue()


def test_synth_edit_masking_specs_and_routing():
    assert len(SYNTH_EDIT_SPLIT_ORDER) == 18
    for sp in SYNTH_EDIT_SPLIT_ORDER:
        ms = MASKING_SPECS_BY_SPLIT[sp]
        assert ms.split_name == sp
        assert ms.loss_weight_inside >= 1.0
        assert ms.suggested_masking_process

    assert route_synth_edit_split({"direction": "forward", "op_type": "camera_angle", "is_camera_orbit": True}) == "camera_angle"
    assert route_synth_edit_split({"direction": "forward", "op_type": "spatial_remove"}) == "spatial_remove"
    assert route_synth_edit_split({"direction": "repair_to_base", "op_type": "hand_repair"}) == "hand_repair"
    assert route_synth_edit_split({"direction": "forward", "op_type": "style_spectrum", "instruction": "Add wire glasses and a neatly trimmed beard"}) == "style_grooming"
    assert route_synth_edit_split({"direction": "forward", "op_type": "style_spectrum", "instruction": "Change wool coat to emerald satin"}) == "style_material"
    assert route_synth_edit_split({"direction": "forward", "op_type": "optics_shift", "pair_id": "fwd__RE_wave5_style9_x__s9_clay", "instruction": "Convert into polymer claymation diorama"}) == "style_medium"
    assert route_synth_edit_split({"direction": "forward", "op_type": "optics_shift", "instruction": "Shift lighting to blue hour"}) == "optics_shift"
    assert route_synth_edit_split({"direction": "cross_facet", "op_type": "optics_shift->camera_angle", "is_camera_orbit": True}) == "cross_facet_camera"
    assert route_synth_edit_split({"direction": "cross_facet", "op_type": "spatial_add->optics_shift", "is_camera_orbit": False}) == "cross_facet_general"

    # Base origin classification preserves Wave 1-4 synthetic renders while tagging Wave 7 PD12M as CC0
    assert _classify_base_origin({"license_tier": "apache_2_0", "domain_mirror": "apache_scenedoc_pd12m_modern_w2", "source_dataset": "pd12m_modern_w2"}) == "synthetic_qwen"
    assert _classify_base_origin({"license_tier": "cc0_cdla", "domain_mirror": "w7_unseen_pd12m_stilllife_object"}) == "public_domain_cc0_pd12m"


def test_scenedoc_translation_sanitizer_blocks_cosxl_ip_and_safety():
    # Hard refusal on CosXL-Edit / omniedit_style origins
    with pytest.raises(ValueError, match="HARD REFUSAL"):
        sanitize_scenedoc_for_translation(
            scenedoc="see: A bright ceramic vase on a table.",
            source_dataset="omniedit_style_anime_v2",
        )
    with pytest.raises(ValueError, match="HARD REFUSAL"):
        sanitize_scenedoc_for_translation(
            scenedoc="see: A painted cottage.",
            source_dataset="cosxl_edit",
        )

    # Blocks brands/IP/minors/watermarks
    assert sanitize_scenedoc_for_translation(
        scenedoc="see: A vibrant Studio Ghibli castle with a Nike billboard.",
        source_dataset="coco2017",
    ) is None
    assert sanitize_scenedoc_for_translation(
        scenedoc="see: A cheerful child in a school uniform holding a lunchbox.",
        source_dataset="coco2017",
    ) is None

    # Clean COCO Lucia SceneDoc translates into vivid generation_prompt + concise simple_prompt
    coco_doc = (
        "see: A close-up, top-down view gathers a blue plastic lunchbox's four compartments into one compact arrangement.\n"
        "name: The blue plastic lunchbox holds steamed broccoli, sliced bread, and almonds.\n"
        "place: Resting flat on a matte cream kitchen countertop.\n"
        "light: Soft even overhead kitchen daylight with gentle shadows.\n"
        "feel: Crisp natural documentary food photograph."
    )
    out = sanitize_scenedoc_for_translation(scenedoc=coco_doc, source_dataset="coco2017")
    assert out is not None
    assert "lunchbox" in out["generation_prompt"].lower()
    assert "broccoli" in out["generation_prompt"].lower()
    assert len(out["simple_prompt"]) <= 180
    assert out["simple_prompt"].endswith(".")


def test_simple_prompt_bank_and_aspect_bucketing():
    bank = build_simple_prompt_bank(count=400, seed=20261222)
    assert len(bank) == 400
    assert len({x["sample_id"] for x in bank}) == 400
    assert len({x["simple_prompt"].lower() for x in bank}) == 400
    assert map_dims_to_1024_bucket(640, 480) == ("4:3", 1152, 896)
    assert map_dims_to_1024_bucket(480, 640) == ("3:4", 896, 1152)
    assert map_dims_to_1024_bucket(1920, 1080) == ("16:9", 1280, 768)
    assert map_dims_to_1024_bucket(1024, 1024) == ("1:1", 1024, 1024)


def test_hf_viewer_arrow_tables_and_zero_source_pixels_invariant():
    wb = _tiny_webp_bytes()
    assert "scenedoc_translated_coco2017" in SYNTH_IMAGE_SPLIT_REGISTRY
    assert "simple_prompt_t2i_v1" in SYNTH_IMAGE_SPLIT_REGISTRY

    img_row = {
        "sample_id": "test_001",
        "image": {"bytes": wb, "path": "test_001.webp"},
        "split_name": "simple_prompt_t2i_v1",
        "split_group": "simple_prompt_t2i",
        "split_partition": "train",
        "origin_dataset": "simple_prompt_t2i_v1",
        "prompt_type": "simple_prompt",
        "simple_prompt": "A red fox in autumn frost.",
        "generation_prompt": "A red fox in autumn frost.",
        "scenedoc": "see: A red fox standing in autumn frost.",
        "wd_tags": "fox, outdoors",
        "generator_model": "Tongyi-MAI/Z-Image-Turbo",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "translation_source_dataset": "",
        "has_source_pixels": False,
        "width": 1024,
        "height": 1024,
        "aspect_bucket": "1:1",
        "dhash64": "0000000000000000",
        "license": "apache-2.0",
        "license_tier": "apache_2_0",
    }
    tbl = build_synth_image_arrow_table([img_row])
    assert tbl.num_rows == 1
    meta = json.loads(tbl.schema.metadata[b"huggingface"].decode("utf-8"))
    assert meta["info"]["features"]["image"]["_type"] == "Image"

    # Hard invariant: has_source_pixels=True MUST raise immediately!
    bad_row = {**img_row, "has_source_pixels": True}
    with pytest.raises(ValueError, match="has_source_pixels=True"):
        build_synth_image_arrow_table([bad_row])

    ms = MASKING_SPECS_BY_SPLIT["spatial_remove"]
    edit_row = {
        "pair_id": "p_001",
        "scene_family_id": "fam_001",
        "task_split": "spatial_remove",
        "task_group": ms.task_group,
        "split_partition": "train",
        "direction": "forward",
        "op_type": "spatial_remove",
        "src_image": {"bytes": wb, "path": "p_001__src.webp"},
        "dst_image": {"bytes": wb, "path": "p_001__dst.webp"},
        "instruction": "Remove the red mug from the table.",
        "booru_tags": "remove_object",
        "plain_english": "Remove the red mug.",
        "avoid_terms": "red mug",
        "reverse_task_split": "spatial_add",
        "reverse_op_type": "spatial_add",
        "reverse_instruction": "Add a red mug on the table.",
        "reverse_booru_tags": "add_object",
        "reverse_plain_english": "Add a red mug.",
        "src_scenedoc": "see: A red mug on a table.",
        "dst_scenedoc": "see: An empty wooden table.",
        "scenedoc_delta_json": "{}",
        "is_camera_orbit": False,
        "camera_azimuth_deg": -1,
        "camera_elevation_deg": -999,
        "camera_distance_factor": -1.0,
        "camera_3d_vec_json": "[]",
        "diff_bbox_xyxy_norm_json": "[0.2, 0.3, 0.5, 0.6]",
        "edit_point_xy_json": "[0.35, 0.45]",
        "diff_area_frac": 0.09,
        "bg_stability_l1": 0.015,
        "depth_corr_global": 0.96,
        "masking_strategy": ms.masking_strategy,
        "mask_source": ms.mask_source,
        "mask_dilation_frac": ms.mask_dilation_frac,
        "feather_px": ms.feather_px,
        "loss_weight_inside": ms.loss_weight_inside,
        "loss_weight_outside": ms.loss_weight_outside,
        "bg_stability_target_l1": ms.bg_stability_target_l1,
        "camera_3d_conditioned": ms.camera_3d_conditioned,
        "suggested_masking_process": ms.suggested_masking_process,
        "domain_mirror": "wave8_real_food_tabletops",
        "source_tag": "RE_wave8_test",
        "base_origin_type": "synthetic_qwen",
        "generator_model": "Qwen/Qwen-Image-Edit-2511",
        "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
        "license": "apache-2.0",
        "license_tier": "apache_2_0",
    }
    etbl = _build_atomic_arrow_table([edit_row])
    assert etbl.num_rows == 1
    emeta = json.loads(etbl.schema.metadata[b"huggingface"].decode("utf-8"))
    assert emeta["info"]["features"]["src_image"]["_type"] == "Image"
    assert emeta["info"]["features"]["dst_image"]["_type"] == "Image"


def test_wave10_synth_edit_blueprint_builder_over_synth_image(tmp_path: Path):
    from synth_edit_wave10 import build_wave10_blueprints_from_synth_image
    from lucia_flow_exp.chicken_run.corpus import row_has_quarantined_nc_lineage

    sp_dir = tmp_path / "synth_image" / "scenedoc_translated_w7_replacement"
    sp_dir.mkdir(parents=True)
    wb = _tiny_webp_bytes()
    rows = [
        {
            "sample_id": "w7rep__hand_01",
            "prompt": "An adult ceramicist shaping clay with both hands on a pottery wheel.",
            "simple_prompt": "Adult hands shaping clay.",
            "scenedoc": "see: An adult ceramicist holding a wet clay bowl with both hands.",
            "webp_bytes": wb,
        },
        {
            "sample_id": "w7rep__sign_02",
            "prompt": "A sunny bakery storefront with a wooden sign above the doorway.",
            "simple_prompt": "Bakery storefront sign.",
            "scenedoc": "see: A sunlit wooden storefront sign reading BAKERY above a blue door.",
            "webp_bytes": wb,
        },
        {
            "sample_id": "w7rep__table_03",
            "prompt": "A ceramic mug and brass lamp resting on a clean walnut tabletop.",
            "simple_prompt": "Ceramic mug on wooden desk.",
            "scenedoc": "see: A ceramic mug and brass lamp on a clean walnut tabletop.",
            "webp_bytes": wb,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), sp_dir / "shard_00000.parquet")

    bps = build_wave10_blueprints_from_synth_image(
        synth_image_root=tmp_path / "synth_image",
        split_names=["scenedoc_translated_w7_replacement"],
        out_img_dir=tmp_path / "out_imgs",
        total_scenes=3,
        edits_per_scene=4,
        thin_task_boost=True,
        seed=42,
    )
    assert len(bps) == 3
    all_ops = set()
    for b in bps:
        assert b["license"] == "apache-2.0"
        assert b["license_tier"] == "apache_2_0"
        assert not row_has_quarantined_nc_lineage(b)
        assert Path(b["base_local_path"]).is_file()
        assert len(b["edits"]) == 4
        for e in b["edits"]:
            all_ops.add(e["op_type"])
    assert "hand_repair" in all_ops
    assert "text_edit" in all_ops

