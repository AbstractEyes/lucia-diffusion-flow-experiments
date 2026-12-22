"""Unit & integration tests for Core v2 Doubling Blueprint (`104k -> ~209k` pure commercial-clean)."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts" / "core_v2_factory"))

import wave_a_foldin as wa
import wave_b_specs as wb
from lucia_flow_exp.chicken_run.corpus import (
    APACHE_BASE_DATASETS,
    APACHE_BASE_TIERS,
    CORE_V2_WAVE_A_DATASETS,
    CORE_V2_WAVE_B_DATASETS,
    SOURCE_TO_INT,
    stage_apache_base_manifest,
)


def _make_colorful_img(w: int = 1024, h: int = 1024, seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = (128 + 90 * np.sin(xx / 40.0) + rng.normal(0, 12, (h, w))).clip(0, 255)
    g = (120 + 95 * np.cos(yy / 55.0) + rng.normal(0, 12, (h, w))).clip(0, 255)
    b = (110 + 85 * np.sin((xx + yy) / 70.0) + rng.normal(0, 12, (h, w))).clip(0, 255)
    return Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")


def _make_turnaround_sheet(w: int = 1024, h: int = 1024) -> Image.Image:
    arr = np.full((h, w, 3), 252, dtype=np.uint8)
    # Two vertical colored figures separated by a pure-white vertical column gap
    arr[150:880, 140:420] = [200, 80, 90]
    arr[150:880, 600:880] = [90, 120, 210]
    return Image.fromarray(arr, mode="RGB")


def test_core_v2_license_firewall_and_zero_v1_overlap():
    # Every Wave B dataset must have strictly commercial-clean non-CC-BY tier
    for ds, sp in wb.WAVE_B_SPECS.items():
        assert sp["license_tier"] in wb.PURE_COMMERCIAL_TIERS
        assert sp["license_tier"] != "cc_by"
        assert ds in APACHE_BASE_DATASETS and ds in SOURCE_TO_INT

    for ds in CORE_V2_WAVE_A_DATASETS:
        assert ds in APACHE_BASE_DATASETS and ds in SOURCE_TO_INT
    assert "bsd_3_clause" in APACHE_BASE_TIERS

    # Quarantined Emi-2 + OmniEdit + Flickr2K + Koala + edit-offset-only NHR MUST NOT be in active T2I registries!
    assert "anime_emi2_cc0_v2" not in wb.WAVE_B_SPECS
    assert "anime_emi2_cc0_v2" not in CORE_V2_WAVE_B_DATASETS
    assert "koala_stock_cc0_v2" not in wb.WAVE_B_SPECS
    assert "koala_stock_cc0_v2" not in CORE_V2_WAVE_B_DATASETS
    from lucia_flow_exp.chicken_run.corpus import (
        EDIT_OFFSET_ONLY_DATASETS,
        QUARANTINED_NON_COMMERCIAL_DATASETS,
        row_has_quarantined_nc_lineage,
    )
    assert not (set(wb.WAVE_B_SPECS.keys()) & QUARANTINED_NON_COMMERCIAL_DATASETS)
    assert not (set(CORE_V2_WAVE_B_DATASETS) & QUARANTINED_NON_COMMERCIAL_DATASETS)
    assert not (set(APACHE_BASE_DATASETS) & QUARANTINED_NON_COMMERCIAL_DATASETS)
    assert not (set(APACHE_BASE_DATASETS) & EDIT_OFFSET_ONLY_DATASETS)
    assert row_has_quarantined_nc_lineage({"dataset": "omniedit_style_cartoon_v2"})
    assert row_has_quarantined_nc_lineage({"dataset": "flickr2k_apache"})
    assert row_has_quarantined_nc_lineage({"dataset": "koala_stock_cc0_v2"})
    assert row_has_quarantined_nc_lineage({
        "dataset": "wave7_apache_unseen_bases_v2",
        "source": "omniedit_tier_a",
        "sample_id": "w7base_v2__oe_00123",
    })
    assert row_has_quarantined_nc_lineage({
        "dataset": "wave7_style9_apache_v2",
        "license_tier": "mit",
        "sample_id": "w7style9_v2__abcdef",
    })
    assert row_has_quarantined_nc_lineage({
        "dataset": "wave7_style9_apache_v2",
        "license_tier": "apache_2_0",
        "scene_family_id": "w7b_flickr2k_0042",
    })
    assert row_has_quarantined_nc_lineage({
        "license_tier": "apache_2_0",
        "pair_id": "RE_wave7_apache_w00_c00__w7a_oe_0_task_1",
    })
    assert row_has_quarantined_nc_lineage({
        "license_tier": "apache_2_0",
        "sample_id": "omniedit-task_obj_swap_12345",
    })
    assert row_has_quarantined_nc_lineage({
        "license_tier": "apache_2_0",
        "sample_id": "flickr2k-000123",
    })
    # Wave 1-6 caption-only synthetic renders (zero source photos) MUST NOT false-positive!
    assert not row_has_quarantined_nc_lineage({
        "dataset": "wave7_style9_apache_v2",
        "license_tier": "apache_2_0",
        "source_id": "fwd__RE_wave5_x__w5s9_apache_w5_style9_spec_omniedit_omniedit-task_83",
    })
    assert not row_has_quarantined_nc_lineage({
        "license_tier": "apache_2_0",
        "pair_id": "fwd__RE_wave3_omniedit_humans_3d_01__sc_omniedit-task_obj_swap_joint_mask_199813-dst__char_ethni",
        "scene_family_id": "RE_wave3_omniedit_humans_3d_01__sc_omniedit-task_obj_swap_joint_mask_199813-dst",
    })
    assert not row_has_quarantined_nc_lineage({
        "license_tier": "apache_2_0",
        "pair_id": "fwd__RE_apache_scenedoc_wave1_03_flickr2k__sd_flickr2k-000001__optics_blue_hour",
        "scene_family_id": "RE_apache_scenedoc_wave1_03_flickr2k__sd_flickr2k-000001",
    })
    assert not row_has_quarantined_nc_lineage({
        "license_tier": "apache_2_0",
        "scene_family_id": "RE_wave6D_body_mobility_01__w6d_oe_omniedit-task_attr_mod_color_92244-src",
    })
    assert not row_has_quarantined_nc_lineage({
        "dataset": "wave7_apache_unseen_bases_v2",
        "license_tier": "cc0_cdla",
        "source": "pd12m_modern_w2",
        "sample_id": "w7base_v2__pd12m_00123",
    })

    # Hard zero-overlap against v1 OmniEdit pinned shards (historical index helper)
    assert not (set(wb.WAVE_B_OMNIEDIT_GENERAL_INDICES) & wb.V1_USED_OMNIEDIT_INDICES)
    assert not (set(wb.WAVE_B_OMNIEDIT_STYLE_INDICES) & wb.V1_USED_OMNIEDIT_INDICES)
    assert not (set(wb.WAVE_B_OMNIEDIT_STYLE_INDICES) & set(wb.WAVE_B_OMNIEDIT_GENERAL_INDICES))
    assert len(wb.V1_USED_PHASE0_SHARDS) == 72


def _make_gray_fused_sheet(w: int = 1024, h: int = 1024) -> Image.Image:
    """Reproduces Sheet 1 Row 1 Col 3 geometry: light-gray [204,205,204] void + two wide figures touching bottom."""
    arr = np.full((h, w, 3), [204, 205, 204], dtype=np.uint8)
    # Two wide dark/red-uniformed figures filling ~60% of the frame, touching bottom edge
    arr[120:1024, 90:470] = [48, 52, 68]
    arr[150:260, 180:380] = [220, 200, 190]  # double-head blob
    arr[140:1024, 540:930] = [55, 45, 72]
    arr[220:420, 650:820] = [190, 45, 55]
    return Image.fromarray(arr, mode="RGB")


def test_anime_emi2_turnaround_and_safety_gates():
    good = _make_colorful_img(1024, 1024, seed=42)
    sheet = _make_turnaround_sheet(1024, 1024)
    gray_fused = _make_gray_fused_sheet(1024, 1024)
    assert wb.passes_anime_emi2_gate(good, phi3_caption="An adult mage standing on a rainy neon bridge", prompt="solo, coat, bridge, rain")
    assert not wb.passes_anime_emi2_gate(sheet, phi3_caption="An adult knight in armor", prompt="solo, armor"), "White turnaround sheet must be rejected"
    assert not wb.passes_anime_emi2_gate(gray_fused, phi3_caption="A female character in a dark coat", prompt="coat, ribbon"), "Light-gray studio cutout sheet (Sheet 1 Row 1 Col 3) must be rejected"
    assert not wb.passes_anime_emi2_gate(good, phi3_caption="A cheerful student wearing a school uniform in a classroom", prompt="school uniform")
    assert not wb.passes_anime_emi2_gate(good, phi3_caption="Character sheet turnaround with multiple views", prompt="reference sheet")
    assert not wb.passes_anime_emi2_gate(good, phi3_caption="An adult mage", prompt="grey background, 2girls, facing another")


def test_anime_vision_defect_and_booru_then_english_contract():
    # Pass-1 WD14 anime sheet blockers
    assert wb.wd14_tags_have_anime_sheet_block("1girl, grey_background, coat", dataset="anime_emi2_cc0_v2") == "grey_background"
    assert wb.wd14_tags_have_anime_sheet_block("1girl, multiple_views, armor", dataset="anime_emi2_cc0_v2") == "multiple_views"
    assert wb.wd14_tags_have_anime_sheet_block("2girls, outdoors, forest", dataset="anime_emi2_cc0_v2") == "2girls"
    assert wb.wd14_tags_have_anime_sheet_block("2girls, outdoors, forest", dataset="omniedit_style_anime_v2") is None
    assert wb.wd14_tags_have_anime_sheet_block("1girl, outdoors, forest, autumn_leaves", dataset="anime_emi2_cc0_v2") is None

    # Pass-2 Qwen9B fused/two-head/sheet defect blockers
    assert wb.text_has_anime_vision_defect("An anime figure with two heads sprouting from one torso on a grey backdrop") == "two heads"
    assert wb.text_has_anime_vision_defect("A character sheet showing multiple poses of the same mage") is not None
    assert wb.text_has_anime_vision_defect("An adult woman mage casting a glowing orange spell inside a stone castle courtyard") is None

    # Booru-first + Plain-English-second canonical ordering & safety hygiene
    assert wb.is_anime_booru_target("anime_emi2_cc0_v2")
    assert wb.is_anime_booru_target("omniedit_style_anime_v2")
    assert not wb.is_anime_booru_target("pxhere_cc0_v2", wd_tags="outdoors, tree, dog, grass")

    plain = "An adult anime sorceress with long brown hair wearing ornate blue armor casts twin fireballs in a sunlit castle courtyard."
    raw_wd = "1girl, :3, highres, autumn_leaves, fire, long_hair, brown_hair, armor, castle, casting, upper_body, looking_at_viewer, amber_eyes, glowing, outdoors"
    prm, tags = wb.format_booru_then_english_prompt(wd_tags_raw=raw_wd, doc_tags="magic, cape", plain_english=plain)

    assert prm.startswith("anime style, cel shading, solo, 1woman, adult, ")
    assert prm.endswith(f". {plain}")
    # Canonical facet ordering: framing before hair/eyes before outfit before pose before scene
    assert tags.index("upper body") < tags.index("long hair") < tags.index("armor") < tags.index("casting") < tags.index("outdoors")
    # Strict safety & noise hygiene: zero '1girl', 'girl', ':3', 'highres'
    assert not wb.text_has_safety_block(prm)
    for forbidden in ("1girl", ":3", "highres", "grey background"):
        assert forbidden not in prm.lower()
    # Non-human anime landscape stays `no humans`
    l_prm, _ = wb.format_booru_then_english_prompt(
        wd_tags_raw="no_humans, outdoors, train, sky, clouds, sunset, scenery",
        doc_tags="anime_coloring",
        plain_english="A commuter train crosses an iron bridge over a river at sunset.",
    )
    assert l_prm.startswith("anime style, cel shading, no humans, ")



def test_omniedit_style_ip_blocker_and_partition():
    # Copyrighted studios / franchises / living artists MUST be blocked
    for bad in (
        "Turn this photo into Studio Ghibli anime style",
        "Make it look like a Disney Pixar movie",
        "Convert to The Simpsons cartoon style",
        "Paint it in the style of Greg Rutkowski",
        "Transform into a Pokemon card illustration",
        "Make it a black and white pencil sketch",
    ):
        assert wb.classify_omniedit_style_row(bad, o_score=9.5, pq_score=9.5) is None, f"Failed to block: {bad}"

    # Generic anime & cartoon/medium prompts MUST partition cleanly
    assert wb.classify_omniedit_style_row("Convert the scene into a vibrant cel-shaded anime illustration", o_score=8.5, pq_score=9.0) == "anime"
    assert wb.classify_omniedit_style_row("Transform into a warm gouache storybook watercolor illustration", o_score=8.5, pq_score=9.0) == "cartoon"
    assert wb.classify_omniedit_style_row("Convert to anime style", o_score=7.5, pq_score=9.5) is None  # below o_score>=8.0


def test_phase0_megalith_pxhere_museum_and_wd14_gates():
    good = _make_colorful_img(1024, 1024, seed=7)
    gray = Image.fromarray(np.full((1024, 1024, 3), 120, dtype=np.uint8), mode="RGB")
    banner = _make_colorful_img(2400, 900, seed=9)  # AR=2.67 > 2.0

    assert wb.passes_phase0_v2_gate(good, "A wooden fishing boat moored beside a rocky harbor at sunset")
    assert not wb.passes_phase0_v2_gate(good, "A retro movie poster with bold title text reading HOECULES")
    assert wb.passes_megalith_cc0_gate(good, caption="Sunlight over red brick rooftops", aesthetic_score=6.5)
    assert not wb.passes_megalith_cc0_gate(good, caption="Stone relief sculpture plaque", aesthetic_score=7.0)
    assert not wb.passes_megalith_cc0_gate(banner, caption="Wide panorama", aesthetic_score=7.0)
    assert not wb.passes_megalith_cc0_gate(gray, caption="Neutral photo", aesthetic_score=7.0)
    assert wb.passes_pxhere_gate(good)
    assert not wb.passes_pxhere_gate(gray)

    # Museum vibrant color gate rejects white matte frames & accepts vibrant full-bleed canvases
    assert wa.passes_vibrant_museum_color_pixel_gate(good)
    framed = np.asarray(good).copy()
    framed[:80, :, :] = 250
    framed[-80:, :, :] = 250
    framed[:, :80, :] = 250
    framed[:, -80:, :] = 250
    assert not wa.passes_vibrant_museum_color_pixel_gate(Image.fromarray(framed))

    # WD14 vision safety tag gate
    assert wb.wd14_tags_have_safety_block("outdoors, tree, fox, forest, sunlight") is None
    assert wb.wd14_tags_have_safety_block("1girl, school_uniform, classroom") == "school_uniform"
    assert wb.wd14_tags_have_safety_block("portrait, child, park") == "child"


def test_dhash_dedupe_and_objaverse_distinct_view_picker():
    im1 = _make_colorful_img(512, 512, seed=1)
    im1_copy = im1.resize((1024, 1024), Image.LANCZOS)
    # Distinct spatial structure (horizontal ramp inverted + vertical stripes)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    arr2 = np.stack([
        ((511 - xx) / 2.0).clip(0, 255),
        (128 + 110 * np.cos(xx / 18.0 - yy / 25.0)).clip(0, 255),
        ((yy * 0.5)).clip(0, 255),
    ], axis=-1).astype(np.uint8)
    im2 = Image.fromarray(arr2, mode="RGB")
    h1, h1c, h2 = wb.compute_dhash64(im1), wb.compute_dhash64(im1_copy), wb.compute_dhash64(im2)
    assert wb.hamming64(h1, h1c) <= 2
    assert wb.hamming64(h1, h2) >= 12

    members = [
        "abc/lighting.json",
        "abc/albedo_00.png",
        "abc/color_0_00.png",
        "abc/color_0_01.png",
        "abc/color_1_02.png",
        "abc/color_2_05.png",
        "abc/color_3_08.png",
    ]
    views = wb.select_distinct_objaverse_views(members, max_views=3)
    assert len(views) == 3
    # All 3 selected views should have distinct lighting indices & camera indices
    l_ids = {Path(v).stem.split("_")[1] for v in views}
    c_ids = {Path(v).stem.split("_")[2] for v in views}
    assert len(l_ids) == 3 and len(c_ids) == 3


def test_corpus_multi_volume_stages_v1_and_v2_seamlessly(tmp_path: Path):
    v1_dir = tmp_path / "commercial_highres_v1"
    v2_dir = tmp_path / "commercial_highres_v2"
    (v1_dir / "pd12m_highres").mkdir(parents=True)
    (v2_dir / "pxhere_cc0_v2").mkdir(parents=True)
    (v2_dir / "infinigen_3d_v2").mkdir(parents=True)

    im = _make_colorful_img(1024, 1024, seed=5)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=90)
    webp = buf.getvalue()

    pq.write_table(
        pa.Table.from_pylist([{"sample_id": "v1_pd12m_0", "width": 1024, "height": 1024, "image_webp": webp}]),
        v1_dir / "pd12m_highres" / "shard_0000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"sample_id": "v2_pxhere_0", "width": 1024, "height": 1024, "image_webp": webp}]),
        v2_dir / "pxhere_cc0_v2" / "shard_0000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"sample_id": "v2_infinigen_0", "width": 1024, "height": 1024, "image_webp": webp}]),
        v2_dir / "infinigen_3d_v2" / "shard_0000.parquet",
    )

    jsonl = tmp_path / "rows.jsonl"
    rows = [
        wa._parse_scenedoc_to_canonical_row(
            sample_id="v1_pd12m_0", dataset="pd12m_highres", source="pd12m", source_id="0",
            split="train", license_tier="cc0_cdla", license_str="CC0-1.0",
            scenedoc="see: A lighthouse.\ncaption: A white lighthouse on rocky cliffs.\nprompt: white lighthouse on rocky cliffs",
            prompt_fallback="", caption_fallback="", wd_tags="lighthouse, cliffs",
            width=1024, height=1024, image_spec={},
        ),
        wa._parse_scenedoc_to_canonical_row(
            sample_id="v2_pxhere_0", dataset="pxhere_cc0_v2", source="pxhere", source_id="0",
            split="train", license_tier="cc0_cdla", license_str="CC0-1.0",
            scenedoc="see: A red fox.\ncaption: A red fox walking in pine woods.\nprompt: red fox in pine forest",
            prompt_fallback="", caption_fallback="", wd_tags="fox, forest",
            width=1024, height=1024, image_spec={},
        ),
        wa._parse_scenedoc_to_canonical_row(
            sample_id="v2_infinigen_0", dataset="infinigen_3d_v2", source="infinigen", source_id="0",
            split="train", license_tier="bsd_3_clause", license_str="BSD-3-Clause",
            scenedoc="see: A 3D living room.\ncaption: A procedural 3D modern living room.\nprompt: procedural 3D living room",
            prompt_fallback="", caption_fallback="", wd_tags="3d, interior",
            width=1024, height=1024, image_spec={},
        ),
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Stage 1024px across comma-separated v1 + v2 volume directories!
    summary = stage_apache_base_manifest(
        volume_dir=f"{v1_dir},{v2_dir}",
        out_dir=tmp_path / "staged",
        stage="1024",
        allow_cc_by=False,
        local_jsonl_paths=[jsonl],
    )
    assert summary["train_joined"] == 3
    assert set(summary["train_by_dataset"].keys()) == {"pd12m_highres", "pxhere_cc0_v2", "infinigen_3d_v2"}
    assert summary["train_by_bucket"]["1024x1024"] == 3


def test_objaverse_uid_extraction_and_rgba_studio_composite():
    import pack_wave_b as pwb

    uid = "9525cde4b189451289432e3f98ffc90d"
    assert pwb._extract_32hex_uid(f"000-000/{uid}/color_4_07.png") == uid
    assert pwb._extract_32hex_uid(f"{uid}/color_0_00.png") == uid
    assert pwb._extract_32hex_uid("000-000/readme.txt") is None

    # Tiny 2% foreground speck must be rejected
    tiny = np.zeros((512, 512, 4), dtype=np.uint8)
    tiny[240:260, 240:260] = [200, 100, 50, 255]
    assert pwb._composite_objaverse_rgba(Image.fromarray(tiny, mode="RGBA"), uid, "color_0_00") is None

    # Rich textured 35% foreground 3D render must pass and composite cleanly to RGB without black borders
    good = np.zeros((512, 512, 4), dtype=np.uint8)
    rng = np.random.default_rng(13)
    good[100:410, 100:410, :3] = rng.integers(30, 230, size=(310, 310, 3), dtype=np.uint8)
    good[100:410, 100:410, 3] = 255
    comp = pwb._composite_objaverse_rgba(Image.fromarray(good, mode="RGBA"), uid, "color_4_07")
    assert comp is not None and comp.mode == "RGB" and comp.size == (512, 512)
    arr = np.asarray(comp, dtype=np.float32)
    assert float(arr[:10, :10].mean()) > 140.0, "Studio backdrop should not be black void"

