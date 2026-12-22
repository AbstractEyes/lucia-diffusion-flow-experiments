"""Unit tests for Wave E Claude-audited real-photo rebalance packer and AbstractPhil/lucia-diffusion-train-set publisher."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "core_v2_factory")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_v2_factory.pack_real_rebalance import (
    _AppendableShardWriter,
    caption_passes_modern_photo_text_gate,
    classify_megalith_gap_bucket,
    is_strict_cc0_license_url,
    passes_real_photo_visual_gate,
    pxhere_passes_anti_ai_meta,
)
from core_v2_factory.wave_b_specs import REAL_REBALANCE_DATASETS, WAVE_B_SPECS
from synth_flagship.publish_train_set import (
    FORBIDDEN_TRAIN_SET_SPLITS,
    SOURCED_SPLIT_REGISTRY,
    build_train_set_arrow_table,
)


def _make_rich_color_photo(w: int = 1280, h: int = 1024, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    # Include crisp structural edges (building/foliage frequency) so 256px Laplacian reflects a real sharp photo
    stripes = (((np.arange(w)[None, :] // 24) + (np.arange(h)[:, None] // 24)) % 2).astype(np.float32) * 55.0
    r = np.clip(60 + 95 * x + stripes + rng.normal(0, 12, (h, w)), 0, 255)
    g = np.clip(70 + 85 * y + 0.7 * stripes + rng.normal(0, 12, (h, w)), 0, 255)
    b = np.clip(50 + 100 * (1 - x) + 0.5 * stripes + rng.normal(0, 12, (h, w)), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_strict_cc0_license_url_enforces_zero_only() -> None:
    assert is_strict_cc0_license_url("https://creativecommons.org/publicdomain/zero/1.0/")
    assert is_strict_cc0_license_url("http://creativecommons.org/publicdomain/zero/1.0")
    assert is_strict_cc0_license_url("CC0-1.0")
    # Must strictly reject Public Domain Mark, CC-BY, NC, and None!
    assert not is_strict_cc0_license_url("https://creativecommons.org/publicdomain/mark/1.0/")
    assert not is_strict_cc0_license_url("https://creativecommons.org/licenses/by/4.0/")
    assert not is_strict_cc0_license_url("https://creativecommons.org/licenses/by-nc/4.0/")
    assert not is_strict_cc0_license_url(None)
    assert not is_strict_cc0_license_url("")


def test_pxhere_anti_ai_filter_requires_pre2019_and_camera_exif() -> None:
    assert pxhere_passes_anti_ai_meta({"uploaded": "03/14/2017", "exif_info": {"camera_model": "Canon EOS 5D Mark III"}})
    assert pxhere_passes_anti_ai_meta({"uploaded": "12/31/2018", "exif_info": {"camera_model": "NIKON D750"}})
    # Reject 2019+ uploads or missing/empty camera EXIF
    assert not pxhere_passes_anti_ai_meta({"uploaded": "01/01/2019", "exif_info": {"camera_model": "Canon EOS R"}})
    assert not pxhere_passes_anti_ai_meta({"uploaded": "06/15/2023", "exif_info": {"camera_model": "Sony A7"}})
    assert not pxhere_passes_anti_ai_meta({"uploaded": "05/10/2017", "exif_info": {"camera_model": ""}})
    assert not pxhere_passes_anti_ai_meta({"uploaded": "05/10/2017", "exif_info": {}})
    assert not pxhere_passes_anti_ai_meta({"uploaded": "", "exif_info": {"camera_model": "Nikon"}})


def test_megalith_gap_buckets_and_modern_text_gate() -> None:
    assert classify_megalith_gap_bucket("A warm sunlit coffee shop interior with wooden tables") == "indoors"
    assert classify_megalith_gap_bucket("City street illuminated by neon streetlights at night") == "night_lowlight"
    assert classify_megalith_gap_bucket("Fresh pasta and bread served on a ceramic plate at a farmers market") == "food_markets"
    assert classify_megalith_gap_bucket("Two hands holding a pottery cup while sculpting clay") == "sport_action_hands"
    assert classify_megalith_gap_bucket("A mountain lake under blue sky") == "general"

    assert caption_passes_modern_photo_text_gate("A bright red bicycle parked outside a bakery")
    assert not caption_passes_modern_photo_text_gate("A black and white photograph of a bridge")
    assert not caption_passes_modern_photo_text_gate("Herbarium specimen sheet of a pressed fern from 1894")
    assert not caption_passes_modern_photo_text_gate("Scanned page of a 19th century newspaper map of Paris")


def test_real_photo_visual_gate_and_appendable_writer(tmp_path: Path) -> None:
    good = _make_rich_color_photo(1280, 1024, seed=1)
    ok, why = passes_real_photo_visual_gate(good)
    assert ok, why

    # White document / herbarium sheet must fail
    white_doc = Image.fromarray(np.full((1200, 1200, 3), 248, dtype=np.uint8), mode="RGB")
    ok_w, why_w = passes_real_photo_visual_gate(white_doc)
    assert not ok_w

    # Low-res must fail
    small = _make_rich_color_photo(800, 600, seed=2)
    ok_s, why_s = passes_real_photo_visual_gate(small)
    assert not ok_s and why_s == "res"

    # Appendable shard writer: Batch 1 -> shard_00000, Batch 2 -> shard_00001 with dedup!
    ds_dir = tmp_path / "megalith_cc0_v3"
    w1 = _AppendableShardWriter("megalith_cc0_v3", ds_dir, tmp_path / "tmp1", rows_per_shard=2)
    assert w1.add_single(
        sample_id="s1", source="megalith_cc0_whole", source_id="crop1", source_url="https://example.com/1.jpg",
        license_tier="cc0_cdla", license_str="CC0-1.0", im=good, gap_bucket="indoors",
    )
    w1.finalize("batch1")
    assert (ds_dir / "shard_00000.parquet").is_file()
    assert (ds_dir / "_audit_sheet_24.png").is_file()

    w2 = _AppendableShardWriter("megalith_cc0_v3", ds_dir, tmp_path / "tmp2", rows_per_shard=2)
    assert w2.shard_idx == 1
    # Duplicate source_id rejected cleanly
    assert not w2.add_single(
        sample_id="s1_dup", source="megalith_cc0_whole", source_id="crop1", source_url="https://example.com/1.jpg",
        license_tier="cc0_cdla", license_str="CC0-1.0", im=_make_rich_color_photo(1280, 1024, seed=9),
    )
    assert w2.add_single(
        sample_id="s2", source="megalith_cc0_whole", source_id="crop2", source_url="https://example.com/2.jpg",
        license_tier="cc0_cdla", license_str="CC0-1.0",
        im=_make_rich_color_photo(1024, 1280, seed=3).transpose(Image.FLIP_LEFT_RIGHT),
        gap_bucket="night_lowlight",
    )
    w2.finalize("batch2")
    assert (ds_dir / "shard_00001.parquet").is_file()
    assert w2.total_rows == 2


def test_train_set_registry_and_firewall() -> None:
    for ds in REAL_REBALANCE_DATASETS:
        assert ds in WAVE_B_SPECS
        assert ds in SOURCED_SPLIT_REGISTRY
    for bad in ("omniedit_general_v2", "flickr2k_apache", "koala_stock_cc0_v2", "nhr_edit", "megalith_cc0_v2", "commoncatalog_sq", "coco2017"):
        assert bad in FORBIDDEN_TRAIN_SET_SPLITS
        assert bad not in SOURCED_SPLIT_REGISTRY

    buf = io.BytesIO()
    _make_rich_color_photo(256, 256, seed=5).save(buf, format="WEBP")
    good_row = {
        "sample_id": "megacc0_v3_abc",
        "image": {"bytes": buf.getvalue(), "path": "megacc0_v3_abc.webp"},
        "split_name": "megalith_cc0_v3",
        "domain_group": "real_photography",
        "split_partition": "train",
        "upstream_repo": "Spawning/megalith-cc0",
        "source": "megalith_cc0_whole",
        "source_id": "crop123",
        "source_url": "https://megalith-8m.s3.us-west-2.amazonaws.com/images/x.jpeg",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "prompt": "A sunlit bakery counter.",
        "caption": "A sunlit bakery counter with pastries.",
        "scenedoc": "SEE: bakery counter\nPLACE: indoor cafe",
        "wd_tags": "indoors, bread",
        "pass1_qwen_text": "bakery counter",
        "caption_model": "AbstractPhil/qwen3.5-9b-think-symbolic-image",
        "width": 1280,
        "height": 1024,
        "aspect_bucket": "4:3",
        "dhash64": "0123456789abcdef",
        "gap_bucket": "indoors",
    }
    tbl = build_train_set_arrow_table([good_row])
    assert tbl.num_rows == 1
    hf_meta = json.loads(tbl.schema.metadata[b"huggingface"].decode("utf-8"))
    assert hf_meta["info"]["features"]["image"]["_type"] == "Image"

    # Hard refusal on forbidden split or NC lineage
    bad_row = dict(good_row, split_name="megalith_cc0_v2")
    with pytest.raises(ValueError, match="HARD FIREWALL"):
        build_train_set_arrow_table([bad_row])
    bad_nc = dict(good_row, sample_id="w7a_oe_1234", license_tier="mit")
    with pytest.raises(ValueError, match="HARD FIREWALL"):
        build_train_set_arrow_table([bad_nc])


def test_multilingual_ocr_script_detection_and_grounding() -> None:
    from core_v2_factory.multilingual_ocr_gate import (
        detect_text_scripts,
        ensure_multilingual_ocr_grounding,
        format_ocr_helper_context,
        format_scripts_human,
        parse_rapidocr_result,
    )

    assert detect_text_scripts("仰仪 Paleolithic") == ["chinese_cjk", "latin"]
    assert format_scripts_human(["chinese_cjk", "latin"]) == "Chinese and English"
    assert detect_text_scripts("氷河期の日本列島") == ["chinese_cjk", "japanese_kana"]
    assert format_scripts_human(["chinese_cjk", "japanese_kana"]) == "Japanese"
    assert detect_text_scripts("서울특별시") == ["korean_hangul"]

    # Simulate RapidOCR tuple output: high-confidence Chinese + English plaque + low-confidence noise
    raw = (
        [
            [[[100, 100], [420, 100], [420, 180], [100, 180]], "仰仪", 0.94],
            [[[100, 200], [560, 200], [560, 260], [100, 260]], "Paleolithic Period", 0.91],
            [[[10, 10], [20, 10], [20, 20], [10, 20]], "x", 0.99],         # stray 1-char Latin noise -> dropped
            [[[50, 50], [300, 50], [300, 100], [50, 100]], "blurry", 0.41], # low score -> dropped
        ],
        0.11,
    )
    rec = parse_rapidocr_result(raw, img_w=1024, img_h=1024)
    assert rec["has_non_latin_text"] is True
    assert rec["ocr_lines"] == ["仰仪", "Paleolithic Period"]
    assert rec["ocr_scripts"] == ["chinese_cjk", "latin"]

    hint = format_ocr_helper_context(rec)
    assert 'Visible Chinese and English text (OCR): "仰仪", "Paleolithic Period".' == hint

    p, c, d = ensure_multilingual_ocr_grounding(
        "A stone museum plaque outdoors.",
        "A gray stone museum plaque with carved lettering.",
        "SEE: gray stone museum plaque\ncheck: outdoor daylight",
        rec,
    )
    assert 'Visible Chinese and English text reads "仰仪", "Paleolithic Period".' in p
    assert 'Visible Chinese and English text reads "仰仪", "Paleolithic Period".' in c
    assert "仰仪" in d and "check:" in d

    # Idempotency: calling twice must NOT duplicate the OCR clause!
    p2, c2, d2 = ensure_multilingual_ocr_grounding(p, c, d, rec)
    assert p2 == p and c2 == c and d2 == d

    # Pure text-free image: zero modification
    empty = parse_rapidocr_result(([], 0.05), img_w=1024, img_h=1024)
    assert empty["has_non_latin_text"] is False
    assert format_ocr_helper_context(empty) == ""
    assert ensure_multilingual_ocr_grounding("A forest trail.", "A forest trail.", "SEE: forest", empty) == (
        "A forest trail.", "A forest trail.", "SEE: forest",
    )

