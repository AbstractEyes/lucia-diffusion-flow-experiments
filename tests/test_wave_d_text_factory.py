"""Unit tests for Wave D pure-Apache rendered-text prompt planner, glyph card renderer, OCR gate, and text eval benchmark."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts"), str(_ROOT / "scripts" / "core_v2_factory")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit.lucia_scene import parse_lucia_document, render_with_section_spans  # noqa: E402
import caption_wave_b_9b as cap9b  # noqa: E402
import eval_text_rendering_benchmark as teval  # noqa: E402
import synth_wave_d_glyph_cards as glyph  # noqa: E402
import wave_b_specs as wb  # noqa: E402
import wave_d_text_prompts as wdp  # noqa: E402
import z_image_fast_engine as zfe  # noqa: E402


def test_wave_d_registry_and_prompt_plan_coverage() -> None:
    for ds in ("z_text_scenes_v2", "synth_glyph_cards_v2"):
        assert ds in wb.WAVE_B_SPECS
        assert wb.WAVE_B_SPECS[ds]["license_tier"] == "apache_2_0"
        assert wb.WAVE_B_SPECS[ds]["is_wave_d_text"] is True
    assert "z_text_scenes_v2" in zfe.RECOMMENDED_WAVE_C_PRESETS
    assert zfe.RECOMMENDED_WAVE_C_PRESETS["z_text_scenes_v2"]["base_only"] is True

    items = wdp.build_wave_d_text_plan("z_text_scenes_v2", 1200)
    assert len(items) == 1200
    assert len({it.sample_id for it in items}) == 1200
    cats = {it.category for it in items}
    assert cats == set(wdp.CATEGORY_LIST)
    buckets = {it.bucket_name for it in items}
    assert buckets == set(wdp.BUCKETS_1024_WH.keys())

    # Guaranteed full A-Z + 0-9 character coverage!
    joined_targets = " ".join(it.target_text.upper() for it in items)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        assert ch in joined_targets, f"Missing character {ch!r} from Wave D target phrases!"


def test_ocr_strict_gate_and_scoring() -> None:
    ok, sc = wdp.ocr_passes_strict_gate("OPEN", "OPEN")
    assert ok and sc["exact"] and sc["char_acc"] == 1.0

    ok_bad, _ = wdp.ocr_passes_strict_gate("OPEN", "OPEM")
    assert not ok_bad, "Short 4-char typo must fail strict gate!"

    ok_multi, sc_m = wdp.ocr_passes_strict_gate("SUNRISE BAKERY", "SUNRISE BAKERY EST 1984")
    assert ok_multi and sc_m["exact"]

    ok_gib, sc_g = wdp.ocr_passes_strict_gate("OPEN", "OPEN " + "X" * 80)
    assert not ok_gib and sc_g["gate_reason"] == "ocr_overflow_gibberish"

    ok_miss, _ = wdp.ocr_passes_strict_gate("WILDFLOWER HONEY", "WILDFLWR HONY")
    assert not ok_miss


def test_glyph_cards_all_10_layouts_and_parquet_pack(tmp_path: Path) -> None:
    fonts = glyph.discover_open_fonts()
    items = wdp.build_wave_d_text_plan("synth_glyph_cards_v2", 20)
    for it in items[:10]:
        im, exact, desc = glyph.render_glyph_card(it, fonts)
        assert im.size == (it.width, it.height)
        arr = np.asarray(im, dtype=np.float32)
        assert float(arr.std()) > 12.0, f"Card {it.index} looks flat/empty!"
        assert it.target_text in exact
        assert it.target_text in desc

    res = glyph.build_glyph_cards_dataset(
        dst_root=tmp_path / "vol",
        tmp_root=tmp_path / "tmp",
        count=24,
        rows_per_shard=24,
        workers=2,
        hf_audit_repo="",
    )
    assert res["rows"] == 24
    assert res["wer_guaranteed"] == 0.0
    pq_path = tmp_path / "vol" / "synth_glyph_cards_v2" / "shard_0000.parquet"
    assert pq_path.is_file()
    assert (tmp_path / "vol" / "synth_glyph_cards_v2" / "_DONE.json").is_file()
    tbl = pq.read_table(pq_path)
    assert tbl.num_rows == 24
    assert "rendered_text" in tbl.schema.names
    assert "image_webp" in tbl.schema.names


def test_captioner_verbatim_text_preservation() -> None:
    p, c, d = cap9b._ensure_verbatim_rendered_text(
        "A cozy green bakery storefront.",
        "A wooden shopfront with gold lettering.",
        "see: green bakery\ncheck: clean wooden sign",
        "SUNRISE BAKERY",
    )
    assert '"SUNRISE BAKERY"' in p
    assert '"SUNRISE BAKERY"' in c
    assert '"SUNRISE BAKERY"' in d

    # Idempotent when already present
    p2, c2, d2 = cap9b._ensure_verbatim_rendered_text(p, c, d, "SUNRISE BAKERY")
    assert p2 == p and c2 == c and d2 == d


def test_12_prompt_text_eval_benchmark_scenedocs_and_cli_help() -> None:
    assert len(teval.TEXT_BENCHMARK_PROMPTS) == 12
    assert sum(1 for x in teval.TEXT_BENCHMARK_PROMPTS if x["sheet"] == "T1") == 6
    assert sum(1 for x in teval.TEXT_BENCHMARK_PROMPTS if x["sheet"] == "T2") == 6
    for sp in teval.TEXT_BENCHMARK_PROMPTS:
        assert sp["target_text"] in sp["prompt"]
        assert sp["target_text"] in sp["doc_text"]
        doc = parse_lucia_document(sp["doc_text"], depth="deep")
        _, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
        assert len(spans) >= 7
        assert len({int(s.facet_id) for s, _, _ in spans}) == 5, f"Missing Pentachoron facet on {sp['tag']}"

    for script in (
        _ROOT / "scripts" / "core_v2_factory" / "synth_wave_d_glyph_cards.py",
        _ROOT / "scripts" / "core_v2_factory" / "synth_wave_d_ztext.py",
        _ROOT / "scripts" / "eval_text_rendering_benchmark.py",
    ):
        proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{script.name} --help failed: {proc.stderr}"
