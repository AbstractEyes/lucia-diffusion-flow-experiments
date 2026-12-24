"""Unit tests for `backfill_triple_depth_scenedocs.py` (CPU-only, zero GPU/network)."""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts" / "core_v2_factory"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import backfill_triple_depth_scenedocs as btd


_SAMPLE_MEDIUM_OCR = """see: A single dark gray plaque sits on grass, its rounded corners framing teal lettering.
say: The English line reads "Yang Yi".
mood: The overcast light suggests a gentle mood.
caption: A dark gray plaque on grass presents English and Chinese text.
prompt: dark gray plaque, teal lettering, grassy outdoor setting, photograph
tags: plaque, chinese text, photograph
question: thing name -> plaque [record]
check: visible English and Japanese OCR text "仰仪", "郭守敬" """

_SAMPLE_DEEP = """see: A single house stands behind a large tree.
place: The house sits at the center of the frame.
form: Vertical trunk against timber grid.
colour: White plaster and dark beams contrast with green leaves.
light: Dappled sunlight breaks across the facade.
mood: The dappled light suggests a gentle mood.
intend: The photograph reads as fine art for a gallery.
compare: Irregular branches interrupt the grid.
check: Lower brickwork anchors the facade.
caption: A half-timbered house stands behind a large tree.
prompt: half-timbered house, white plaster, wooden beams, dappled sunlight
tags: house, tree, photograph
critique: The trunk gives strong vertical counterpoint.
question: thing name -> house [record]"""

_SAMPLE_QUICK = """see: A red ceramic mug rests on a wooden desk.
caption: A red ceramic mug sits on a wooden desk.
question: thing name -> mug [record]"""


def test_depth_classification_and_missing_depths():
    d_med, _ = btd.classify_existing_scenedoc_depth(_SAMPLE_MEDIUM_OCR)
    assert d_med == "medium"
    assert btd.missing_depths_for_row(d_med) == ["simple", "deep"]

    d_deep, _ = btd.classify_existing_scenedoc_depth(_SAMPLE_DEEP)
    assert d_deep == "deep"
    assert btd.missing_depths_for_row(d_deep) == ["simple", "medium"]

    d_quick, _ = btd.classify_existing_scenedoc_depth(_SAMPLE_QUICK)
    assert d_quick == "simple"
    assert btd.missing_depths_for_row(d_quick) == ["medium", "deep"]

    d_none, _ = btd.classify_existing_scenedoc_depth("not a scenedoc at all")
    assert d_none == "none"
    assert btd.missing_depths_for_row(d_none) == ["simple", "medium", "deep"]


def test_ocr_extraction_and_carryover():
    checks = btd.extract_ocr_check_lines(_SAMPLE_MEDIUM_OCR)
    assert len(checks) == 1
    assert "仰仪" in checks[0]

    new_doc_without_ocr = """see: A plaque on grass.
light: Soft overcast daylight.
caption: A plaque sits on grass.
check: Rounded corners stay sharp."""
    merged = btd.carry_over_ocr_grounding(new_doc_without_ocr, checks)
    assert "仰仪" in merged and "郭守敬" in merged
    assert merged.count("check:") == 1

    # Already-present OCR should not duplicate
    merged2 = btd.carry_over_ocr_grounding(merged, checks)
    assert merged2 == merged


def test_lpt_shard_plan_balances_across_gpus():
    shards = [
        {"repo_id": "r", "shard_path": f"data/s{i}/sh.parquet", "est_missing_tokens": tok}
        for i, tok in enumerate([500, 500, 500, 500, 200, 200, 100, 100])
    ]
    plan = btd.build_lpt_shard_plan(shards, world=4)
    totals = [sum(x["est_missing_tokens"] for x in b) for b in plan]
    assert len(plan) == 4
    assert max(totals) - min(totals) <= 100
    assert sum(len(b) for b in plan) == len(shards)


class _StubEngine:
    def __init__(self) -> None:
        self.calls: List[Tuple[int, int]] = []

    def generate_requests(self, requests: Sequence[Dict[str, Any]], *, max_new_tokens: int) -> Tuple[List[str], int]:
        self.calls.append((len(requests), max_new_tokens))
        outs: List[str] = []
        for req in requests:
            ut = req["user_text"]
            if "a quick look" in ut:
                outs.append(_SAMPLE_QUICK)
            elif "a long look" in ut:
                outs.append(_SAMPLE_DEEP)
            else:
                outs.append(_SAMPLE_MEDIUM_OCR)
        return outs, sum(len(x.split()) for x in outs)


def test_process_parquet_shard_end_to_end(tmp_path: Path):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(120, 180, 90)).save(buf, format="WEBP")
    img_bytes = buf.getvalue()

    pq_path = tmp_path / "shard_0000.parquet"
    tbl = pa.table({
        "sample_id": ["id_med_ocr", "id_deep_v1"],
        "image": [{"bytes": img_bytes, "path": "a.webp"}, {"bytes": img_bytes, "path": "b.webp"}],
        "split_name": ["megalith_cc0_v3", "pd12m_modern_w2"],
        "prompt": ["plaque with text", "half-timbered house"],
        "caption": ["plaque on grass", "house behind tree"],
        "pass1_qwen_text": ["dark gray plaque on grass", "half-timbered house behind tree"],
        "scenedoc": [_SAMPLE_MEDIUM_OCR, _SAMPLE_DEEP],
        "wd_tags": ["plaque, text", "house, tree"],
    })
    pq.write_table(tbl, pq_path)

    eng = _StubEngine()
    out_tbl, summary = btd.process_parquet_shard(
        eng,
        pq_path,
        repo_id="AbstractPhil/lucia-diffusion-train-set",
        shard_path="data/megalith_cc0_v3/shard_0000.parquet",
        split_name="megalith_cc0_v3",
        chunk_images=8,
    )
    assert out_tbl.num_rows == 2
    assert summary["depths"]["simple"]["generated"] == 2
    assert summary["depths"]["medium"]["generated"] == 1
    assert summary["depths"]["medium"]["reused"] == 1
    assert summary["depths"]["deep"]["generated"] == 1
    assert summary["depths"]["deep"]["reused"] == 1
    assert summary["ocr_total"] == 1
    assert summary["ocr_preserved"] == 1
    # Row 0 (med+OCR) must carry OCR check into its newly generated deep SceneDoc
    assert "仰仪" in out_tbl["scenedoc_deep"][0].as_py()
    assert out_tbl["has_optics_deep"][0].as_py() is True
    assert out_tbl["wf_quick"][0].as_py() is True
    assert out_tbl["wf_medium"][1].as_py() is True
