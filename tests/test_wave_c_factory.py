#!/usr/bin/env python3
"""Unit & integration tests for Wave C prompt factory, Parquet schema compatibility, and Core v2 registries."""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "core_v2_factory"))

import caption_wave_b_9b as cap9b
import synth_wave_c_zimage as wc_synth
import wave_b_specs as wb
import wave_c_prompts as wcp
import z_image_fast_engine as zfe
from lucia_flow_exp.chicken_run.corpus import (
    APACHE_BASE_DATASETS,
    CORE_V2_WAVE_C_DATASETS,
    SOURCE_TO_INT,
)


def test_wave_c_registry_consistency_and_license_firewall() -> None:
    expected = ("z_anime_distill8_v2", "z_anime_clear_v2", "z_cartoon_saturday_v2")
    assert CORE_V2_WAVE_C_DATASETS == expected
    for ds in expected:
        assert ds in wb.WAVE_B_SPECS
        assert wb.WAVE_B_SPECS[ds]["license_tier"] == "apache_2_0"
        assert wb.WAVE_B_SPECS[ds]["is_wave_c_synth"] is True
        assert ds in APACHE_BASE_DATASETS
        assert ds in SOURCE_TO_INT
        assert ds in zfe.RECOMMENDED_WAVE_C_PRESETS
    assert wb.is_anime_booru_target("z_anime_distill8_v2")
    assert wb.is_anime_booru_target("z_anime_clear_v2")
    assert not wb.is_anime_booru_target("z_cartoon_saturday_v2")


def test_wave_c_14000_prompts_unique_safe_multi_aspect() -> None:
    d8 = wcp.build_wave_c_prompt_plan("z_anime_distill8_v2", 5000)
    clr = wcp.build_wave_c_prompt_plan("z_anime_clear_v2", 5000)
    sat = wcp.build_wave_c_prompt_plan("z_cartoon_saturday_v2", 4000)
    all_items = d8 + clr + sat
    assert len(all_items) == 14000

    # Strictly unique sample_ids & seeds across all 14,000 items
    assert len({it.sample_id for it in all_items}) == 14000
    assert len({it.seed for it in all_items}) == 14000

    # >99.5% unique prompts inside each pool, zero safety leaks, all 5 1024px buckets covered
    for name, items in (("distill8", d8), ("clear", clr), ("saturday", sat)):
        uniq_p = len({it.prompt for it in items})
        assert uniq_p >= int(len(items) * 0.99), f"{name} prompt uniqueness too low: {uniq_p}/{len(items)}"
        b_counts = collections.Counter(it.bucket_name for it in items)
        assert len(b_counts) == 5, f"{name} missing aspect buckets: {b_counts}"
        for it in items:
            assert it.width % 16 == 0 and it.height % 16 == 0
            assert ((it.width // 16) * (it.height // 16)) % 32 == 0
            assert not wb.text_has_safety_block(it.prompt)

    # Determinism check
    assert wcp.build_wave_c_prompt_plan("z_anime_distill8_v2", 25) == d8[:25]


def test_wave_c_parquet_schema_roundtrips_through_caption_wave_b_9b(tmp_path: Path) -> None:
    pool = "z_anime_distill8_v2"
    ds_dir = tmp_path / pool
    ds_dir.mkdir(parents=True)

    # Create colorful synthetic image and verify pixel health gate
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
    arr = np.stack([(128 + 90 * np.sin(xx / 30)).clip(0, 255), (128 + 80 * np.cos(yy / 40)).clip(0, 255), ((xx + yy) / 9).clip(0, 255)], axis=-1).astype(np.uint8)
    good_im = Image.fromarray(arr, mode="RGB")
    black_im = Image.fromarray(np.zeros((1024, 1024, 3), dtype=np.uint8), mode="RGB")
    assert wc_synth._passes_synth_pixel_health(good_im)
    assert not wc_synth._passes_synth_pixel_health(black_im)

    wb_bytes, w, h = wc_synth._encode_webp_exact(good_im, quality=94)
    it = wcp.build_wave_c_prompt_plan(pool, 1)[0]
    row = {
        "sample_id": it.sample_id,
        "dataset": pool,
        "source": pool,
        "source_id": f"{it.category}:{it.bucket_name}:seed={it.seed}",
        "split": wb.assign_v2_split(it.sample_id),
        "license_tier": "apache_2_0",
        "license": wb.WAVE_B_SPECS[pool]["license"],
        "width": w,
        "height": h,
        "helper_caption": it.prompt[:600],
        "dhash64": str(wb.compute_dhash64(good_im)),
        "image_webp": wb_bytes,
    }
    pq_path = ds_dir / "shard_0000.parquet"
    pq.write_table(pa.Table.from_pylist([row]), pq_path, compression="zstd")

    # Verify caption_wave_b_9b discovers & loads Wave C shard cleanly!
    pending = cap9b.discover_pending_shards(tmp_path, datasets=[pool])
    assert pending == [(pool, pq_path)]
    loaded = cap9b._load_items_from_parquet(pool, pq_path, is_edit=False)
    assert len(loaded) == 1
    assert loaded[0]["sample_id"] == it.sample_id
    assert loaded[0]["license_tier"] == "apache_2_0"
    assert loaded[0]["width"] == 1024 and loaded[0]["height"] == 1024
