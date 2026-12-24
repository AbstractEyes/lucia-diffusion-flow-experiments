"""Unit tests for shared 3-level reasoning training primitives (`reasoning_crucible.py`)."""
from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from lucia_flow_exp.chicken_run.reasoning_crucible import (
    ThreeLevelModalityMix,
    build_full_uncond_eval_plan,
    build_matched_geometry_eval_plans,
    build_pairing_metadata,
    clear_frozen_grads_to_none,
    compute_cache_provenance_digest,
    compute_param_fingerprint,
    sample_modality_and_depth,
    sanitize_prompt_text,
    summarize_monotonic_depth_mse,
    verify_or_invalidate_cache_manifest,
)


def test_modality_and_depth_distribution_matches_targets():
    mix = ThreeLevelModalityMix()
    mix.validate()
    rng = random.Random(2026)
    modes = collections.Counter()
    levels = collections.Counter()
    facet_only_hits = 0
    n = 20_000
    for _ in range(n):
        plan = sample_modality_and_depth(rng, mix)
        modes[plan.mode] += 1
        if plan.use_scene:
            levels[plan.reasoning_level] += 1
            if plan.facet_only:
                facet_only_hits += 1
        else:
            assert plan.reasoning_level == 0
            assert not plan.facet_only
        if plan.mode == "uncond":
            assert not plan.use_text and not plan.use_scene and not plan.use_3d

    assert abs(modes["uncond"] / n - 0.10) < 0.01
    assert abs(modes["text_only"] / n - 0.20) < 0.01
    assert abs(modes["scene_only"] / n - 0.20) < 0.01
    assert abs(modes["dual"] / n - 0.50) < 0.01

    n_sc = sum(levels.values())
    assert abs(levels[1] / n_sc - 0.25) < 0.015
    assert abs(levels[2] / n_sc - 0.35) < 0.015
    assert abs(levels[3] / n_sc - 0.40) < 0.015
    assert abs(facet_only_hits / n_sc - 0.30) < 0.015


def test_matched_geometry_vs_full_uncond_eval_plans_are_strictly_separated():
    """bmo gate 3: matched-geometry 4-corner eval holds geometry constant; full_uncond tracked separately."""
    for g_on, expected_tag in ((False, "3d_off"), (True, "3d_on")):
        plans = build_matched_geometry_eval_plans(geometry_on=g_on)
        assert set(plans.keys()) >= {"uncond", "text_only", "scene_deep", "quick", "medium", "deep"}
        for name, p in plans.items():
            assert p.use_3d is g_on, f"{name} broke matched geometry_on={g_on}"
            assert p.geometry_mode == expected_tag
        assert not plans["uncond"].use_text and not plans["uncond"].use_scene
        assert plans["text_only"].use_text and not plans["text_only"].use_scene
        assert not plans["scene_deep"].use_text and plans["scene_deep"].use_scene and plans["scene_deep"].reasoning_level == 3
        assert plans["deep"].use_text and plans["deep"].use_scene and plans["deep"].reasoning_level == 3

    full_u = build_full_uncond_eval_plan()
    assert not full_u.use_text and not full_u.use_scene and not full_u.use_3d
    assert full_u.geometry_mode == "full_uncond_3d_off"


def test_cache_provenance_digest_detects_any_roster_or_stat_drift(tmp_path: Path):
    ids = ["a", "b", "c"]
    d1 = compute_cache_provenance_digest(
        ordered_sample_ids=ids,
        resolution=256,
        triple_depth_sha256="aaa",
        weights_v2_sha256="bbb",
        latent_mean=[0.1, 0.2],
        latent_std=[1.0, 1.1],
        text_encoder_id="lucia_2b_v12",
        cache_kind="crucible",
    )
    d_reordered = compute_cache_provenance_digest(
        ordered_sample_ids=["b", "a", "c"],
        resolution=256,
        triple_depth_sha256="aaa",
        weights_v2_sha256="bbb",
        latent_mean=[0.1, 0.2],
        latent_std=[1.0, 1.1],
        text_encoder_id="lucia_2b_v12",
        cache_kind="crucible",
    )
    d_prod = compute_cache_provenance_digest(
        ordered_sample_ids=ids,
        resolution=256,
        triple_depth_sha256="aaa",
        weights_v2_sha256="bbb",
        latent_mean=[0.1, 0.2],
        latent_std=[1.0, 1.1],
        text_encoder_id="lucia_2b_v12",
        cache_kind="production",
    )
    assert d1 != d_reordered
    assert d1 != d_prod

    cache_dir = tmp_path / "cache_256"
    cache_dir.mkdir()
    assert not verify_or_invalidate_cache_manifest(cache_dir, d1)
    (cache_dir / "READY").write_text("ok", encoding="utf-8")
    (cache_dir / "cache_provenance.json").write_text(json.dumps({"provenance_sha256": d1}), encoding="utf-8")
    assert verify_or_invalidate_cache_manifest(cache_dir, d1)
    assert not verify_or_invalidate_cache_manifest(cache_dir, d_reordered)


def test_warmup_freeze_fingerprint_and_sanitizer():
    trunk = nn.Linear(8, 8)
    head = nn.Linear(8, 4)
    opt = torch.optim.AdamW(
        [
            {"params": trunk.parameters(), "lr": 1e-2, "weight_decay": 0.1},
            {"params": head.parameters(), "lr": 1e-2, "weight_decay": 0.0},
        ]
    )
    fp_before = compute_param_fingerprint(trunk.parameters())
    x = torch.randn(4, 8)
    loss = head(trunk(x)).pow(2).mean()
    loss.backward()
    clear_frozen_grads_to_none(trunk.parameters())
    opt.step()
    assert compute_param_fingerprint(trunk.parameters()) == fp_before
    assert "saturd4ym0rning" not in sanitize_prompt_text("saturd4ym0rning, classic cartoon dog")


def test_mse_validator_fails_closed_on_empty_missing_unequal_nonfinite_and_mismatched_pairing():
    """bmo gate 2: never return false-green on empty, missing, truncated, non-finite, or mismatched inputs."""
    # 1. Empty mapping MUST be invalid + False (previous bug returned True!)
    res_empty = summarize_monotonic_depth_mse({})
    assert res_empty["valid"] is False
    assert res_empty["strict_monotonic_chain"] is False
    assert res_empty["descriptive_monotonic_mse_order"] is False

    # 2. Missing required condition MUST be invalid + False
    res_miss = summarize_monotonic_depth_mse({"uncond": [0.4], "text_only": [0.3], "quick": [0.2]})
    assert res_miss["valid"] is False
    assert res_miss["strict_monotonic_chain"] is False

    # 3. Unequal lengths MUST NOT silently truncate
    res_uneq = summarize_monotonic_depth_mse({
        "uncond": [0.40, 0.42, 0.39],
        "text_only": [0.30, 0.31, 0.29],
        "quick": [0.27, 0.28, 0.26],
        "medium": [0.24, 0.25, 0.23],
        "deep": [0.20, 0.21],
    })
    assert res_uneq["valid"] is False
    assert res_uneq["strict_monotonic_chain"] is False

    # 4. Non-finite NaN/Inf fails closed
    res_nan = summarize_monotonic_depth_mse({
        "uncond": [0.40, math.nan],
        "text_only": [0.30, 0.31],
        "quick": [0.27, 0.28],
        "medium": [0.24, 0.25],
        "deep": [0.20, 0.21],
    })
    assert res_nan["valid"] is False

    # 5. Mismatched sample_ids or mismatched geometry_mode (mixing full_uncond 3D=off with 3D=on!) fails closed
    base = {
        "uncond": [0.40, 0.42, 0.39],
        "text_only": [0.30, 0.31, 0.29],
        "quick": [0.27, 0.28, 0.26],
        "medium": [0.24, 0.25, 0.23],
        "deep": [0.20, 0.21, 0.19],
    }
    ids_ok = {k: ["s0", "s1", "s2"] for k in base}
    ids_bad = dict(ids_ok, deep=["s0", "s2", "s1"])
    assert summarize_monotonic_depth_mse(base, sample_ids_by_condition=ids_bad)["valid"] is False

    meta_g1 = build_pairing_metadata(sample_ids=["s0", "s1", "s2"], timesteps=[0.2, 0.5, 0.8], noise_digest="n1", geometry_mode="3d_on")
    meta_u0 = build_pairing_metadata(sample_ids=["s0", "s1", "s2"], timesteps=[0.2, 0.5, 0.8], noise_digest="n1", geometry_mode="full_uncond_3d_off")
    meta_mixed = {k: meta_g1 for k in base}
    meta_mixed["uncond"] = meta_u0
    assert summarize_monotonic_depth_mse(base, sample_ids_by_condition=ids_ok, pairing_metadata_by_condition=meta_mixed)["valid"] is False
    with pytest.raises(ValueError, match="geometry_mode"):
        summarize_monotonic_depth_mse(base, sample_ids_by_condition=ids_ok, pairing_metadata_by_condition=meta_mixed, strict=True)

    # 6. Properly paired matched-geometry eval succeeds, compares UNROUNDED means, and computes paired 95% CIs
    meta_clean = {k: meta_g1 for k in base}
    sub_6dec = {
        "uncond": [0.2500009, 0.2500009, 0.2500009],
        "text_only": [0.2500007, 0.2500007, 0.2500007],
        "quick": [0.2500005, 0.2500005, 0.2500005],
        "medium": [0.2500003, 0.2500003, 0.2500003],
        "deep": [0.2500001, 0.2500001, 0.2500001],
    }
    res_unrounded = summarize_monotonic_depth_mse(
        sub_6dec, sample_ids_by_condition=ids_ok, pairing_metadata_by_condition=meta_clean, strict=True
    )
    assert res_unrounded["valid"] is True
    assert res_unrounded["descriptive_monotonic_mse_order"] is True
    assert res_unrounded["geometry_mode"] == "3d_on"

    res_ok = summarize_monotonic_depth_mse(
        base, sample_ids_by_condition=ids_ok, pairing_metadata_by_condition=meta_clean, strict=True
    )
    assert res_ok["valid"] is True
    assert res_ok["descriptive_monotonic_mse_order"] is True
    assert res_ok["paired_deltas"]["deep_vs_medium"]["win_rate_pct"] == 100.0
    assert res_ok["paired_deltas"]["deep_vs_medium"]["mean_delta_exact"] < 0.0
    assert len(res_ok["paired_deltas"]["deep_vs_medium"]["ci95"]) == 2

    # 7. strict=True MUST reject missing sample_ids or pairing_metadata (no unverified scientific pass!)
    with pytest.raises(ValueError, match="sample_ids_by_condition"):
        summarize_monotonic_depth_mse(base, pairing_metadata_by_condition=meta_clean, strict=True)
    with pytest.raises(ValueError, match="pairing_metadata_by_condition"):
        summarize_monotonic_depth_mse(base, sample_ids_by_condition=ids_ok, strict=True)
