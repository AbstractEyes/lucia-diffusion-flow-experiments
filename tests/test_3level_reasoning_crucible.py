"""Unit tests for shared 3-level reasoning training primitives (`reasoning_crucible.py`)."""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

import torch
import torch.nn as nn

from lucia_flow_exp.chicken_run.reasoning_crucible import (
    ThreeLevelModalityMix,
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
    # Reordering IDs, changing resolution, or switching smoke/prod MUST change digest!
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


def test_warmup_freeze_fingerprint_and_monotonic_mse_summary():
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

    summ = summarize_monotonic_depth_mse({
        "uncond": [0.40, 0.42, 0.39],
        "text_only": [0.30, 0.31, 0.29],
        "quick": [0.27, 0.28, 0.26],
        "medium": [0.24, 0.25, 0.23],
        "deep": [0.20, 0.21, 0.19],
    })
    assert summ["strict_monotonic_chain"] is True
    assert summ["win_rates_pct"]["deep_beats_medium"] == 100.0
    assert summ["win_rates_pct"]["deep_beats_quick"] == 100.0
    assert "saturd4ym0rning" not in sanitize_prompt_text("saturd4ym0rning, classic cartoon dog")
