"""Unit tests for non-cheat 3D geometric gauges, sigma-band schedules, and 16-ch ablation masks."""

from __future__ import annotations

import numpy as np
import torch

from lucia_flow_exp.imprint_3d.metrics_3d import (
    CHANNEL_GROUPS,
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_write_liveness_and_erank,
    detrend_depth_plane,
    make_sigma_band_schedule,
    mask_undertone_channels,
)


def test_plane_detrending_eliminates_horizon_ramp_cheat() -> None:
    """Two scenes sharing only a floor ramp (no overlapping objects) must score ~0 on `r_detrend`."""
    H, W = 64, 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, H), np.linspace(0.0, 1.0, W), indexing="ij")
    ramp = 0.8 * yy + 0.1 * xx  # pure floor perspective gradient

    # Object A on far left, Object B on far right
    fg_a = ((yy - 0.5) ** 2 + (xx - 0.25) ** 2) < 0.015
    fg_b = ((yy - 0.5) ** 2 + (xx - 0.75) ** 2) < 0.015
    scene_a = ramp + 0.25 * fg_a.astype(np.float64)
    scene_b = ramp + 0.25 * fg_b.astype(np.float64)

    g_mismatch = compute_depth_gauges(scene_b, scene_a, fg_a.astype(np.float64))
    g_match = compute_depth_gauges(scene_a, scene_a, fg_a.astype(np.float64))

    # Raw Pearson r is fooled by the shared floor ramp (> 0.80!), while r_detrend & r_grad catch the mismatch!
    assert g_mismatch["r_raw"] > 0.80
    assert g_mismatch["r_detrend"] < 0.10
    assert g_mismatch["r_grad"] < 0.20
    assert g_mismatch["fg_iou"] < 0.05

    assert g_match["r_detrend"] > 0.999
    assert g_match["r_grad"] > 0.999
    assert g_match["fg_iou"] > 0.999


def test_detrend_depth_plane_zeros_exact_plane() -> None:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32), indexing="ij")
    plane = 0.42 * xx - 0.73 * yy + 0.5
    resid = detrend_depth_plane(plane)
    assert float(np.max(np.abs(resid))) < 1e-10


def test_write_liveness_and_erank_detects_rank_collapse() -> None:
    g = torch.Generator().manual_seed(0)
    base = torch.randn(4, 64, 32, generator=g)
    # Full-rank write
    full_delta = 0.3 * torch.randn(4, 64, 32, generator=g)
    m_full = compute_write_liveness_and_erank(full_delta, base)
    # Rank-1 collapsed write
    u = torch.randn(4, 64, 1, generator=g)
    v = torch.randn(1, 1, 32, generator=g)
    r1_delta = 0.3 * (u * v)
    m_r1 = compute_write_liveness_and_erank(r1_delta, base)

    assert 0.20 < m_full["liveness"] < 0.40
    assert m_full["erank"] > 15.0
    assert m_r1["erank"] < 1.05
    assert m_r1["top1_energy"] > 0.99


def test_sigma_band_schedules_and_channel_masks() -> None:
    taper = make_sigma_band_schedule("smooth_taper")
    assert taper(0.50) == 1.0
    assert taper(0.05) == 0.0
    assert 0.45 < taper(0.225) < 0.55

    u = torch.ones(2, 16, 16, 16)
    u_no_depth = mask_undertone_channels(u, drop_groups=("depth",))
    assert float(u_no_depth[:, 0].abs().sum()) == 0.0
    assert float(u_no_depth[:, 1:].min()) == 1.0

    u_only_dnm = mask_undertone_channels(u, keep_only_groups=("depth", "normals", "masks"))
    keep = set(CHANNEL_GROUPS["depth"] + CHANNEL_GROUPS["normals"] + CHANNEL_GROUPS["masks"])
    for c in range(16):
        if c in keep:
            assert float(u_only_dnm[:, c].min()) == 1.0
        else:
            assert float(u_only_dnm[:, c].abs().sum()) == 0.0

    u_soft = coarsen_undertone_to_soft_blob(u, sigma=2.0)
    assert u_soft.shape == u.shape
    assert float(u_soft[:, 4:6].abs().sum()) == 0.0  # grad_depth zeroed
    assert float(u_soft[:, 15:16].abs().sum()) == 0.0  # clay_luma zeroed
