"""Unit tests for the Level-2 analytical 3D primitive blob fitter (COCO polygons, capsules/boxes/ellipsoids)."""

from __future__ import annotations

import numpy as np
import torch

from lucia_flow_exp.imprint_3d.blob_undertone import UNDERTONE_CHANNELS
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (
    PRIMITIVE_SHAPES,
    fit_primitive_blobs_from_masks_and_depth,
    rasterize_coco_segmentation,
)


def test_primitive_blob_fitter_all_shapes_and_zbuffer() -> None:
    H, W = 64, 64
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    depth = np.clip(0.25 + 0.25 * (yy + 1.0) * 0.5, 0.05, 0.95).astype(np.float32)

    # Two distinct foreground objects: tall left object (closer) + compact right object (farther)
    m_left = ((xx + 0.40) ** 2 / 0.04 + (yy) ** 2 / 0.22) <= 1.0
    m_right = ((xx - 0.38) ** 2 / 0.06 + (yy - 0.1) ** 2 / 0.06) <= 1.0
    depth[m_left] = 0.82
    depth[m_right] = 0.58

    for shp in PRIMITIVE_SHAPES + ("random", "aspect_heuristic"):
        bundle, fitted = fit_primitive_blobs_from_masks_and_depth(
            depth,
            [m_left.astype(np.float32), m_right.astype(np.float32)],
            out_h=64,
            out_w=64,
            shape_policy=shp,
            seed=42,
        )
        assert bundle.undertone.shape == (UNDERTONE_CHANNELS, 64, 64)
        assert torch.isfinite(bundle.undertone).all()
        assert len(fitted) == 2
        # Nearest object must be rank 1 (left object at depth 0.82)
        assert fitted[0].rank_id == 1
        assert fitted[0].center_xy[0] < 0.0
        assert fitted[1].center_xy[0] > 0.0
        # Normals are unit-length everywhere
        n_norm = bundle.undertone[1:4].norm(dim=0)
        assert float(n_norm.min()) > 0.95
        assert float(n_norm.max()) < 1.05
        # Both clusters survive early deterministic filtering
        assert len(bundle.surviving_clusters) == 2


def test_primitive_blob_fitter_mask_free_fallback() -> None:
    H, W = 64, 64
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    depth = (0.20 + 0.15 * (yy + 1.0) * 0.5).astype(np.float32)
    blob = (xx ** 2 + yy ** 2) < 0.12
    depth[blob] = 0.85

    bundle, fitted = fit_primitive_blobs_from_masks_and_depth(depth, instance_masks=None, out_h=64, out_w=64, seed=7)
    assert bundle.undertone.shape == (16, 64, 64)
    assert len(fitted) >= 1
    assert abs(fitted[0].center_xy[0]) < 0.15
    assert abs(fitted[0].center_xy[1]) < 0.15


def test_coco_polygon_and_rle_rasterization_center_crop() -> None:
    # Rectangular 400x600 image -> center square crop is x in [100, 500], y in [0, 400]
    poly = [[200.0, 100.0, 400.0, 100.0, 400.0, 300.0, 200.0, 300.0]]
    m = rasterize_coco_segmentation(poly, orig_h=400, orig_w=600, out_h=64, out_w=64)
    assert m is not None
    assert m.shape == (64, 64)
    # Center square [200..400, 100..300] occupies exact middle 50% x 50% = 25% area!
    assert 0.22 < float(m.mean()) < 0.28
    assert m[32, 32] == 1.0
    assert m[4, 4] == 0.0
