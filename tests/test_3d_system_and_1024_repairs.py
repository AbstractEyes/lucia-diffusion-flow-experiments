"""Regression & parity tests for 3D Imprint system unification and Core v2 1024px trainer/corpus repairs."""

from __future__ import annotations

import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    ALL_CHICKEN_BUCKETS,
    APACHE_BASE_DATASETS,
    ApacheMmapBucketStore,
    CORE_V2_WAVE_D_TEXT_DATASETS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    SOURCE_TO_INT,
)
from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    UNDERTONE_CHANNELS,
    extract_undertone_from_real_image,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_3d.metrics_3d import coarsen_undertone_to_soft_blob  # noqa: E402
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (  # noqa: E402
    FittedPrimitive3D,
    build_custom_primitives_undertone,
    fit_primitive_blobs_from_masks_and_depth,
)
from lucia_flow_exp.imprint_3d.scene3d import (  # noqa: E402
    Primitive3D,
    Scene3DSpec,
    render_scene_3d,
)
import train_chicken_run_apache_ddp as tr  # noqa: E402


# --------------------------------------------------------------------------- 1. 3D Metrics & Non-Mutation

def test_coarsen_undertone_no_inplace_mutation() -> None:
    g = torch.Generator().manual_seed(123)
    u3 = torch.randn((UNDERTONE_CHANNELS, 64, 64), generator=g)
    u3[1:4] = torch.nn.functional.normalize(u3[1:4], dim=0)
    u3[6:8] = torch.rand((2, 64, 64), generator=g)
    u3_orig = u3.clone()

    out3 = coarsen_undertone_to_soft_blob(u3, sigma=3.5)
    assert out3.shape == u3.shape
    assert torch.equal(u3, u3_orig), "3D input undertone was mutated in-place!"

    u4 = u3.unsqueeze(0).repeat(3, 1, 1, 1)
    u4_orig = u4.clone()
    out4 = coarsen_undertone_to_soft_blob(u4, sigma=3.5)
    assert out4.shape == u4.shape
    assert torch.equal(u4, u4_orig), "4D batch undertone was mutated in-place!"


def test_coarsen_undertone_resolution_invariance() -> None:
    """Scaled blur keeps coarsening strength consistent across 256/512/768/1024 latent grids."""
    l1_diffs: List[float] = []
    for side in (32, 64, 96, 128):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, side),
            torch.linspace(-1.0, 1.0, side),
            indexing="ij",
        )
        r2 = xx * xx + yy * yy
        depth = torch.where(r2 < 0.25, 0.75 + 0.20 * (1.0 - r2 / 0.25).clamp_min(0.0).sqrt(), 0.20 + 0.15 * (yy + 1.0) * 0.5)
        b = extract_undertone_from_real_image(depth, out_h=side, out_w=side, patch_size=2)
        c = coarsen_undertone_to_soft_blob(b.undertone, sigma=3.5, scale_to_resolution=True)
        l1_diffs.append(float((c - b.undertone).abs().mean().item()))

    # Across 4x linear resolution scaling (32 -> 128), blur delta stays tightly clustered (< 0.01 spread)
    assert max(l1_diffs) - min(l1_diffs) < 0.01, f"Resolution drift in soft-blob blur: {l1_diffs}"


# --------------------------------------------------------------------------- 2. Four-Way 3D Coordinate Parity

def _make_sphere_depth(side: int = 64) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, side), np.linspace(-1.0, 1.0, side), indexing="ij")
    r2 = xx * xx + yy * yy
    rad2 = 0.22
    fg = r2 < rad2
    bg_depth = 0.12 + 0.18 * np.clip((yy - 0.10) / 0.90, 0.0, 1.0)
    sp_depth = 0.60 + 0.35 * np.sqrt(np.clip(1.0 - r2 / rad2, 0.0, 1.0))
    depth = np.where(fg, sp_depth, bg_depth).astype(np.float32)
    return depth, fg.astype(np.float32)


def test_four_way_3d_canonical_coordinate_parity() -> None:
    """All 4 undertone generators must share (+X right, +Y up, -Z toward cam), upper-left clay, and floor-only mask."""
    side = 64
    depth, fg_mask = _make_sphere_depth(side)

    # 1. Runtime analytical raytracer (scene3d.py)
    spec_front = Scene3DSpec(
        archetype="test",
        assembly="single_sphere",
        seed=1,
        fov_deg=50.0,
        pitch_deg=0.0,
        yaw_deg=0.0,
        cam_pos=(0.0, 1.2, 0.0),
        light_dir=(-0.45, 0.78, -0.43),
        primitives=[
            Primitive3D(kind="sphere", object_id=4, role="blob", center=(0.0, 1.2, 3.0), params=(0.65,)),
        ],
    )
    snap_front = render_scene_3d(spec_front, height=128, width=128)
    b_scene = undertone_from_scene_snap(snap_front, out_h=side, out_w=side, patch_size=2)

    # 2. Real-image depth extractor (blob_undertone.py)
    b_real = extract_undertone_from_real_image(torch.from_numpy(depth), out_h=side, out_w=side, patch_size=2)

    # 3. Level-2 primitive fitter (primitive_blob_fitter.py)
    b_fit, _ = fit_primitive_blobs_from_masks_and_depth(
        depth, [fg_mask], out_h=side, out_w=side, patch_size=2, shape_policy="ellipsoid", seed=7
    )

    # 4. Custom primitives builder (primitive_blob_fitter.py)
    b_cust = build_custom_primitives_undertone(
        [
            FittedPrimitive3D(
                shape="ellipsoid",
                rank_id=1,
                center_xy=(0.0, 0.0),
                angle_rad=0.0,
                radii_xy=(0.47, 0.47),
                depth_base=0.72,
                depth_thickness=0.22,
                area_frac=0.17,
            )
        ],
        out_h=side,
        out_w=side,
        patch_size=2,
    )

    for name, b in [
        ("scene3d", b_scene),
        ("real_depth", b_real),
        ("prim_fitter", b_fit),
        ("custom_prims", b_cust),
    ]:
        u = b.undertone
        fg = u[6] > 0.5
        assert int(fg.sum()) > 50, f"{name}: foreground too small"
        yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, side), torch.linspace(-1.0, 1.0, side), indexing="ij")

        # Normals: +X right, +Y up (top of image has yy < 0), -Z toward camera
        nx_right = float(u[1][fg & (xx > 0.12)].mean())
        nx_left = float(u[1][fg & (xx < -0.12)].mean())
        ny_top = float(u[2][fg & (yy < -0.12)].mean())
        ny_bot = float(u[2][fg & (yy > 0.12)].mean())
        nz_fg = float(u[3][fg].mean())

        assert nx_right > 0.25 and nx_left < -0.25, f"{name}: bad nx ({nx_left:.3f}, {nx_right:.3f})"
        assert ny_top > 0.25 and ny_bot < -0.25, f"{name}: bad ny ({ny_top:.3f}, {ny_bot:.3f})"
        assert nz_fg < -0.50, f"{name}: bad nz ({nz_fg:.3f}, expected negative toward camera)"

        # Clay key light from upper-left-front: top-left brighter than bottom-right
        clay_tl = float(u[15][fg & (xx < -0.05) & (yy < -0.05)].mean())
        clay_br = float(u[15][fg & (xx > 0.05) & (yy > 0.05)].mean())
        assert clay_tl > clay_br + 0.15, f"{name}: inverted clay shading (TL={clay_tl:.3f} vs BR={clay_br:.3f})"

        # Surface mask: floor only (bottom background lit, top sky background near zero)
        bg_top = float(u[7][(~fg) & (yy < -0.45)].mean())
        bg_bot = float(u[7][(~fg) & (yy > 0.55)].mean())
        assert bg_top < 0.05, f"{name}: sky incorrectly marked as support surface ({bg_top:.3f})"
        assert bg_bot > 0.30, f"{name}: floor missing from support surface ({bg_bot:.3f})"


def test_scene_snap_camera_space_local3d_orbit_invariance() -> None:
    """Rotating the camera 90 degrees around a sphere keeps camera-space local_3d X consistent."""
    b0 = undertone_from_scene_snap(
        render_scene_3d(
            Scene3DSpec(
                archetype="test",
                assembly="orbit0",
                seed=1,
                pitch_deg=0.0,
                yaw_deg=0.0,
                cam_pos=(0.0, 1.2, 0.0),
                primitives=[Primitive3D(kind="sphere", object_id=4, role="blob", center=(0.0, 1.2, 3.0), params=(0.65,))],
            ),
            height=128,
            width=128,
        ),
        out_h=64,
        out_w=64,
        patch_size=2,
    )
    b90 = undertone_from_scene_snap(
        render_scene_3d(
            Scene3DSpec(
                archetype="test",
                assembly="orbit90",
                seed=1,
                pitch_deg=0.0,
                yaw_deg=90.0,
                cam_pos=(0.0, 1.2, 0.0),
                primitives=[Primitive3D(kind="sphere", object_id=4, role="blob", center=(3.0, 1.2, 0.0), params=(0.65,))],
            ),
            height=128,
            width=128,
        ),
        out_h=64,
        out_w=64,
        patch_size=2,
    )
    _, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, 64), torch.linspace(-1.0, 1.0, 64), indexing="ij")
    m0 = (b0.undertone[6] > 0.5) & (xx > 0.12)
    m90 = (b90.undertone[6] > 0.5) & (xx > 0.12)
    lx0 = float(b0.undertone[12][m0].mean())
    lx90 = float(b90.undertone[12][m90].mean())
    assert lx0 > 0.30 and lx90 > 0.30 and abs(lx0 - lx90) < 0.05, f"local_3d broke under 90deg orbit: {lx0:.3f} vs {lx90:.3f}"


def test_grad_depth_resolution_invariance() -> None:
    d64, _ = _make_sphere_depth(64)
    d128, _ = _make_sphere_depth(128)
    u64 = extract_undertone_from_real_image(torch.from_numpy(d64), out_h=64, out_w=64, patch_size=2).undertone
    u128 = extract_undertone_from_real_image(torch.from_numpy(d128), out_h=128, out_w=128, patch_size=2).undertone
    # Measure smooth interior of sphere (excluding 1px step discontinuity rim whose area scales as 1/N)
    yy64, xx64 = torch.meshgrid(torch.linspace(-1.0, 1.0, 64), torch.linspace(-1.0, 1.0, 64), indexing="ij")
    yy128, xx128 = torch.meshgrid(torch.linspace(-1.0, 1.0, 128), torch.linspace(-1.0, 1.0, 128), indexing="ij")
    in64 = (xx64 * xx64 + yy64 * yy64) < 0.14
    in128 = (xx128 * xx128 + yy128 * yy128) < 0.14
    g64 = float(u64[4:6, in64].abs().mean())
    g128 = float(u128[4:6, in128].abs().mean())
    ratio = g128 / max(g64, 1e-6)
    assert 0.90 < ratio < 1.12, f"Smooth interior grad_depth drifted across 64 vs 128: {g64:.4f} vs {g128:.4f}"


# --------------------------------------------------------------------------- 3. Chunked Store & cm_l0 / Legacy Fallback

def _write_synthetic_shard(
    path: Path,
    n: int,
    lat_h: int,
    lat_w: int,
    source_id: int,
    *,
    include_cm_l0: bool = True,
    flat_depth: bool = False,
) -> None:
    gh, gw = lat_h // 2, lat_w // 2
    u_l0 = torch.randn((n, 16, lat_h, lat_w), dtype=torch.float16) * 0.3
    if flat_depth:
        u_l0[:, 0].fill_(0.0)
    else:
        yy = torch.linspace(-1.0, 1.0, lat_h).view(1, lat_h, 1).expand(n, lat_h, lat_w)
        u_l0[:, 0] = yy.to(torch.float16)
    u_l2 = torch.randn((n, 16, lat_h, lat_w), dtype=torch.float16) * 0.3
    cm_l2 = torch.full((n, gh * gw), 2, dtype=torch.uint8)
    tok_per_row = 12
    sec_per_row = 4
    payload: Dict[str, object] = {
        "bucket": f"{lat_w * 8}x{lat_h * 8}",
        "sample_ids": [f"sid_{source_id}_{path.stem}_{i}" for i in range(n)],
        "source_id": torch.full((n,), source_id, dtype=torch.int16),
        "latents": torch.randn((n, 32, lat_h, lat_w), dtype=torch.float16),
        "u_l0": u_l0,
        "u_l2": u_l2,
        "cm_l2": cm_l2,
        "edit_bbox": torch.zeros((n, 4), dtype=torch.float32),
        "nat_cond": torch.randn((n * tok_per_row, 2048), dtype=torch.bfloat16) * 0.05,
        "nat_offsets": torch.arange(0, (n + 1) * tok_per_row, tok_per_row, dtype=torch.int64),
        "sec_embs": torch.randn((n * sec_per_row, 2048), dtype=torch.bfloat16) * 0.05,
        "sec_roles": torch.zeros((n * sec_per_row,), dtype=torch.uint8),
        "sec_facets": torch.zeros((n * sec_per_row,), dtype=torch.uint8),
        "sec_provs": torch.zeros((n * sec_per_row,), dtype=torch.uint8),
        "sec_offsets": torch.arange(0, (n + 1) * sec_per_row, sec_per_row, dtype=torch.int64),
    }
    if include_cm_l0:
        payload["cm_l0"] = torch.full((n, gh * gw), 1, dtype=torch.uint8)
    torch.save(payload, path)


def test_chunked_bucket_store_cm_l0_and_microbatch_guards(tmp_path: Path) -> None:
    shards = tmp_path / "shards_256"
    bdir = shards / "256x256"
    bdir.mkdir(parents=True)
    torch.save(
        {
            "uncond_emb": torch.zeros((1, MAX_SEQ_LEN, 2048), dtype=torch.bfloat16),
            "uncond_mask": torch.ones((1, MAX_SEQ_LEN), dtype=torch.bool),
        },
        shards / "uncond.pt",
    )

    # Multi-chunk shards for normal 3D pool, legacy shard without cm_l0, and flat 2D lineart + glyph pools
    _write_synthetic_shard(bdir / "part_r0_c000.pt", 4, 32, 32, SOURCE_TO_INT["pxhere_cc0_v2"], include_cm_l0=True)
    _write_synthetic_shard(bdir / "part_r0_c001.pt", 4, 32, 32, SOURCE_TO_INT["pxhere_cc0_v2"], include_cm_l0=True)
    _write_synthetic_shard(bdir / "part_r1_c000.pt", 4, 32, 32, SOURCE_TO_INT["z_anime_distill8_v2"], include_cm_l0=False)
    _write_synthetic_shard(bdir / "part_r2_c000.pt", 4, 32, 32, SOURCE_TO_INT["bw_lineart_apache_v2"], include_cm_l0=True)
    _write_synthetic_shard(bdir / "part_r3_c000.pt", 4, 32, 32, SOURCE_TO_INT["synth_glyph_cards_v2"], include_cm_l0=True)
    _write_synthetic_shard(bdir / "part_r4_c000.pt", 4, 32, 32, SOURCE_TO_INT["z_text_scenes_v2"], include_cm_l0=True, flat_depth=True)

    store = ApacheMmapBucketStore(shards)
    assert store.bucket_totals["256x256"] == 24
    assert len(store.index_by_bucket_source[("256x256", "pxhere_cc0_v2")]) == 8

    # Sample pxhere -> cm_l0 == 1, cm_l2 == 2; legacy anime shard falls back cm_l0 -> cm_l2 (== 2)
    raw_px = store.sample_batch("256x256", "pxhere_cc0_v2", 4, random.Random(1))
    assert int(raw_px["cm_l0"].min()) == 1 and int(raw_px["cm_l2"].min()) == 2
    raw_leg = store.sample_batch("256x256", "z_anime_distill8_v2", 4, random.Random(2))
    assert torch.equal(raw_leg["cm_l0"], raw_leg["cm_l2"])

    # Prepare microbatches: check cm_in matches L0/L1 (==1) vs L2 (==2), and check valid_3d_spine guard
    mb_px = tr.prepare_chicken_microbatch_cpu(store, "pxhere_cc0_v2", "256x256", 32, random.Random(99))
    assert bool(mb_px["valid_3d_spine"].all()), "Normal 3D scene should have valid_3d_spine=True"
    seen_cm_vals = set(int(mb_px["cm_in"][i, 0].item()) for i in range(32))
    assert seen_cm_vals == {1, 2}, f"Expected both cm_l0 (1) and cm_l2 (2) routed into cm_in, got {seen_cm_vals}"
    for i in range(32):
        if float(mb_px["loose"][i]) >= 0.60:
            assert int(mb_px["cm_in"][i, 0]) == 2, "L2 loose blob must use cm_l2"
        else:
            assert int(mb_px["cm_in"][i, 0]) == 1, "L0/L1/bare must use cm_l0"

    for flat_src in ("bw_lineart_apache_v2", "synth_glyph_cards_v2", "z_text_scenes_v2"):
        mb_flat = tr.prepare_chicken_microbatch_cpu(store, flat_src, "256x256", 8, random.Random(7))
        assert not bool(mb_flat["valid_3d_spine"].any()), f"{flat_src} must mask valid_3d_spine=False"
        assert float(mb_flat["active"].abs().max()) == 0.0, f"{flat_src} must disable active 3D conditioning"

    # Weights preset core_v2 covers all 5 sources in store cleanly; base preset MUST fail loudly!
    pairs, weights = tr.build_step_schedule_weights(store, weights_preset="core_v2", strict_coverage=True)
    assert len(pairs) == 5 and abs(sum(weights) - 1.0) < 1e-6
    with pytest.raises(RuntimeError, match="assigns 0% weight"):
        tr.build_step_schedule_weights(store, weights_preset="base", strict_coverage=True)


# --------------------------------------------------------------------------- 4. Core v2 Weight Coverage, Polish Cutoff & CLI

def test_core_v2_weights_cover_all_active_apache_datasets() -> None:
    from lucia_flow_exp.chicken_run.corpus import QUARANTINED_NON_COMMERCIAL_DATASETS

    excluded_default = {"nhr_edit", "nhr_edit_w2"}
    active = [d for d in APACHE_BASE_DATASETS if d not in excluded_default]
    missing = [d for d in active if d not in tr.TARGET_CORE_V2_WEIGHTS]
    assert not missing, f"Active APACHE_BASE_DATASETS missing from TARGET_CORE_V2_WEIGHTS: {missing}"
    for td in CORE_V2_WAVE_D_TEXT_DATASETS:
        assert td in tr.TARGET_CORE_V2_WEIGHTS and td in SOURCE_TO_INT
    # Quarantine regression gate: ZERO OmniEdit or Flickr2K in any active preset or APACHE_BASE_DATASETS!
    assert not (set(tr.TARGET_CORE_V2_WEIGHTS.keys()) & QUARANTINED_NON_COMMERCIAL_DATASETS)
    assert not (set(tr.TARGET_APACHE_WEIGHTS.keys()) & QUARANTINED_NON_COMMERCIAL_DATASETS)
    assert not (set(APACHE_BASE_DATASETS) & QUARANTINED_NON_COMMERCIAL_DATASETS)


def test_patch_mask_end_frac_and_eval_stratification() -> None:
    assert tr.should_apply_patch_mask(0, 10000, 0.30, 0.70) is True
    assert tr.should_apply_patch_mask(6999, 10000, 0.30, 0.70) is True
    assert tr.should_apply_patch_mask(7000, 10000, 0.30, 0.70) is False
    assert tr.should_apply_patch_mask(9999, 10000, 0.30, 0.70) is False
    assert tr.should_apply_patch_mask(0, 10000, 0.0, 0.70) is False

    fake_eval = [
        {"sample_id": "a", "dataset": "pd12m_highres"},
        {"sample_id": "b", "dataset": "z_anime_distill8_v2"},
        {"sample_id": "c", "dataset": "z_cartoon_saturday_v2"},
        {"sample_id": "d", "dataset": "arb_objaverse_cc0_v2"},
        {"sample_id": "e", "dataset": "z_text_scenes_v2"},
        {"sample_id": "f", "dataset": "pxhere_cc0_v2"},
        {"sample_id": "g", "dataset": "qwen_deepfashion_fused"},
    ]
    picked = tr.select_stratified_eval_rows(fake_eval, k=6)
    picked_ds = [r["dataset"] for r in picked]
    assert picked_ds == [
        "z_anime_distill8_v2",
        "z_cartoon_saturday_v2",
        "arb_objaverse_cc0_v2",
        "z_text_scenes_v2",
        "pxhere_cc0_v2",
        "qwen_deepfashion_fused",
    ]


def test_trainer_cli_help_exposes_core_v2_flags() -> None:
    proc = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "train_chicken_run_apache_ddp.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    for flag in (
        "--extraction-prefixes",
        "--max-rows-per-part",
        "--patch-mask-end-frac",
        "--eval-method",
        "--eval-steps",
        "core_v2",
    ):
        assert flag in proc.stdout, f"Missing {flag!r} in trainer --help output"
