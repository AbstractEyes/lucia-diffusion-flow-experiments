"""Unit, mathematical-invariant, and parity tests for imprint_3d (runtime 3D blobs + deterministic undertone + hip adapter)."""

from __future__ import annotations

import math
import pytest
import torch

from geofractal.model.unified_flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from lucia_flow_exp.imprint_3d import (
    BACKGROUND_ARCHETYPES,
    BLOB_ASSEMBLIES,
    ID_FIRST_BLOB,
    UNDERTONE_CHANNELS,
    Hip3DWrappedUnifiedFlowDiT,
    build_random_scene_spec,
    compute_subpredictor_3d_loss,
    extract_undertone_from_real_image,
    make_blob_correlated_noise,
    render_scene_3d,
    undertone_from_scene_snap,
)


def _tiny_dit() -> UnifiedFlowDiT:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,  # 4ch * 2 * 2
        hidden_dim=64,
        cond_dim=32,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        phase_pairs=8,
        layer_modes=("chordal", "softmax", "chordal", "softmax"),
        find_layers=(1, 3),
        flow_shift=2.5,
    )
    torch.manual_seed(11)
    dit = UnifiedFlowDiT(cfg)
    with torch.no_grad():
        dit.patch_out.weight.normal_(std=0.05)
    return dit


def test_runtime_3d_all_archetypes_and_assemblies_render_cleanly():
    for idx, arch in enumerate(BACKGROUND_ARCHETYPES):
        asm = BLOB_ASSEMBLIES[idx % len(BLOB_ASSEMBLIES)]
        spec = build_random_scene_spec(seed=100 + idx, archetype=arch, assembly=asm)
        snap = render_scene_3d(spec, height=64, width=64)
        assert snap.depth_inv.shape == (64, 64)
        assert snap.normals_cam.shape == (64, 64, 3)
        assert snap.clay_rgb.shape == (64, 64, 3)
        assert torch.isfinite(snap.depth_inv).all()
        assert torch.isfinite(snap.normals_cam).all()
        assert torch.isfinite(snap.clay_rgb).all()
        # Normals are unit-length
        norms = snap.normals_cam.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
        # Foreground blobs are visibly present and grounded
        assert float(snap.fg_mask.sum().item()) > 10.0, f"{arch}/{asm} had no visible blobs"


def test_early_deterministic_cluster_pruning_and_depth_ranking():
    spec = build_random_scene_spec(seed=42, archetype="table_and_wall", assembly="tabletop_still_life")
    snap = render_scene_3d(spec, height=64, width=64)
    # Inject a tiny 1-pixel sliver object (id=99) that MUST be deterministically pruned at min_tokens=2
    obj_with_sliver = snap.object_id.clone()
    obj_with_sliver[5, 5] = 99
    snap_mod = type(snap)(**{**snap.__dict__, "object_id": obj_with_sliver})

    bundle = undertone_from_scene_snap(snap_mod, out_h=64, out_w=64, patch_size=2, min_tokens=2)
    assert bundle.undertone.shape == (UNDERTONE_CHANNELS, 64, 64)
    assert 99 in bundle.pruned_object_ids
    assert len(bundle.surviving_clusters) >= 2
    # Depth-sorted nearest-to-farthest (higher depth_inv first)
    depths = [c.mean_depth_inv for c in bundle.surviving_clusters]
    assert depths == sorted(depths, reverse=True)
    # Simplex codes inside surviving clusters are unit-norm, background is exact 0
    bg_code_norm = bundle.undertone[8:12, bundle.cluster_map == 0].abs().max().item()
    assert bg_code_norm == 0.0
    fg_code_norms = bundle.undertone[8:12, bundle.cluster_map > 0].norm(dim=0)
    assert torch.allclose(fg_code_norms, torch.ones_like(fg_code_norms), atol=1e-5)


def test_real_image_deterministic_extractor_matches_undertone_contract():
    spec = build_random_scene_spec(seed=77, archetype="courtyard_terrace", assembly="multi_monolith_cluster")
    snap = render_scene_3d(spec, height=64, width=64)
    # Pretend we ONLY received a pretrained depth map from a real photograph (zero 3D ground truth!)
    real_bundle = extract_undertone_from_real_image(snap.depth_inv, out_h=64, out_w=64, patch_size=2, min_tokens=2)
    assert real_bundle.undertone.shape == (UNDERTONE_CHANNELS, 64, 64)
    assert torch.isfinite(real_bundle.undertone).all()
    assert len(real_bundle.surviving_clusters) >= 1
    # Depth channel matches input depth identically
    rec_depth = (real_bundle.undertone[0] + 1.0) * 0.5
    assert (rec_depth - snap.depth_inv).abs().mean().item() < 0.02


def test_blob_correlated_noise_preserves_zero_mean_unit_variance_and_intra_cluster_correlation():
    # Two large non-overlapping clusters on a 32x32 grid, many channels for low MC variance
    cm = torch.zeros((32, 32), dtype=torch.int64)
    cm[2:14, 2:14] = 1
    cm[18:30, 18:30] = 2
    B, C, H, W = 256, 32, 32, 32
    rho = 0.5
    g = torch.Generator().manual_seed(1234)
    eps = make_blob_correlated_noise((B, C, H, W), cm, undertone=None, rho=rho, generator=g)

    # Marginal mean ~ 0, variance ~ 1 everywhere (both foreground blobs and background!)
    fg_vals = eps[:, :, cm > 0]
    bg_vals = eps[:, :, cm == 0]
    assert abs(float(fg_vals.mean().item())) < 0.03
    assert abs(float(fg_vals.var().item()) - 1.0) < 0.04
    assert abs(float(bg_vals.mean().item())) < 0.03
    assert abs(float(bg_vals.var().item()) - 1.0) < 0.04

    # Two pixels inside SAME cluster 1 must correlate at ~ rho^2 = 0.25
    p1 = eps[:, :, 4, 4].flatten()
    p2 = eps[:, :, 10, 10].flatten()
    p_other = eps[:, :, 22, 22].flatten()
    corr_same = float((p1 * p2).mean().item())
    corr_diff = float((p1 * p_other).mean().item())
    assert abs(corr_same - (rho ** 2)) < 0.04, f"Expected intra-cluster corr ~{rho**2}, got {corr_same}"
    assert abs(corr_diff) < 0.04, f"Expected inter-cluster corr ~0, got {corr_diff}"


def test_hip_adapter_zero_born_bit_exact_snap_out_and_subpredictor_learning():
    dit = _tiny_dit()
    wrapped = Hip3DWrappedUnifiedFlowDiT(dit, channels=4, patch_size=2, inner_dim=32, with_subpredictor=True)

    spec = build_random_scene_spec(seed=5, archetype="table_and_wall", assembly="tabletop_still_life")
    snap = render_scene_3d(spec, height=16, width=16)
    b = undertone_from_scene_snap(snap, out_h=16, out_w=16, patch_size=2, min_tokens=1)
    u_batch = torch.stack([b.undertone, b.undertone.flip(-1)], dim=0)

    torch.manual_seed(9)
    x = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.35, 0.72])
    cond = torch.randn(2, 6, 32)
    cmask = torch.ones(2, 6, dtype=torch.bool)

    # 1. Zero-born init: hip_scale=1.0 equals hip_scale=0.0 bit-exactly!
    v_bare = wrapped(x, t, cond, cmask, undertone=u_batch, hip_scale=0.0)
    v_init = wrapped(x, t, cond, cmask, undertone=u_batch, hip_scale=1.0)
    assert (v_bare - v_init).abs().max().item() == 0.0

    # 2. Freeze trunk, train hip adapter + 3D sub-predictor for 15 steps -> both losses drop sharply!
    for p in wrapped.dit.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in wrapped.parameters() if p.requires_grad], lr=5e-3)
    target = torch.randn_like(x)
    loss_start = None
    loss_end = None
    for step in range(20):
        opt.zero_grad()
        v_pred, pred_3d = wrapped(x, t, cond, cmask, undertone=u_batch, hip_scale=1.0, return_3d_pred=True)
        l_flow = (v_pred - target).pow(2).mean()
        l_3d = compute_subpredictor_3d_loss(pred_3d, u_batch)["loss_3d"]
        loss = l_flow + 0.5 * l_3d
        loss.backward()
        opt.step()
        if step == 0:
            loss_start = float(loss.item())
        loss_end = float(loss.item())
    assert loss_end < loss_start * 0.65, f"Expected joint hip+3D loss to drop: {loss_start:.4f} -> {loss_end:.4f}"

    # 3. After training, hip_scale=0.0 STILL snaps out bit-exactly to the original bare trunk!
    v_after_snap = wrapped(x, t, cond, cmask, undertone=u_batch, hip_scale=0.0)
    assert (v_after_snap - v_bare).abs().max().item() == 0.0
    # And hip_scale=1.0 actively modifies the velocity field
    v_after_armed = wrapped(x, t, cond, cmask, undertone=u_batch, hip_scale=1.0)
    assert (v_after_armed - v_bare).abs().max().item() > 1e-3

    # 4. Midpoint ODE sampling from blob-correlated noise runs cleanly
    z_samp = wrapped.cfg_sample_3d(
        cond, cmask,
        undertone=u_batch,
        cluster_map=torch.stack([b.cluster_map, b.cluster_map.flip(-1)], dim=0),
        rho_blob_noise=0.35,
        hip_scale=1.0,
        h_lat=16, w_lat=16, steps=4, cfg=1.0,
    )
    assert z_samp.shape == (2, 4, 16, 16)
    assert torch.isfinite(z_samp).all()


def test_all_scene3d_prompts_pass_vocabulary_linter():
    from lucia_flow_exp.imprint_3d import CAMERA_PROFILES
    from lucia_flow_exp.imprint_layers import assert_safe_prompt

    assert len(BACKGROUND_ARCHETYPES) == 20
    assert len(BLOB_ASSEMBLIES) == 8
    assert len(CAMERA_PROFILES) == 6
    for i, arch in enumerate(BACKGROUND_ARCHETYPES):
        for j, asm in enumerate(BLOB_ASSEMBLIES):
            cprof = CAMERA_PROFILES[(i + j) % len(CAMERA_PROFILES)]
            spec = build_random_scene_spec(seed=100 + i * 10 + j, archetype=arch, assembly=asm, camera_profile=cprof)
            assert_safe_prompt(spec.scene_prompt, context=f"{arch}/{asm}/{cprof}")
            # Spot-render all 20 environments & 8 assemblies to guarantee finite geometry
            if j == (i % len(BLOB_ASSEMBLIES)):
                snap = render_scene_3d(spec, height=32, width=32)
                assert torch.isfinite(snap.depth_inv).all()
                assert torch.isfinite(snap.normals_cam).all()
                assert snap.fg_mask.sum().item() > 0


def test_patchify_matches_canonical_geofractal_c007():
    from geofractal.model.unified_flow_dit.real_image_pipeline import patchify_latents, unpatchify_latents
    from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d

    x = torch.randn(2, 32, 16, 16)
    tok_ours, gh, gw = _patchify_4d(x, patch_size=2)
    tok_ref = patchify_latents(x, patch_size=2)
    assert gh == 8 and gw == 8
    assert (tok_ours - tok_ref).abs().max().item() == 0.0
    rec_ours = _unpatchify_4d(tok_ours, gh, gw, channels=32, patch_size=2)
    rec_ref = unpatchify_latents(tok_ref, grid_size=8, channels=32, patch_size=2)
    assert (rec_ours - rec_ref).abs().max().item() == 0.0
    assert (rec_ours - x).abs().max().item() == 0.0


def test_3point_hip_adapter_and_readout_routing():
    from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
    from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig
    from lucia_flow_exp.optim_ablation import _is_readout_matrix

    assert LuciaSceneDocumentEncoderConfig is not None

    cfg = UnifiedFlowDiTConfig(
        patch_dim=16, hidden_dim=64, cond_dim=32, num_layers=6, num_heads=4,
        mlp_ratio=2.0, find_layers=(), fast_sdpa=False,
    )
    dit = UnifiedFlowDiT(cfg)
    wrapped = Hip3DWrappedUnifiedFlowDiT(
        dit, channels=4, patch_size=2, inner_dim=32,
        use_mid_injection=True, use_late_injection=True, with_subpredictor=True,
    )
    assert wrapped.hip_late is not None
    x = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.3, 0.7])
    cond = torch.randn(2, 6, 32)
    cmask = torch.ones(2, 6, dtype=torch.bool)
    u = torch.randn(2, UNDERTONE_CHANNELS, 16, 16)
    v_bare = wrapped(x, t, cond, cmask, undertone=None, hip_scale=1.0)
    v_init = wrapped(x, t, cond, cmask, undertone=u, hip_scale=1.0)
    assert (v_bare - v_init).abs().max().item() == 0.0
    assert _is_readout_matrix("hip_late.out_proj.weight")
    assert _is_readout_matrix("dit.blocks.0.attn.qkv.lora_B.default.weight")
    assert _is_readout_matrix("subpredictor.head.weight")
    assert not _is_readout_matrix("dit.blocks.0.attn.qkv.lora_A.default.weight")


