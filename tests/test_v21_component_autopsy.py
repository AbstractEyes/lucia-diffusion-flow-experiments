"""Comprehensive CPU unit & end-to-end tests for `scripts/diagnose_v21_components_and_oplora.py`."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

_EXP_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    str(_EXP_ROOT / "src"),
    str(_EXP_ROOT / "scripts"),
    "/home/antigravity/AbstractEyes/geofractal/src",
    "/home/antigravity/AbstractEyes/geolip-svd-triton",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import diagnose_v21_components_and_oplora as diag
from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
)
from lucia_flow_exp.chicken_run.svd_oplora import (
    attach_oplora_to_dit,
    extract_oplora_adapter_state_dict,
)


def _make_full_tiny_dit(seed: int = 101) -> UnifiedFlowDiT:
    """Build a miniature 4-layer UnifiedFlowDiT with ALL v2.1 organs wired (SceneDoc + Bridge + 3D + Coop)."""
    torch.manual_seed(seed)
    L, D, H, imp_dim = 4, 64, 4, 32
    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,   # 32-ch * 2x2 patch
        hidden_dim=D,
        cond_dim=64,
        num_layers=L,
        num_heads=H,
        mlp_ratio=2.0,
        rotary_kind="golden_irrational",
        rotary_theta=10000.0,
        layer_modes=None,
        find_layers=tuple(range(1, L, 2)),
        phase_pairs=4,
        init_find_gain=8.0,
        fast_sdpa=True,
        flow_shift=3.0,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(
            input_dim=64,
            scene_dim=D,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            use_facet_tokens=True,
        ),
        layer_indices=tuple(range(0, L, 2)),
    )
    dit.scene_encoder.enable_reasoning_strength()
    dit.attach_cond_bridge(
        bridge_dim=D,
        num_layers=1,
        num_heads=H,
        mlp_ratio=2.0,
        scene_fusion_dim=D,
    )
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            inner_dim=imp_dim,
            patch_size=2,
            encoder_layers=1,
            mlp_ratio=2.0,
            inject_early=True,
            mid_layer_idx=L // 2,
            late_layer_idx=L - 1,
            with_subpredictor=True,
            use_looseness_taper=True,
            auto_attenuate_edges=True,
        ),
        dtype=torch.float32,
    )
    dit.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(imprint3d_dim=imp_dim, scene_dim=D, num_heads=4),
        dtype=torch.float32,
    )
    # Give zero-born outputs non-zero pretrained-like scale so hooks/gradients are live
    with torch.no_grad():
        nn.init.normal_(dit.patch_out.weight, std=0.05)
        for blk in dit.blocks:
            nn.init.normal_(blk.ada_ln.weight, std=0.05)
        for sc in dit.scene_conditioners.values():
            nn.init.normal_(sc.out_proj.weight, std=0.05)
            nn.init.normal_(sc.global_ada.weight, std=0.05)
    dit.eval()
    return dit


def _make_fake_batch(B: int = 2, lat_h: int = 8, lat_w: int = 8, cond_dim: int = 64, seed: int = 7) -> dict:
    g = torch.Generator("cpu").manual_seed(seed)
    gh, gw = lat_h // 2, lat_w // 2
    b = {
        "lat_h": lat_h,
        "lat_w": lat_w,
        "gh": gh,
        "gw": gw,
        "x0": torch.randn((B, 32, lat_h, lat_w), generator=g),
        "spatial_weight": torch.ones((B, gh * gw, 1)),
        "u_gt": torch.randn((B, 16, lat_h, lat_w), generator=g).clamp(-1.0, 1.0),
        "cm_in": torch.randint(0, 3, (B, gh, gw), generator=g, dtype=torch.long),
        "valid_3d": torch.ones((B,), dtype=torch.bool),
        "cond": torch.randn((B, 6, cond_dim), generator=g),
        "cmask": torch.ones((B, 6), dtype=torch.bool),
    }
    for dn in ("quick", "medium", "deep"):
        b[f"sec_{dn}_embs"] = torch.randn((B, 4, cond_dim), generator=g)
        b[f"sec_{dn}_roles"] = torch.tensor([[0, 1, 2, 3]] * B, dtype=torch.long)
        b[f"sec_{dn}_facets"] = torch.tensor([[0, 1, 2, 3]] * B, dtype=torch.long)
        b[f"sec_{dn}_provs"] = torch.tensor([[0, 1, 2, 0]] * B, dtype=torch.long)
        b[f"sec_{dn}_valid"] = torch.ones((B, 4), dtype=torch.bool)
    return b


def test_bmo_one_sided_and_joint_leak_invariants() -> None:
    """Verify exact E11/E12/E21/E22 leak decomposition per bmo 20261227T155900Z."""
    n = 16
    I = torch.eye(n, dtype=torch.float64)
    U_k = I[:, :4]
    V_k = I[:, :4]

    # E11: pure top-k x top-k -> joint=1, left=1, right=1, pure_complement=0
    E11 = torch.zeros((n, n), dtype=torch.float64)
    E11[:4, :4] = 1.0
    r11 = diag.one_sided_and_joint_leaks(E11, U_k, V_k)
    assert r11["joint_leak_norm"] == pytest.approx(1.0, abs=1e-12)
    assert r11["left_leak_norm"] == pytest.approx(1.0, abs=1e-12)
    assert r11["right_leak_norm"] == pytest.approx(1.0, abs=1e-12)
    assert r11["pure_complement_frac"] == pytest.approx(0.0, abs=1e-12)

    # E12: top-k left x complement right -> joint=0, left=1, right=0, pure_complement=0
    E12 = torch.zeros((n, n), dtype=torch.float64)
    E12[:4, 4:] = 1.0
    r12 = diag.one_sided_and_joint_leaks(E12, U_k, V_k)
    assert r12["joint_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r12["left_leak_norm"] == pytest.approx(1.0, abs=1e-12)
    assert r12["right_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r12["pure_complement_frac"] == pytest.approx(0.0, abs=1e-12)

    # E21: complement left x top-k right -> joint=0, left=0, right=1, pure_complement=0
    E21 = torch.zeros((n, n), dtype=torch.float64)
    E21[4:, :4] = 1.0
    r21 = diag.one_sided_and_joint_leaks(E21, U_k, V_k)
    assert r21["joint_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r21["left_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r21["right_leak_norm"] == pytest.approx(1.0, abs=1e-12)
    assert r21["pure_complement_frac"] == pytest.approx(0.0, abs=1e-12)

    # E22: pure double-sided complement -> joint=0, left=0, right=0, pure_complement=1
    E22 = torch.zeros((n, n), dtype=torch.float64)
    E22[4:, 4:] = 1.0
    r22 = diag.one_sided_and_joint_leaks(E22, U_k, V_k)
    assert r22["joint_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r22["left_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r22["right_leak_norm"] == pytest.approx(0.0, abs=1e-12)
    assert r22["pure_complement_frac"] == pytest.approx(1.0, abs=1e-12)


def test_svd_stats_intruders_and_grassmann_angles() -> None:
    torch.manual_seed(9)
    w = torch.randn(32, 32)
    w[0] = 0.0  # 1 dead out row
    st = diag.svd_matrix_stats(w)
    assert st["dead_out_rows"] == 1
    assert 1.0 < st["erank"] <= 32.0
    assert st["k_55"] <= st["k_75"] <= st["k_90"]

    # Intruder detection: orthogonal giant rank-1 perturbation creates an intruder in top-8
    I = torch.eye(40)
    w_base = torch.diag(torch.cat([torch.linspace(3.0, 1.0, 16), torch.zeros(24)]))
    dw_intr = torch.zeros((40, 40))
    dw_intr[39, 39] = 10.0
    rep = diag.intruder_dimensions_report(w_base, dw_intr, top_m=4, base_k=16, cos_threshold=0.5)
    assert rep["intruder_count_top8"] >= 1
    assert rep["sigma1_merged_over_base"] > 3.0

    # Grassmann angles: identical vs orthogonal
    a = torch.randn(16, 4) @ torch.randn(4, 16)
    g_same = diag.grassmann_principal_angles(a, a)
    assert g_same["frob_cos"] == pytest.approx(1.0, abs=1e-4)
    assert g_same["grassmann_lr"] == pytest.approx(1.0, abs=1e-4)

    p1 = torch.zeros((16, 16)); p1[:4, :4] = torch.eye(4)
    p2 = torch.zeros((16, 16)); p2[8:12, 8:12] = torch.eye(4)
    g_orth = diag.grassmann_principal_angles(p1, p2)
    assert g_orth["frob_cos"] == pytest.approx(0.0, abs=1e-5)
    assert g_orth["grassmann_lr"] == pytest.approx(0.0, abs=1e-5)


def test_end_to_end_phase_a_and_phase_b_on_tiny_dit(tmp_path: Path) -> None:
    """Exercise A1, A2 (all 19 modes + hooks), A3 (grads + collisions), Sampler A4, and Phase B (OP-LoRA) on CPU."""
    device = torch.device("cpu")
    dit = _make_full_tiny_dit(seed=42)
    base_ckpt = tmp_path / "base.safetensors"
    save_file({f"model.{k}": v.detach().cpu().contiguous() for k, v in dit.state_dict().items()}, str(base_ckpt))
    base_sha = diag.sha256_file(base_ckpt)

    # A1: Spectral & drift census
    a1 = diag.run_phase_a1_spectral_census(dit, polished_ckpt_path=base_ckpt)
    assert a1["total_params"] > 0
    assert a1["special_organs"]["find_gain_completely_dead"] is True
    assert a1["special_organs"]["scene_pentachoron_simplex_volume"] >= 0.0
    assert "blocks.self_attn.qkv" in a1["group_summary"]
    assert a1["group_summary"]["blocks.self_attn.qkv"]["mean_drift_vs_v2_polished"] == 0.0

    # Paired fake trait batches + uncond
    task_batches = {
        "v21_synth_hands_apache": [_make_fake_batch(B=2, seed=11)],
        "v21_synth_niche_ocr_apache": [_make_fake_batch(B=2, seed=22)],
        "core_v2_holdout": [_make_fake_batch(B=2, seed=33)],
    }
    unc_e = torch.zeros((1, 6, 64))
    unc_m = torch.ones((1, 6), dtype=torch.bool)
    eps = torch.randn((2, 32, 8, 8))

    # A2: Hook telemetry
    rec = diag.ComponentHookRecorder(dit)
    rec.attach()
    r_full = diag.eval_batch_mode(
        dit, task_batches["v21_synth_hands_apache"][0],
        t_val=0.50, eps=eps, uncond_emb=unc_e, uncond_mask=unc_m,
        mode="full_text_scene_3d_coop", device=device,
    )
    hook_sum = rec.summarize()
    rec.remove()
    assert math.isfinite(r_full["mse"]) and r_full["r_detrend"] is not None
    assert "L00" in hook_sum["per_layer"] and "L03" in hook_sum["per_layer"]
    assert "cond_bridge.total" in hook_sum["organ_rel_deltas_mean"]
    assert "scene_blob_bridge.s2b" in hook_sum["organ_rel_deltas_mean"]
    assert "self_attn_vs_mlp" in hook_sum["mean_update_cosines"]

    # A2: Test ALL ablation modes including blind-3D-self-feedback & skip_L
    modes = (
        "t2i_scenedoc_deep",
        "t2i_bare_text",
        "scenedoc_only_no_text",
        "scenedoc_lvl1_quick",
        "scenedoc_lvl2_medium",
        "scenedoc_facet_only",
        "scenedoc_shuffled_wrong",
        "scenedoc_no_global_ada",
        "scenedoc_no_xattn",
        "scenedoc_no_bridge_fuser",
        "cond_bridge_off",
        "3d_on_no_coop",
        "blind_self_3d_feedback_l60",
        "blind_self_3d_feedback_l40",
        "skip_L0_1",
        "skip_L2_3",
    )
    for md in modes:
        res = diag.eval_batch_mode(
            dit, task_batches["v21_synth_hands_apache"][0],
            t_val=0.50, eps=eps, uncond_emb=unc_e, uncond_mask=unc_m,
            mode=md, device=device,
        )
        assert math.isfinite(res["mse"]) and math.isfinite(res["roi_mse"]), f"Non-finite in mode {md}"

    # A3: Gradients, Law-D probe, TaskxTask and TimestepxTimestep collisions
    t_regimes = [("HIGH_t", 0.85), ("MID_t", 0.50), ("LOW_t", 0.15)]
    a3 = diag.run_phase_a3_gradient_collisions(dit, task_batches, t_regimes=t_regimes, device=device)
    grad_vecs = a3.pop("_grad_vecs_mem")
    assert all(not p.requires_grad for p in dit.parameters())
    assert "HIGH_t" in a3["task_collisions_by_t_group"]
    assert "v21_synth_hands_apache" in a3["timestep_collisions_by_task_group"]
    assert "probe_layer" in a3["law_d_nullspace_probe"]

    # A4 Sampler: verify all 5 visual intervention modes + step_callback run cleanly
    sc_out = dit.scene_encoder(
        task_batches["v21_synth_hands_apache"][0]["sec_deep_embs"][:1],
        task_batches["v21_synth_hands_apache"][0]["sec_deep_roles"][:1],
        task_batches["v21_synth_hands_apache"][0]["sec_deep_facets"][:1],
        task_batches["v21_synth_hands_apache"][0]["sec_deep_provs"][:1],
        task_batches["v21_synth_hands_apache"][0]["sec_deep_valid"][:1],
        reasoning_level=3,
    )
    sc_tuple = (sc_out.scene_tokens, sc_out.scene_mask, sc_out.scene_global)
    seen_ts = []
    for smode in ("bare_text", "scenedoc_deep", "scenedoc_high_mid_only", "blind_3d_self_feedback", "cond_bridge_off"):
        z = diag._sample_with_custom_intervention(
            dit, lat_h=8, lat_w=8,
            cond=task_batches["v21_synth_hands_apache"][0]["cond"][:1],
            cmask=task_batches["v21_synth_hands_apache"][0]["cmask"][:1],
            uncond=unc_e, umask=unc_m,
            scene_tuple=sc_tuple, mode=smode, seed=123, steps=4, shift=3.0,
            step_callback=(seen_ts.append if smode == "bare_text" else None),
            device=device,
        )
        assert z.shape == (1, 32, 8, 8) and torch.isfinite(z).all()
    assert len(seen_ts) == 4

    # Phase B: Build 2 real OP-LoRA adapters (arm4 e=0.55, arm5 e=0.75) and audit collisions & pathways!
    base_snap = {k: v.detach().clone() for k, v in dit.state_dict().items()}
    adapter_paths = {}
    for arm_name, e_thr, s_seed in [("arm4", 0.55, 501), ("arm5", 0.75, 502)]:
        dit_copy = _make_full_tiny_dit(seed=42)
        attach_oplora_to_dit(dit_copy, rank=4, alpha=4.0, energy_threshold=e_thr)
        torch.manual_seed(s_seed)
        with torch.no_grad():
            for name, p in dit_copy.named_parameters():
                if name.endswith(".lora_B"):
                    nn.init.normal_(p, std=0.05)
        ap = tmp_path / f"{arm_name}.safetensors"
        asd, ameta, _ = extract_oplora_adapter_state_dict(
            dit_copy, None, parent_ckpt_sha256=base_sha, extra_metadata={"arm": arm_name, "energy_threshold": str(e_thr)},
        )
        save_file(asd, str(ap), metadata=ameta)
        adapter_paths[arm_name] = ap

    phase_b = diag.run_phase_b_oplora_audit(
        dit,
        base_ckpt_sha=base_sha,
        adapter_paths=adapter_paths,
        task_batches=task_batches,
        t_regimes=t_regimes,
        uncond_emb=unc_e,
        uncond_mask=unc_m,
        phase_a_grad_vecs=grad_vecs,
        device=device,
    )
    assert phase_b["primary_arm_analyzed"] == "arm5"
    # Verify exact double-sided OP-LoRA orthogonality on standalone deltas!
    for arm_name in ("arm4", "arm5"):
        lk = phase_b["b1_leak_and_intruders"][arm_name]["standalone_leak_max"]
        assert lk["joint_leak_norm"] < 1e-6
        assert lk["left_leak_norm"] < 1e-6
        assert lk["right_leak_norm"] < 1e-6
        assert lk["pure_complement_frac"] > 0.9999
    assert "arm4__vs__arm5" in phase_b["b3_cross_arm_subspace_collisions"]
    assert "attn_plus_w1_no_w2" in phase_b["b2_pathway_isolation"]
    assert "MID_t" in phase_b["b3_arm5_dw_vs_neg_task_grad"]
    assert "self_attn_vs_mlp" in phase_b["b3_arm5_activation_collisions"]["mean_update_cosines"]

    # Base weights must be restored bit-identically after Phase B!
    for k, v0 in base_snap.items():
        assert torch.allclose(dit.state_dict()[k], v0, atol=1e-6), f"Weight drift on {k}"
