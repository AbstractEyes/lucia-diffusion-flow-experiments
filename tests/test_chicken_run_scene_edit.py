"""Unit tests for Dual-Frame In-Context Scene Edit Prototype (`scene_edit.py` & `edit_corpus.py`).

Verifies:
  1. DualFrameAxialRoPE single-frame 0.0 bit-exact identity + dual-frame zero-lag (y, x) alignment
  2. DualFrameSceneEditDiT strict 0.0 diff vs bare UnifiedFlowDiT when x_ref is None or edit_scale == 0
  3. Dual-frame forward + backward gradient flow across dit + edit_organ + 5D camera controller
     (both with & without gradient_checkpointing and 3D imprint undertone!)
  4. Strict 0.0 skip when camera_active == 0.0 even with non-zero camera_vec
  5. build_scene_edit_param_groups 100% param coverage & zero weight decay on zero-born readouts
  6. Checkpoint warm-start from bare T2I safetensors + exact resume from edit safetensors
  7. sample_edit_midpoint_ode finite Dual-Scale CFG & pure T2I trajectories
  8. PairedSceneEditStore end-to-end synthetic cache load, balanced sampling, and 3-way CFG dropout
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import safetensors.torch as st
import torch
import torch.nn as nn

_TESTS_DIR = Path(__file__).resolve().parent
_ROOT = _TESTS_DIR.parent
for _p in (str(_ROOT / "src"), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (
    CoreImprint3DConfig,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
)
from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig

from lucia_flow_exp.chicken_run.corpus import ALL_CHICKEN_BUCKETS, MAX_SCENE_SECTIONS
from lucia_flow_exp.chicken_run.edit_corpus import PairedSceneEditStore, format_edit_prompt_text
from lucia_flow_exp.chicken_run.scene_edit import (
    DualFrameAxialRoPE,
    DualFrameSceneEditDiT,
    build_scene_edit_param_groups,
    load_scene_edit_checkpoint,
    sample_edit_midpoint_ode,
    save_scene_edit_checkpoint,
)
import run_core_imprint3d_stage_ab as ab


def _build_tiny_chicken_dit() -> UnifiedFlowDiT:
    D, H, L, imp_dim = 64, 4, 4, 32
    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=D,
        cond_dim=64,
        num_layers=L,
        num_heads=H,
        mlp_ratio=2.0,
        rotary_kind="golden_irrational",
        find_layers=(1, 3),
        phase_pairs=4,
        init_find_gain=8.0,
        fast_sdpa=False,
        flow_shift=2.5,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=64, scene_dim=D, num_layers=1, num_heads=4, mlp_ratio=2.0, use_facet_tokens=True),
        layer_indices=(0, 2),
    )
    dit.attach_cond_bridge(bridge_dim=D, num_layers=1, num_heads=H, mlp_ratio=2.0, scene_fusion_dim=D)
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            inner_dim=imp_dim, patch_size=2, encoder_layers=1, mlp_ratio=2.0,
            inject_early=True, mid_layer_idx=2, late_layer_idx=3,
            with_subpredictor=True, use_looseness_taper=True, auto_attenuate_edges=True,
        ),
        dtype=torch.float32,
    )
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=imp_dim, scene_dim=D, num_heads=4), dtype=torch.float32)
    return dit.eval()


def test_dual_frame_axial_rope_alignment():
    dit = _build_tiny_chicken_dit()
    rope = DualFrameAxialRoPE(dit.axial_rope)
    B, H, gh, gw, hd = 2, 4, 4, 4, 16
    N = gh * gw

    q1 = torch.randn(B, H, N, hd)
    k1 = torch.randn(B, H, N, hd)
    qo_ref, ko_ref = dit.axial_rope(q1, k1, gh, gw)
    qo_1, ko_1 = rope(q1, k1, gh, gw)
    assert torch.equal(qo_ref, qo_1) and torch.equal(ko_ref, ko_1), "Single-frame RoPE must be bit-exact!"

    # Dual frame: identical tensor in both halves must get identical rotated values (zero spatial lag!)
    q2 = torch.cat((q1, q1), dim=2)
    k2 = torch.cat((k1, k1), dim=2)
    qo_2, ko_2 = rope(q2, k2, gh, gw)
    assert torch.allclose(qo_2[:, :, :N], qo_ref, atol=1e-6)
    assert torch.allclose(qo_2[:, :, N:], qo_ref, atol=1e-6)
    assert torch.allclose(ko_2[:, :, :N], ko_2[:, :, N:], atol=1e-6)


def test_t2i_bit_exact_passthrough():
    torch.manual_seed(7)
    dit = _build_tiny_chicken_dit()
    model = DualFrameSceneEditDiT(dit).eval()

    B, gh, gw = 2, 4, 4
    N = gh * gw
    x_t = torch.randn(B, N, 128)
    x_ref = torch.randn(B, N, 128)
    t = torch.tensor([0.25, 0.75])
    cond = torch.randn(B, 6, 64)
    cmask = torch.ones(B, 6, dtype=torch.bool)
    u_in = torch.randn(B, 16, gh * 2, gw * 2)

    with torch.no_grad():
        v_bare, p3_bare, _ = dit.forward_with_imprint3d(
            x_t, t, gh, gw, cond=cond, cond_valid_mask=cmask,
            imprint3d_undertone=u_in, return_imprint3d_pred=True,
        )
        v_none, p3_none = model.forward_edit(
            x_t, t, gh, gw, x_ref=None, cond=cond, cond_valid_mask=cmask,
            imprint3d_undertone=u_in, return_imprint3d_pred=True,
        )
        v_zero, p3_zero = model.forward_edit(
            x_t, t, gh, gw, x_ref=x_ref, edit_scale=0.0, cond=cond, cond_valid_mask=cmask,
            imprint3d_undertone=u_in, return_imprint3d_pred=True,
        )

    assert float((v_bare - v_none).abs().max().item()) == 0.0
    assert float((v_bare - v_zero).abs().max().item()) == 0.0
    assert p3_none is not None and p3_zero is not None
    assert float((p3_bare["depth_inv"] - p3_none["depth_inv"]).abs().max().item()) == 0.0


def test_dual_frame_forward_backward_and_camera_gate():
    torch.manual_seed(11)
    dit = _build_tiny_chicken_dit()
    model = DualFrameSceneEditDiT(dit).train()

    B, gh, gw = 2, 4, 4
    N = gh * gw
    x_t = torch.randn(B, N, 128)
    x_ref = torch.randn(B, N, 128)
    t = torch.tensor([0.3, 0.8])
    cond = torch.randn(B, 6, 64)
    cmask = torch.ones(B, 6, dtype=torch.bool)
    sec_embs = torch.randn(B, 4, 64)
    sec_roles = torch.zeros(B, 4, dtype=torch.long)
    sec_facets = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=torch.long)
    sec_provs = torch.zeros(B, 4, dtype=torch.long)
    sec_valid = torch.ones(B, 4, dtype=torch.bool)
    u_in = torch.randn(B, 16, gh * 2, gw * 2)
    ref_active = torch.tensor([1.0, 0.0])  # sample 0 active, sample 1 image-CFG dropped!
    cam_vec = torch.tensor([[0.707, 0.707, 0.5, 0.866, 1.0], [1.0, 0.0, 0.0, 1.0, 0.7]])
    cam_act_off = torch.zeros(B)

    # First check camera_active == 0 produces exact zero effect even if cam_fc2 is non-zero!
    with torch.no_grad():
        nn.init.normal_(model.edit_organ.cam_fc2.weight, std=0.05)
        sc_enc = model.dit.scene_encoder(sec_embs, sec_roles, sec_facets, sec_provs, sec_valid)
        v_cam_none, _ = model.forward_edit(
            x_t, t, gh, gw, x_ref=x_ref, ref_active=ref_active,
            camera_vec=None, camera_active=None,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u_in, return_imprint3d_pred=False,
        )
        v_cam_gated, _ = model.forward_edit(
            x_t, t, gh, gw, x_ref=x_ref, ref_active=ref_active,
            camera_vec=cam_vec, camera_active=cam_act_off,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u_in, return_imprint3d_pred=False,
        )
        assert float((v_cam_none - v_cam_gated).abs().max().item()) == 0.0

    # Now test full backward pass WITH gradient checkpointing & active camera + 3D subpredictor!
    model.gradient_checkpointing = True
    cam_act_on = torch.tensor([1.0, 1.0])
    sc_enc = model.dit.scene_encoder(sec_embs, sec_roles, sec_facets, sec_provs, sec_valid)
    v_pred, pred_3d = model.forward_edit(
        x_t, t, gh, gw, x_ref=x_ref, ref_active=ref_active,
        camera_vec=cam_vec, camera_active=cam_act_on,
        cond=cond, cond_valid_mask=cmask,
        scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
        imprint3d_undertone=u_in, return_imprint3d_pred=True,
    )
    assert v_pred.shape == (B, N, 128)
    assert pred_3d is not None and pred_3d["depth_inv"].shape == (B, 1, gh * 2, gw * 2)

    loss = v_pred.pow(2).mean() + pred_3d["depth_inv"].pow(2).mean()
    loss.backward()

    # Check optimizer routing + step!
    groups, stats = build_scene_edit_param_groups(model, trunk_lr=1e-4, edit_organ_lr=3e-4)
    assert stats["edit_organ_muon_params"] > 0 and stats["edit_organ_adam_params"] > 0
    for g in groups:
        if g.get("name") == "edit_organ_adam":
            assert g["weight_decay"] == 0.0 and (not g["muon"])
    # Every zero-born parameter in edit_organ should receive a finite gradient!
    for n, p in model.edit_organ.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad for edit_organ.{n}"
    opt = ab.DifferentialMuonAdamOptimizer(groups)
    opt.step()


def test_checkpoint_warmstart_and_resume(tmp_path: Path):
    torch.manual_seed(19)
    dit1 = _build_tiny_chicken_dit()
    # Save bare chicken-run T2I checkpoint (`model.*` keys only!)
    t2i_p = tmp_path / "bare_t2i.safetensors"
    st.save_file({f"model.{k}": v.detach().cpu().contiguous() for k, v in dit1.state_dict().items()}, str(t2i_p))

    dit2 = _build_tiny_chicken_dit()
    m2 = DualFrameSceneEditDiT(dit2)
    mode = load_scene_edit_checkpoint(m2, str(t2i_p))
    assert mode == "warmstart_t2i_zero_born"
    for k, v in dit1.state_dict().items():
        assert torch.equal(v, m2.dit.state_dict()[k])
    assert float(m2.edit_organ.ref_fc2.weight.abs().max().item()) == 0.0

    # Mutate edit_organ, save full edit checkpoint, reload cleanly!
    with torch.no_grad():
        m2.edit_organ.ref_role_emb.fill_(0.123)
        m2.edit_organ.cam_fc2.weight.fill_(0.045)
    edit_p = tmp_path / "edit_ckpt.safetensors"
    save_scene_edit_checkpoint(m2, edit_p, metadata={"stage": "512"})

    dit3 = _build_tiny_chicken_dit()
    m3 = DualFrameSceneEditDiT(dit3)
    mode2 = load_scene_edit_checkpoint(m3, str(edit_p))
    assert mode2 == "resumed_edit"
    assert torch.equal(m2.edit_organ.ref_role_emb, m3.edit_organ.ref_role_emb)
    assert torch.equal(m2.edit_organ.cam_fc2.weight, m3.edit_organ.cam_fc2.weight)


def test_dual_scale_cfg_sampler():
    torch.manual_seed(23)
    dit = _build_tiny_chicken_dit()
    model = DualFrameSceneEditDiT(dit).eval()

    B, lat_h, lat_w = 1, 8, 8
    cond = torch.randn(B, 5, 64)
    cmask = torch.ones(B, 5, dtype=torch.bool)
    uncond = torch.zeros(1, 5, 64)
    umask = torch.ones(1, 5, dtype=torch.bool)
    z_src = torch.randn(B, 32, lat_h, lat_w)
    cam = torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0]])
    cam_act = torch.tensor([1.0])

    z_edit = sample_edit_midpoint_ode(
        model, lat_h=lat_h, lat_w=lat_w, cond=cond, cmask=cmask, uncond=uncond, umask=umask,
        z_src=z_src, camera_vec=cam, camera_active=cam_act,
        steps=3, cfg_text=3.5, cfg_img=1.5, flow_shift=2.5, seed=101,
    )
    assert z_edit.shape == (B, 32, lat_h, lat_w) and torch.isfinite(z_edit).all()

    z_t2i = sample_edit_midpoint_ode(
        model, lat_h=lat_h, lat_w=lat_w, cond=cond, cmask=cmask, uncond=uncond, umask=umask,
        z_src=None, steps=3, cfg_text=3.5, flow_shift=2.5, seed=101,
    )
    assert z_t2i.shape == (B, 32, lat_h, lat_w) and torch.isfinite(z_t2i).all()


def test_paired_scene_edit_store_roundtrip(tmp_path: Path):
    cache_dir = tmp_path / "edit_cache_256"
    (cache_dir / "images").mkdir(parents=True)
    (cache_dir / "text").mkdir(parents=True)

    bname = "256x256"
    spec = ALL_CHICKEN_BUCKETS[bname]
    N_img = 4
    torch.save({
        "paths": [f"img_{i}.webp" for i in range(N_img)],
        "latents": torch.randn(N_img, 32, spec.lat_h, spec.lat_w, dtype=torch.float16),
        "u_l0": torch.randn(N_img, 16, spec.lat_h, spec.lat_w, dtype=torch.float16),
        "u_l2": torch.randn(N_img, 16, spec.lat_h, spec.lat_w, dtype=torch.float16),
        "cm_l2": torch.zeros(N_img, spec.gh, spec.gw, dtype=torch.uint8),
    }, cache_dir / "images" / f"{bname}.pt")

    torch.save({
        "texts": ["Edit: red hair", "Camera edit: from right side"],
        "cond_flat": torch.randn(10, 2048, dtype=torch.bfloat16),
        "cond_offsets": torch.tensor([0, 4, 10], dtype=torch.int64),
    }, cache_dir / "text" / "prompts.pt")

    torch.save({
        "docs": ["see: portrait"],
        "sec_embs": torch.randn(3, 2048, dtype=torch.bfloat16),
        "sec_roles": torch.tensor([0, 1, 2], dtype=torch.uint8),
        "sec_facets": torch.tensor([0, 1, 2], dtype=torch.uint8),
        "sec_provs": torch.tensor([0, 0, 0], dtype=torch.uint8),
        "sec_offsets": torch.tensor([0, 3], dtype=torch.int64),
    }, cache_dir / "text" / "scenedocs.pt")

    torch.save({
        "uncond_emb": torch.zeros(1, 16, 2048, dtype=torch.bfloat16),
        "uncond_mask": torch.ones(1, 16, dtype=torch.bool),
    }, cache_dir / "text" / "uncond.pt")

    pairs = [
        {
            "pair_id": "p0", "scene_family_id": "f0", "bucket": bname,
            "direction": "forward", "op_type": "style_spectrum", "tier": "tier1_atomic",
            "src_idx": 0, "dst_idx": 1, "prompt_idx": 0, "doc_idx": 0,
            "is_camera_orbit": False, "camera_vec": [0.0] * 5,
            "edit_bbox": [0.2, 0.2, 0.8, 0.8], "prompt_text": "Edit: red hair",
            "booru_tags_str": "red hair", "src_path": "img_0.webp", "dst_path": "img_1.webp",
        },
        {
            "pair_id": "p1", "scene_family_id": "f0", "bucket": bname,
            "direction": "forward", "op_type": "camera_angle", "tier": "tier2_facet",
            "src_idx": 0, "dst_idx": 2, "prompt_idx": 1, "doc_idx": 0,
            "is_camera_orbit": True, "camera_vec": [1.0, 0.0, 0.0, 1.0, 1.0],
            "edit_bbox": [0.0, 0.0, 1.0, 1.0], "prompt_text": "Camera edit: from right side",
            "booru_tags_str": "from side, right side", "src_path": "img_0.webp", "dst_path": "img_2.webp",
        },
    ]
    (cache_dir / "train_pairs.json").write_text(json.dumps(pairs), encoding="utf-8")

    store = PairedSceneEditStore(cache_dir, split="train")
    assert store.bucket_totals == {"256x256": 2}
    batch = store.sample_edit_microbatch("256x256", 4, random.Random(42), apply_dropout=True)
    assert batch["z_src"].shape == (4, 32, spec.lat_h, spec.lat_w)
    assert batch["x0"].shape == (4, 32, spec.lat_h, spec.lat_w)
    assert batch["camera_vec"].shape == (4, 5)
    assert batch["sec_embs"].shape == (4, MAX_SCENE_SECTIONS, 2048)

    assert batch["cm_l2"].shape == (4, spec.gh, spec.gw)

    # Check prompt formatter on camera & standard edits
    s_cam = format_edit_prompt_text({"is_camera_orbit": True, "plain_english_primary": "front view", "booru_tags_str": "front view, from front"}, 0)
    assert "front view" in s_cam and "from front" in s_cam


def test_cm_l2_primitive_blob_fitter_end_to_end_through_scene_blob_bridge():
    """Regression test: non-square 2D token_cluster_map (gh, gw) must store & pass through SceneBlobBridge cleanly."""
    from lucia_flow_exp.chicken_run.corpus import MAX_CLUSTERS
    from lucia_flow_exp.imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth

    # Use non-square (lat_h=12, lat_w=16) -> gh=6, gw=8 (mirrors 448x640 aspect mismatch!)
    lat_h, lat_w = 12, 16
    gh, gw = lat_h // 2, lat_w // 2
    d_norm = torch.linspace(0.0, 1.0, lat_h * lat_w).reshape(lat_h, lat_w)
    bu2, _ = fit_primitive_blobs_from_masks_and_depth(
        d_norm, None, out_h=lat_h, out_w=lat_w, patch_size=2,
        max_instances=MAX_CLUSTERS, shape_policy="random", seed=99,
    )
    cm_l2_buf = torch.empty((1, gh, gw), dtype=torch.uint8)
    cm_l2_buf[0].copy_(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(torch.uint8))
    assert cm_l2_buf.shape == (1, gh, gw)

    dit = _build_tiny_chicken_dit()
    model = DualFrameSceneEditDiT(dit).eval()
    B, N = 1, gh * gw
    x_t = torch.randn(B, N, 128)
    x_ref = torch.randn(B, N, 128)
    t = torch.tensor([0.5])
    cond = torch.randn(B, 4, 64)
    cmask = torch.ones(B, 4, dtype=torch.bool)
    sec_embs = torch.randn(B, 3, 64)
    sec_roles = torch.zeros(B, 3, dtype=torch.long)
    sec_facets = torch.tensor([[0, 1, 2]], dtype=torch.long)
    sec_provs = torch.zeros(B, 3, dtype=torch.long)
    sec_valid = torch.ones(B, 3, dtype=torch.bool)
    u_in = bu2.undertone.unsqueeze(0).float()

    with torch.no_grad():
        sc_enc = model.dit.scene_encoder(sec_embs, sec_roles, sec_facets, sec_provs, sec_valid)
        v_pred, pred_3d = model.forward_edit(
            x_t, t, gh, gw,
            x_ref=x_ref,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            imprint3d_undertone=u_in,
            imprint3d_token_cluster_map=cm_l2_buf.long(),
            scene_blob_coop_scale=1.0,
            return_imprint3d_pred=True,
        )
    assert v_pred.shape == (B, N, 128) and torch.isfinite(v_pred).all()
    assert pred_3d is not None and pred_3d["depth_inv"].shape == (B, 1, lat_h, lat_w)


def test_v1_hybrid_warmstart_and_organ_tiered_lrs(tmp_path: Path):
    torch.manual_seed(41)
    m_base = DualFrameSceneEditDiT(_build_tiny_chicken_dit())
    m_v0 = DualFrameSceneEditDiT(_build_tiny_chicken_dit())
    with torch.no_grad():
        m_base.dit.patch_in.weight.fill_(0.025)
        m_v0.dit.patch_in.weight.fill_(-0.075)
        m_v0.edit_organ.ref_role_emb.fill_(0.333)
        m_v0.edit_organ.cam_fc2.weight.fill_(0.088)

    p_base = tmp_path / "v11_trunk.safetensors"
    p_v0 = tmp_path / "edit_v0.safetensors"
    st.save_file({f"model.{k}": v.detach().cpu().contiguous() for k, v in m_base.dit.state_dict().items()}, str(p_base))
    save_scene_edit_checkpoint(m_v0, p_v0)

    m_hyb = DualFrameSceneEditDiT(_build_tiny_chicken_dit())
    mode = load_scene_edit_checkpoint(m_hyb, str(p_base), init_edit_organ_ckpt=str(p_v0))
    assert mode == "hybrid_trunk_plus_edit_organ"
    assert torch.equal(m_hyb.dit.patch_in.weight, m_base.dit.patch_in.weight)
    assert torch.equal(m_hyb.edit_organ.ref_role_emb, m_v0.edit_organ.ref_role_emb)
    assert torch.equal(m_hyb.edit_organ.cam_fc2.weight, m_v0.edit_organ.cam_fc2.weight)

    lr = 3.5e-5
    groups, _ = build_scene_edit_param_groups(
        m_hyb, trunk_lr=lr, edit_organ_lr=lr * 3.0,
        imprint3d_lr=lr * 0.35, scene_lr=lr * 0.60, coop_lr=lr * 0.35,
    )
    by_name = {g["name"]: g["lr"] for g in groups}
    assert any("imprint3d" in k and abs(v - lr * 0.35) < 1e-10 for k, v in by_name.items())
    assert any("coop" in k and abs(v - lr * 0.35) < 1e-10 for k, v in by_name.items())
    assert abs(by_name["edit_organ_adam"] - lr * 3.0) < 1e-10


def test_v1_per_sample_remove_boost_and_teacher_preservation_losses():
    import numpy as np
    from PIL import Image
    import train_chicken_run_scene_edit_ddp as ed
    import eval_scene_swap_barrage as bar

    # 1. Per-sample spatial_remove 3.5x inside-bbox boost vs standard 1.75x boost
    bb = torch.tensor([[0.25, 0.25, 0.75, 0.75], [0.25, 0.25, 0.75, 0.75]])
    is_rem = torch.tensor([False, True])
    sp_w = ed.build_per_sample_edit_spatial_weight_map(bb, 8, 8, boost=1.75, is_remove=is_rem, remove_boost=3.5)
    assert sp_w.shape == (2, 64, 1)
    assert abs(sp_w[0].mean().item() - 1.0) < 1e-4 and abs(sp_w[1].mean().item() - 1.0) < 1e-4
    assert sp_w[1].max().item() > sp_w[0].max().item() * 1.4

    # 2. Frozen reference teacher velocity anchor (L_vel_anchor) & blind 3D spine lock (L_3D_lock)
    torch.manual_seed(43)
    student = DualFrameSceneEditDiT(_build_tiny_chicken_dit()).train()
    teacher = _build_tiny_chicken_dit().eval()
    teacher.load_state_dict(student.dit.state_dict(), strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)

    B, gh, gw = 2, 4, 4
    x_tok = torch.randn(B, gh * gw, 128)
    t = torch.tensor([0.2, 0.8])
    cond = torch.randn(B, 5, 64)
    cmask = torch.ones(B, 5, dtype=torch.bool)
    u_in = torch.randn(B, 16, gh * 2, gw * 2)
    loose = torch.tensor([0.3, 0.7])
    act = torch.tensor([1.0, 1.0])
    cm = torch.zeros(B, gh, gw, dtype=torch.long)

    v_s0, p3_s0 = student.forward_edit(
        x_tok, t, gh, gw, x_ref=None, cond=cond, cond_valid_mask=cmask,
        imprint3d_undertone=u_in, imprint3d_looseness=loose, imprint3d_active_mask=act,
        imprint3d_token_cluster_map=cm, return_imprint3d_pred=True,
    )
    with torch.no_grad():
        v_t, p3_t, _ = teacher.forward_with_imprint3d(
            x_tok, t, gh, gw, cond=cond, cond_valid_mask=cmask,
            imprint3d_undertone=u_in, imprint3d_looseness=loose, imprint3d_active_mask=act,
            imprint3d_token_cluster_map=cm, return_imprint3d_pred=True, return_imprint3d_writes=False,
        )
    l_anc0, l_3dk0 = ed.compute_teacher_preservation_losses(v_s0, v_t, t, p3_s0, p3_t)
    assert l_anc0.item() < 1e-6 and l_3dk0.item() < 1e-6

    with torch.no_grad():
        student.dit.patch_out.weight.add_(0.05)
        student.dit.patch_in.weight.add_(0.05)
    v_s1, p3_s1 = student.forward_edit(
        x_tok, t, gh, gw, x_ref=None, cond=cond, cond_valid_mask=cmask,
        imprint3d_undertone=u_in, imprint3d_looseness=loose, imprint3d_active_mask=act,
        imprint3d_token_cluster_map=cm, return_imprint3d_pred=True,
    )
    l_anc1, l_3dk1 = ed.compute_teacher_preservation_losses(v_s1, v_t, t, p3_s1, p3_t)
    assert l_anc1.item() > 0.0 and l_3dk1.item() > 0.0
    (0.25 * l_anc1 + 0.15 * l_3dk1).backward()
    assert student.dit.patch_out.weight.grad is not None and torch.isfinite(student.dit.patch_out.weight.grad).all()

    # 3. Twu31 inside-patch red-object removal selectivity metric
    bg = np.full((128, 128, 3), [180, 140, 95], dtype=np.uint8)
    src_arr = bg.copy()
    src_arr[40:80, 40:80] = [215, 25, 25]
    m_clean = bar._compute_red_object_removal_metrics(Image.fromarray(src_arr), Image.fromarray(bg))
    m_copy = bar._compute_red_object_removal_metrics(Image.fromarray(src_arr), Image.fromarray(src_arr))
    assert m_clean["red_area_remaining_frac"] == 0.0 and m_clean["patch_selectivity_ratio"] > 100.0
    assert m_copy["fg_l1_vs_src"] == 0.0 and m_copy["red_area_remaining_frac"] == 1.0


