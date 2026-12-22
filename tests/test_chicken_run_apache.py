"""Offline unit + synthetic whole-piece smoke tests for `chicken-run-apache` (`UnifiedFlowDiT` v2)."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    APACHE_BASE_TIERS,
    ApacheMmapBucketStore,
    assign_stage_bucket,
    stage_apache_base_manifest,
)
import train_chicken_run_apache_ddp as trainer  # noqa: E402
from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
)
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    LuciaSceneDocumentEncoderConfig,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402


def _make_webp_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="WEBP", quality=90)
    return buf.getvalue()


def test_stage_apache_manifest_enforces_zero_ccby_and_zero_leak(tmp_path):
    """Pure Apache base manifest must reject CC-BY/NC rows, join edit pairs + singles, and enforce train/val split."""
    vol = tmp_path / "vol"
    (vol / "nhr_edit").mkdir(parents=True)
    (vol / "pd12m_highres").mkdir(parents=True)
    (vol / "commoncatalog_sq").mkdir(parents=True)

    wb = _make_webp_bytes(1024, 1024, (80, 140, 200))
    pq.write_table(
        pa.Table.from_pylist([
            {
                "pair_id": "nhredit-p1-1",
                "src_sample_id": "nhredit-p1-1-src",
                "dst_sample_id": "nhredit-p1-1-dst",
                "width": 1024,
                "height": 1024,
                "src_width": 1024,
                "src_height": 1024,
                "src_image_webp": wb,
                "dst_image_webp": wb,
                "edit_diff_geometry_json": json.dumps({"diff_bbox_norm": [0.2, 0.2, 0.6, 0.7], "is_localized_edit": True}),
            }
        ]),
        vol / "nhr_edit" / "pairs_0000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"sample_id": "pd12m-val-1", "width": 1200, "height": 800, "image_webp": wb}]),
        vol / "pd12m_highres" / "shard_0000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([{"sample_id": "ccby-1", "width": 1024, "height": 1024, "image_webp": wb}]),
        vol / "commoncatalog_sq" / "shard_0000.parquet",
    )

    rows_j = tmp_path / "rows.jsonl"
    sample_rows = [
        {"sample_id": "nhredit-p1-1-src", "dataset": "nhr_edit", "license_tier": "apache_2_0", "split": "train", "rejected": None, "wordings": {"prompt": "A red mug on an oak desk.", "caption": "Red mug on desk."}, "text": "see: a red ceramic mug\nplace: on an oak desk\nlight: warm window light"},
        {"sample_id": "nhredit-p1-1-dst", "dataset": "nhr_edit", "license_tier": "apache_2_0", "split": "train", "rejected": None, "wordings": {"prompt": "A brass lamp beside a red mug on an oak desk.", "caption": "Lamp and mug."}, "text": "see: a brass lamp and red mug\nplace: on an oak desk\nlight: warm glow"},
        {"sample_id": "pd12m-val-1", "dataset": "pd12m_highres", "license_tier": "cc0_cdla", "split": "val", "rejected": None, "wordings": {"prompt": "Snowy mountain peaks under clear blue sky.", "caption": "Mountain peaks."}, "text": "see: jagged snow peaks\nlight: bright noon sun"},
        {"sample_id": "ccby-1", "dataset": "commoncatalog_sq", "license_tier": "cc_by", "split": "train", "rejected": None, "wordings": {"prompt": "A green forest path.", "caption": "Forest path."}, "text": "see: green trees"},
        {"sample_id": "ffhq-bad", "dataset": "ffhq", "license_tier": "non_commercial", "split": "train", "rejected": None, "wordings": {"prompt": "Portrait.", "caption": "Portrait."}, "text": "see: portrait"},
    ]
    rows_j.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")

    out_t2i = tmp_path / "man_t2i"
    msum_t2i = stage_apache_base_manifest(
        volume_dir=vol,
        out_dir=out_t2i,
        stage="256",
        allow_cc_by=False,
        local_jsonl_paths=[rows_j],
    )
    assert msum_t2i["train_joined"] == 0, "nhr_edit must stay out of T2I pretraining by default!"
    assert msum_t2i["val_joined"] == 1

    out = tmp_path / "man"
    msum = stage_apache_base_manifest(
        volume_dir=vol,
        out_dir=out,
        stage="256",
        allow_cc_by=False,
        allow_edit_offset_datasets=True,
        local_jsonl_paths=[rows_j],
    )
    assert msum["train_joined"] == 2
    assert msum["val_joined"] == 1
    assert set(msum["train_by_dataset"].keys()) == {"nhr_edit"}
    tr = json.loads((out / "train_manifest_256.json").read_text())
    assert all(r["license_tier"] in APACHE_BASE_TIERS for r in tr)
    assert tr[0]["is_localized_edit"] is True
    assert tr[0]["edit_bbox"] == [0.2, 0.2, 0.6, 0.7]


def test_build_706m_meta_all_parameters_routed_to_muon_adam():
    """Verify Option C (706M) instantiates cleanly and 100.0% of parameters are routed into Muon/AdamW groups."""
    with torch.device("meta"):
        dit = trainer.build_chicken_run_dit("706m", device=torch.device("meta"))
    tot = sum(p.numel() for p in dit.parameters())
    assert 690_000_000 <= tot <= 725_000_000, f"Unexpected 706M param count: {tot:,}"

    groups, p_stats = build_core_imprint3d_param_groups(
        dit,
        trunk_lr=2e-4,
        imprint3d_lr=2e-4,
        scene_lr=2e-4,
        coop_lr=2e-4,
        train_find_gain=True,
        muon_lr_ratio=3.0,
        weight_decay=0.01,
    )
    routed = {id(p) for g in groups for p in g["params"]}
    missing = [n for n, p in dit.named_parameters() if id(p) not in routed]
    assert not missing, f"Unrouted parameters found: {missing}"
    pc = p_stats["param_counts"]
    assert pc["scene_muon"] > 0 and pc["imprint3d_muon"] > 0 and pc["trunk_muon"] > 0 and pc["coop_muon"] > 0


def test_whole_piece_forward_backward_edit_weighted_step_cpu(tmp_path):
    """End-to-end synthetic whole-piece forward + backward + Muon/Adam step exercises ALL organs simultaneously."""
    cfg = UnifiedFlowDiTConfig(
        patch_dim=128,
        hidden_dim=64,
        cond_dim=64,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        rotary_kind="golden_irrational",
        find_layers=(1, 3),
        phase_pairs=8,
        fast_sdpa=False,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(LuciaSceneDocumentEncoderConfig(input_dim=64, scene_dim=64, num_layers=1, num_heads=4), layer_indices=(0, 2))
    dit.attach_cond_bridge(bridge_dim=64, num_layers=1, num_heads=4, mlp_ratio=2.0, scene_fusion_dim=64)
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=32, mid_layer_idx=2, late_layer_idx=3))
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=64, num_heads=4))

    groups, _ = build_core_imprint3d_param_groups(
        dit, trunk_lr=1e-3, imprint3d_lr=1e-3, scene_lr=1e-3, coop_lr=1e-3, train_find_gain=True, muon_lr_ratio=2.0
    )
    opt = ab.DifferentialMuonAdamOptimizer(groups)

    B, H, W = 2, 16, 16  # 128px toy latents -> 8x8 patches
    x0 = torch.randn(B, 32, H, W)
    eps = torch.randn_like(x0)
    t = torch.tensor([0.35, 0.72])
    xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
    v_tgt = eps - x0
    x_tok, gh, gw = _patchify_4d(xt, 2)
    v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

    cond = torch.randn(B, 12, 64)
    cmask = torch.ones(B, 12, dtype=torch.bool)
    sec_embs = torch.randn(B, 6, 64)
    sec_roles = torch.randint(0, 10, (B, 6))
    sec_facets = torch.randint(0, 5, (B, 6))
    sec_provs = torch.zeros(B, 6, dtype=torch.long)
    sec_valid = torch.tensor([[True, True, True, False, False, False], [False] * 6])
    facet_only = torch.tensor([True, False])

    u_in = torch.randn(B, 16, H, W)
    u_gt = torch.sigmoid(torch.randn(B, 16, H, W))
    cm_l2 = torch.randint(0, 4, (B, gh, gw))
    edit_bb = torch.tensor([[0.25, 0.25, 0.75, 0.75], [0.0, 0.0, 0.0, 0.0]])
    sp_w = trainer.build_edit_spatial_weight_map(edit_bb, gh, gw, boost=1.75)
    assert abs(float(sp_w[0].mean().item()) - 1.0) < 1e-4
    assert float(sp_w[0].max().item()) > float(sp_w[0].min().item())

    # Run 3 steps so zero-born residual projections (patch_out, out_proj) wake up and backprop reaches ALL organs!
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        sc_enc = dit.scene_encoder(sec_embs, sec_roles, sec_facets, sec_provs, sec_valid, facet_only_mask=facet_only)
        v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
            x_tok, t, gh, gw,
            cond=cond, cond_valid_mask=cmask,
            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask, scene_global=sc_enc.scene_global,
            scene_scale=1.0,
            imprint3d_undertone=u_in, imprint3d_looseness=torch.tensor([0.0, 0.75]),
            imprint3d_active_mask=torch.tensor([1.0, 1.0]), imprint3d_token_cluster_map=cm_l2,
            scene_blob_coop_scale=1.0, return_imprint3d_pred=True,
        )
        l_flow, l_vel, l_grad = trainer.compute_weighted_highres_flow_loss(
            v_pred_tok, v_tgt_tok, t, gh, gw, spatial_weight=sp_w, x0_weight=0.20, grad_weight=0.10
        )
        l3 = compute_subpredictor_3d_loss(pred_3d, u_gt)["loss_3d"]
        loss = l_flow + 0.08 * l3
        assert torch.isfinite(loss)
        loss.backward()
        if _step < 2:
            opt.step()

    # By step 3, gradients MUST flow into ALL 7 organs (zero dormant / zero dead branches!)
    organs_with_grad = {
        "trunk": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.blocks.parameters()),
        "cond_bridge": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.cond_bridge.parameters()),
        "scene_encoder": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.scene_encoder.parameters()),
        "scene_conditioners": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.scene_conditioners.parameters()),
        "imprint3d_encoder": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.imprint3d_encoder.parameters()),
        "imprint3d_subpredictor": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.imprint3d_subpredictor.parameters()),
        "scene_blob_bridge": any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in dit.scene_blob_bridge.parameters()),
    }
    assert all(organs_with_grad.values()), f"Zero gradients on some organ(s): {organs_with_grad}"
    opt.step()

    # Also verify HF AutoModel export compiles and writes Apache-2.0 LICENSE + config.json + model.safetensors!
    from geofractal.model.unified_flow_dit import export_hf_automodel
    exp_dir = tmp_path / "hf_exp"
    export_hf_automodel(
        dit,
        out_dir=exp_dir,
        grid_size=8,
        patch_side=2,
        repo_id="AbstractPhil/lucia-diffusion-chicken-run",
        vae_id="black-forest-labs/FLUX.2-klein-4B",
        text_encoder_id="Qwen/Qwen3.5-2B",
        lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=[0.0] * 128,
        latent_std=[1.0] * 128,
        track_name="chicken-run-apache-toy",
        license_id="apache-2.0",
        license_name=None,
        datasets=["nhr_edit"],
        receipt={"steps": 3, "stage": "256"},
    )
    assert (exp_dir / "config.json").is_file()
    assert (exp_dir / "model.safetensors").is_file()
    readme_txt = (exp_dir / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in readme_txt
    assert "license_name:" not in readme_txt.split("---")[1]


def test_scenedoc_spans_and_ode_eval_path():
    """Verify SceneDoc span rendering, sample_chicken_ode (bare + SceneDoc + L2), and blind 3D spine depth_inv gauges."""
    from geofractal.model.unified_flow_dit.lucia_scene import (
        parse_lucia_document,
        render_with_section_spans,
    )
    from lucia_flow_exp.imprint_3d.metrics_3d import compute_depth_gauges

    raw_doc = (
        "see: a ceramic red mug resting on a sunlit oak desk\n"
        "hold: matte glazed clay cylinder with curved handle\n"
        "place: rule of thirds, mug left of center on oak grain\n"
        "light: warm morning window light, soft shadows, f/2.8 shallow depth of field\n"
        "feel: calm quiet morning atmosphere\n"
        "prompt: A red ceramic mug on an oak desk in morning window light.\n"
        "caption: Red mug on desk.\n"
    )
    doc = parse_lucia_document(raw_doc, depth="deep")
    rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
    assert "caption:" not in rtxt.lower()
    assert len(spans) >= 4
    for sec, c0, c1 in spans:
        assert c1 > c0
        assert 0 <= int(sec.role_id) < 24
        assert 0 <= int(sec.facet_id) < 5

    cfg = UnifiedFlowDiTConfig(
        patch_dim=128, hidden_dim=64, cond_dim=64, num_layers=2, num_heads=4,
        mlp_ratio=2.0, rotary_kind="golden_irrational", find_layers=(1,), phase_pairs=8, fast_sdpa=False,
    )
    dit = UnifiedFlowDiT(cfg).eval()
    dit.attach_scene_encoder(LuciaSceneDocumentEncoderConfig(input_dim=64, scene_dim=64, num_layers=1, num_heads=4), layer_indices=(0,))
    dit.attach_cond_bridge(bridge_dim=64, num_layers=1, num_heads=4, mlp_ratio=2.0, scene_fusion_dim=64)
    dit.attach_imprint3d(CoreImprint3DConfig(inner_dim=32, mid_layer_idx=1, late_layer_idx=1))
    dit.attach_scene_blob_bridge(SceneBlobBridgeConfig(imprint3d_dim=32, scene_dim=64, num_heads=4))

    cond = torch.randn(1, 8, 64)
    cmask = torch.ones(1, 8, dtype=torch.bool)
    uncond = torch.zeros(1, 8, 64)
    umask = torch.ones(1, 8, dtype=torch.bool)
    u_l2 = torch.randn(1, 16, 16, 16)
    cm_l2 = torch.zeros(1, 8, 8, dtype=torch.long)
    z_out = trainer.sample_chicken_ode(
        dit, cond, cmask, uncond, umask,
        lat_h=16, lat_w=16, undertone=u_l2, cluster_map=cm_l2, looseness=0.72, imprint3d_scale=1.0, steps=2, seed=7,
    )
    assert z_out.shape == (1, 32, 16, 16) and torch.isfinite(z_out).all()

    gt_tok, gh, gw = _patchify_4d(z_out, 2)
    _, pred_spine, _ = dit.forward_with_imprint3d(
        gt_tok, torch.tensor([0.02]), gh, gw, cond=uncond, cond_valid_mask=umask,
        imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0, return_imprint3d_pred=True,
    )
    assert pred_spine is not None and "depth_inv" in pred_spine
    gauges = compute_depth_gauges(pred_spine["depth_inv"][0, 0], u_l2[0, 0])
    assert "r_raw" in gauges and "r_detrend" in gauges

    tile_a = Image.new("RGB", (64, 64), (120, 40, 200))
    tile_b = Image.new("RGB", (96, 64), (40, 180, 90))
    sheet = trainer._make_contact_sheet([[(tile_a, "A"), (tile_b, "B")]], title="unit_test_sheet", tile_size=64)
    assert sheet.size[0] >= 128 and sheet.size[1] >= 64


def test_8gpu_defaults_pet_bus_showcase_and_stratified_eval():
    """Verify 8-GPU scaling defaults, Pet Bus showcase SceneDoc parsing, stratified val selection, and NHR exclusion metadata."""
    from geofractal.model.unified_flow_dit.lucia_scene import parse_lucia_document, render_with_section_spans

    d4 = trainer.resolve_stage_defaults("256", world=4)
    d8 = trainer.resolve_stage_defaults("256", world=8)
    assert d8["lr"] > d4["lr"]
    assert d8["steps"] * d8["micro_batch"] * 8 >= d4["steps"] * d4["micro_batch"] * 4

    assert trainer.FLAGSHIP_SHOWCASE_PROMPTS[0]["tag"] == "pet_bus"
    assert len(trainer.FLAGSHIP_SHOWCASE_PROMPTS) >= 6
    for sp in trainer.FLAGSHIP_SHOWCASE_PROMPTS:
        doc = parse_lucia_document(sp["doc_text"], depth="deep")
        rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
        assert len(spans) >= 7, f"Too few SceneDoc spans on {sp['tag']}: {rtxt}"
        assert len({int(s.facet_id) for s, _, _ in spans}) == 5, f"Missing Pentachoron facet on {sp['tag']}"

    fake_eval = [
        {"sample_id": f"pd-{i}", "dataset": "pd12m_modern_w2"} for i in range(5)
    ] + [
        {"sample_id": "df-0", "dataset": "qwen_deepfashion_fused"},
        {"sample_id": "sc-0", "dataset": "qwen_synth_characters_fused"},
        {"sample_id": "sd-0", "dataset": "sdxl_qwen_phase0"},
        {"sample_id": "px-0", "dataset": "pxhere_cc0_v2"},
        {"sample_id": "mg-0", "dataset": "megalith_cc0_v2"},
    ]
    picked = trainer.select_stratified_eval_rows(fake_eval, k=6)
    assert len(picked) == 6
    assert len({r["dataset"] for r in picked}) == 6

    active, note = trainer._build_active_dataset_metadata(False, ["nhr_edit", "nhr_edit_w2"])
    assert "nhr_edit" not in active and "nhr_edit_w2" not in active
    assert "qwen_deepfashion_fused" in active and "pxhere_cc0_v2" in active
    assert "omniedit_humans_w3" not in active and "flickr2k_apache" not in active
    assert "excluded: nhr_edit, nhr_edit_w2" in note



