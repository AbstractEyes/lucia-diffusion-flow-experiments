"""Comprehensive CPU unit tests for `lucia_flow_exp` before any GPU spend."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image

from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
from geofractal.model.unified_flow_dit.lucia_scene import LUCIA_FACETS, LUCIA_ROLES, parse_lucia_document
from geofractal.model.unified_flow_dit.real_image_pipeline import patchify_latents

from lucia_flow_exp.buckets import (
    LIMINAL_BUCKETS_512,
    MEGA_LIMINAL_CLASS_REPEATS,
    BucketBatchSampler,
    assign_bucket,
    bucket_crop_resize_pil,
    class_repeat_weight,
    unpatchify_rect_latents,
)
from lucia_flow_exp.caption_9b import LUCIA_WRITER_SPECS, build_tri_caption_record, resize_long_side
from lucia_flow_exp.hub_store import (
    INDEX_END,
    INDEX_START,
    build_remote_path,
    format_step_folder,
    load_adapter_bundle,
    merge_index_readme,
    save_adapter_bundle,
)
from lucia_flow_exp.lora_and_scene import (
    DiTLoRALinear,
    TriStreamBatch,
    UnifiedTriStreamDiTWrapper,
    sample_more_or_less_conditioning_masks,
    trunk_fingerprint,
)
from lucia_flow_exp.optim_ablation import assert_trainable_fp32, build_scene_optimizer, cosine_lr_scale


def _tiny_dit(num_layers: int = 4, hidden_dim: int = 64, cond_dim: int = 32, num_heads: int = 4) -> UnifiedFlowDiT:
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16,  # 4 channels * 2 * 2
        hidden_dim=hidden_dim,
        cond_dim=cond_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_ratio=2.0,
        find_layers=(1, 3),
        phase_pairs=4,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_cond_bridge(bridge_dim=hidden_dim, num_layers=1, num_heads=num_heads, mlp_ratio=2.0)
    # Emulate a pretrained DiT: open adaLN gates, non-zero final_ada, and non-zero patch_out
    nn.init.normal_(dit.patch_out.weight, std=0.05)
    nn.init.normal_(dit.final_ada.weight, std=0.05)
    nn.init.normal_(dit.final_ada.bias, std=0.05)
    for blk in dit.blocks:
        nn.init.constant_(blk.ada_ln.bias, 0.25)
    return dit


def _dummy_tri_batch(B: int = 4, cond_dim: int = 32, seed: int = 0) -> TriStreamBatch:
    g = torch.Generator().manual_seed(seed)
    return TriStreamBatch(
        plain_h=torch.randn((B, 10, cond_dim), generator=g),
        plain_m=torch.ones((B, 10), dtype=torch.bool),
        tags_h=torch.randn((B, 6, cond_dim), generator=g),
        tags_m=torch.ones((B, 6), dtype=torch.bool),
        scene_h=torch.randn((B, 14, cond_dim), generator=g),
        scene_m=torch.ones((B, 14), dtype=torch.bool),
        scene_role_ids=torch.randint(0, len(LUCIA_ROLES), (B, 14), generator=g),
        scene_facet_ids=torch.randint(0, len(LUCIA_FACETS), (B, 14), generator=g),
    )


def test_wonky_buckets_rect_unpatchify_and_dampened_sampler():
    for b in LIMINAL_BUCKETS_512:
        assert b.width % 32 == 0 and b.height % 32 == 0
        assert 1000 <= b.num_tokens <= 1024
        z = torch.randn((2, 32, b.lat_h, b.lat_w))
        toks = patchify_latents(z, patch_size=2)
        assert toks.shape == (2, b.num_tokens, 128)
        rec = unpatchify_rect_latents(toks, b.grid_h, b.grid_w, channels=32, patch_size=2)
        assert torch.equal(z, rec)

    assert assign_bucket(600, 1200).name == "tall_portrait"
    assert assign_bucket(1000, 1000).name == "square"
    assert assign_bucket(2100, 1000).name == "ultrawide"

    im = Image.new("RGB", (1400, 800), (120, 130, 140))
    b_wide = assign_bucket(*im.size)
    out_im, _ = bucket_crop_resize_pil(im, b_wide)
    assert out_im.size == (b_wide.width, b_wide.height)

    # Dampened class repeat weights raise sparse classes over dense ones
    assert class_repeat_weight("movie theatre") == 8.0
    assert class_repeat_weight("mega liminal") == 1.0
    assert len(MEGA_LIMINAL_CLASS_REPEATS) == 10

    sampler = BucketBatchSampler(["square", "square", "wide"], batch_size=4, item_weights=[1.0, 8.0, 1.0], seed=7)
    counts = Counter()
    for _ in range(200):
        bname, idxs = sampler.sample_batch()
        assert len(idxs) == 4
        if bname == "square":
            counts.update(idxs)
    assert counts[1] > counts[0] * 4


def test_more_or_less_dropout_regimes():
    tri = _dummy_tri_batch(B=400, cond_dim=16, seed=9)
    gen = torch.Generator().manual_seed(123)
    masked, drop_primary = sample_more_or_less_conditioning_masks(tri, generator=gen)

    has_p = masked.plain_m.any(dim=-1)
    has_t = masked.tags_m.any(dim=-1)
    has_s = masked.scene_m.any(dim=-1)

    n_null = int((~has_p & ~has_t & ~has_s).sum().item())
    n_plain_only = int((has_p & ~has_t & ~has_s).sum().item())
    n_more = int((has_p & has_t & has_s).sum().item())
    n_scene_no_plain = int((~has_p & has_s).sum().item())
    n_tags_only = int((~has_p & has_t & ~has_s).sum().item())

    assert n_null > 15
    assert n_plain_only > 40
    assert n_more > 50
    assert n_scene_no_plain > 80
    assert n_tags_only > 15
    assert torch.equal(drop_primary, ~has_p)


def test_fp32_master_guard_rejects_bf16_trainable():
    lin = nn.Linear(16, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fp32 master weights"):
        assert_trainable_fp32(lin.named_parameters())
    lin_fp32 = nn.Linear(16, 16, dtype=torch.float32)
    assert assert_trainable_fp32(lin_fp32.named_parameters()) == 2
    assert 0.0 < cosine_lr_scale(0, 100, warmup_steps=10) <= 1.0


@pytest.mark.parametrize("opt_kind", ["adam", "muon"])
@pytest.mark.parametrize("lora_rank", [0, 8])
def test_all_layer_tristream_and_lora_ignition_under_adam_and_muon(opt_kind: str, lora_rank: int):
    torch.manual_seed(5)
    dit = _tiny_dit(num_layers=4, hidden_dim=64, cond_dim=32, num_heads=4)
    fp0 = trunk_fingerprint(dit)

    wrapper = UnifiedTriStreamDiTWrapper(
        dit,
        connector_layers=2,
        mlp_ratio=2.0,
        freeze_base=True,
        enable_tri_stream=True,
        lora_rank=lora_rank,
        seed=42,
    )
    # Every scene cross-attention out_proj is strictly bias-free
    assert wrapper.all_layer_scene_attn is not None
    for blk in wrapper.all_layer_scene_attn:
        assert blk.out_proj.bias is None

    # Exact 0.0 birth delta across all layers + LoRA
    B = 2
    gh, gw = 4, 6  # rectangular portrait/landscape grid!
    x0 = torch.randn((B, gh * gw, 16))
    t = torch.tensor([0.3, 0.7])
    tri = _dummy_tri_batch(B=B, cond_dim=32, seed=11)

    with torch.no_grad():
        v_bare, _ = dit(x0, t, gh, gw, cond=tri.plain_h, cond_valid_mask=tri.plain_m, find_enabled=False, scene_fusion_scale=0.0)
        v_off = wrapper(x0, t, gh, gw, cond=tri.plain_h, cond_valid_mask=tri.plain_m, tri_batch=None, tri_scale=0.0, lora_scale=0.0)
        v_on = wrapper(x0, t, gh, gw, cond=tri.plain_h, cond_valid_mask=tri.plain_m, tri_batch=tri, tri_scale=1.0, lora_scale=1.0)
    assert float((v_off - v_bare).abs().max().item()) == 0.0, "Wrapper(scale=0) drifted from bare UnifiedFlowDiT.forward()!"
    assert float((v_off - v_on).abs().max().item()) == 0.0

    # Train 3 steps under pure Adam(wd=0) OR native Muon(wd=0)+Adam(wd=0)
    opt = build_scene_optimizer(wrapper.adapter_named_parameters(), kind=opt_kind, lr=1e-2, weight_decay=0.0, require_fp32=True)
    for step in range(3):
        opt.zero_grad()
        out = wrapper.rectified_flow_loss(
            x0, gh, gw,
            cond=tri.plain_h, cond_valid_mask=tri.plain_m,
            tri_batch=tri, tri_scale=1.0, lora_scale=1.0,
            t=t, noise=torch.ones_like(x0) * 0.5,
        )
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        if step >= 1:
            # By step 2, EVERY single layer's scene out_proj AND connector AND LoRA must have non-zero finite grads!
            for idx, sa in enumerate(wrapper.all_layer_scene_attn):
                assert sa.out_proj.weight.grad is not None
                assert torch.isfinite(sa.out_proj.weight.grad).all()
                assert float(sa.out_proj.weight.grad.abs().sum().item()) > 0.0, f"layer {idx} dead!"
            assert float(wrapper.tri_connector.in_proj.weight.grad.abs().sum().item()) > 0.0
        opt.step()

    # Frozen trunk fingerprint MUST remain byte-identical!
    assert wrapper.trunk_fingerprint() == fp0

    # Telemetry must confirm all 4 layers ignited (> 0 RMS)
    tel = wrapper.weight_telemetry()
    assert tel["layer_rms_min"] > 0.0
    if lora_rank > 0:
        assert tel["lora_b_rms_mean"] > 0.0

    # Bit-exact s=0.0 toggle still reproduces exact frozen base output even AFTER training!
    with torch.no_grad():
        v_after_off = wrapper(x0, t, gh, gw, cond=tri.plain_h, cond_valid_mask=tri.plain_m, tri_batch=tri, tri_scale=0.0, lora_scale=0.0)
        v_after_on = wrapper(x0, t, gh, gw, cond=tri.plain_h, cond_valid_mask=tri.plain_m, tri_batch=tri, tri_scale=1.0, lora_scale=1.0)
    assert float((v_after_off - v_off).abs().max().item()) == 0.0
    assert float((v_after_on - v_off).abs().max().item()) > 1e-4

    # Dynamic multi-aspect CFG sampling across tall, square, and wide grids
    for (h_g, w_g) in ((6, 4), (4, 4), (4, 6)):
        noise = torch.randn((B, h_g * w_g, 16))
        samp = wrapper.cfg_sample(
            noise, h_g, w_g,
            cond=tri.plain_h, uncond=torch.zeros_like(tri.plain_h),
            cond_valid_mask=tri.plain_m, uncond_valid_mask=torch.zeros_like(tri.plain_m),
            tri_batch=tri, tri_scale=1.0, lora_scale=1.0,
            steps=3, cfg_scale=3.0,
        )
        assert samp.shape == (B, h_g * w_g, 16)
        assert torch.isfinite(samp).all()


def test_seeded_dit_lora_init_parity_and_safetensors_hub_bundle(tmp_path: Path):
    dit1 = _tiny_dit()
    dit2 = _tiny_dit()
    dit2.load_state_dict(dit1.state_dict())

    w1 = UnifiedTriStreamDiTWrapper(dit1, lora_rank=8, seed=99)
    w2 = UnifiedTriStreamDiTWrapper(dit2, lora_rank=8, seed=99)
    s1 = w1.extract_adapter_state_dict()
    s2 = w2.extract_adapter_state_dict()
    assert set(s1.keys()) == set(s2.keys())
    for k in s1:
        assert torch.equal(s1[k], s2[k]), f"Seeded mismatch at {k}"

    # Save & reload real safetensors bundle + verify tamper detection
    bundle_dir = tmp_path / "bundle"
    cfg = w1.adapter_config(base_model_id="AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007")
    info = save_adapter_bundle(bundle_dir, s1, cfg, metrics={"val_v_mse": 0.42})
    assert info["bytes"] > 0
    loaded_state, loaded_cfg = load_adapter_bundle(bundle_dir, verify_sha=True)
    assert loaded_cfg["content_sha256"] == info["content_sha256"]
    for k in s1:
        assert torch.equal(s1[k], loaded_state[k])

    # Folder path and delimited README index merge
    assert build_remote_path("unified-flow-dit-v1-280m", "mega_liminal_adam", 4000) == "unified-flow-dit-v1-280m/mega_liminal_adam/step_004000"
    assert format_step_folder(250) == "step_000250"
    orig_rm = f"# Title\n\nHand-written note.\n\n{INDEX_START}\nold table\n{INDEX_END}\n\nFooter note.\n"
    merged = merge_index_readme(orig_rm, "| A | B |\n|---|---|\n| 1 | 2 |")
    assert "Hand-written note." in merged
    assert "Footer note." in merged
    assert "old table" not in merged
    assert "| 1 | 2 |" in merged


def test_caption_9b_helpers():
    assert LUCIA_WRITER_SPECS["lucia_9b_v12"]["license"] == "apache-2.0"
    big = Image.new("RGB", (2400, 1200))
    small = resize_long_side(big, max_long_side=1024)
    assert max(small.size) == 1024 and small.size == (1024, 512)

    doc = parse_lucia_document(
        "see: an empty tiled indoor pool\n"
        "place: arched doorway in back\n"
        "light: pale skylight glow\n"
        "mood: quiet liminal stillness\n"
        "caption: A deserted tiled indoor pool under a skylight.\n"
        "tags: indoor pool, skylight, tiles\n"
    )
    rec = build_tri_caption_record(
        item_id="sha_test",
        file_name="empty_mall/pool.jpg",
        width=1200,
        height=800,
        bucket_name="wide",
        existing_caption="old cap",
        helper_tags="no humans, architecture, tiles",
        plain_english_9b="An empty tiled indoor pool lit by a skylight.",
        doc=doc,
        writer_key="lucia_9b_v12",
        class_name="empty mall",
    )
    assert rec["repeat_weight"] == 7.0
    assert "architecture" in rec["combined_tags"]
    assert "no humans" not in rec["combined_tags"]
    assert "quiet liminal stillness" in rec["lucia_scene_text"]
