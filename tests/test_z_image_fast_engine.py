#!/usr/bin/env python3
"""Unit tests for ZImageFastEngine numerical equivalence, fusions, RoPE, and bucketing."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.core_v2_factory.z_image_fast_engine import (
    NativeFP8DynamicLinear,
    SEQ_MULTI_OF,
    ZImageFastTransformer,
    apply_rope_real,
    build_grid_cos_sin,
    group_into_homogeneous_batches,
    precompute_rope_axis_tables,
    round_up_cap_bucket,
)


def _reference_complex_rope(x_in: torch.Tensor, axes_dims, axes_lens, theta, pos_ids: torch.Tensor) -> torch.Tensor:
    freqs_list = []
    for d, end in zip(axes_dims, axes_lens):
        freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
        t = torch.arange(end, dtype=torch.float64)
        ang = torch.outer(t, freqs).float()
        freqs_list.append(torch.polar(torch.ones_like(ang), ang).to(torch.complex64))
    fc = torch.cat([freqs_list[i][pos_ids[:, i]] for i in range(3)], dim=-1).unsqueeze(0).unsqueeze(2)
    xc = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
    return torch.view_as_real(xc * fc).flatten(3).type_as(x_in)


def test_real_rope_bit_exact_against_complex_rope() -> None:
    torch.manual_seed(0)
    axes_dims = (8, 12, 12)
    axes_lens = (128, 64, 64)
    theta = 256.0
    cos_t, sin_t = precompute_rope_axis_tables(axes_dims, axes_lens, theta)
    cos, sin = build_grid_cos_sin(cos_t, sin_t, (1, 4, 6), (33, 0, 0), pad_len=8, device=torch.device("cpu"))

    axes = [torch.arange(s, s + n, dtype=torch.long) for s, n in zip((33, 0, 0), (1, 4, 6))]
    g0, g1, g2 = torch.meshgrid(axes, indexing="ij")
    ids = torch.cat([torch.stack((g0, g1, g2), dim=-1).reshape(-1, 3), torch.zeros((8, 3), dtype=torch.long)], dim=0)

    x = torch.randn(2, 32, 4, 32, dtype=torch.float32)
    y_fast = apply_rope_real(x, cos, sin)
    y_ref = _reference_complex_rope(x, axes_dims, axes_lens, theta, ids)
    assert torch.allclose(y_fast, y_ref, atol=1e-6, rtol=1e-6)


def test_fast_transformer_batch_independence_and_comfy_vs_diffusers_parity() -> None:
    torch.manual_seed(42)
    dim = 96
    n_heads = 3
    cap_dim = 64
    axes_dims = (8, 12, 12)
    axes_lens = (256, 64, 64)

    m1 = ZImageFastTransformer(
        in_channels=4,
        patch_size=2,
        dim=dim,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=n_heads,
        cap_feat_dim=cap_dim,
        axes_dims=axes_dims,
        axes_lens=axes_lens,
    ).eval()

    # Build synthetic Diffusers-style and ComfyUI-style state dicts from m1 and reload into m2, m3
    sd1 = m1.state_dict()
    diff_sd = {
        "all_x_embedder.2-1.weight": sd1["x_embedder.weight"],
        "all_x_embedder.2-1.bias": sd1["x_embedder.bias"],
        "all_final_layer.2-1.adaLN_modulation.1.weight": sd1["final_layer.adaLN_linear.weight"],
        "all_final_layer.2-1.adaLN_modulation.1.bias": sd1["final_layer.adaLN_linear.bias"],
        "all_final_layer.2-1.linear.weight": sd1["final_layer.linear.weight"],
        "all_final_layer.2-1.linear.bias": sd1["final_layer.linear.bias"],
        "t_embedder.mlp.0.weight": sd1["t_embedder.mlp.0.weight"],
        "t_embedder.mlp.0.bias": sd1["t_embedder.mlp.0.bias"],
        "t_embedder.mlp.2.weight": sd1["t_embedder.mlp.2.weight"],
        "t_embedder.mlp.2.bias": sd1["t_embedder.mlp.2.bias"],
        "cap_embedder.0.weight": sd1["cap_norm_weight"],
        "cap_embedder.1.weight": sd1["cap_linear.weight"],
        "cap_embedder.1.bias": sd1["cap_linear.bias"],
        "x_pad_token": sd1["x_pad_token"],
        "cap_pad_token": sd1["cap_pad_token"],
    }
    comfy_sd = {
        "model.diffusion_model.x_embedder.weight": sd1["x_embedder.weight"],
        "model.diffusion_model.x_embedder.bias": sd1["x_embedder.bias"],
        "model.diffusion_model.final_layer.adaLN_modulation.1.weight": sd1["final_layer.adaLN_linear.weight"],
        "model.diffusion_model.final_layer.adaLN_modulation.1.bias": sd1["final_layer.adaLN_linear.bias"],
        "model.diffusion_model.final_layer.linear.weight": sd1["final_layer.linear.weight"],
        "model.diffusion_model.final_layer.linear.bias": sd1["final_layer.linear.bias"],
        "model.diffusion_model.t_embedder.mlp.0.weight": sd1["t_embedder.mlp.0.weight"],
        "model.diffusion_model.t_embedder.mlp.0.bias": sd1["t_embedder.mlp.0.bias"],
        "model.diffusion_model.t_embedder.mlp.2.weight": sd1["t_embedder.mlp.2.weight"],
        "model.diffusion_model.t_embedder.mlp.2.bias": sd1["t_embedder.mlp.2.bias"],
        "model.diffusion_model.cap_embedder.0.weight": sd1["cap_norm_weight"],
        "model.diffusion_model.cap_embedder.1.weight": sd1["cap_linear.weight"],
        "model.diffusion_model.cap_embedder.1.bias": sd1["cap_linear.bias"],
        "model.diffusion_model.x_pad_token": sd1["x_pad_token"],
        "model.diffusion_model.cap_pad_token": sd1["cap_pad_token"],
    }
    for pfx, count, has_mod in (("noise_refiner", 1, True), ("context_refiner", 1, False), ("layers", 2, True)):
        for i in range(count):
            p = f"{pfx}.{i}"
            q, k, v = sd1[f"{p}.attention.qkv.weight"].chunk(3, dim=0)
            w1, w3 = sd1[f"{p}.feed_forward.w13.weight"].chunk(2, dim=0)
            diff_sd[f"{p}.attention.to_q.weight"] = q
            diff_sd[f"{p}.attention.to_k.weight"] = k
            diff_sd[f"{p}.attention.to_v.weight"] = v
            diff_sd[f"{p}.attention.to_out.0.weight"] = sd1[f"{p}.attention.to_out.weight"]
            diff_sd[f"{p}.attention.norm_q.weight"] = sd1[f"{p}.attention.norm_q_weight"]
            diff_sd[f"{p}.attention.norm_k.weight"] = sd1[f"{p}.attention.norm_k_weight"]
            diff_sd[f"{p}.feed_forward.w1.weight"] = w1
            diff_sd[f"{p}.feed_forward.w3.weight"] = w3
            diff_sd[f"{p}.feed_forward.w2.weight"] = sd1[f"{p}.feed_forward.w2.weight"]
            diff_sd[f"{p}.attention_norm1.weight"] = sd1[f"{p}.attention_norm1_weight"]
            diff_sd[f"{p}.attention_norm2.weight"] = sd1[f"{p}.attention_norm2_weight"]
            diff_sd[f"{p}.ffn_norm1.weight"] = sd1[f"{p}.ffn_norm1_weight"]
            diff_sd[f"{p}.ffn_norm2.weight"] = sd1[f"{p}.ffn_norm2_weight"]

            cp = f"model.diffusion_model.{p}"
            comfy_sd[f"{cp}.attention.qkv.weight"] = sd1[f"{p}.attention.qkv.weight"]
            comfy_sd[f"{cp}.attention.out.weight"] = sd1[f"{p}.attention.to_out.weight"]
            comfy_sd[f"{cp}.attention.q_norm.weight"] = sd1[f"{p}.attention.norm_q_weight"]
            comfy_sd[f"{cp}.attention.k_norm.weight"] = sd1[f"{p}.attention.norm_k_weight"]
            comfy_sd[f"{cp}.feed_forward.w1.weight"] = w1
            comfy_sd[f"{cp}.feed_forward.w3.weight"] = w3
            comfy_sd[f"{cp}.feed_forward.w2.weight"] = sd1[f"{p}.feed_forward.w2.weight"]
            comfy_sd[f"{cp}.attention_norm1.weight"] = sd1[f"{p}.attention_norm1_weight"]
            comfy_sd[f"{cp}.attention_norm2.weight"] = sd1[f"{p}.attention_norm2_weight"]
            comfy_sd[f"{cp}.ffn_norm1.weight"] = sd1[f"{p}.ffn_norm1_weight"]
            comfy_sd[f"{cp}.ffn_norm2.weight"] = sd1[f"{p}.ffn_norm2_weight"]
            if has_mod:
                diff_sd[f"{p}.adaLN_modulation.0.weight"] = sd1[f"{p}.adaLN_linear.weight"]
                diff_sd[f"{p}.adaLN_modulation.0.bias"] = sd1[f"{p}.adaLN_linear.bias"]
                comfy_sd[f"{cp}.adaLN_modulation.0.weight"] = sd1[f"{p}.adaLN_linear.weight"]
                comfy_sd[f"{cp}.adaLN_modulation.0.bias"] = sd1[f"{p}.adaLN_linear.bias"]

    m2 = ZImageFastTransformer(
        in_channels=4, patch_size=2, dim=dim, n_layers=2, n_refiner_layers=1,
        n_heads=n_heads, cap_feat_dim=cap_dim, axes_dims=axes_dims, axes_lens=axes_lens,
    ).eval()
    m2.load_from_diffusers_state_dict(diff_sd)

    m3 = ZImageFastTransformer(
        in_channels=4, patch_size=2, dim=dim, n_layers=2, n_refiner_layers=1,
        n_heads=n_heads, cap_feat_dim=cap_dim, axes_dims=axes_dims, axes_lens=axes_lens,
    ).eval()
    m3.load_from_comfy_state_dict(comfy_sd)

    # Test both pad_len == 0 (8x16 -> 32 patches) and pad_len > 0 (6x10 -> 15 patches -> 17 pad)
    dev = torch.device("cpu")
    for h_lat, w_lat in ((8, 16), (6, 10)):
        caps = [torch.randn(17, cap_dim), torch.randn(29, cap_dim), torch.randn(32, cap_dim)]
        blen = round_up_cap_bucket(32)
        x_cos, x_sin, c_cos, c_sin, u_cos, u_sin = m1.get_rope_tables(h_lat, w_lat, blen, dev)
        lat = torch.randn(3, 4, h_lat, w_lat)
        t = torch.tensor([0.25, 0.25, 0.25])

        with torch.inference_mode():
            c1 = m1.prepare_caption_context(caps, blen, c_cos, c_sin, dev, torch.float32)
            c2 = m2.prepare_caption_context(caps, blen, c_cos, c_sin, dev, torch.float32)
            c3 = m3.prepare_caption_context(caps, blen, c_cos, c_sin, dev, torch.float32)
            y1 = m1.forward_denoise_step(lat, t, c1, x_cos, x_sin, u_cos, u_sin)
            y2 = m2.forward_denoise_step(lat, t, c2, x_cos, x_sin, u_cos, u_sin)
            y3 = m3.forward_denoise_step(lat, t, c3, x_cos, x_sin, u_cos, u_sin)

            # Exact weight reload parity
            assert torch.equal(y1, y2)
            assert torch.equal(y1, y3)

            # Strict batch independence: bs=3 slice [i] == bs=1 for item i!
            for i in range(3):
                ci = m1.prepare_caption_context([caps[i]], blen, c_cos, c_sin, dev, torch.float32)
                yi = m1.forward_denoise_step(lat[i : i + 1], t[i : i + 1], ci, x_cos, x_sin, u_cos, u_sin)
                assert torch.allclose(y1[i : i + 1], yi, atol=1e-5, rtol=1e-5), (
                    f"Batch bleed detected for ({h_lat}x{w_lat}) item {i}: max_diff={(y1[i:i+1]-yi).abs().max().item()}"
                )


def test_homogeneous_bucketing_guarantees_uniform_bucket_len() -> None:
    embs = [torch.zeros(L, 16) for L in (12, 32, 33, 64, 65, 95, 96, 97, 128)]
    seeds = list(range(len(embs)))
    batches = group_into_homogeneous_batches(embs, seeds, batch_size=2)
    seen = set()
    for blen, idxs in batches:
        assert blen % SEQ_MULTI_OF == 0
        assert 1 <= len(idxs) <= 2
        for idx in idxs:
            seen.add(idx)
            assert round_up_cap_bucket(embs[idx].shape[0]) == blen
    assert seen == set(range(len(embs)))


def test_fp8_module_dtype_protection() -> None:
    lin = torch.nn.Linear(32, 64, bias=False)
    fp8 = NativeFP8DynamicLinear(lin, rowwise=True)
    fp8.to(dtype=torch.bfloat16)
    assert fp8.w_fp8.dtype == torch.float8_e4m3fn
    assert fp8.scale_b.dtype == torch.float32


def test_runner_resets_scheduler_step_index_across_batches() -> None:
    from types import SimpleNamespace
    from scripts.core_v2_factory.z_image_fast_engine import ZImageFastRunner

    class _MockFlowScheduler:
        def __init__(self):
            self.config = {"base_image_seq_len": 256, "max_image_seq_len": 4096, "base_shift": 0.5, "max_shift": 1.15}
            self._step_index = None
            self._begin_index = 0
            self.timesteps = None
            self.sigmas = None

        def set_timesteps(self, sigmas, device=None, mu=None):
            s = list(sigmas) + [0.0]
            self.sigmas = torch.tensor(s, dtype=torch.float32, device=device)
            self.timesteps = torch.tensor(list(sigmas), dtype=torch.float32, device=device) * 1000.0
            self._step_index = None

        def set_begin_index(self, begin_index=0):
            self._begin_index = begin_index

        def step(self, model_output, timestep, sample, return_dict=False):
            if self._step_index is None:
                self._step_index = self._begin_index
            sigma = self.sigmas[self._step_index]
            sigma_next = self.sigmas[self._step_index + 1]
            self._step_index += 1
            return (sample + (sigma_next - sigma) * model_output,)

    class _MockVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(block_out_channels=[8, 8], scaling_factor=1.0, shift_factor=0.0)
            self.decoder = torch.nn.Identity()

        def decode(self, z, return_dict=False):
            # Map (B, 4, H, W) -> (B, 3, H*2, W*2)
            out = F.interpolate(z[:, :3], scale_factor=2, mode="nearest")
            return (out,)

    m = ZImageFastTransformer(
        in_channels=4, patch_size=2, dim=96, n_layers=1, n_refiner_layers=1,
        n_heads=3, cap_feat_dim=64, axes_dims=(8, 12, 12), axes_lens=(128, 64, 64),
    ).eval()
    runner = ZImageFastRunner(m, _MockVAE(), _MockFlowScheduler(), device=torch.device("cpu"), dtype=torch.float32)
    embs = [torch.randn(10, 64), torch.randn(12, 64), torch.randn(15, 64)]
    imgs, timing = runner.generate_from_embeds(embs, [1, 2, 3], height=16, width=16, num_inference_steps=3, batch_size=1)
    assert len(imgs) == 3
    assert timing.n_images == 3


def test_sage_nan_auto_fallback_to_sdpa_and_presets(monkeypatch) -> None:
    from types import SimpleNamespace
    import scripts.core_v2_factory.z_image_fast_engine as zfe

    class _MockFlowScheduler:
        def __init__(self):
            self.config = {"base_image_seq_len": 256, "max_image_seq_len": 4096, "base_shift": 0.5, "max_shift": 1.15}
            self._step_index = None
            self._begin_index = 0
            self.timesteps = None
            self.sigmas = None

        def set_timesteps(self, sigmas, device=None, mu=None):
            self.sigmas = torch.tensor(list(sigmas) + [0.0], dtype=torch.float32, device=device)
            self.timesteps = torch.tensor(list(sigmas), dtype=torch.float32, device=device) * 1000.0
            self._step_index = None

        def set_begin_index(self, begin_index=0):
            self._begin_index = begin_index

        def step(self, model_output, timestep, sample, return_dict=False):
            if self._step_index is None:
                self._step_index = self._begin_index
            s0, s1 = self.sigmas[self._step_index], self.sigmas[self._step_index + 1]
            self._step_index += 1
            return (sample + (s1 - s0) * model_output,)

    class _MockVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(block_out_channels=[8, 8], scaling_factor=1.0, shift_factor=0.0)
            self.decoder = torch.nn.Identity()

        def decode(self, z, return_dict=False):
            return (F.interpolate(z[:, :3], scale_factor=2, mode="nearest"),)

    # Simulate SageAttention FP16 V-overflow returning NaNs -> runner MUST auto-switch to SDPA and succeed!
    monkeypatch.setattr(zfe, "_SAGE_CHECKED", True)
    monkeypatch.setattr(zfe, "_SAGE_ATTN_FN", lambda q, k, v, **kw: torch.full_like(q, float("nan")))

    m = ZImageFastTransformer(
        in_channels=4, patch_size=2, dim=96, n_layers=1, n_refiner_layers=1,
        n_heads=3, cap_feat_dim=64, axes_dims=(8, 12, 12), axes_lens=(128, 64, 64),
        attn_backend="sage",
    ).eval()
    runner = zfe.ZImageFastRunner(m, _MockVAE(), _MockFlowScheduler(), device=torch.device("cpu"), dtype=torch.float32)
    imgs, _ = runner.generate_from_embeds([torch.randn(10, 64)], [7], height=16, width=16, num_inference_steps=2, batch_size=1)
    assert len(imgs) == 1
    assert m.layers[0].attention.attn_backend == "sdpa"

    # Verify presets keep Distill-8 safely on SDPA and Saturday-Morning fused
    assert zfe.RECOMMENDED_WAVE_C_PRESETS["z_anime_distill8_v2"]["attn_backend"] == "sdpa"
    assert zfe.RECOMMENDED_WAVE_C_PRESETS["z_anime_clear_v2"]["steps"] == 10
    assert zfe.RECOMMENDED_WAVE_C_PRESETS["z_cartoon_saturday_v2"]["fuse_lora"] is True
    assert zfe.RECOMMENDED_WAVE_C_PRESETS["z_cartoon_saturday_v2"]["steps"] == 8


