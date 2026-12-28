"""CPU unit & invariant tests for Asymmetric 3-Band Sigma-Gated Double-Sided OP-LoRA (`sigma_oplora.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_EXP_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    str(_EXP_ROOT / "src"),
    str(_EXP_ROOT / "scripts"),
    "/home/antigravity/AbstractEyes/geofractal/src",
    "/home/antigravity/AbstractEyes/geolip-svd-triton",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (
    LuciaSceneDocumentEncoderConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
)
from lucia_flow_exp.chicken_run.sigma_oplora import (
    SigmaBandedOPLoRALinear,
    attach_sigma_oplora_to_dit,
    attach_standalone_sigma_oplora,
    extract_sigma_oplora_adapter_state_dict,
    save_sigma_oplora_adapter,
    sigma_band_weights,
)


def _tiny_dit(seed: int = 7) -> UnifiedFlowDiT:
    torch.manual_seed(seed)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=16, hidden_dim=32, cond_dim=32, num_layers=2, num_heads=4,
        mlp_ratio=2.0, find_layers=(1,), fast_sdpa=True,
    )
    dit = UnifiedFlowDiT(cfg)
    dit.attach_scene_encoder(
        LuciaSceneDocumentEncoderConfig(input_dim=32, scene_dim=32, num_layers=1, num_heads=4, mlp_ratio=2.0, use_facet_tokens=True),
        layer_indices=(0,),
    )
    with torch.no_grad():
        nn.init.normal_(dit.patch_out.weight, std=0.05)
        for blk in dit.blocks:
            nn.init.normal_(blk.ada_ln.weight, std=0.05)
        for sc in dit.scene_conditioners.values():
            nn.init.normal_(sc.out_proj.weight, std=0.05)
    return dit


def test_sigma_band_weights_partition_of_unity_and_surgical_windows() -> None:
    s = torch.linspace(0.0, 1.0, 1001)
    w = sigma_band_weights(s, band_edges=(0.35, 0.75), xfade=0.06)
    assert w.shape == (1001, 3)
    assert torch.allclose(w.sum(dim=-1), torch.ones_like(s), atol=1e-6)
    assert (w >= 0.0).all() and (w <= 1.0).all()

    # Pure interior points must be strictly 1-hot (zero cross-band bleed!)
    w_pt = sigma_band_weights(torch.tensor([0.15, 0.55, 0.90]), band_edges=(0.35, 0.75), xfade=0.06)
    assert torch.allclose(w_pt, torch.eye(3), atol=1e-6)


def test_sigma_oplora_zero_birth_surgical_gradient_isolation_and_roundtrip(tmp_path: Path) -> None:
    dit_base = _tiny_dit(seed=17)
    dit_train = _tiny_dit(seed=17)
    dit_train.load_state_dict(dit_base.state_dict())
    dit_infer = _tiny_dit(seed=17)
    dit_infer.load_state_dict(dit_base.state_dict())

    ctx, stats, params, handles = attach_sigma_oplora_to_dit(
        dit_train,
        band_ranks=(8, 6, 4),
        band_edges=(0.35, 0.75),
        xfade=0.06,
        energy_threshold={"find_attn": 0.75, "scene": 0.75, "default": 0.55},
        target_scope="blocks_find_and_scene",
        per_group_band_ranks={"w2": (0, 0, 0), "scene": (4, 4, 0), "default": (8, 6, 4)},
        init_seed=2026,
    )
    # Confirm w2 was completely omitted and find_attn was wrapped!
    wrapped_names = [n for n, m in dit_train.named_modules() if isinstance(m, SigmaBandedOPLoRALinear)]
    assert any(".find_attn." in n for n in wrapped_names)
    assert not any(n.endswith(".w2") for n in wrapped_names)
    assert stats["n_wrapped_layers"] == len(wrapped_names)

    x = torch.randn(3, 4, 16)
    cond = torch.randn(3, 5, 32)
    cmask = torch.ones(3, 5, dtype=torch.bool)
    t_mix = torch.tensor([0.15, 0.55, 0.90])

    def _v(m: nn.Module, xi: torch.Tensor, ti: torch.Tensor, ci: torch.Tensor, mi: torch.Tensor) -> torch.Tensor:
        out = m(xi, ti, 2, 2, cond=ci, cond_valid_mask=mi)
        return out[0] if isinstance(out, tuple) else out

    # 1. Exact zero-birth parity with base model
    dit_base.eval(); dit_train.eval()
    with torch.no_grad():
        y_base = _v(dit_base, x, t_mix, cond, cmask)
        y_zero = _v(dit_train, x, t_mix, cond, cmask)
    assert torch.allclose(y_base, y_zero, atol=1e-6)

    # 2. Surgical gradient isolation: training on pure LOW-band t=0.15 MUST produce ZERO gradient in MID and HIGH bands!
    dit_train.train()
    t_low = torch.full((3,), 0.15)
    loss_low = _v(dit_train, x, t_low, cond, cmask).pow(2).mean()
    loss_low.backward()
    low_grad_max, mid_grad_max, high_grad_max = 0.0, 0.0, 0.0
    for n, p in dit_train.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        gm = float(p.grad.abs().max().item())
        if ".lora_B.low" in n:
            low_grad_max = max(low_grad_max, gm)
        elif ".lora_B.mid" in n:
            mid_grad_max = max(mid_grad_max, gm)
        elif ".lora_B.high" in n:
            high_grad_max = max(high_grad_max, gm)
    assert low_grad_max > 1e-5
    assert mid_grad_max == 0.0 and high_grad_max == 0.0
    dit_train.zero_grad(set_to_none=True)

    # 3. Surgical forward isolation: perturbing ONLY LOW band leaves HIGH-band (t=0.90) output bit-identical to base!
    torch.manual_seed(999)
    with torch.no_grad():
        for n, p in dit_train.named_parameters():
            if ".lora_B.low" in n:
                nn.init.normal_(p, std=0.25)
    dit_train.eval()
    with torch.no_grad():
        t_high = torch.full((3,), 0.90)
        y_base_hi = _v(dit_base, x, t_high, cond, cmask)
        y_tr_hi = _v(dit_train, x, t_high, cond, cmask)
        y_base_lo = _v(dit_base, x, t_low, cond, cmask)
        y_tr_lo = _v(dit_train, x, t_low, cond, cmask)
    assert torch.allclose(y_base_hi, y_tr_hi, atol=1e-6), "LOW band leaked into HIGH band!"
    assert float((y_tr_lo - y_base_lo).abs().max().item()) > 1e-3

    # 4. Now perturb all active bands, extract standalone adapter, verify <1e-6 one-sided leaks & bit-exact roundtrip!
    with torch.no_grad():
        for n, p in dit_train.named_parameters():
            if ".lora_B." in n:
                nn.init.normal_(p, std=0.10)

    good_sha = "abcd" * 16
    wrong_sha = "1234" * 16
    asd, ameta, adiag = extract_sigma_oplora_adapter_state_dict(dit_train, None, parent_ckpt_sha256=good_sha)
    assert adiag["max_joint_leak"] < 1e-6
    assert adiag["max_left_leak"] < 1e-6
    assert adiag["max_right_leak"] < 1e-6

    ap = save_sigma_oplora_adapter(tmp_path / "sigma_oplora.safetensors", asd, ameta)

    # Wrong parent SHA-256 MUST fail closed without mutating dit_infer!
    with pytest.raises(ValueError, match="parent_ckpt_sha256 mismatch"):
        attach_standalone_sigma_oplora(dit_infer, ap, expected_parent_sha256=wrong_sha)
    assert not any(isinstance(m, SigmaBandedOPLoRALinear) for m in dit_infer.modules())

    # Correct parent SHA-256 attaches cleanly and reproduces trained model across all t (including crossfade edges!)
    ctx_inf, h_inf, info_inf = attach_standalone_sigma_oplora(dit_infer, ap, expected_parent_sha256=good_sha)
    assert info_inf["parent_verified"] is True
    dit_infer.eval()
    t_all = torch.tensor([0.10, 0.35, 0.55, 0.75, 0.90])
    x5 = torch.randn(5, 4, 16)
    c5 = torch.randn(5, 5, 32)
    m5 = torch.ones(5, 5, dtype=torch.bool)
    with torch.no_grad():
        y_tr = _v(dit_train, x5, t_all, c5, m5)
        y_inf = _v(dit_infer, x5, t_all, c5, m5)
    assert torch.allclose(y_tr, y_inf, atol=1e-5)

    for h in handles + h_inf:
        h.remove()


def test_apply_any_oplora_adapters_and_param_groups(tmp_path: Path) -> None:
    from lucia_flow_exp.chicken_run.sigma_oplora import (
        apply_any_oplora_adapters,
        build_sigma_oplora_param_groups,
        measure_sigma_oplora_diagnostics,
    )
    from safetensors.torch import save_file
    from lucia_flow_exp.chicken_run.svd_oplora import (
        attach_oplora_to_dit,
        extract_oplora_adapter_state_dict,
    )

    dit_base = _tiny_dit(seed=23)
    dit_sig = _tiny_dit(seed=23)
    dit_sig.load_state_dict(dit_base.state_dict())
    dit_std = _tiny_dit(seed=23)
    dit_std.load_state_dict(dit_base.state_dict())

    _, _, _, h_sig = attach_sigma_oplora_to_dit(
        dit_sig, band_ranks=(4, 4, 2), target_scope="blocks_find_and_scene", init_seed=99,
    )
    groups = build_sigma_oplora_param_groups(dit_sig, lr=2e-4, band_lr_mults=(1.5, 1.0, 0.5))
    assert len(groups) == 3
    assert groups[0]["lr"] == pytest.approx(3e-4)
    assert groups[2]["lr"] == pytest.approx(1e-4)

    with torch.no_grad():
        for n, p in dit_sig.named_parameters():
            if ".lora_B." in n:
                nn.init.normal_(p, std=0.05)
    live_d = measure_sigma_oplora_diagnostics(dit_sig)
    assert live_d["max_joint_leak"] < 1e-6
    assert live_d["max_left_leak"] < 1e-6
    assert live_d["max_right_leak"] < 1e-6

    good_sha = "cafe" * 16
    asd_s, ameta_s, _ = extract_sigma_oplora_adapter_state_dict(dit_sig, None, parent_ckpt_sha256=good_sha)
    p_sig = save_sigma_oplora_adapter(tmp_path / "sig.safetensors", asd_s, ameta_s)

    attach_oplora_to_dit(dit_std, rank=4, alpha=4.0, target_scope="blocks_only", init_seed=77)
    with torch.no_grad():
        for n, p in dit_std.named_parameters():
            if ".lora_B" in n:
                nn.init.normal_(p, std=0.05)
    asd_o, ameta_o, _ = extract_oplora_adapter_state_dict(dit_std, None, parent_ckpt_sha256=good_sha)
    p_std = tmp_path / "std.safetensors"
    save_file(asd_o, str(p_std), metadata=ameta_o)

    dit_eval = _tiny_dit(seed=23)
    dit_eval.load_state_dict(dit_base.state_dict())
    info = apply_any_oplora_adapters(
        dit_eval,
        [(str(p_std), 1.0), (str(p_sig), 0.5)],
        expected_parent_sha256=good_sha,
        sigma_band_scales=(1.0, 0.8, 0.0),
    )
    assert info["applied_adapters"] == 2
    assert info["standard_adapters"] == 1
    assert info["sigma_adapters"] == 1
    assert info["sigma_ctx"] is not None
    assert info["sigma_ctx"].band_scales == pytest.approx((0.5, 0.4, 0.0))

    x = torch.randn(2, 4, 16)
    c = torch.randn(2, 5, 32)
    m = torch.ones(2, 5, dtype=torch.bool)
    t = torch.tensor([0.2, 0.85])
    with torch.no_grad():
        out = dit_eval(x, t, 2, 2, cond=c, cond_valid_mask=m)
    assert torch.isfinite(out[0] if isinstance(out, tuple) else out).all()

    for h in h_sig + info["sigma_handles"]:
        h.remove()


def test_sigma_oplora_fused_forward_exact_algebraic_parity_and_bf16_autocast() -> None:
    from lucia_flow_exp.chicken_run.sigma_oplora import BAND_NAMES, SigmaBandContext

    torch.manual_seed(42)
    base = nn.Linear(48, 32, bias=True)
    ctx = SigmaBandContext(band_edges=(0.35, 0.75), xfade=0.06)
    layer = SigmaBandedOPLoRALinear(
        base, ctx, band_ranks=(8, 6, 4), band_alphas=(8.0, 6.0, 4.0), energy_threshold=0.55, init_seed=123
    )
    with torch.no_grad():
        for bname in BAND_NAMES:
            nn.init.normal_(layer.lora_B[bname], std=0.15)
    ctx.band_scales = (1.1, 0.85, 1.3)

    x = torch.randn(4, 7, 48)
    t = torch.tensor([0.10, 0.35, 0.55, 0.88])
    ctx.set_from_t(t)
    y_fused = layer(x)

    # Explicit reference per-band loop
    w = ctx.w_bands.view(4, 1, 3)
    y_ref = base(x)
    for b, bname in enumerate(BAND_NAMES):
        Bp, Ap = layer.projected_band_factors(bname)
        eff_s = layer.band_scales[b] * ctx.band_scales[b] * layer.layer_scale
        y_ref = y_ref + torch.nn.functional.linear(torch.nn.functional.linear(x, Ap), Bp) * eff_s * w[..., b : b + 1]
    assert torch.allclose(y_fused, y_ref, atol=1e-5, rtol=1e-5)

    # Verify BF16 autocast executes cleanly in bf16 with finite grads and exact band isolation on pure-low t
    ctx.set_from_t(torch.full((4,), 0.10))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_bf16 = layer(x)
    assert y_bf16.dtype == torch.bfloat16
    y_bf16.float().pow(2).mean().backward()
    assert float(layer.lora_B["low"].grad.abs().max().item()) > 1e-4
    assert float(layer.lora_B["mid"].grad.abs().max().item()) == 0.0
    assert float(layer.lora_B["high"].grad.abs().max().item()) == 0.0


