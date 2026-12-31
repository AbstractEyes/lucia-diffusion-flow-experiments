r"""Asymmetric 3-Band Sigma-Gated Double-Sided OP-LoRA (`SigmaBandedOPLoRALinear`) for `chicken-run-v2.1`.

Synthesizes two verified house laws without a full retrain:
  1. **Double-Sided SVD Complement Protection (`geolip-svd-triton`):**
       $$\Delta W_b = s_b \cdot P_L (B_b A_b) P_R, \quad P_L = I - U_k U_k^T,\; P_R = I - V_k V_k^T$$
     guarantees exact `< 1e-6` joint, left-only (`||U_k^T dW_b||_F`), and right-only (`||dW_b V_k||_F`)
     leakage against the parent `UnifiedFlowDiT` top-k energy singular subspace.
  2. **Structural Cosine Crossfade Sigma-Banding (`amoe-lora/laws.py`, verified 50–200x band isolation):**
     On shift-warped flow timestep `s01 = t in [0, 1]`, three smooth, differentiable positional windows
     (`LOW` `s01 <= e1`, `MID` `e1 < s01 <= e2`, `HIGH` `s01 > e2`, crossfade half-width `xfade`)
     sum identically to `1.0` everywhere with ZERO learned router:
       $$\Delta y(x, s_{01}) = \sum_{b \in \{0,1,2\}} w_b(s_{01}) \cdot x \, (\Delta W_b)^T$$
     allowing asymmetric per-band ranks (e.g. `r_LOW=64, r_MID=48, r_HIGH=16` or `r_HIGH=0`) and
     differentiated per-organ scopes (`blocks.self_attn`, `blocks.find_attn`, `blocks.mlp.w1`,
     optional `blocks.mlp.w2`, optional `scene_conditioners`).

Standalone pre-projected adapter bundles (`geofractal_sigma_oplora_v1`) store ONLY `(B_proj, A_proj)`
per active `(layer, band)` (~90–210 MB, ZERO 2.85 GB fused core checkpoints) with mandatory
fail-closed `parent_ckpt_sha256` verification before attachment.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .svd_oplora import (
    VALID_OPLORA_SCOPES,
    _clean_key,
    _compute_subspace_leak_metrics,
    _is_oplora_target,
    _resolve_layer_energy_threshold,
    _set_submodule,
    _verify_parent_fingerprint,
)

SIGMA_OPLORA_ADAPTER_FORMAT = "geofractal_sigma_oplora_v1"
DEFAULT_BAND_EDGES: Tuple[float, float] = (0.35, 0.75)
DEFAULT_XFADE: float = 0.06
BAND_NAMES: Tuple[str, str, str] = ("low", "mid", "high")


def sigma_band_weights(
    s01: torch.Tensor,
    *,
    band_edges: Tuple[float, float] = DEFAULT_BAND_EDGES,
    xfade: float = DEFAULT_XFADE,
) -> torch.Tensor:
    """Compute smooth structural 3-band cosine crossfade weights `(..., 3)` summing to 1.0 everywhere.

    Matches `amoe.diffusion.core.multiband.band_weights` verbatim:
      - band 0 (`low`):  `s01 <= e1` (fine anatomy / fingers / local finish)
      - band 1 (`mid`):  `e1 < s01 <= e2` (limbs / pose / multi-entity geometry)
      - band 2 (`high`): `s01 > e2` (global layout / niche concepts / composition)
    """
    e1, e2 = float(band_edges[0]), float(band_edges[1])
    xf = max(float(xfade), 1e-6)

    def _ramp(x: torch.Tensor) -> torch.Tensor:
        u = ((x / xf).clamp(-1.0, 1.0) + 1.0) * 0.5
        return 0.5 - 0.5 * torch.cos(u * math.pi)

    s = s01.float()
    up1 = _ramp(s - e1)
    up2 = _ramp(s - e2)
    w_low = 1.0 - up1
    w_mid = up1 * (1.0 - up2)
    w_high = up1 * up2
    return torch.stack((w_low, w_mid, w_high), dim=-1)


class SigmaBandContext:
    """Lightweight shared holder propagating current batch/step `w_bands: [B, 3]` into all
    wrapped `SigmaBandedOPLoRALinear` modules during a single forward pass."""

    def __init__(
        self,
        *,
        band_edges: Tuple[float, float] = DEFAULT_BAND_EDGES,
        xfade: float = DEFAULT_XFADE,
    ) -> None:
        self.band_edges = (float(band_edges[0]), float(band_edges[1]))
        self.xfade = float(xfade)
        self.w_bands: Optional[torch.Tensor] = None
        self.band_scales: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.enabled: bool = True

    def set_from_t(self, t: Union[float, torch.Tensor], *, batch_size: Optional[int] = None, device: Optional[torch.device] = None) -> torch.Tensor:
        if isinstance(t, (int, float)):
            B = int(batch_size or 1)
            t_vec = torch.full((B,), float(t), device=device, dtype=torch.float32)
        else:
            t_vec = t.detach().float().reshape(-1)
            if device is not None and t_vec.device != device:
                t_vec = t_vec.to(device)
        w = sigma_band_weights(t_vec, band_edges=self.band_edges, xfade=self.xfade)
        self.w_bands = w
        return w

    def clear(self) -> None:
        self.w_bands = None


def _compute_top_energy_uv_fp64(
    weight: torch.Tensor,
    *,
    energy_threshold: float,
    top_k: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact fp64 SVD top-k singular basis `(U_k, V_k, k)` preserving `>= energy_threshold` energy."""
    w64 = weight.detach().to(device="cpu", dtype=torch.float64)
    U, S, Vh = torch.linalg.svd(w64, full_matrices=False)
    if top_k is not None:
        k = max(0, min(int(top_k), int(S.numel())))
    else:
        e = S.pow(2)
        tot = float(e.sum().item())
        if tot <= 1e-24 or float(energy_threshold) <= 0.0:
            k = 0
        else:
            cum = torch.cumsum(e, dim=0) / tot
            k = int(torch.searchsorted(cum, torch.tensor(float(energy_threshold), dtype=torch.float64)).item()) + 1
            k = max(1, min(k, int(S.numel())))
    return U[:, :k].contiguous(), Vh[:k, :].T.contiguous(), k


class SigmaBandedOPLoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` with up to 3 sigma-banded double-sided OP-LoRA experts (`low`, `mid`, `high`).

    - Base `nn.Linear` stays strictly frozen (`requires_grad=False`).
    - Any band with `rank == 0` is omitted completely (zero parameters, zero compute).
    - During training (`preprojected=False`), factors `(B_b, A_b)` are dynamically projected via
      `P_L = I - U_k U_k^T` and `P_R = I - V_k V_k^T` on every forward pass (`O(d * r * k)`).
    - During standalone inference (`preprojected=True`), `(B_proj_b, A_proj_b)` are already projected
      in `fp64`, so `U_k/V_k` buffers are NOT needed at all!
    """

    def __init__(
        self,
        base: nn.Linear,
        ctx: SigmaBandContext,
        *,
        band_ranks: Tuple[int, int, int] = (64, 48, 16),
        band_alphas: Optional[Tuple[float, float, float]] = None,
        energy_threshold: float = 0.55,
        top_k: Optional[int] = None,
        init_seed: Optional[int] = None,
        preprojected: bool = False,
        layer_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.ctx = ctx
        self.band_ranks = tuple(int(r) for r in band_ranks)
        if band_alphas is None:
            self.band_alphas = tuple(float(max(1, r)) for r in self.band_ranks)
        else:
            self.band_alphas = tuple(float(a) for a in band_alphas)
        self.band_scales = tuple(
            (self.band_alphas[b] / float(r)) if r > 0 else 0.0
            for b, r in enumerate(self.band_ranks)
        )
        self.energy_threshold = float(energy_threshold)
        self.preprojected = bool(preprojected)
        self.layer_scale = float(layer_scale)

        out_f, in_f = int(base.weight.shape[0]), int(base.weight.shape[1])
        dev = base.weight.device

        if not self.preprojected:
            Uk, Vk, k_prot = _compute_top_energy_uv_fp64(
                base.weight, energy_threshold=self.energy_threshold, top_k=top_k
            )
            self.k_protected = int(k_prot)
            self.register_buffer("U_k", Uk.to(device=dev, dtype=torch.float32))
            self.register_buffer("V_k", Vk.to(device=dev, dtype=torch.float32))
        else:
            self.k_protected = 0
            self.register_buffer("U_k", torch.empty((out_f, 0), device=dev, dtype=torch.float32))
            self.register_buffer("V_k", torch.empty((in_f, 0), device=dev, dtype=torch.float32))

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for b, r in enumerate(self.band_ranks):
            if r <= 0:
                continue
            bname = BAND_NAMES[b]
            a_t = torch.empty((r, in_f), dtype=torch.float32)
            if init_seed is not None:
                g = torch.Generator(device="cpu").manual_seed(int(init_seed) + b * 31337)
                nn.init.kaiming_uniform_(a_t, a=math.sqrt(5.0), generator=g)
            else:
                nn.init.kaiming_uniform_(a_t, a=math.sqrt(5.0))
            b_t = torch.zeros((out_f, r), dtype=torch.float32)
            self.lora_A[bname] = nn.Parameter(a_t.to(device=dev))
            self.lora_B[bname] = nn.Parameter(b_t.to(device=dev))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    def projected_band_factors(self, bname: str) -> Tuple[torch.Tensor, torch.Tensor]:
        B = self.lora_B[bname]
        A = self.lora_A[bname]
        if self.preprojected or self.k_protected <= 0:
            return B, A
        with torch.amp.autocast(device_type=B.device.type, enabled=False):
            Uk = self.U_k
            Vk = self.V_k
            B_proj = B - Uk @ (Uk.transpose(0, 1) @ B)
            A_proj = A - (A @ Vk) @ Vk.transpose(0, 1)
        return B_proj, A_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.ctx.enabled or not self.lora_A:
            return y
        w_bands = self.ctx.w_bands
        if w_bands is None:
            raise RuntimeError(
                "SigmaBandedOPLoRALinear requires SigmaBandContext.w_bands to be set from timestep `t` "
                "(automatically handled by the attached DiT pre-hook)."
            )
        B_x = int(x.shape[0])
        B_w = int(w_bands.shape[0])
        if B_w != B_x:
            if B_w == 1:
                w_bands = w_bands.expand(B_x, -1)
            else:
                raise ValueError(f"SigmaBandContext batch size {B_w} != input batch size {B_x}")

        act_dtype = y.dtype
        w_b_dev = w_bands.to(device=x.device, dtype=act_dtype)
        active_A: List[torch.Tensor] = []
        active_B: List[torch.Tensor] = []
        w_cols: List[torch.Tensor] = []
        for b, bname in enumerate(BAND_NAMES):
            if bname not in self.lora_A:
                continue
            b_mult = float(self.ctx.band_scales[b]) * float(self.layer_scale)
            if b_mult == 0.0:
                continue
            r_b = int(self.band_ranks[b])
            if r_b <= 0:
                continue
            wb_col = w_b_dev[:, b : b + 1]
            # Fast inference skip if entire batch has exact zero weight in this band
            if not torch.is_grad_enabled() and float(wb_col.abs().max().item()) == 0.0:
                continue
            eff_s = float(self.band_scales[b]) * b_mult
            active_A.append(self.lora_A[bname])
            active_B.append(self.lora_B[bname] if eff_s == 1.0 else (self.lora_B[bname] * eff_s))
            w_cols.append(wb_col.expand(B_x, r_b))

        if not active_A:
            return y

        # Fused exact FP32 double-sided SVD projection across all active bands (column/row independent -> exact zero cross-band grad bleed)
        A_cat = active_A[0] if len(active_A) == 1 else torch.cat(active_A, dim=0)
        B_cat = active_B[0] if len(active_B) == 1 else torch.cat(active_B, dim=1)
        if (not self.preprojected) and self.k_protected > 0:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                Uk = self.U_k
                Vk = self.V_k
                B_proj = B_cat - Uk @ (Uk.transpose(0, 1) @ B_cat)
                A_proj = A_cat - (A_cat @ Vk) @ Vk.transpose(0, 1)
        else:
            B_proj, A_proj = B_cat, A_cat

        # Single fused native/BF16 Tensor-Core down-proj -> tiny [B, ..., r_tot] band gating -> up-proj (ZERO x.float() copy!)
        x_in = x if x.dtype == act_dtype else x.to(dtype=act_dtype)
        h = F.linear(x_in, A_proj if A_proj.dtype == act_dtype else A_proj.to(dtype=act_dtype))
        w_rep = w_cols[0] if len(w_cols) == 1 else torch.cat(w_cols, dim=1)
        w_view = w_rep.view(B_x, *([1] * (x.ndim - 2)), int(w_rep.shape[1]))
        delta = F.linear(h * w_view, B_proj if B_proj.dtype == act_dtype else B_proj.to(dtype=act_dtype))
        return y + delta


def _install_dit_timestep_hook(dit: nn.Module, ctx: SigmaBandContext) -> List[Any]:
    """Attach forward pre-hooks on `dit.time_embed` so EVERY forward pass (`dit(...)` or
    `dit.forward_with_imprint3d(...)`) automatically updates `ctx.w_bands` from shift-warped `t`!"""
    handles: List[Any] = []

    def _time_pre(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
        if args and isinstance(args[0], torch.Tensor):
            ctx.set_from_t(args[0])

    if hasattr(dit, "time_embed"):
        handles.append(dit.time_embed.register_forward_pre_hook(_time_pre))
    else:
        raise AttributeError("UnifiedFlowDiT missing `time_embed` required for automatic SigmaBandContext hook.")
    return handles


def attach_sigma_oplora_to_dit(
    dit: nn.Module,
    *,
    band_ranks: Tuple[int, int, int] = (64, 48, 16),
    band_alphas: Optional[Tuple[float, float, float]] = None,
    band_edges: Tuple[float, float] = DEFAULT_BAND_EDGES,
    xfade: float = DEFAULT_XFADE,
    energy_threshold: Union[float, Mapping[str, float]] = 0.55,
    top_k: Optional[int] = None,
    target_scope: str = "blocks_find_and_scene",
    per_group_band_ranks: Optional[Mapping[str, Tuple[int, int, int]]] = None,
    init_seed: Optional[int] = None,
) -> Tuple[SigmaBandContext, Dict[str, Any], List[nn.Parameter], List[Any]]:
    """Freeze `dit` base weights and attach Asymmetric 3-Band Sigma-Gated OP-LoRA across `target_scope`.

    Supports differentiated per-organ band ranks via `per_group_band_ranks`, e.g.:
      `{"scene": (16, 16, 0), "w2": (0, 0, 0), "find_attn": (64, 48, 16), "default": (64, 48, 16)}`
    Returns `(ctx, stats, trainable_params, hook_handles)`.
    """
    if target_scope not in VALID_OPLORA_SCOPES:
        raise ValueError(f"Unsupported target_scope={target_scope!r}; choose from {VALID_OPLORA_SCOPES}")

    for p in dit.parameters():
        p.requires_grad_(False)

    ctx = SigmaBandContext(band_edges=band_edges, xfade=xfade)
    handles = _install_dit_timestep_hook(dit, ctx)

    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in dit.named_modules():
        if isinstance(mod, nn.Linear) and _is_oplora_target(name, target_scope):
            targets.append((name, mod))
    if not targets:
        raise RuntimeError(f"attach_sigma_oplora_to_dit matched 0 Linear modules for scope={target_scope!r}")

    def _organ_key(lname: str) -> str:
        c = _clean_key(lname)
        if ".find_attn." in c:
            return "find_attn"
        if c.startswith("scene_conditioners."):
            parts = c.split(".")
            li = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            return "early_scene" if li <= 6 else "mid_late_scene"
        if c.endswith(".w2"):
            return "w2"
        if c.endswith(".w1"):
            return "w1"
        if c.endswith(".qkv") or c.endswith(".proj"):
            return "self_attn"
        return "default"

    def _ranks_for(lname: str) -> Tuple[int, int, int]:
        if not per_group_band_ranks:
            return tuple(int(r) for r in band_ranks)
        ok = _organ_key(lname)
        if ok in per_group_band_ranks:
            return tuple(int(r) for r in per_group_band_ranks[ok])
        if ok in ("early_scene", "mid_late_scene") and "scene" in per_group_band_ranks:
            return tuple(int(r) for r in per_group_band_ranks["scene"])
        return tuple(int(r) for r in per_group_band_ranks.get("default", band_ranks))

    lora_params: List[nn.Parameter] = []
    k_list: List[int] = []
    wrapped_count = 0
    for idx_t, (name, lin) in enumerate(targets):
        r_tup = _ranks_for(name)
        if sum(r_tup) <= 0:
            continue
        e_thr_i = _resolve_layer_energy_threshold(name, energy_threshold)
        l_seed = (int(init_seed) + idx_t * 1009) if init_seed is not None else None
        wrapped = SigmaBandedOPLoRALinear(
            lin,
            ctx,
            band_ranks=r_tup,
            band_alphas=band_alphas,
            energy_threshold=e_thr_i,
            top_k=top_k,
            init_seed=l_seed,
            preprojected=False,
        )
        _set_submodule(dit, name, wrapped)
        k_list.append(int(wrapped.k_protected))
        wrapped_count += 1
        for bname in BAND_NAMES:
            if bname in wrapped.lora_A:
                lora_params.extend([wrapped.lora_A[bname], wrapped.lora_B[bname]])

    trainable = sum(p.numel() for p in lora_params)
    total = sum(p.numel() for p in dit.parameters())
    stats = {
        "adapter_format": SIGMA_OPLORA_ADAPTER_FORMAT,
        "n_wrapped_layers": wrapped_count,
        "target_scope": target_scope,
        "band_ranks": list(band_ranks),
        "band_edges": list(band_edges),
        "xfade": float(xfade),
        "energy_threshold": energy_threshold if isinstance(energy_threshold, Mapping) else float(energy_threshold),
        "init_seed": init_seed,
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_frac": round(trainable / max(1, total), 6),
        "mean_k_protected": round(sum(k_list) / max(1, len(k_list)), 2),
    }
    return ctx, stats, lora_params, handles


@torch.no_grad()
def extract_sigma_oplora_adapter_state_dict(
    dit: nn.Module,
    phema: Any = None,
    *,
    gamma: float = 8.0,
    dtype: torch.dtype = torch.float32,
    parent_ckpt: str = "",
    parent_ckpt_sha256: str = "",
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str], Dict[str, Any]]:
    """Extract a compact standalone pre-projected 3-band Sigma OP-LoRA adapter (zero base weights,
    zero `U_k/V_k` buffers) with exact one-sided (`left`, `right`) + `joint` leak verification."""
    if phema is not None and hasattr(phema, "shadows") and float(gamma) in phema.shadows:
        raw_sd = {_clean_key(k): v for k, v in phema.shadows[float(gamma)].items()}
    else:
        raw_sd = {_clean_key(k): v for k, v in dit.state_dict().items()}

    mods: Dict[str, SigmaBandedOPLoRALinear] = {}
    ctx_ref: Optional[SigmaBandContext] = None
    for name, mod in dit.named_modules():
        if isinstance(mod, SigmaBandedOPLoRALinear):
            mods[_clean_key(name)] = mod
            if ctx_ref is None:
                ctx_ref = mod.ctx
    if not mods or ctx_ref is None:
        raise RuntimeError("extract_sigma_oplora_adapter_state_dict found 0 SigmaBandedOPLoRALinear modules.")

    adapter_sd: Dict[str, torch.Tensor] = {}
    j_leaks: List[float] = []
    l_leaks: List[float] = []
    r_leaks: List[float] = []
    rel_dws_by_band: Dict[str, List[float]] = {bn: [] for bn in BAND_NAMES}
    scales_map: Dict[str, float] = {}

    for name, mod in sorted(mods.items()):
        w0 = raw_sd[f"{name}.base.weight"].detach().to(dtype=torch.float64)
        Uk = raw_sd[f"{name}.U_k"].detach().to(dtype=torch.float64)
        Vk = raw_sd[f"{name}.V_k"].detach().to(dtype=torch.float64)
        k_prot = int(mod.k_protected)
        for b, bname in enumerate(BAND_NAMES):
            if bname not in mod.lora_A:
                continue
            B = raw_sd[f"{name}.lora_B.{bname}"].detach().to(dtype=torch.float64)
            A = raw_sd[f"{name}.lora_A.{bname}"].detach().to(dtype=torch.float64)
            if k_prot > 0:
                B_proj = B - Uk @ (Uk.transpose(0, 1) @ B)
                A_proj = A - (A @ Vk) @ Vk.transpose(0, 1)
            else:
                B_proj, A_proj = B, A
            scale_f = float(mod.band_scales[b])
            dW = scale_f * (B_proj @ A_proj)
            lk = _compute_subspace_leak_metrics(dW, Uk, Vk) if k_prot > 0 else _compute_subspace_leak_metrics(dW, Uk[:, :0], Vk[:, :0])
            j_leaks.append(lk["joint_norm"])
            l_leaks.append(lk["left_norm"])
            r_leaks.append(lk["right_norm"])
            rel_dws_by_band[bname].append(float(dW.norm().item()) / (float(w0.norm().item()) + 1e-12))
            scales_map[f"{name}.{bname}"] = scale_f

            adapter_sd[f"{name}.{bname}.lora_B"] = B_proj.to(device="cpu", dtype=dtype).contiguous()
            adapter_sd[f"{name}.{bname}.lora_A"] = A_proj.to(device="cpu", dtype=dtype).contiguous()

    diag = {
        "adapter_format": SIGMA_OPLORA_ADAPTER_FORMAT,
        "n_layers": len(mods),
        "n_tensors": len(adapter_sd),
        "n_params": int(sum(t.numel() for t in adapter_sd.values())),
        "band_edges": list(ctx_ref.band_edges),
        "xfade": float(ctx_ref.xfade),
        "max_joint_leak": float(max(j_leaks)) if j_leaks else 0.0,
        "max_left_leak": float(max(l_leaks)) if l_leaks else 0.0,
        "max_right_leak": float(max(r_leaks)) if r_leaks else 0.0,
        "mean_rel_dw_by_band": {
            bn: round(float(sum(vs) / len(vs)), 6) if vs else 0.0
            for bn, vs in rel_dws_by_band.items()
        },
        "dtype": str(dtype).replace("torch.", ""),
    }
    meta: Dict[str, str] = {
        "format": SIGMA_OPLORA_ADAPTER_FORMAT,
        "band_edges": f"{ctx_ref.band_edges[0]},{ctx_ref.band_edges[1]}",
        "xfade": str(ctx_ref.xfade),
        "n_layers": str(len(mods)),
        "max_joint_leak": f"{diag['max_joint_leak']:.3e}",
        "max_left_leak": f"{diag['max_left_leak']:.3e}",
        "max_right_leak": f"{diag['max_right_leak']:.3e}",
        "parent_ckpt": str(parent_ckpt),
        "parent_ckpt_sha256": str(parent_ckpt_sha256),
        "dtype": diag["dtype"],
        "preprojected": "true",
        "band_scales_json": __import__("json").dumps(scales_map),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    return adapter_sd, meta, diag


def save_sigma_oplora_adapter(
    path: Union[str, Path],
    adapter_sd: Mapping[str, torch.Tensor],
    meta: Mapping[str, str],
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in adapter_sd.items()}, str(p), metadata=dict(meta))
    return p


@torch.no_grad()
def attach_standalone_sigma_oplora(
    dit: nn.Module,
    adapter: Union[str, Path, Tuple[Mapping[str, torch.Tensor], Mapping[str, str]]],
    *,
    expected_parent_sha256: Optional[str] = None,
    allow_unverified_parent: bool = False,
    band_scales: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[SigmaBandContext, List[Any], Dict[str, Any]]:
    """Attach a saved pre-projected standalone 3-band Sigma OP-LoRA adapter onto a clean `UnifiedFlowDiT`
    for inference, with fail-closed parent SHA-256 preflight BEFORE mutating any module!"""
    if isinstance(adapter, tuple):
        a_sd, a_meta = dict(adapter[0]), dict(adapter[1])
        label = "in_memory_sigma_oplora"
    else:
        p = Path(adapter)
        label = str(p)
        a_sd = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            a_meta = dict(f.metadata() or {})
            for k in f.keys():
                a_sd[k] = f.get_tensor(k)

    if a_meta.get("format") != SIGMA_OPLORA_ADAPTER_FORMAT:
        raise ValueError(f"Expected format={SIGMA_OPLORA_ADAPTER_FORMAT!r}, got {a_meta.get('format')!r}")
    parent_verified = _verify_parent_fingerprint(
        label, a_meta,
        expected_parent_sha256=expected_parent_sha256,
        allow_unverified_parent=allow_unverified_parent,
    )

    e_parts = [float(x) for x in str(a_meta.get("band_edges", "0.35,0.75")).split(",")]
    band_edges = (e_parts[0], e_parts[1])
    xfade = float(a_meta.get("xfade", DEFAULT_XFADE))
    scales_map = __import__("json").loads(a_meta.get("band_scales_json") or "{}")

    # Parse `<layer>.<band>.lora_A` / `.lora_B` and preflight all layers & shapes BEFORE mutating `dit`
    parsed: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    for k, v in a_sd.items():
        if k.endswith(".lora_A") or k.endswith(".lora_B"):
            ab = k[-1]
            stem = k[:-7]
            lname, bname = stem.rsplit(".", 1)
            if bname not in BAND_NAMES:
                raise ValueError(f"Unknown band {bname!r} in key {k!r}")
            parsed.setdefault(lname, {}).setdefault(bname, {})[ab] = v

    mod_map = {_clean_key(n): m for n, m in dit.named_modules()}
    for lname, bdict in parsed.items():
        if lname not in mod_map or not isinstance(mod_map[lname], nn.Linear):
            raise KeyError(f"Sigma OP-LoRA layer {lname!r} not found as nn.Linear in model.")
        w_shape = tuple(mod_map[lname].weight.shape)
        for bname, pair in bdict.items():
            if "A" not in pair or "B" not in pair:
                raise ValueError(f"Incomplete (A, B) pair for {lname}.{bname}")
            if (int(pair["B"].shape[0]), int(pair["A"].shape[1])) != w_shape:
                raise ValueError(f"Shape mismatch on {lname}.{bname}: {(pair['B'].shape[0], pair['A'].shape[1])} vs {w_shape}")

    ctx = SigmaBandContext(band_edges=band_edges, xfade=xfade)
    ctx.band_scales = tuple(float(s) for s in band_scales)
    handles = _install_dit_timestep_hook(dit, ctx)

    for lname, bdict in sorted(parsed.items()):
        lin = mod_map[lname]
        assert isinstance(lin, nn.Linear)
        r_tup = tuple(int(bdict[bn]["A"].shape[0]) if bn in bdict else 0 for bn in BAND_NAMES)
        a_tup = tuple(
            float(scales_map.get(f"{lname}.{bn}", 1.0)) * float(r_tup[bi]) if r_tup[bi] > 0 else 0.0
            for bi, bn in enumerate(BAND_NAMES)
        )
        wrapped = SigmaBandedOPLoRALinear(
            lin, ctx,
            band_ranks=r_tup,
            band_alphas=a_tup,
            preprojected=True,
        )
        dev = lin.weight.device
        for bn, pair in bdict.items():
            wrapped.lora_A[bn].data.copy_(pair["A"].to(device=dev, dtype=torch.float32))
            wrapped.lora_B[bn].data.copy_(pair["B"].to(device=dev, dtype=torch.float32))
            wrapped.lora_A[bn].requires_grad_(False)
            wrapped.lora_B[bn].requires_grad_(False)
        _set_submodule(dit, lname, wrapped)

    return ctx, handles, {
        "n_layers": len(parsed),
        "band_edges": list(band_edges),
        "xfade": xfade,
        "parent_verified": parent_verified,
    }


def build_sigma_oplora_param_groups(
    dit: nn.Module,
    *,
    lr: float = 2.0e-4,
    weight_decay: float = 0.0,
    band_lr_mults: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    per_group_lr_mults: Optional[Mapping[str, float]] = None,
    use_normuon_a: bool = False,
    muon_lr_ratio: float = 3.0,
) -> List[Dict[str, Any]]:
    """Build parameter groups for all attached `SigmaBandedOPLoRALinear` adapters,
    with optional per-band LR multipliers `(low, mid, high)`, per-organ LR multipliers,
    and audited `OPLoRA + NorMuon NS_8` split routing (`lora_A` on NorMuon wd=0.0, zero-born
    `lora_B` strictly on Adam wd=0.0 per `SVD006` & `geolip-svd-triton@v0.2.2`)."""
    def _org(lname: str) -> str:
        c = _clean_key(lname)
        if ".find_attn." in c:
            return "find_attn"
        if c.startswith("scene_conditioners."):
            parts = c.split(".")
            li = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            return "early_scene" if li <= 6 else "mid_late_scene"
        if c.endswith(".w2"):
            return "w2"
        if c.endswith(".w1"):
            return "w1"
        if c.endswith(".qkv") or c.endswith(".proj"):
            return "self_attn"
        return "default"

    def _org_mult(ok: str) -> float:
        if not per_group_lr_mults:
            return 1.0
        if ok in per_group_lr_mults:
            return float(per_group_lr_mults[ok])
        if ok in ("early_scene", "mid_late_scene") and "scene" in per_group_lr_mults:
            return float(per_group_lr_mults["scene"])
        return float(per_group_lr_mults.get("default", 1.0))

    buckets: Dict[Tuple[str, bool, float, float], List[nn.Parameter]] = {}
    for lname, mod in dit.named_modules():
        if isinstance(mod, SigmaBandedOPLoRALinear):
            om = _org_mult(_org(lname))
            for b, bn in enumerate(BAND_NAMES):
                if bn in mod.lora_A:
                    base_eff_lr = float(lr) * float(band_lr_mults[b]) * om
                    pA = mod.lora_A[bn]
                    pB = mod.lora_B[bn]
                    if pA.requires_grad:
                        lr_a = base_eff_lr * float(muon_lr_ratio) if use_normuon_a else base_eff_lr
                        wd_a = 0.0 if use_normuon_a else float(weight_decay)
                        buckets.setdefault((bn, bool(use_normuon_a), round(lr_a, 12), round(wd_a, 12)), []).append(pA)
                    if pB.requires_grad:
                        # Zero-born lora_B ALWAYS stays on Adam with weight_decay=0.0 (SVD006 / v0.2.2)
                        buckets.setdefault((bn, False, round(base_eff_lr, 12), 0.0), []).append(pB)
    groups: List[Dict[str, Any]] = []
    for idx_g, ((bn, is_muon, eff_lr, wd_val), ps) in enumerate(
        sorted(buckets.items(), key=lambda kv: (BAND_NAMES.index(kv[0][0]), not kv[0][1], -kv[0][2]))
    ):
        if ps:
            groups.append(
                {
                    "name": f"sigma_oplora_{bn}_g{idx_g}_{'muon' if is_muon else 'adam'}",
                    "params": ps,
                    "lr": float(eff_lr),
                    "weight_decay": float(wd_val),
                    "muon": bool(is_muon),
                }
            )
    if not groups:
        raise RuntimeError("build_sigma_oplora_param_groups found 0 trainable SigmaBandedOPLoRALinear parameters.")
    return groups


@torch.no_grad()
def measure_sigma_oplora_diagnostics(dit: nn.Module) -> Dict[str, Any]:
    """Measure live joint, left-only, right-only leak and per-band relative `||dW||/||W0||` across all Sigma OP-LoRA layers."""
    j_leaks: List[float] = []
    l_leaks: List[float] = []
    r_leaks: List[float] = []
    rel_by_band: Dict[str, List[float]] = {bn: [] for bn in BAND_NAMES}
    n_layers = 0
    for mod in dit.modules():
        if not isinstance(mod, SigmaBandedOPLoRALinear):
            continue
        n_layers += 1
        w0_n = float(mod.base.weight.detach().float().norm().item()) + 1e-12
        Uk = mod.U_k.detach().to(dtype=torch.float64)
        Vk = mod.V_k.detach().to(dtype=torch.float64)
        for b, bn in enumerate(BAND_NAMES):
            if bn not in mod.lora_A:
                continue
            Bp, Ap = mod.projected_band_factors(bn)
            dW = (Bp.detach().to(dtype=torch.float64) @ Ap.detach().to(dtype=torch.float64)) * float(mod.band_scales[b])
            lk = _compute_subspace_leak_metrics(dW, Uk, Vk)
            j_leaks.append(lk["joint_norm"])
            l_leaks.append(lk["left_norm"])
            r_leaks.append(lk["right_norm"])
            rel_by_band[bn].append(float(dW.norm().item()) / w0_n)
    return {
        "n_sigma_oplora_layers": n_layers,
        "max_joint_leak": round(max(j_leaks), 10) if j_leaks else 0.0,
        "max_left_leak": round(max(l_leaks), 10) if l_leaks else 0.0,
        "max_right_leak": round(max(r_leaks), 10) if r_leaks else 0.0,
        "mean_rel_dw_by_band": {
            bn: round(float(sum(vs) / len(vs)), 6) if vs else 0.0
            for bn, vs in rel_by_band.items()
        },
    }


def inspect_adapter_format(path: Union[str, Path]) -> Tuple[str, Dict[str, str]]:
    """Read only safetensors header metadata to identify adapter format (`geofractal_sigma_oplora_v1` vs `geofractal_oplora_v1`)."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
    return str(meta.get("format") or "geofractal_oplora_v1"), meta


@torch.no_grad()
def apply_any_oplora_adapters(
    dit: nn.Module,
    adapter_specs: Sequence[Tuple[str, float]],
    *,
    hf_token: Optional[str] = None,
    expected_parent_sha256: Optional[str] = None,
    allow_unverified_parent: bool = False,
    sigma_band_scales: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, Any]:
    """Unified fail-closed adapter loader supporting BOTH standard `geofractal_oplora_v1`
    and 3-band `geofractal_sigma_oplora_v1` standalone adapters seamlessly!

    Standard adapters compose additively into base weights (preserving zero overhead), while a
    `geofractal_sigma_oplora_v1` adapter wraps target layers with `SigmaBandedOPLoRALinear` and
    installs the automatic `dit.time_embed` pre-hook for exact shift-warped timestep gating.
    """
    from .svd_oplora import _resolve_adapter_path, apply_oplora_adapters

    std_specs: List[Tuple[str, float]] = []
    sigma_specs: List[Tuple[Path, float, str]] = []
    for raw_spec, sc in adapter_specs:
        lp = _resolve_adapter_path(raw_spec, hf_token=hf_token)
        fmt, _ = inspect_adapter_format(lp)
        if fmt == SIGMA_OPLORA_ADAPTER_FORMAT:
            sigma_specs.append((lp, float(sc), str(raw_spec)))
        else:
            std_specs.append((str(lp), float(sc)))

    if len(sigma_specs) > 1:
        raise ValueError(f"At most 1 Sigma-Banded OP-LoRA adapter may be active simultaneously (got {len(sigma_specs)}).")

    out: Dict[str, Any] = {
        "applied_adapters": 0,
        "standard_adapters": 0,
        "sigma_adapters": 0,
        "specs": [],
        "sigma_ctx": None,
        "sigma_handles": [],
    }
    if std_specs:
        std_info = apply_oplora_adapters(
            dit,
            std_specs,
            hf_token=hf_token,
            expected_parent_sha256=expected_parent_sha256,
            allow_unverified_parent=allow_unverified_parent,
        )
        out["applied_adapters"] += int(std_info.get("applied_adapters", 0))
        out["standard_adapters"] = int(std_info.get("applied_adapters", 0))
        out["specs"].extend(std_info.get("specs", []))

    if sigma_specs:
        lp, sc, raw_s = sigma_specs[0]
        eff_scales = tuple(float(x) * float(sc) for x in sigma_band_scales)
        ctx, handles, s_info = attach_standalone_sigma_oplora(
            dit,
            lp,
            expected_parent_sha256=expected_parent_sha256,
            allow_unverified_parent=allow_unverified_parent,
            band_scales=eff_scales,
        )
        out["applied_adapters"] += 1
        out["sigma_adapters"] = 1
        out["sigma_ctx"] = ctx
        out["sigma_handles"] = handles
        out["specs"].append({
            "spec": raw_s,
            "path": str(lp),
            "format": SIGMA_OPLORA_ADAPTER_FORMAT,
            "scale": float(sc),
            "band_scales": list(eff_scales),
            **s_info,
        })
    return out

