r"""SVD/Polar Triton Optimizer + Double-Sided Orthogonal-Projection LoRA (`OPLoRALinear`)
integration for `chicken-run-v2` (`UnifiedFlowDiT-706M`).

Bridges the audited `AbstractEyes/geolip-svd-triton` (`SVD001`–`SVD042`) mechanisms directly
into `chicken-run-v2` training while keeping 100% `AutoModel` checkpoint compatibility (`674` keys):
  1. `DifferentialSVDMuonAdamOptimizer`:
     - `torch_ns5_bf16`: exact PyTorch `torch.optim.Muon(ns_steps=5, adjust_lr_fn="match_rms_adamw")` baseline
     - `triton_ns7_s8_fp16`: 2-seed BEDROCK champion (`newton_schulz_polar`, `steps=7`, `schatten8_norm=True`,
       scale-invariant `fp16` `scale_num=m^{1/4}`, `target_rms=0.2` exact RMS-matched step size)
     - `triton_pe7_notch_s8_fp16`: Polar Express 7 (`lb=2e-4`) + Schatten-8 + `fp16` + fused Step-1
       Polar Top-Notch ($I - c_2 \hat{G} - c_4 \hat{G}^2$), `target_rms=0.2`
     - Shape-batched execution across all 24 DiT blocks + 12 scene conditioners; readouts, 1D norms/biases,
       and zero-born toggle/3D gates remain on fused `torch.optim.Adam` (`wd=0.0`).
  2. `attach_oplora_to_dit` / `extract_merged_phema_state_dict`:
     - Wraps interior attention/MLP/scene-conditioner `nn.Linear` projections with `geolip_svd_triton.ortho.OPLoRALinear`
       ($\Delta W = (\alpha / r) P_L (B A) P_R$, $P_L = I - U_k U_k^T$, $P_R = I - V_k V_k^T$ from exact `fp64` SVD).
     - Strict zero-born `lora_B`, `subspace_leak < 1e-6` (`ieee_fp32_matmul(True)`), and exact `fp64` merge back
       into a clean `674`-key `UnifiedFlowDiT` `state_dict` with zero runtime overhead.
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

VALID_MUON_BACKENDS = (
    "torch_ns5_bf16",
    "triton_ns7_s8_fp16",
    "triton_pe7_notch_s8_fp16",
    "triton_ns8_fp16",
    "triton_normuon_ns8_fp16",
)

OPLORA_ADAPTER_FORMAT = "geofractal_oplora_v1"

_BLOCK_LINEAR_SUFFIXES = (".qkv", ".proj", ".w1", ".w2")
_BLOCK_NO_W2_LINEAR_SUFFIXES = (".qkv", ".proj", ".w1")
_FIND_ATTN_LINEAR_SUFFIXES = (".find_attn.q_proj", ".find_attn.k_proj", ".find_attn.v_proj", ".find_attn.out_proj")
_SCENE_COND_LINEAR_SUFFIXES = (".q_proj", ".k_proj", ".v_proj", ".out_proj")
_IMPRINT3D_LINEAR_SUFFIXES = (".w1", ".w2", ".proj_in", ".out_proj")
_SCENE_BLOB_BRIDGE_LINEAR_NAMES = (
    "scene_blob_bridge.b2s_q",
    "scene_blob_bridge.b2s_k",
    "scene_blob_bridge.b2s_v",
    "scene_blob_bridge.b2s_attn_proj",
    "scene_blob_bridge.b2s_out_proj",
    "scene_blob_bridge.b2s_w1",
    "scene_blob_bridge.b2s_w2",
    "scene_blob_bridge.s2b_q",
    "scene_blob_bridge.s2b_k",
    "scene_blob_bridge.s2b_v",
    "scene_blob_bridge.s2b_attn_proj",
    "scene_blob_bridge.s2b_out_proj",
    "scene_blob_bridge.s2b_w1",
    "scene_blob_bridge.s2b_w2",
)


def _clean_key(k: str) -> str:
    return k.replace("_orig_mod.", "")


def _is_oplora_module(mod: nn.Module) -> bool:
    """True for standard `OPLoRALinear` and `FastOPLoRALinear` (excludes 3-band `SigmaBandedOPLoRALinear`)."""
    cls_n = mod.__class__.__name__
    if cls_n not in ("OPLoRALinear", "FastOPLoRALinear"):
        return False
    return hasattr(mod, "lora_A") and hasattr(mod, "U_k") and isinstance(mod.lora_A, nn.Parameter)


def _apply_normuon_batched_(
    D_stack: torch.Tensor,
    v_stack: torch.Tensor,
    beta2: float,
    red_dim: int,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Norm-preserving neuron-wise second-moment normalization (NorMuon, matching geolip-svd-triton@489e74b)."""
    red_dim_size = D_stack.size(red_dim)
    v_mean = D_stack.float().square().mean(dim=red_dim, keepdim=True)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    v_stack.lerp_(v_mean, 1.0 - float(beta2))
    step_size = v_stack.clamp_min(eps).rsqrt()
    v_norm_new = ((v_mean * step_size.square()).sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    scale = step_size * (v_norm / v_norm_new.clamp_min(eps))
    return D_stack * scale.to(D_stack.dtype)


def _import_geolip_svd():
    try:
        import geolip_svd_triton.dispatch as svd_dispatch
        import geolip_svd_triton.ortho as svd_ortho
        return svd_dispatch, svd_ortho
    except ImportError as exc:
        raise ImportError(
            "geolip_svd_triton is required for SVD/Polar backends and OPLoRA. "
            "Install via `pip install --no-deps -e /path/to/geolip-svd-triton`."
        ) from exc


def _import_samuon_fn():
    try:
        from geolip_svd_triton.optim.svd_optim import _apply_samuon_batched
        return _apply_samuon_batched
    except Exception:
        return None


class DifferentialSVDMuonAdamOptimizer:
    """Drop-in replacement for `DifferentialMuonAdamOptimizer` supporting `geolip-svd-triton`
    shape-batched `NorMuon NS_8 fp16` (pure-Frobenius champion, match_rms_adamw scaling without
    rank-deficient inflation), `NS_8 fp16`, `NS_7 + Schatten-8 + fp16`, and `PE_7 + Polar Top-Notch`
    alongside exact PyTorch `torch.optim.Muon` (`ns_steps=5`, `bf16`) control parity.

    Also supports two audited `SVD088`–`SVD101` upgrades:
      - Fast-to-Slow Polar-SNR Cosine $\beta$-Annealing (`beta_anneal_start` -> `beta_anneal_end`
        over `[beta_anneal_start_frac, beta_anneal_end_frac] * total_steps`, exact `w_sum` bias
        correction, 0 extra VRAM / 0% extra FLOPs, Law E 4/4 win paired with `pHEMA`).
      - Norm-Matched `Triton-SAMuon-16` (`samuon=True`, `samuon_gamma=2.0`, `samuon_rank=16`,
        `samuon_preserve_norm=True`; strictly pair with `normuon_beta2=0.95` per `SVD090`).
    """

    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        *,
        muon_backend: str = "torch_ns5_bf16",
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
        polar_lower_bound: float = 2e-4,
        notch_c2: float = 0.35,
        notch_c4: float = 0.0,
        target_rms: Optional[float] = None,
        normuon_beta2: float = 0.95,
        beta_anneal_start: Optional[float] = None,
        beta_anneal_end: Optional[float] = None,
        beta_anneal_start_frac: float = 0.25,
        beta_anneal_end_frac: float = 0.95,
        total_steps: int = 0,
        samuon: bool = False,
        samuon_gamma: float = 2.0,
        samuon_rank: int = 16,
        samuon_warmup_steps: int = 400,
        samuon_power_iters: int = 2,
        samuon_preserve_norm: bool = True,
    ) -> None:
        if muon_backend not in VALID_MUON_BACKENDS:
            raise ValueError(f"Unsupported muon_backend={muon_backend!r}; choose from {VALID_MUON_BACKENDS}")
        self.muon_backend = str(muon_backend)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.polar_lower_bound = float(polar_lower_bound)
        self.notch_c2 = float(notch_c2)
        self.notch_c4 = float(notch_c4)
        # Note: target_rms=None uses canonical `0.2 * sqrt(max(M, N))` scaling matching torch.optim.Muon,
        # avoiding the 5.5x step inflation on rank-deficient fine-tuning layers caused by forced target_rms=0.2!
        self.target_rms: Optional[float] = float(target_rms) if target_rms is not None else None
        self.normuon_beta2 = float(normuon_beta2)
        self.beta_anneal_start: Optional[float] = float(beta_anneal_start) if beta_anneal_start is not None else None
        self.beta_anneal_end: Optional[float] = float(beta_anneal_end) if beta_anneal_end is not None else None
        self.beta_anneal_start_frac = float(beta_anneal_start_frac)
        self.beta_anneal_end_frac = float(beta_anneal_end_frac)
        self.total_steps = int(total_steps)
        self.samuon = bool(samuon)
        self.samuon_gamma = float(samuon_gamma) if self.samuon else 1.0
        self.samuon_rank = int(samuon_rank)
        self.samuon_warmup_steps = int(samuon_warmup_steps)
        self.samuon_power_iters = int(samuon_power_iters)
        self.samuon_preserve_norm = bool(samuon_preserve_norm)

        self.muon_groups: List[Dict[str, Any]] = []
        self.adam_groups: List[Dict[str, Any]] = []
        self.muon_base_lrs: List[float] = []
        self.adam_base_lrs: List[float] = []
        self.muon_group_names: List[str] = []
        self.adam_group_names: List[str] = []

        for g in param_groups:
            params = [p for p in g["params"] if p.requires_grad]
            if not params:
                continue
            gname = str(g.get("name", ""))
            for p in params:
                if p.dtype != torch.float32:
                    raise ValueError(f"Expected fp32 master weight in group {gname}, got {p.dtype}")
            lr_val = float(g["lr"])
            wd_val = float(g.get("weight_decay", 0.0))
            if bool(g.get("muon", g.get("use_muon", False))):
                p2d = [p for p in params if p.ndim == 2]
                p_other = [p for p in params if p.ndim != 2]
                if p2d:
                    self.muon_groups.append({
                        "name": gname,
                        "params": p2d,
                        "lr": lr_val,
                        "weight_decay": wd_val,
                        "momentum": self.momentum,
                        "nesterov": self.nesterov,
                        "ns_steps": self.ns_steps,
                        "adjust_lr_fn": adjust_lr_fn,
                    })
                    self.muon_base_lrs.append(lr_val)
                    self.muon_group_names.append(gname)
                if p_other:
                    adam_fb_lr = float(g.get("adam_lr", lr_val / 3.0))
                    self.adam_groups.append({
                        "name": f"{gname}_adam_fallback" if gname else "adam_fallback",
                        "params": p_other,
                        "lr": adam_fb_lr,
                        "weight_decay": 0.0,
                        "betas": (0.9, 0.98),
                        "eps": 1e-8,
                    })
                    self.adam_base_lrs.append(adam_fb_lr)
                    self.adam_group_names.append(gname)
            else:
                self.adam_groups.append({
                    "name": gname,
                    "params": params,
                    "lr": lr_val,
                    "weight_decay": wd_val,
                    "betas": (0.9, 0.98),
                    "eps": 1e-8,
                })
                self.adam_base_lrs.append(lr_val)
                self.adam_group_names.append(gname)

        self.muon_opt: Optional[torch.optim.Optimizer] = None
        self._svd_state: Dict[int, Dict[str, Any]] = {}
        self._svd_dispatch = None
        self._samuon_fn = None
        if self.muon_groups:
            if self.muon_backend == "torch_ns5_bf16":
                self.muon_opt = torch.optim.Muon(self.muon_groups, lr=1e-4)
            else:
                self._svd_dispatch, _ = _import_geolip_svd()
                if self.samuon:
                    self._samuon_fn = _import_samuon_fn()

        if self.adam_groups:
            all_cuda = all(p.is_cuda for g in self.adam_groups for p in g["params"])
            self.adam_opt = torch.optim.Adam(self.adam_groups, lr=1e-4, betas=(0.9, 0.98), eps=1e-8, fused=all_cuda)
        else:
            self.adam_opt = None

        self.step_count: int = 0
        self.last_muon_beta: float = self.momentum
        self.last_step_rms_mean: float = 0.0

    def active_muon_beta(self, step_idx: int) -> float:
        """Fast-to-Slow Polar-SNR cosine beta schedule matching `geolip-svd-triton@6254e86` (`SVD101` Law E)."""
        if (
            self.beta_anneal_start is None
            or self.beta_anneal_end is None
            or self.total_steps <= 0
        ):
            return float(self.momentum)
        prog = float(step_idx) / float(max(self.total_steps, 1))
        if prog <= self.beta_anneal_start_frac:
            return float(self.beta_anneal_start)
        span = max(self.beta_anneal_end_frac - self.beta_anneal_start_frac, 1e-6)
        u = min(max((prog - self.beta_anneal_start_frac) / span, 0.0), 1.0)
        c = 0.5 * (1.0 - math.cos(math.pi * u))
        return float(self.beta_anneal_start + c * (self.beta_anneal_end - self.beta_anneal_start))

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        elif self.muon_groups:
            for g in self.muon_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        if set_to_none:
                            p.grad = None
                        else:
                            p.grad.zero_()
        if self.adam_opt is not None:
            self.adam_opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        s = float(scale)
        if self.muon_opt is not None:
            for pg, blr in zip(self.muon_opt.param_groups, self.muon_base_lrs):
                pg["lr"] = blr * s
        elif self.muon_groups:
            for pg, blr in zip(self.muon_groups, self.muon_base_lrs):
                pg["lr"] = blr * s
        if self.adam_opt is not None:
            for pg, blr in zip(self.adam_opt.param_groups, self.adam_base_lrs):
                pg["lr"] = blr * s

    def set_group_lr_scales(self, scale_fn: Any) -> None:
        if self.muon_opt is not None:
            for pg, blr, gname in zip(self.muon_opt.param_groups, self.muon_base_lrs, self.muon_group_names):
                pg["lr"] = blr * float(scale_fn(gname))
        elif self.muon_groups:
            for pg, blr, gname in zip(self.muon_groups, self.muon_base_lrs, self.muon_group_names):
                pg["lr"] = blr * float(scale_fn(gname))
        if self.adam_opt is not None:
            for pg, blr, gname in zip(self.adam_opt.param_groups, self.adam_base_lrs, self.adam_group_names):
                pg["lr"] = blr * float(scale_fn(gname))

    @torch.no_grad()
    def _step_svd_muon(self) -> None:
        assert self._svd_dispatch is not None
        anneal_active = (
            self.beta_anneal_start is not None
            and self.beta_anneal_end is not None
            and self.total_steps > 0
        )
        cur_beta = self.active_muon_beta(self.step_count) if anneal_active else self.momentum
        self.last_muon_beta = float(cur_beta)

        step_rms_vals: List[float] = []
        for g in self.muon_groups:
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            mu = float(cur_beta) if anneal_active else float(g["momentum"])
            nesterov = bool(g["nesterov"])
            if lr == 0.0 and wd == 0.0:
                continue

            # Group active 2D matrices by exact (M, N, device) for batched Triton/cuBLAS polar calls
            buckets: Dict[Tuple[int, int, torch.device], Tuple[List[torch.nn.Parameter], List[torch.Tensor]]] = {}
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                pid = id(p)
                st = self._svd_state.get(pid)
                if st is None:
                    buf = torch.zeros_like(grad)
                    st = {"momentum_buffer": buf, "w_sum": 0.0}
                    self._svd_state[pid] = st
                else:
                    buf = st["momentum_buffer"]
                if anneal_active:
                    # Exact time-varying w_sum bias correction matching geolip-svd-triton@6254e86 (SVD101 P10-P11)
                    buf.mul_(mu).add_(grad, alpha=1.0 - mu)
                    w_sum = mu * float(st.get("w_sum", 0.0)) + (1.0 - mu)
                    st["w_sum"] = w_sum
                    m_hat = buf / max(w_sum, 1e-12)
                    upd = grad.lerp(m_hat, mu) if nesterov else m_hat
                else:
                    # Exact PyTorch torch.optim._muon EMA-Nesterov update
                    buf.lerp_(grad, 1.0 - mu)
                    upd = grad.lerp(buf, mu) if nesterov else buf
                key = (int(p.shape[0]), int(p.shape[1]), p.device)
                ent = buckets.get(key)
                if ent is None:
                    buckets[key] = ([p], [upd])
                else:
                    ent[0].append(p)
                    ent[1].append(upd)

            for (M, N, dev), (p_list, upd_list) in buckets.items():
                X_batch = torch.stack(upd_list, dim=0)  # (B, M, N) fp32
                pe_dt = torch.float16 if dev.type == "cuda" else torch.float32
                if self.muon_backend == "triton_ns7_s8_fp16":
                    deltas = self._svd_dispatch.newton_schulz_polar(
                        X_batch,
                        steps=7,
                        compute_dtype=pe_dt,
                        schatten8_norm=True,
                        use_triton_ops=(dev.type == "cuda"),
                        target_rms=self.target_rms,
                    )
                elif self.muon_backend == "triton_pe7_notch_s8_fp16":
                    deltas = self._svd_dispatch.polar_express_polar(
                        X_batch,
                        steps=7,
                        lower_bound=self.polar_lower_bound,
                        compute_dtype=pe_dt,
                        schatten8_norm=True,
                        use_triton_ops=(dev.type == "cuda"),
                        notch_c2=self.notch_c2,
                        notch_c4=self.notch_c4,
                        target_rms=self.target_rms,
                    )
                elif self.muon_backend in ("triton_ns8_fp16", "triton_normuon_ns8_fp16"):
                    # Pure-Frobenius NS_8 in fp16 (Law D safe; Tasks 127-166 horizon champion)
                    deltas = self._svd_dispatch.newton_schulz_polar(
                        X_batch,
                        steps=8,
                        compute_dtype=pe_dt,
                        schatten8_norm=False,
                        use_triton_ops=(dev.type == "cuda"),
                        target_rms=self.target_rms,
                    )
                else:
                    raise ValueError(f"Unhandled backend {self.muon_backend}")

                delta_f32 = deltas.to(dtype=torch.float32)
                if self.target_rms is not None:
                    # Explicit fixed target_rms mode (legacy compatibility)
                    if dev.type != "cuda":
                        inv_sqrt_mn = 1.0 / math.sqrt(float(M * N))
                        cur_rms = (torch.linalg.vector_norm(delta_f32.reshape(len(p_list), -1), dim=-1) * inv_sqrt_mn).clamp_min(1e-12)
                        delta_f32 = delta_f32 * (self.target_rms / cur_rms).view(-1, 1, 1)
                else:
                    # Canonical Moonlight / torch.optim.Muon match_rms_adamw scaling: 0.2 * sqrt(max(M, N))
                    # Avoids 5.5x step inflation on rank-deficient fine-tuning layers!
                    delta_f32 = delta_f32 * (0.2 * math.sqrt(float(max(M, N))))

                # Optional Norm-Matched Triton-SAMuon-16 (SVD088-091: right after Polar, right before NorMuon!)
                if (
                    self.samuon
                    and self._samuon_fn is not None
                    and abs(self.samuon_gamma - 1.0) > 1e-12
                    and min(M, N) >= max(32, self.samuon_rank)
                ):
                    delta_f32 = self._samuon_fn(
                        X_batch,
                        delta_f32,
                        gamma=self.samuon_gamma,
                        rank=self.samuon_rank,
                        warmup_steps=self.samuon_warmup_steps,
                        step_idx=self.step_count,
                        power_iters=self.samuon_power_iters,
                        preserve_norm=self.samuon_preserve_norm,
                        compute_dtype="fp32",
                    )

                if self.muon_backend == "triton_normuon_ns8_fp16" and self.normuon_beta2 > 0.0:
                    red_dim = -1 if M >= N else -2
                    v_shape = (M, 1) if M >= N else (1, N)
                    v_list: List[torch.Tensor] = []
                    for p in p_list:
                        st = self._svd_state[id(p)]
                        if "normuon_v" not in st:
                            st["normuon_v"] = torch.zeros(v_shape, device=dev, dtype=torch.float32)
                        v_list.append(st["normuon_v"])
                    v_stack = torch.stack(v_list, dim=0)
                    delta_f32 = _apply_normuon_batched_(delta_f32, v_stack, self.normuon_beta2, red_dim)
                    for idx_p, p in enumerate(p_list):
                        self._svd_state[id(p)]["normuon_v"].copy_(v_stack[idx_p])

                step_rms_vals.append(float(delta_f32.pow(2).mean().sqrt().item()))

                if wd != 0.0:
                    decay_mult = 1.0 - lr * wd
                    if hasattr(torch, "_foreach_mul_"):
                        torch._foreach_mul_(p_list, decay_mult)
                    else:
                        for p in p_list:
                            p.mul_(decay_mult)
                d_list = list(delta_f32.unbind(0))
                if hasattr(torch, "_foreach_add_"):
                    torch._foreach_add_(p_list, d_list, alpha=-lr)
                else:
                    for p, d in zip(p_list, d_list):
                        p.add_(d, alpha=-lr)

        if step_rms_vals:
            self.last_step_rms_mean = float(sum(step_rms_vals) / len(step_rms_vals))

    def step(self) -> None:
        self.step_count += 1
        if self.muon_opt is not None:
            self.muon_opt.step()
        elif self.muon_groups:
            self._step_svd_muon()
        if self.adam_opt is not None:
            self.adam_opt.step()


# --------------------------------------------------------------------------- OPLoRA Attachment & Exact Merge

VALID_OPLORA_SCOPES = (
    "blocks_only",
    "blocks_and_scene",
    "blocks_find_and_scene",
    "blocks_find_scene_3d",
    "blocks_find_no_w2",
    "blocks_find_only",
)


def _is_oplora_target(name: str, scope: str) -> bool:
    clean = _clean_key(name)
    if scope == "blocks_find_no_w2":
        if clean.startswith("blocks.") and any(clean.endswith(sfx) for sfx in _BLOCK_NO_W2_LINEAR_SUFFIXES):
            return True
        if clean.startswith("blocks.") and any(clean.endswith(sfx) for sfx in _FIND_ATTN_LINEAR_SUFFIXES):
            return True
        return False
    if clean.startswith("blocks.") and any(clean.endswith(sfx) for sfx in _BLOCK_LINEAR_SUFFIXES):
        return True
    if scope in ("blocks_find_and_scene", "blocks_find_scene_3d", "blocks_find_only"):
        if clean.startswith("blocks.") and any(clean.endswith(sfx) for sfx in _FIND_ATTN_LINEAR_SUFFIXES):
            return True
    if scope in ("blocks_and_scene", "blocks_find_and_scene", "blocks_find_scene_3d"):
        if clean.startswith("scene_conditioners.") and any(clean.endswith(sfx) for sfx in _SCENE_COND_LINEAR_SUFFIXES):
            return True
    if scope == "blocks_find_scene_3d":
        if (clean.startswith("imprint3d_encoder.blocks.") or clean.startswith("imprint3d_injectors.")) and any(
            clean.endswith(sfx) for sfx in _IMPRINT3D_LINEAR_SUFFIXES
        ):
            return True
        if clean in _SCENE_BLOB_BRIDGE_LINEAR_NAMES:
            return True
    return False


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for seg in parts[:-1]:
        parent = getattr(parent, seg)
    setattr(parent, parts[-1], new_mod)


def _resolve_layer_energy_threshold(
    name: str,
    energy_threshold: Union[float, Mapping[str, float]],
) -> float:
    if not isinstance(energy_threshold, Mapping):
        return float(energy_threshold)
    clean = _clean_key(name)
    if clean.startswith("imprint3d_") and "imprint3d" in energy_threshold:
        return float(energy_threshold["imprint3d"])
    if clean.startswith("scene_blob_bridge.") and "scene_blob" in energy_threshold:
        return float(energy_threshold["scene_blob"])
    if ".find_attn." in clean and "find_attn" in energy_threshold:
        return float(energy_threshold["find_attn"])
    if clean.startswith("scene_conditioners.") and "scene" in energy_threshold:
        return float(energy_threshold["scene"])
    if clean.endswith(".w2") and "w2" in energy_threshold:
        return float(energy_threshold["w2"])
    if clean.endswith(".w1") and "w1" in energy_threshold:
        return float(energy_threshold["w1"])
    if clean.startswith("blocks."):
        parts = clean.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            b_idx = int(parts[1])
            if b_idx <= 10 and "early_blocks" in energy_threshold:
                return float(energy_threshold["early_blocks"])
            if b_idx >= 11 and "late_blocks" in energy_threshold:
                return float(energy_threshold["late_blocks"])
    return float(energy_threshold.get("default", 0.55))


_FAST_OPLORA_CLS_CACHE: Dict[type, type] = {}


def _get_fast_oplora_cls(base_cls: type) -> type:
    """Return a cached `FastOPLoRALinear(OPLoRALinear)` subclass that keeps orthogonal subspace
    projection `(P_L B, A P_R)` in exact fp32 while casting ONLY the tiny rank-r factors to
    the activation dtype (`bf16` under autocast) instead of upcasting giant `[B, 4096, 4096]`
    activations to fp32. Fully `torch.compile`-safe with zero graph breaks."""
    cached = _FAST_OPLORA_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    import torch.nn.functional as F

    class FastOPLoRALinear(base_cls):  # type: ignore[misc,valid-type]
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

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            dev_type = x.device.type
            if dev_type in ("cuda", "cpu"):
                with torch.amp.autocast(dev_type, enabled=False):
                    B_proj, A_proj = self.projected_factors()
            else:
                B_proj, A_proj = self.projected_factors()
            act_dt = base_out.dtype
            x_in = x if x.dtype == act_dt else x.to(act_dt)
            delta = F.linear(F.linear(x_in, A_proj.to(act_dt)), B_proj.to(act_dt)) * self.scale
            return base_out + delta.to(base_out.dtype)

    _FAST_OPLORA_CLS_CACHE[base_cls] = FastOPLoRALinear
    return FastOPLoRALinear


def attach_oplora_to_dit(
    dit: nn.Module,
    *,
    rank: int = 64,
    alpha: float = 64.0,
    energy_threshold: Union[float, Mapping[str, float]] = 0.55,
    top_k: Optional[int] = None,
    target_scope: str = "blocks_and_scene",
    init_seed: Optional[int] = None,
    fast_bf16_act: bool = True,
    polar_a: bool = False,
    pad_uv_for_compile: bool = True,
) -> Tuple[Dict[str, Any], List[nn.Parameter]]:
    """Freeze all base weights of `dit` and wrap targeted interior Linear layers with
    `geolip_svd_triton.ortho.OPLoRALinear` (exact fp64 SVD top-k subspace projection).

    When `fast_bf16_act=True` (default), uses `FastOPLoRALinear` so `(P_L B, A P_R)` stays in
    exact `fp32` while activation matmuls stay in native `bf16` Tensor Cores under autocast.
    When `pad_uv_for_compile=True` (default), trailing zero columns are appended to `(U_k, V_k)`
    so all layers in the same structural family (e.g. `blocks.*.qkv`, `scene_conditioners.*.k_proj`)
    share identical buffer shapes — mathematically bit-exact (`0` columns contribute `0.0` to
    projections & subspace leaks) while eliminating `torch._dynamo` `recompile_limit` fallbacks.
    When `init_seed` is provided (per bmo 20261227T142020Z), each layer's raw `lora_A` is
    deterministically Kaiming-initialized on CPU with `init_seed + layer_idx` so paired
    threshold/hyperparameter sweeps share identical raw `lora_A` before SVD projection.
    """
    if target_scope not in VALID_OPLORA_SCOPES:
        raise ValueError(f"Unsupported target_scope={target_scope!r}; choose from {VALID_OPLORA_SCOPES}")
    _, svd_ortho = _import_geolip_svd()
    OPLoRALinear = svd_ortho.OPLoRALinear
    wrapper_cls = _get_fast_oplora_cls(OPLoRALinear) if fast_bf16_act else OPLoRALinear

    # Freeze every base parameter first
    for p in dit.parameters():
        p.requires_grad_(False)

    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in dit.named_modules():
        if isinstance(mod, nn.Linear) and _is_oplora_target(name, target_scope):
            targets.append((name, mod))
    if not targets:
        raise RuntimeError(f"attach_oplora_to_dit matched 0 Linear modules for scope={target_scope!r}")

    k_list: List[int] = []
    frac_list: List[float] = []
    lora_params: List[nn.Parameter] = []
    wrapped_records: List[Tuple[str, nn.Module]] = []
    for idx_t, (name, lin) in enumerate(targets):
        e_thr_i = _resolve_layer_energy_threshold(name, energy_threshold)
        wrapped_kwargs: Dict[str, Any] = {
            "rank": int(rank),
            "alpha": float(alpha),
            "energy_threshold": e_thr_i,
            "top_k": top_k,
        }
        if polar_a:
            wrapped_kwargs["polar_a"] = True
        wrapped = wrapper_cls(lin, **wrapped_kwargs)
        # Ensure lora_A / lora_B live on exact same device & fp32 dtype as base layer
        dev = lin.weight.device
        wrapped.to(device=dev)
        if init_seed is not None:
            g = torch.Generator(device="cpu").manual_seed(int(init_seed) + idx_t * 1009)
            a_init = torch.empty(wrapped.lora_A.shape, dtype=torch.float32)
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0), generator=g)
            wrapped.lora_A.data.copy_(a_init.to(device=dev, dtype=torch.float32))
            wrapped.lora_B.data.zero_()
        else:
            wrapped.lora_A.data = wrapped.lora_A.data.to(device=dev, dtype=torch.float32)
            wrapped.lora_B.data = wrapped.lora_B.data.to(device=dev, dtype=torch.float32)
        wrapped.U_k = wrapped.U_k.to(device=dev, dtype=torch.float32)
        wrapped.V_k = wrapped.V_k.to(device=dev, dtype=torch.float32)
        _set_submodule(dit, name, wrapped)
        wrapped_records.append((name, wrapped))
        min_dim = min(int(lin.weight.shape[0]), int(lin.weight.shape[1]))
        k_list.append(int(wrapped.k_protected))
        frac_list.append(float(wrapped.k_protected) / float(max(1, min_dim)))
        lora_params.extend([wrapped.lora_A, wrapped.lora_B])

    padded_groups = 0
    if pad_uv_for_compile and wrapped_records:
        def _family_key(layer_name: str, mod: nn.Module) -> Tuple[str, int, int]:
            # Normalize numeric indices (e.g. blocks.17.qkv -> blocks.*.qkv) so sibling layers match
            parts = ["*" if tok.isdigit() else tok for tok in layer_name.split(".")]
            return (".".join(parts), int(mod.U_k.shape[0]), int(mod.V_k.shape[0]))

        fam_max_k: Dict[Tuple[str, int, int], int] = {}
        for lname, mod in wrapped_records:
            fk = _family_key(lname, mod)
            k_cur = int(mod.U_k.shape[1])
            if k_cur > fam_max_k.get(fk, 0):
                fam_max_k[fk] = k_cur
        for lname, mod in wrapped_records:
            fk = _family_key(lname, mod)
            k_cur = int(mod.U_k.shape[1])
            k_tgt = fam_max_k[fk]
            if k_tgt > k_cur:
                pad_cols = k_tgt - k_cur
                z_u = torch.zeros((int(mod.U_k.shape[0]), pad_cols), device=mod.U_k.device, dtype=mod.U_k.dtype)
                z_v = torch.zeros((int(mod.V_k.shape[0]), pad_cols), device=mod.V_k.device, dtype=mod.V_k.dtype)
                mod.U_k = torch.cat([mod.U_k, z_u], dim=1).contiguous()
                mod.V_k = torch.cat([mod.V_k, z_v], dim=1).contiguous()
        padded_groups = len(fam_max_k)

    trainable_params = sum(p.numel() for p in lora_params)
    total_params = sum(p.numel() for p in dit.parameters())
    stats = {
        "n_wrapped_layers": len(targets),
        "target_scope": target_scope,
        "rank": int(rank),
        "alpha": float(alpha),
        "energy_threshold": energy_threshold if isinstance(energy_threshold, Mapping) else float(energy_threshold),
        "top_k": top_k,
        "init_seed": init_seed,
        "fast_bf16_act": bool(fast_bf16_act),
        "polar_a": bool(polar_a),
        "pad_uv_for_compile": bool(pad_uv_for_compile),
        "uv_shape_groups": int(padded_groups),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_frac": round(trainable_params / max(1, total_params), 6),
        "min_k_protected": min(k_list),
        "max_k_protected": max(k_list),
        "mean_k_protected": round(sum(k_list) / len(k_list), 2),
        "mean_protected_frac": round(sum(frac_list) / len(frac_list), 4),
    }
    return stats, lora_params


def build_oplora_param_groups(
    dit: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.0,
    use_normuon_a: bool = False,
    muon_lr_ratio: float = 3.0,
) -> List[Dict[str, Any]]:
    """Build parameter groups for OPLoRA factors.

    Per `SVD006` and `geolip-svd-triton@v0.2.2` continual-learning audit (`-49.6%` vs `-44.3%` MSE):
      - Zero-born `lora_B` ALWAYS stays on `Adam` with `weight_decay = 0.0` (never starved by wd!).
      - When `use_normuon_a=True`, `lora_A` routes to `NorMuon NS_8` (`muon=True`, `lr * muon_lr_ratio`,
        `weight_decay = 0.0`) so rank-`r` basis rows remain spectrally isotropic across epochs.
      - When `use_normuon_a=False`, `lora_A` stays on `Adam` (`weight_decay = weight_decay`) while
        `lora_B` still keeps `weight_decay = 0.0`.
    """
    lora_a_params: List[nn.Parameter] = []
    lora_b_params: List[nn.Parameter] = []
    other_params: List[nn.Parameter] = []
    for name, p in dit.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        if low.endswith(".lora_a") or low == "lora_a":
            lora_a_params.append(p)
        elif low.endswith(".lora_b") or low == "lora_b":
            lora_b_params.append(p)
        else:
            other_params.append(p)

    groups: List[Dict[str, Any]] = []
    if lora_a_params:
        groups.append({
            "name": "oplora_a_muon" if use_normuon_a else "oplora_a_adam",
            "params": lora_a_params,
            "lr": float(lr) * float(muon_lr_ratio) if use_normuon_a else float(lr),
            "weight_decay": 0.0 if use_normuon_a else float(weight_decay),
            "muon": bool(use_normuon_a),
        })
    if lora_b_params:
        groups.append({
            "name": "oplora_b_adam",
            "params": lora_b_params,
            "lr": float(lr),
            "weight_decay": 0.0,
            "muon": False,
        })
    if other_params:
        groups.append({
            "name": "oplora_other_adam",
            "params": other_params,
            "lr": float(lr),
            "weight_decay": 0.0,
            "muon": False,
        })
    if not groups:
        raise RuntimeError("No trainable OPLoRA parameters found on model!")
    return groups


@torch.no_grad()
def _compute_subspace_leak_metrics(
    dW: torch.Tensor,
    Uk: torch.Tensor,
    Vk: torch.Tensor,
) -> Dict[str, float]:
    """Compute exact fp64 joint, left-only (`||U_k^T dW||_F`), right-only (`||dW V_k||_F`),
    and pure-complement energy metrics (per bmo 20261227T155900Z)."""
    d64 = dW.detach().to(dtype=torch.float64)
    dn = float(d64.norm().item())
    if Uk.shape[1] == 0 or Vk.shape[1] == 0:
        return {
            "joint_norm": 0.0, "left_norm": 0.0, "right_norm": 0.0,
            "joint_abs": 0.0, "left_abs": 0.0, "right_abs": 0.0,
            "pure_complement_frac": 1.0 if dn > 0.0 else 0.0,
        }
    u64 = Uk.detach().to(device=d64.device, dtype=torch.float64)
    v64 = Vk.detach().to(device=d64.device, dtype=torch.float64)
    left_m = u64.transpose(0, 1) @ d64
    right_m = d64 @ v64
    joint_m = left_m @ v64
    left_abs = float(left_m.norm().item())
    right_abs = float(right_m.norm().item())
    joint_abs = float(joint_m.norm().item())
    denom = dn + 1e-12
    comp_sq = max(0.0, dn * dn - left_abs * left_abs - right_abs * right_abs + joint_abs * joint_abs)
    return {
        "joint_norm": joint_abs / denom,
        "left_norm": left_abs / denom,
        "right_norm": right_abs / denom,
        "joint_abs": joint_abs,
        "left_abs": left_abs,
        "right_abs": right_abs,
        "pure_complement_frac": math.sqrt(comp_sq) / denom,
    }


@torch.no_grad()
def measure_oplora_diagnostics(dit: nn.Module) -> Dict[str, Any]:
    """Measure joint, left-only, right-only subspace leaks and relative Delta-W magnitude across all OPLoRALinear modules."""
    j_leaks: List[float] = []
    l_leaks: List[float] = []
    r_leaks: List[float] = []
    l_abs: List[float] = []
    r_abs: List[float] = []
    rel_dws: List[float] = []
    for _, mod in dit.named_modules():
        if _is_oplora_module(mod):
            B_proj, A_proj = mod.projected_factors()
            dW = float(mod.scale) * (B_proj.detach().to(torch.float64) @ A_proj.detach().to(torch.float64))
            lk = _compute_subspace_leak_metrics(dW, mod.U_k, mod.V_k) if int(mod.k_protected) > 0 else _compute_subspace_leak_metrics(dW, mod.U_k[:, :0], mod.V_k[:, :0])
            j_leaks.append(lk["joint_norm"])
            l_leaks.append(lk["left_norm"])
            r_leaks.append(lk["right_norm"])
            l_abs.append(lk["left_abs"])
            r_abs.append(lk["right_abs"])
            w0_n = mod.base.weight.detach().float().norm().item()
            rel_dws.append(float(dW.norm().item()) / (w0_n + 1e-12))
    if not j_leaks:
        return {}
    return {
        "n_oplora_layers": len(j_leaks),
        "max_subspace_leak": float(max(j_leaks)),
        "mean_subspace_leak": float(sum(j_leaks) / len(j_leaks)),
        "max_left_subspace_leak": float(max(l_leaks)),
        "max_right_subspace_leak": float(max(r_leaks)),
        "max_left_subspace_leak_abs": float(max(l_abs)),
        "max_right_subspace_leak_abs": float(max(r_abs)),
        "mean_rel_dw_norm": round(float(sum(rel_dws) / len(rel_dws)), 6),
        "max_rel_dw_norm": round(float(max(rel_dws)), 6),
    }


@torch.no_grad()
def extract_merged_phema_state_dict(
    dit: nn.Module,
    phema: Any,
    *,
    gamma: float = 8.0,
    prefix: str = "model.",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Extract a clean, uncompiled, `AutoModel`-compatible `UnifiedFlowDiT` `state_dict` from
    `pHEMA` (or live weights), folding any `OPLoRALinear` layers via exact `fp64` projection merge:
        W_merged = W_0 + (alpha / r) * (P_L @ B) @ (A @ P_R)

    Reports BOTH internal `fp64` pre-cast leaks AND post-cast `fp32` stored-delta readback leaks
    (`joint`, `left`, `right`, normalized & absolute, per bmo 20261227T155900Z).
    """
    raw_sd: Dict[str, torch.Tensor] = {}
    if phema is not None and hasattr(phema, "shadows") and float(gamma) in phema.shadows:
        raw_sd = {_clean_key(k): v for k, v in phema.shadows[float(gamma)].items()}
    else:
        raw_sd = {_clean_key(k): v for k, v in dit.state_dict().items()}

    oplora_mods: Dict[str, Any] = {}
    for name, mod in dit.named_modules():
        if _is_oplora_module(mod):
            oplora_mods[_clean_key(name)] = mod

    out_sd: Dict[str, torch.Tensor] = {}
    if not oplora_mods:
        for k, v in raw_sd.items():
            out_sd[f"{prefix}{k}"] = v.detach().to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype).contiguous()
        return out_sd, {"merged_oplora_layers": 0}

    skip_prefixes = tuple(f"{m}." for m in oplora_mods.keys())
    for k, v in raw_sd.items():
        if k.startswith(skip_prefixes):
            continue
        out_sd[f"{prefix}{k}"] = v.detach().to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype).contiguous()

    merge_j: List[float] = []
    merge_l: List[float] = []
    merge_r: List[float] = []
    rb_j: List[float] = []
    rb_l: List[float] = []
    rb_r: List[float] = []
    merge_rel_dws: List[float] = []
    for name, mod in oplora_mods.items():
        w0 = raw_sd[f"{name}.base.weight"].detach().to(dtype=torch.float64)
        B = raw_sd[f"{name}.lora_B"].detach().to(dtype=torch.float64)
        A = raw_sd[f"{name}.lora_A"].detach().to(dtype=torch.float64)
        Uk = raw_sd[f"{name}.U_k"].detach().to(dtype=torch.float64)
        Vk = raw_sd[f"{name}.V_k"].detach().to(dtype=torch.float64)
        if int(mod.k_protected) > 0:
            B_proj = B - Uk @ (Uk.transpose(0, 1) @ B)
            A_proj = A - (A @ Vk) @ Vk.transpose(0, 1)
        else:
            B_proj, A_proj = B, A
        dW = float(mod.scale) * (B_proj @ A_proj)
        w_merged = (w0 + dW).to(device="cpu", dtype=torch.float32).contiguous()
        dw_readback = w_merged.to(dtype=torch.float64) - w0.to(device="cpu", dtype=torch.float64)

        lk_pre = _compute_subspace_leak_metrics(dW, Uk, Vk) if int(mod.k_protected) > 0 else _compute_subspace_leak_metrics(dW, Uk[:, :0], Vk[:, :0])
        lk_rb = _compute_subspace_leak_metrics(dw_readback, Uk.cpu(), Vk.cpu()) if int(mod.k_protected) > 0 else _compute_subspace_leak_metrics(dw_readback, Uk[:, :0].cpu(), Vk[:, :0].cpu())
        merge_j.append(lk_pre["joint_norm"]); merge_l.append(lk_pre["left_norm"]); merge_r.append(lk_pre["right_norm"])
        rb_j.append(lk_rb["joint_norm"]); rb_l.append(lk_rb["left_norm"]); rb_r.append(lk_rb["right_norm"])
        merge_rel_dws.append(float(dW.norm().item()) / (float(w0.norm().item()) + 1e-12))

        out_sd[f"{prefix}{name}.weight"] = w_merged
        bias_k = f"{name}.base.bias"
        if bias_k in raw_sd:
            out_sd[f"{prefix}{name}.bias"] = raw_sd[bias_k].detach().to(device="cpu", dtype=torch.float32).contiguous()

    diag = {
        "merged_oplora_layers": len(oplora_mods),
        "merged_max_subspace_leak": float(max(merge_j)) if merge_j else 0.0,
        "merged_mean_subspace_leak": float(sum(merge_j) / len(merge_j)) if merge_j else 0.0,
        "merged_max_left_leak": float(max(merge_l)) if merge_l else 0.0,
        "merged_max_right_leak": float(max(merge_r)) if merge_r else 0.0,
        "readback_fp32_max_joint_leak": float(max(rb_j)) if rb_j else 0.0,
        "readback_fp32_max_left_leak": float(max(rb_l)) if rb_l else 0.0,
        "readback_fp32_max_right_leak": float(max(rb_r)) if rb_r else 0.0,
        "merged_mean_rel_dw_norm": round(float(sum(merge_rel_dws) / len(merge_rel_dws)), 6) if merge_rel_dws else 0.0,
        "merged_max_rel_dw_norm": round(float(max(merge_rel_dws)), 6) if merge_rel_dws else 0.0,
    }
    return out_sd, diag


@torch.no_grad()
def measure_dit_weight_diagnostics(
    merged_sd: Mapping[str, torch.Tensor],
    *,
    base_sd: Optional[Mapping[str, torch.Tensor]] = None,
    device: Optional[torch.device] = None,
    prefix: str = "model.",
) -> Dict[str, Any]:
    """Compute mechanistic spectral diagnostics (effective rank `erank`, readout spectral norm,
    and relative weight shift vs `base_sd`) matching `SVD001`–`SVD042` reporting."""
    dev = device if device is not None else torch.device("cpu")
    eranks: List[float] = []
    last_block_eranks: List[float] = []
    rel_shifts: List[float] = []

    # Discover highest block index
    blk_indices = sorted({
        int(k.split("blocks.", 1)[1].split(".", 1)[0])
        for k in merged_sd.keys()
        if "blocks." in k and k.endswith(".weight")
    })
    sample_blks = sorted({blk_indices[0], blk_indices[len(blk_indices) // 3], blk_indices[(2 * len(blk_indices)) // 3], blk_indices[-1]}) if blk_indices else []
    last_blk = blk_indices[-1] if blk_indices else -1

    for b_idx in sample_blks:
        for sfx in ("qkv", "proj", "w1", "w2"):
            k = f"{prefix}blocks.{b_idx}.{sfx}.weight"
            if k not in merged_sd:
                k = f"blocks.{b_idx}.{sfx}.weight"
            if k not in merged_sd:
                continue
            W = merged_sd[k].to(device=dev, dtype=torch.float32)
            s = torch.linalg.svdvals(W)
            p = (s * s)
            p = p / p.sum().clamp_min(1e-12)
            er = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())
            eranks.append(er)
            if b_idx == last_blk:
                last_block_eranks.append(er)

    if base_sd is not None:
        for k, v in merged_sd.items():
            if not (k.endswith(".weight") and v.ndim == 2 and ("blocks." in k or "scene_conditioners." in k)):
                continue
            bv = base_sd.get(k)
            if bv is None:
                bv = base_sd.get(k[len(prefix):] if k.startswith(prefix) else f"{prefix}{k}")
            if bv is None or bv.shape != v.shape:
                continue
            diff_n = float((v.float() - bv.float()).norm().item())
            base_n = float(bv.float().norm().item()) + 1e-12
            rel_shifts.append(diff_n / base_n)

    patch_out_sn = None
    for pk in (f"{prefix}patch_out.weight", "patch_out.weight"):
        if pk in merged_sd:
            W_out = merged_sd[pk].to(device=dev, dtype=torch.float32)
            patch_out_sn = round(float(torch.linalg.svdvals(W_out)[0].item()), 4)
            break

    return {
        "sampled_blocks": sample_blks,
        "mean_block_erank": round(float(sum(eranks) / len(eranks)), 2) if eranks else None,
        "last_block_erank": round(float(sum(last_block_eranks) / len(last_block_eranks)), 2) if last_block_eranks else None,
        "patch_out_spectral_norm": patch_out_sn,
        "mean_rel_dw_norm_vs_base": round(float(sum(rel_shifts) / len(rel_shifts)), 6) if rel_shifts else None,
        "max_rel_dw_norm_vs_base": round(float(max(rel_shifts)), 6) if rel_shifts else None,
    }


# --------------------------------------------------------------------------- Standalone OP-LoRA Adapters & Multi-LoRA Composition

def parse_oplora_adapter_specs(spec_str: str) -> List[Tuple[str, float]]:
    """Parse comma-separated `path[:scale]` adapter specs (supports `hf://owner/repo/path:0.8`)."""
    out: List[Tuple[str, float]] = []
    if not str(spec_str or "").strip():
        return out
    for raw in str(spec_str).split(","):
        tok = raw.strip()
        if not tok:
            continue
        path_part, scale_val = tok, 1.0
        if ":" in tok:
            left, right = tok.rsplit(":", 1)
            # Guard against splitting `hf://...` scheme when no trailing scale is present
            if left and not left.endswith("/"):
                try:
                    scale_val = float(right)
                    path_part = left
                except ValueError:
                    path_part, scale_val = tok, 1.0
        out.append((path_part, float(scale_val)))
    return out


def _resolve_adapter_path(spec: Union[str, Path], *, hf_token: Optional[str] = None) -> Path:
    s = str(spec)
    if s.startswith("hf://"):
        body = s[len("hf://"):]
        parts = body.split("/", 2)
        if len(parts) != 3:
            raise ValueError(f"Expected hf://<owner>/<repo>/<path_in_repo>, got {s!r}")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = parts[2]
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model", token=hf_token or None)
        return Path(local)
    p = Path(s)
    if not p.is_file():
        raise FileNotFoundError(f"OP-LoRA adapter file not found: {p}")
    return p


@torch.no_grad()
def extract_oplora_adapter_state_dict(
    dit: nn.Module,
    phema: Any,
    *,
    gamma: float = 8.0,
    dtype: torch.dtype = torch.float32,
    parent_ckpt: str = "",
    parent_ckpt_sha256: str = "",
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str], Dict[str, Any]]:
    """Extract a standalone pre-projected OP-LoRA adapter (`~126 MB` fp32 / `~63 MB` bf16) from
    `pHEMA` (or live weights) without storing base weights or SVD `U_k/V_k` buffers.

    Because $B_{\\text{proj}} = P_L B$ and $A_{\\text{proj}} = A P_R$ are pre-projected in `fp64`,
    applying the adapter at inference ($W_0 + w \\cdot (\\alpha/r) B_{\\text{proj}} A_{\\text{proj}}$)
    is strictly orthogonal to the protected subspace and algebraically identical to a fused checkpoint.
    """
    if phema is not None and hasattr(phema, "shadows") and float(gamma) in phema.shadows:
        raw_sd = {_clean_key(k): v for k, v in phema.shadows[float(gamma)].items()}
    else:
        raw_sd = {_clean_key(k): v for k, v in dit.state_dict().items()}

    oplora_mods: Dict[str, Any] = {}
    for name, mod in dit.named_modules():
        if _is_oplora_module(mod):
            oplora_mods[_clean_key(name)] = mod
    if not oplora_mods:
        raise RuntimeError("extract_oplora_adapter_state_dict found 0 OPLoRALinear modules on model.")

    adapter_sd: Dict[str, torch.Tensor] = {}
    j_leaks: List[float] = []
    l_leaks: List[float] = []
    r_leaks: List[float] = []
    rel_dws: List[float] = []
    ranks = set()
    alphas = set()
    scales = set()
    k_prot_list: List[int] = []

    for name, mod in oplora_mods.items():
        w0 = raw_sd[f"{name}.base.weight"].detach().to(dtype=torch.float64)
        B = raw_sd[f"{name}.lora_B"].detach().to(dtype=torch.float64)
        A = raw_sd[f"{name}.lora_A"].detach().to(dtype=torch.float64)
        Uk = raw_sd[f"{name}.U_k"].detach().to(dtype=torch.float64)
        Vk = raw_sd[f"{name}.V_k"].detach().to(dtype=torch.float64)
        k_prot = int(mod.k_protected)
        k_prot_list.append(k_prot)
        if k_prot > 0:
            B_proj = B - Uk @ (Uk.transpose(0, 1) @ B)
            A_proj = A - (A @ Vk) @ Vk.transpose(0, 1)
        else:
            B_proj, A_proj = B, A

        scale_f = float(mod.scale)
        dW = scale_f * (B_proj @ A_proj)
        lk = _compute_subspace_leak_metrics(dW, Uk, Vk) if k_prot > 0 else _compute_subspace_leak_metrics(dW, Uk[:, :0], Vk[:, :0])
        j_leaks.append(lk["joint_norm"])
        l_leaks.append(lk["left_norm"])
        r_leaks.append(lk["right_norm"])
        rel_dws.append(float(dW.norm().item()) / (float(w0.norm().item()) + 1e-12))

        ranks.add(int(A.shape[0]))
        alphas.add(round(scale_f * int(A.shape[0]), 6))
        scales.add(round(scale_f, 8))

        adapter_sd[f"{name}.lora_B"] = B_proj.to(device="cpu", dtype=dtype).contiguous()
        adapter_sd[f"{name}.lora_A"] = A_proj.to(device="cpu", dtype=dtype).contiguous()

    rank_val = next(iter(ranks)) if len(ranks) == 1 else -1
    alpha_val = next(iter(alphas)) if len(alphas) == 1 else -1.0
    scale_val = next(iter(scales)) if len(scales) == 1 else 1.0

    diag = {
        "adapter_format": OPLORA_ADAPTER_FORMAT,
        "n_oplora_layers": len(oplora_mods),
        "rank": rank_val,
        "alpha": alpha_val,
        "scale": scale_val,
        "mean_k_protected": round(sum(k_prot_list) / len(k_prot_list), 2),
        "max_subspace_leak": float(max(j_leaks)) if j_leaks else 0.0,
        "mean_subspace_leak": float(sum(j_leaks) / len(j_leaks)) if j_leaks else 0.0,
        "max_left_subspace_leak": float(max(l_leaks)) if l_leaks else 0.0,
        "max_right_subspace_leak": float(max(r_leaks)) if r_leaks else 0.0,
        "mean_rel_dw_norm": round(float(sum(rel_dws) / len(rel_dws)), 6) if rel_dws else 0.0,
        "max_rel_dw_norm": round(float(max(rel_dws)), 6) if rel_dws else 0.0,
        "n_tensors": len(adapter_sd),
        "n_params": int(sum(t.numel() for t in adapter_sd.values())),
        "dtype": str(dtype).replace("torch.", ""),
    }

    meta: Dict[str, str] = {
        "format": OPLORA_ADAPTER_FORMAT,
        "rank": str(rank_val),
        "alpha": str(alpha_val),
        "scale": str(scale_val),
        "n_layers": str(len(oplora_mods)),
        "mean_k_protected": str(diag["mean_k_protected"]),
        "max_subspace_leak": f"{diag['max_subspace_leak']:.3e}",
        "max_left_subspace_leak": f"{diag['max_left_subspace_leak']:.3e}",
        "max_right_subspace_leak": f"{diag['max_right_subspace_leak']:.3e}",
        "mean_rel_dw_norm": str(diag["mean_rel_dw_norm"]),
        "parent_ckpt": str(parent_ckpt),
        "parent_ckpt_sha256": str(parent_ckpt_sha256),
        "dtype": diag["dtype"],
        "preprojected": "true",
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    return adapter_sd, meta, diag


def load_oplora_adapter(
    path: Union[str, Path],
    *,
    hf_token: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Load a standalone `geofractal_oplora_v1` safetensors adapter and its header metadata."""
    from safetensors import safe_open

    resolved = _resolve_adapter_path(path, hf_token=hf_token)
    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(resolved), framework="pt", device=device) as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, meta


def _parse_adapter_layers(adapter_sd: Mapping[str, torch.Tensor]) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    layers: Dict[str, Dict[str, torch.Tensor]] = {}
    for raw_k, v in adapter_sd.items():
        k = _clean_key(raw_k)
        if k.startswith("model."):
            k = k[len("model."):]
        if k.endswith(".lora_B"):
            layers.setdefault(k[:-len(".lora_B")], {})["B"] = v
        elif k.endswith(".lora_A"):
            layers.setdefault(k[:-len(".lora_A")], {})["A"] = v
    out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_name, pair in layers.items():
        if "B" not in pair or "A" not in pair:
            raise ValueError(f"Incomplete OP-LoRA factor pair for layer {layer_name!r}: keys={list(pair.keys())}")
        out[layer_name] = (pair["B"], pair["A"])
    if not out:
        raise ValueError("No `.lora_A`/`.lora_B` pairs found in OP-LoRA adapter.")
    return out


def _adapter_base_scale(meta: Mapping[str, str], A: torch.Tensor) -> float:
    if "scale" in meta and str(meta["scale"]).strip():
        return float(meta["scale"])
    if "alpha" in meta and "rank" in meta:
        r = max(1, int(float(meta["rank"])))
        return float(meta["alpha"]) / float(r)
    if "alpha" in meta:
        return float(meta["alpha"]) / float(max(1, int(A.shape[0])))
    return 1.0


def _verify_parent_fingerprint(
    label: str,
    meta: Mapping[str, str],
    *,
    expected_parent_sha256: Optional[str],
    allow_unverified_parent: bool = False,
) -> bool:
    """Fail-closed parent identity admission (per bmo 20261227T165600Z).

    Returns True if verified against `expected_parent_sha256`, False if explicitly allowed unverified.
    Raises ValueError on mismatch or missing fingerprint when `expected_parent_sha256` is supplied.
    """
    exp = str(expected_parent_sha256 or "").strip().lower()
    if not exp:
        return False
    declared = str(meta.get("parent_ckpt_sha256") or "").strip().lower()
    if not declared:
        if allow_unverified_parent:
            return False
        raise ValueError(
            f"OP-LoRA adapter {label!r} is missing `parent_ckpt_sha256` metadata "
            f"(required to verify against base {exp[:16]}...; pass allow_unverified_parent=True to override)."
        )
    if declared != exp:
        if allow_unverified_parent:
            return False
        raise ValueError(
            f"OP-LoRA parent_ckpt_sha256 mismatch for {label!r}: "
            f"adapter declares {declared[:16]}... != active base {exp[:16]}..."
        )
    return True


@torch.no_grad()
def apply_oplora_adapters(
    target: Union[nn.Module, Dict[str, torch.Tensor]],
    adapters: Sequence[Tuple[Union[str, Path, Tuple[Mapping[str, torch.Tensor], Mapping[str, str]]], float]],
    *,
    unapply: bool = False,
    hf_token: Optional[str] = None,
    prefix: str = "",
    expected_parent_sha256: Optional[str] = None,
    allow_unverified_parent: bool = False,
) -> Dict[str, Any]:
    """Compose one or more standalone OP-LoRA adapters directly onto a loaded `UnifiedFlowDiT`
    or `state_dict` in memory with `fp64` delta accumulation:

        W <- W +/- sum_i (weight_i * (alpha_i / r_i) * B_proj^(i) @ A_proj^(i))

    Performs atomic preflight validation (parent SHA-256, layer keys, and tensor shapes) across
    EVERY adapter BEFORE mutating a single base parameter (per bmo 20261227T165600Z).
    """
    if not adapters:
        return {"applied_adapters": 0, "touched_layers": 0}

    is_module = isinstance(target, nn.Module)
    if is_module:
        param_map: Dict[str, torch.nn.Parameter] = {_clean_key(n): p for n, p in target.named_parameters()}
    else:
        param_map = target  # type: ignore[assignment]

    loaded: List[Tuple[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]], Mapping[str, str], float, bool]] = []
    all_layer_names = set()
    for idx, (spec, w_scale) in enumerate(adapters):
        if isinstance(spec, tuple):
            a_sd, a_meta = spec
            label = f"in_memory_{idx}"
        else:
            a_sd, a_meta = load_oplora_adapter(spec, hf_token=hf_token, device="cpu")
            label = str(spec)
        parent_verified = _verify_parent_fingerprint(
            label,
            a_meta,
            expected_parent_sha256=expected_parent_sha256,
            allow_unverified_parent=allow_unverified_parent,
        )
        layers = _parse_adapter_layers(a_sd)
        all_layer_names.update(layers.keys())
        loaded.append((label, layers, a_meta, float(w_scale), parent_verified))

    # Preflight every target key & shape BEFORE mutating any parameter!
    resolved_keys: Dict[str, str] = {}
    for layer_name in sorted(all_layer_names):
        candidates = (
            f"{prefix}{layer_name}.weight",
            f"{layer_name}.weight",
            f"model.{layer_name}.weight",
        )
        t_key = next((c for c in candidates if c in param_map), None)
        if t_key is None:
            raise KeyError(f"OP-LoRA layer {layer_name!r} has no matching `.weight` in target (tried {candidates})")
        w_shape = tuple(param_map[t_key].shape)
        for lbl, layers, _, w_scale, _ in loaded:
            pair = layers.get(layer_name)
            if pair is None or w_scale == 0.0:
                continue
            B, A = pair
            if (int(B.shape[0]), int(A.shape[1])) != w_shape:
                raise ValueError(
                    f"Shape mismatch on {layer_name} ({lbl}): "
                    f"adapter ({int(B.shape[0])}, {int(A.shape[1])}) vs base={w_shape}"
                )
        resolved_keys[layer_name] = t_key

    sign = -1.0 if unapply else 1.0
    touched = 0
    for layer_name in sorted(all_layer_names):
        t_key = resolved_keys[layer_name]
        w_ref = param_map[t_key]
        dev = w_ref.device
        orig_dt = w_ref.dtype
        acc = torch.zeros(w_ref.shape, device="cpu", dtype=torch.float64)
        for _, layers, a_meta, w_scale, _ in loaded:
            pair = layers.get(layer_name)
            if pair is None or w_scale == 0.0:
                continue
            B, A = pair
            eff_scale = sign * w_scale * _adapter_base_scale(a_meta, A)
            dW = eff_scale * (B.detach().to(device="cpu", dtype=torch.float64) @ A.detach().to(device="cpu", dtype=torch.float64))
            acc.add_(dW)
        w_new = (w_ref.detach().to(device="cpu", dtype=torch.float64) + acc).to(device=dev, dtype=orig_dt)
        if is_module:
            w_ref.data.copy_(w_new)
        else:
            param_map[t_key] = w_new.contiguous()
        touched += 1

    return {
        "applied_adapters": len(loaded),
        "unapply": bool(unapply),
        "touched_layers": touched,
        "parent_verified_all": all(pv for _, _, _, _, pv in loaded),
        "specs": [
            {"label": lbl, "weight": ws, "n_layers": len(ly), "parent_verified": pv}
            for lbl, ly, _, ws, pv in loaded
        ],
    }


class OPLoRAStackManager:
    """Drift-free multi-LoRA composition & hot-swap manager for a single loaded `UnifiedFlowDiT`.

    Snapshots exact `fp32` base copies of only the touched layers on first modification so arbitrary
    multi-LoRA combinations (`[(loraA, 1.0), (loraB, 0.5)]`) can be swapped indefinitely in `<0.1s`
    with zero floating-point drift, fail-closed parent SHA-256 admission BEFORE clearing active
    weights, and zero full-checkpoint duplication.
    """

    def __init__(self, dit: nn.Module, *, base_ckpt_sha256: str = "") -> None:
        self.dit = dit
        self.base_ckpt_sha256 = str(base_ckpt_sha256 or "").strip().lower()
        self._base_snapshots: Dict[str, torch.Tensor] = {}
        self.active_specs: List[Dict[str, Any]] = []

    @torch.no_grad()
    def clear(self) -> None:
        if not self._base_snapshots:
            self.active_specs = []
            return
        pmap = {_clean_key(n): p for n, p in self.dit.named_parameters()}
        for k, base_cpu in self._base_snapshots.items():
            p = pmap[k]
            p.data.copy_(base_cpu.to(device=p.device, dtype=p.dtype))
        self.active_specs = []

    @torch.no_grad()
    def set_adapters(
        self,
        adapters: Sequence[Tuple[Union[str, Path, Tuple[Mapping[str, torch.Tensor], Mapping[str, str]]], float]],
        *,
        hf_token: Optional[str] = None,
        allow_unverified_parent: bool = False,
    ) -> Dict[str, Any]:
        if not adapters:
            self.clear()
            return {"applied_adapters": 0, "touched_layers": 0}
        pmap = {_clean_key(n): p for n, p in self.dit.named_parameters()}
        # Preflight load, parse, parent-fingerprint, key, & shape validation BEFORE calling clear()!
        # A rejected swap MUST leave previously active weights & active_specs 100% unchanged.
        materialized: List[Tuple[Tuple[Dict[str, torch.Tensor], Dict[str, str]], float]] = []
        touched_keys: List[str] = []
        for idx, (spec, w_scale) in enumerate(adapters):
            if isinstance(spec, tuple):
                a_sd, a_meta = spec
                label = f"in_memory_{idx}"
            else:
                a_sd, a_meta = load_oplora_adapter(spec, hf_token=hf_token, device="cpu")
                label = str(spec)
            _verify_parent_fingerprint(
                label,
                a_meta,
                expected_parent_sha256=self.base_ckpt_sha256 or None,
                allow_unverified_parent=allow_unverified_parent,
            )
            layers = _parse_adapter_layers(a_sd)
            for layer_name, (B, A) in layers.items():
                t_key = f"{layer_name}.weight"
                if t_key not in pmap:
                    raise KeyError(f"OP-LoRA layer {layer_name!r} has no matching `.weight` in model")
                w_shape = tuple(pmap[t_key].shape)
                if float(w_scale) != 0.0 and (int(B.shape[0]), int(A.shape[1])) != w_shape:
                    raise ValueError(
                        f"Shape mismatch on {layer_name} ({label}): "
                        f"adapter ({int(B.shape[0])}, {int(A.shape[1])}) vs base={w_shape}"
                    )
                touched_keys.append(t_key)
            materialized.append(((dict(a_sd), dict(a_meta)), float(w_scale)))

        # All adapters validated -> now safely clear previous state, snapshot any newly touched layers, and apply!
        self.clear()
        for t_key in touched_keys:
            if t_key not in self._base_snapshots:
                self._base_snapshots[t_key] = pmap[t_key].detach().to(device="cpu", dtype=torch.float32).clone()
        info = apply_oplora_adapters(
            self.dit,
            materialized,
            unapply=False,
            expected_parent_sha256=self.base_ckpt_sha256 or None,
            allow_unverified_parent=allow_unverified_parent,
        )
        self.active_specs = list(info.get("specs", []))
        return info


@torch.no_grad()
def extract_oplora_adapter_from_merged_diff(
    base_sd: Mapping[str, torch.Tensor],
    merged_sd: Mapping[str, torch.Tensor],
    *,
    rank: int = 64,
    alpha: float = 64.0,
    target_scope: str = "blocks_and_scene",
    parent_ckpt: str = "",
    parent_ckpt_sha256: str = "",
    dtype: torch.dtype = torch.float32,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str], Dict[str, Any]]:
    """Losslessly recover a standalone rank-`r` pre-projected OP-LoRA adapter (`~126 MB`) from
    `(base_sd, merged_sd)` via exact `fp64` truncated SVD on $\\Delta W = W_{\\text{merged}} - W_0$.
    """
    base_clean = {_clean_key(k).removeprefix("model."): v for k, v in base_sd.items()}
    merged_clean = {_clean_key(k).removeprefix("model."): v for k, v in merged_sd.items()}

    scale_f = float(alpha) / float(rank)
    adapter_sd: Dict[str, torch.Tensor] = {}
    recon_rel_errs: List[float] = []
    rel_dws: List[float] = []
    non_target_max_diff = 0.0

    for k, w_m in merged_clean.items():
        if k not in base_clean:
            raise KeyError(f"Key {k!r} missing from base_sd")
        w_0 = base_clean[k]
        layer_name = k[:-len(".weight")] if k.endswith(".weight") else ""
        is_target = bool(layer_name and w_m.ndim == 2 and _is_oplora_target(layer_name, target_scope))
        if not is_target:
            if w_m.is_floating_point():
                d_nt = float((w_m.float() - w_0.float()).abs().max().item())
                if d_nt > non_target_max_diff:
                    non_target_max_diff = d_nt
            continue

        dW = w_m.detach().to(device="cpu", dtype=torch.float64) - w_0.detach().to(device="cpu", dtype=torch.float64)
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        r_eff = min(int(rank), int(S.shape[0]))
        s_top = S[:r_eff].clamp_min(0.0)
        sqrt_s = (s_top / scale_f).sqrt()
        B_proj = U[:, :r_eff] * sqrt_s.unsqueeze(0)
        A_proj = sqrt_s.unsqueeze(1) * Vh[:r_eff, :]
        if r_eff < int(rank):
            pad_B = torch.zeros((dW.shape[0], int(rank) - r_eff), dtype=torch.float64)
            pad_A = torch.zeros((int(rank) - r_eff, dW.shape[1]), dtype=torch.float64)
            B_proj = torch.cat([B_proj, pad_B], dim=1)
            A_proj = torch.cat([A_proj, pad_A], dim=0)

        recon = scale_f * (B_proj @ A_proj)
        err = float((dW - recon).norm().item()) / (float(dW.norm().item()) + 1e-12)
        recon_rel_errs.append(err)
        rel_dws.append(float(dW.norm().item()) / (float(w_0.double().norm().item()) + 1e-12))

        adapter_sd[f"{layer_name}.lora_B"] = B_proj.to(dtype=dtype).contiguous()
        adapter_sd[f"{layer_name}.lora_A"] = A_proj.to(dtype=dtype).contiguous()

    n_layers = len(adapter_sd) // 2
    if n_layers == 0:
        raise RuntimeError(f"extract_oplora_adapter_from_merged_diff matched 0 layers for scope={target_scope!r}")

    diag = {
        "adapter_format": OPLORA_ADAPTER_FORMAT,
        "n_oplora_layers": n_layers,
        "rank": int(rank),
        "alpha": float(alpha),
        "scale": scale_f,
        "max_recon_rel_err": float(max(recon_rel_errs)),
        "mean_recon_rel_err": float(sum(recon_rel_errs) / len(recon_rel_errs)),
        "max_non_target_diff": float(non_target_max_diff),
        "mean_rel_dw_norm": round(float(sum(rel_dws) / len(rel_dws)), 6),
        "max_rel_dw_norm": round(float(max(rel_dws)), 6),
        "n_params": int(sum(t.numel() for t in adapter_sd.values())),
        "dtype": str(dtype).replace("torch.", ""),
    }
    meta: Dict[str, str] = {
        "format": OPLORA_ADAPTER_FORMAT,
        "rank": str(int(rank)),
        "alpha": str(float(alpha)),
        "scale": str(scale_f),
        "n_layers": str(n_layers),
        "max_recon_rel_err": f"{diag['max_recon_rel_err']:.3e}",
        "mean_rel_dw_norm": str(diag["mean_rel_dw_norm"]),
        "parent_ckpt": str(parent_ckpt),
        "parent_ckpt_sha256": str(parent_ckpt_sha256),
        "dtype": diag["dtype"],
        "preprojected": "true",
        "extracted_from_merged_diff": "true",
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    return adapter_sd, meta, diag

