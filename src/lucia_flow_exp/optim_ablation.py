"""
Paired Optimizer Factory (`Adam` vs Native `torch.optim.Muon`) with FP32 Master Guard
=====================================================================================

Encodes two empirical lessons from prior diffusion adapter training:
  1. Default `weight_decay = 0.0` so zero-born / sparse cross-attention and LoRA matrices
     are never decayed toward zero on inactive batches (preventing decoupled AdamW dormancy).
  2. Trainable adapter & LoRA parameters MUST remain `torch.float32` (never bare `bf16` leaves),
     preventing sub-ULP gradient freezing where small `~1e-4` updates stall under `bf16` rounding.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


def assert_trainable_fp32(named_params: Iterable[Tuple[str, nn.Parameter]]) -> int:
    """Assert every trainable parameter is `torch.float32` (prevents bf16 sub-ULP freezing)."""
    bad: List[str] = []
    count = 0
    for name, p in named_params:
        if not p.requires_grad:
            continue
        count += 1
        if p.dtype != torch.float32:
            bad.append(f"{name} ({p.dtype})")
    if bad:
        preview = ", ".join(bad[:8])
        raise ValueError(
            f"Trainable adapter/LoRA parameters must be fp32 master weights to avoid bf16 sub-ULP freezing; "
            f"found {len(bad)} non-fp32 tensors: {preview}"
        )
    return count


class DualOptimizer:
    """Unified wrapper over one or more PyTorch optimizers (e.g. Muon + Adam) with cosine LR scheduling."""

    def __init__(self, optimizers: List[Tuple[str, torch.optim.Optimizer, List[float]]]):
        self.entries = optimizers  # [(tag, opt, base_lrs), ...]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, opt, _ in self.entries:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for _, opt, _ in self.entries:
            opt.step()

    def set_lr_scale(self, scale: float) -> None:
        s = float(scale)
        for _, opt, base_lrs in self.entries:
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * s

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for tag, opt, base_lrs in self.entries:
            n_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
            n_tensors = sum(len(g["params"]) for g in opt.param_groups)
            out[tag] = {
                "n_tensors": int(n_tensors),
                "n_params": int(n_params),
                "base_lr": float(base_lrs[0]) if base_lrs else 0.0,
                "weight_decay": float(opt.param_groups[0].get("weight_decay", 0.0)) if opt.param_groups else 0.0,
            }
        return out


def cosine_lr_scale(step: int, total_steps: int, warmup_steps: int = 100, min_ratio: float = 0.05) -> float:
    """Linear warmup + cosine decay multiplier in `[min_ratio, 1.0]`."""
    warm = max(1, min(int(warmup_steps), max(1, total_steps // 10)))
    if step < warm:
        return float(step + 1) / float(warm)
    prog = float(step - warm) / float(max(1, total_steps - warm))
    prog = min(1.0, max(0.0, prog))
    return float(min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _is_readout_matrix(name: str) -> bool:
    """True for residual write-back / readout matrices (`out_proj`, `lora_B`, `head`) that inject back into the trunk.

    Per `claude-mind` F12 / `final_layer_direction.md`, keeping residual write-backs on Adam prevents
    clip-blind Muon step inflation while interior 2D matrices enjoy Muon's even spectral distribution.
    """
    low = name.lower()
    return (
        low.endswith(".out_proj.weight")
        or low.endswith(".lora_b")
        or low == "lora_b"
        or ".lora_b." in low
        or low.endswith(".head.weight")
    )


def _is_muon_matrix(name: str, param: torch.Tensor, *, exclude_readouts: bool = False) -> bool:
    if param.ndim != 2:
        return False
    low = name.lower()
    if any(k in low for k in ("embed", "emb", "codebook", "norm", "bias")):
        return False
    if exclude_readouts and _is_readout_matrix(name):
        return False
    return True


def build_scene_optimizer(
    named_params: Iterable[Tuple[str, nn.Parameter]],
    *,
    kind: str = "adam",
    lr: float = 3e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 0.0,
    muon_adjust_lr_fn: str = "match_rms_adamw",
    require_fp32: bool = True,
) -> DualOptimizer:
    """Build `adam`, `adamw`, `muon` (all 2D on Muon), or `muon_adam_readout` (interior 2D on Muon, readouts/1D on Adam)."""
    kind_low = kind.strip().lower()
    trainable = [(n, p) for n, p in named_params if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters provided to build_scene_optimizer.")
    if require_fp32:
        assert_trainable_fp32(trainable)

    if kind_low == "adam":
        params = [p for _, p in trainable]
        use_fused = any(p.is_cuda for p in params)
        opt = torch.optim.Adam(
            params, lr=float(lr), betas=(0.9, 0.98), eps=1e-8, weight_decay=float(weight_decay), fused=use_fused
        )
        return DualOptimizer([("adam", opt, [float(lr)])])

    if kind_low == "adamw":
        params = [p for _, p in trainable]
        use_fused = any(p.is_cuda for p in params)
        opt = torch.optim.AdamW(
            params, lr=float(lr), betas=(0.9, 0.98), eps=1e-8, weight_decay=float(weight_decay), fused=use_fused
        )
        return DualOptimizer([("adamw", opt, [float(lr)])])

    if kind_low in ("muon", "muon_adam_readout"):
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError(
                f"torch.optim.Muon requires PyTorch with native Muon support (found torch {torch.__version__})."
            )
        exclude_readouts = kind_low == "muon_adam_readout"
        muon_params: List[nn.Parameter] = []
        adam_params: List[nn.Parameter] = []
        for n, p in trainable:
            if _is_muon_matrix(n, p, exclude_readouts=exclude_readouts):
                muon_params.append(p)
            else:
                adam_params.append(p)

        eff_muon_lr = float(
            muon_lr if muon_lr is not None else (lr * 3.0 if muon_adjust_lr_fn == "match_rms_adamw" else lr * 20.0)
        )
        entries: List[Tuple[str, torch.optim.Optimizer, List[float]]] = []
        if muon_params:
            opt_m = torch.optim.Muon(
                muon_params,
                lr=eff_muon_lr,
                weight_decay=float(weight_decay),
                momentum=0.95,
                nesterov=True,
                ns_steps=5,
                adjust_lr_fn=muon_adjust_lr_fn,
            )
            entries.append(("muon_2d", opt_m, [eff_muon_lr]))
        if adam_params:
            use_fused = any(p.is_cuda for p in adam_params)
            opt_a = torch.optim.Adam(
                adam_params,
                lr=float(lr),
                betas=(0.9, 0.98),
                eps=1e-8,
                weight_decay=float(weight_decay),
                fused=use_fused,
            )
            tag = "adam_readout_aux" if exclude_readouts else "adam_aux"
            entries.append((tag, opt_a, [float(lr)]))
        return DualOptimizer(entries)

    raise ValueError(
        f"Unsupported optimizer kind={kind!r}; choose from ('adam', 'muon', 'muon_adam_readout', 'adamw')."
    )
