"""Zero-Born Hip-Attached 3D Imprint Adapter, 3D Sub-Predictor Head, and UnifiedFlowDiT Wrapper.

Attaches cleanly "at the hip" of ANY pretrained `UnifiedFlowDiT` (e.g. C007 16-layer 512px)
without modifying a single trunk weight:
  1. `Hip3DImprintAdapter`:
     - Encodes the deterministic 16-channel 3D undertone `U_struct [B, 16, H_lat, W_lat]` into
       additive spatial token residuals `[B, gh*gw, hidden_dim]` injected right after `patch_in`
       (and optionally at mid-layer `L // 2`).
     - Zero-born (`out_proj.weight = 0`, `bias = False`) and bit-exact snap-out (`scale == 0.0`
       executes a literal early return -> 0.0 max diff vs bare pretrained trunk!).
     - Compatible with `muon_adam_readout`: interior Conv/Linear weights can ride Muon while
       `out_proj` stays strictly on Adam with `weight_decay = 0.0`.
  2. `SubPredictor3DHead`:
     - Tiny spatial assistant head reading mid-layer hidden states `h_mid [B, gh*gw, hidden_dim]`
       to predict `(depth_inv [B, 1, H_lat, W_lat], normals_cam [B, 3, H_lat, W_lat],
       fg_mask_logit [B, 1, H_lat, W_lat])`.
     - Serves dual purpose: (a) auxiliary geometric spine loss aligning diffusion features with
       objective 3D rationality, and (b) live runtime 3D depth/normal/mask extractor on real images!
  3. `Hip3DWrappedUnifiedFlowDiT`:
     - Clean wrapper providing training forward (with optional 3D sub-prediction and strict
       `wrong_scene` rolled falsification control) AND Midpoint ODE sampling from either i.i.d.
       noise or variance-preserving 3D blob-correlated noise (`make_blob_correlated_noise`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blob_undertone import UNDERTONE_CHANNELS, make_blob_correlated_noise


class Hip3DImprintAdapter(nn.Module):
    """Tiny zero-born 3D spatial conditioner attaching at the hip of `UnifiedFlowDiT`."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        in_channels: int = UNDERTONE_CHANNELS,
        inner_dim: int = 256,
        patch_size: int = 2,
        time_dim: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.in_channels = int(in_channels)
        self.inner_dim = int(inner_dim)
        self.patch_size = int(patch_size)
        self.enabled = True

        groups = 8 if (self.inner_dim % 8 == 0) else 4
        # Patch-stride spatial stem aligning [B, 16, H_lat, W_lat] -> [B, inner, gh, gw]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.inner_dim, kernel_size=self.patch_size, stride=self.patch_size, bias=True),
            nn.GroupNorm(groups, self.inner_dim),
            nn.SiLU(),
            nn.Conv2d(self.inner_dim, self.inner_dim, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(groups, self.inner_dim),
            nn.SiLU(),
        )
        # Optional timestep modulation so the model can trust early-t 3D structure & refine late-t texture
        self.time_mod = nn.Linear(int(time_dim), 2 * self.inner_dim, bias=True) if time_dim is not None else None
        if self.time_mod is not None:
            nn.init.zeros_(self.time_mod.weight)
            nn.init.zeros_(self.time_mod.bias)

        # Strict zero-born, bias-free write-back projection (readout -> Adam, wd=0)
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        h: torch.Tensor,
        undertone: Optional[torch.Tensor],
        gh: int,
        gw: int,
        *,
        t_emb: Optional[torch.Tensor] = None,
        scale: float = 1.0,
    ) -> torch.Tensor:
        """Add zero-born 3D undertone residual onto patch tokens `h [B, gh*gw, D]`."""
        if (not self.enabled) or (undertone is None) or (float(scale) == 0.0):
            return h
        u = undertone.to(device=h.device, dtype=self.stem[0].weight.dtype)
        if u.ndim == 3:
            u = u.unsqueeze(0).expand(h.shape[0], -1, -1, -1)
        expected_h, expected_w = gh * self.patch_size, gw * self.patch_size
        if u.shape[-2:] != (expected_h, expected_w):
            u = F.interpolate(u, size=(expected_h, expected_w), mode="area")

        feat = self.stem(u)  # [B, inner, gh, gw]
        tok = feat.flatten(2).transpose(1, 2)  # [B, N, inner]
        if self.time_mod is not None and t_emb is not None:
            shift, mod_s = self.time_mod(F.silu(t_emb.to(tok.dtype))).chunk(2, dim=-1)
            tok = tok * (1.0 + mod_s[:, None, :]) + shift[:, None, :]
        delta = self.out_proj(tok).to(dtype=h.dtype)
        if float(scale) != 1.0:
            delta = delta * float(scale)
        return h + delta


class SubPredictor3DHead(nn.Module):
    """Lightweight 3D sub-predictor reading mid-layer DiT tokens -> `(depth_inv, normals_cam, fg_mask)`."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        inner_dim: int = 256,
        patch_size: int = 2,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.inner_dim = int(inner_dim)
        self.patch_size = int(patch_size)
        groups = 8 if (self.inner_dim % 8 == 0) else 4

        self.in_norm = nn.LayerNorm(self.hidden_dim)
        self.in_proj = nn.Linear(self.hidden_dim, self.inner_dim, bias=True)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(self.inner_dim, self.inner_dim // 2, kernel_size=self.patch_size, stride=self.patch_size),
            nn.GroupNorm(max(1, groups // 2), self.inner_dim // 2),
            nn.SiLU(),
            nn.Conv2d(self.inner_dim // 2, self.inner_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        # Predicts 5 channels: [depth_logit (1), normal_xyz (3), fg_mask_logit (1)]
        self.head = nn.Conv2d(self.inner_dim // 2, 5, kernel_size=1)

    def forward(self, h_mid: torch.Tensor, gh: int, gw: int) -> Dict[str, torch.Tensor]:
        B, N, D = h_mid.shape
        with torch.autocast("cuda", enabled=False) if h_mid.device.type == "cuda" else _nullcontext():
            w_dtype = self.in_proj.weight.dtype
            x = self.in_proj(self.in_norm(h_mid.to(w_dtype))).transpose(1, 2).reshape(B, self.inner_dim, gh, gw)
            feat = self.up(x)
            raw = self.head(feat).float()  # [B, 5, gh*p, gw*p] in strict fp32
            depth_inv = torch.sigmoid(raw[:, 0:1])
            normals = F.normalize(raw[:, 1:4], dim=1, eps=1e-6)
            fg_logit = raw[:, 4:5]
            return {
                "depth_inv": depth_inv,
                "normals_cam": normals,
                "fg_mask_logit": fg_logit,
                "fg_mask_prob": torch.sigmoid(fg_logit),
            }


def compute_subpredictor_3d_loss(
    pred: Dict[str, torch.Tensor],
    undertone_gt: torch.Tensor,
    *,
    depth_weight: float = 1.0,
    normal_weight: float = 0.5,
    mask_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute 3D sub-predictor supervision loss directly from the deterministic 16-ch undertone."""
    gt = undertone_gt.float()
    if gt.shape[-2:] != pred["depth_inv"].shape[-2:]:
        gt = F.interpolate(gt, size=pred["depth_inv"].shape[-2:], mode="area")
    gt_depth = ((gt[:, 0:1] + 1.0) * 0.5).clamp(0.0, 1.0)
    gt_norm = F.normalize(gt[:, 1:4], dim=1, eps=1e-6)
    gt_fg = gt[:, 6:7].clamp(0.0, 1.0)

    l_depth = F.l1_loss(pred["depth_inv"], gt_depth)
    cos_sim = (pred["normals_cam"] * gt_norm).sum(dim=1).clamp(-1.0, 1.0)
    l_norm = (1.0 - cos_sim).mean()
    l_bce = F.binary_cross_entropy_with_logits(pred["fg_mask_logit"], gt_fg)
    # Soft Dice on foreground blob mask for sharp silhouettes
    p_fg = pred["fg_mask_prob"]
    inter = (p_fg * gt_fg).sum(dim=(1, 2, 3))
    denom = p_fg.sum(dim=(1, 2, 3)) + gt_fg.sum(dim=(1, 2, 3)) + 1e-5
    l_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    l_mask = 0.5 * l_bce + 0.5 * l_dice

    total = float(depth_weight) * l_depth + float(normal_weight) * l_norm + float(mask_weight) * l_mask
    return {
        "loss_3d": total,
        "loss_depth": l_depth,
        "loss_normal": l_norm,
        "loss_mask": l_mask,
    }


def _patchify_4d(x: torch.Tensor, patch_size: int) -> Tuple[torch.Tensor, int, int]:
    """Canonical UnifiedFlowDiT C007 patchify: `(B, C, H, W) -> (B, gh*gw, C*p*p)` in `(C, p, p)` order."""
    B, C, H, W = x.shape
    p = int(patch_size)
    gh, gw = H // p, W // p
    tok = x.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p)
    return tok, gh, gw


def _unpatchify_4d(tok: torch.Tensor, gh: int, gw: int, channels: int, patch_size: int) -> torch.Tensor:
    """Canonical UnifiedFlowDiT C007 unpatchify: `(B, gh*gw, C*p*p) -> (B, C, gh*p, gw*p)`."""
    B = tok.shape[0]
    p = int(patch_size)
    return tok.reshape(B, gh, gw, channels, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, channels, gh * p, gw * p)


class Hip3DWrappedUnifiedFlowDiT(nn.Module):
    """Non-invasive wrapper attaching `Hip3DImprintAdapter` (early/mid/late) + `SubPredictor3DHead` onto `UnifiedFlowDiT`."""

    def __init__(
        self,
        dit: nn.Module,
        *,
        channels: int = 32,
        patch_size: int = 2,
        inner_dim: int = 256,
        mid_layer_idx: Optional[int] = None,
        late_layer_idx: Optional[int] = None,
        use_mid_injection: bool = True,
        use_late_injection: bool = False,
        with_subpredictor: bool = True,
    ):
        super().__init__()
        self.dit = dit
        self.channels = int(channels)
        self.patch_size = int(patch_size)
        hidden_dim = int(dit.config.hidden_dim)
        num_layers = len(dit.blocks)
        self.mid_layer_idx = int(mid_layer_idx) if mid_layer_idx is not None else (num_layers // 2)
        self.late_layer_idx = int(late_layer_idx) if late_layer_idx is not None else max(self.mid_layer_idx + 1, (3 * num_layers) // 4)

        self.hip_early = Hip3DImprintAdapter(
            hidden_dim=hidden_dim,
            in_channels=UNDERTONE_CHANNELS,
            inner_dim=inner_dim,
            patch_size=self.patch_size,
            time_dim=hidden_dim,
        )
        self.hip_mid = (
            Hip3DImprintAdapter(
                hidden_dim=hidden_dim,
                in_channels=UNDERTONE_CHANNELS,
                inner_dim=inner_dim,
                patch_size=self.patch_size,
                time_dim=hidden_dim,
            )
            if use_mid_injection
            else None
        )
        self.hip_late = (
            Hip3DImprintAdapter(
                hidden_dim=hidden_dim,
                in_channels=UNDERTONE_CHANNELS,
                inner_dim=inner_dim,
                patch_size=self.patch_size,
                time_dim=hidden_dim,
            )
            if use_late_injection and self.late_layer_idx < num_layers
            else None
        )
        self.subpredictor = (
            SubPredictor3DHead(hidden_dim=hidden_dim, inner_dim=inner_dim, patch_size=self.patch_size)
            if with_subpredictor
            else None
        )

    def forward(
        self,
        x_4d: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        cond_valid_mask: Optional[torch.Tensor] = None,
        *,
        undertone: Optional[torch.Tensor] = None,
        hip_scale: float = 1.0,
        undertone_mode: str = "true",
        return_3d_pred: bool = False,
    ):
        """Forward pass with exact `hip_scale=0.0` snap-out identity and optional `wrong_scene` control."""
        eff_u = undertone
        if eff_u is not None and undertone_mode == "wrong_scene":
            if eff_u.ndim == 4 and eff_u.shape[0] > 1:
                eff_u = torch.roll(eff_u, shifts=1, dims=0)
            else:
                eff_u = torch.flip(eff_u, dims=(-1, -2))
        elif undertone_mode == "off":
            eff_u = None

        dit = self.dit
        x_tok, gh, gw = _patchify_4d(x_4d, self.patch_size)
        if x_tok.dtype != dit.patch_in.weight.dtype:
            x_tok = x_tok.to(dit.patch_in.weight.dtype)
        h = dit.patch_in(x_tok)
        t_emb = dit.time_embed(t)

        if dit.cond_bridge is not None and float(dit.cond_bridge_scale) != 0.0:
            cond = dit.cond_bridge(cond, cond_valid_mask=cond_valid_mask, scale=float(dit.cond_bridge_scale))

        # Hip injection right after patch_in (bit-exact skip when hip_scale == 0.0 or eff_u is None)
        h = self.hip_early(h, eff_u, gh, gw, t_emb=t_emb, scale=hip_scale)

        h_mid = None
        for idx, blk in enumerate(dit.blocks):
            h, _ = blk(
                h,
                t_emb,
                dit.axial_rope,
                gh,
                gw,
                cond=cond,
                cond_valid_mask=cond_valid_mask,
                find_enabled=False,
                return_find_attn=False,
            )
            if idx == self.mid_layer_idx:
                h_mid = h
                if self.hip_mid is not None:
                    h = self.hip_mid(h, eff_u, gh, gw, t_emb=t_emb, scale=hip_scale)
            elif self.hip_late is not None and idx == self.late_layer_idx:
                h = self.hip_late(h, eff_u, gh, gw, t_emb=t_emb, scale=hip_scale)

        # Strict fp32 readout matching UnifiedFlowDiT.forward
        with torch.autocast("cuda", enabled=False) if h.device.type == "cuda" else _nullcontext():
            hf = h.float()
            tf = t_emb.float()
            fa_b = dit.final_ada.bias.float() if dit.final_ada.bias is not None else None
            shift_f, scale_f = F.linear(F.silu(tf), dit.final_ada.weight.float(), fa_b).chunk(2, dim=-1)
            hf = dit.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
            po_b = dit.patch_out.bias.float() if dit.patch_out.bias is not None else None
            v_tok = F.linear(hf, dit.patch_out.weight.float(), po_b)
            v_4d = _unpatchify_4d(v_tok, gh, gw, channels=self.channels, patch_size=self.patch_size)

        if return_3d_pred and self.subpredictor is not None and h_mid is not None:
            pred_3d = self.subpredictor(h_mid, gh, gw)
            return v_4d, pred_3d
        return v_4d

    @torch.no_grad()
    def cfg_sample_3d(
        self,
        cond: torch.Tensor,
        cond_mask: Optional[torch.Tensor],
        uncond: Optional[torch.Tensor] = None,
        uncond_mask: Optional[torch.Tensor] = None,
        *,
        undertone: Optional[torch.Tensor] = None,
        cluster_map: Optional[torch.Tensor] = None,
        rho_blob_noise: float = 0.0,
        hip_scale: float = 1.0,
        uncond_hip_scale: Optional[float] = None,
        undertone_mode: str = "true",
        h_lat: int = 64,
        w_lat: int = 64,
        steps: int = 28,
        cfg: float = 5.0,
        shift: float = 2.5,
        power: float = 1.0,
        seed: int = 42,
    ) -> torch.Tensor:
        """Midpoint ODE sampler matching C007 schedule (`power=1.0`, `shift=2.5`) with optional blob noise."""
        device = cond.device
        B = cond.shape[0]
        g = torch.Generator(device=device).manual_seed(int(seed))
        if rho_blob_noise > 0.0 and cluster_map is not None:
            eff_cm = cluster_map
            eff_u_noise = undertone
            if undertone_mode == "wrong_scene":
                if eff_cm.ndim == 3 and eff_cm.shape[0] > 1:
                    eff_cm = torch.roll(eff_cm, shifts=1, dims=0)
                else:
                    eff_cm = torch.flip(eff_cm, dims=(-1, -2))
                if eff_u_noise is not None:
                    if eff_u_noise.ndim == 4 and eff_u_noise.shape[0] > 1:
                        eff_u_noise = torch.roll(eff_u_noise, shifts=1, dims=0)
                    else:
                        eff_u_noise = torch.flip(eff_u_noise, dims=(-1, -2))
            elif undertone_mode == "off":
                eff_u_noise = None
            x = make_blob_correlated_noise(
                (B, self.channels, h_lat, w_lat),
                cluster_map=eff_cm,
                undertone=eff_u_noise,
                rho=rho_blob_noise,
                generator=g,
                device=device,
                dtype=torch.float32,
            )
        else:
            x = torch.randn((B, self.channels, h_lat, w_lat), generator=g, device=device, dtype=torch.float32)

        u = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
        ts = 1.0 - (u ** float(power))
        if float(shift) != 1.0:
            ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

        eff_u_hip = float(hip_scale) if uncond_hip_scale is None else float(uncond_hip_scale)

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else _nullcontext():
                vc = self.forward(
                    x_in, tb, cond, cond_mask,
                    undertone=undertone, hip_scale=hip_scale, undertone_mode=undertone_mode,
                ).float()
                if float(cfg) != 1.0 and uncond is not None:
                    vu = self.forward(
                        x_in, tb, uncond, uncond_mask,
                        undertone=(undertone if eff_u_hip != 0.0 else None),
                        hip_scale=eff_u_hip,
                        undertone_mode=(undertone_mode if eff_u_hip != 0.0 else "off"),
                    ).float()
                    return vu + float(cfg) * (vc - vu)
                return vc

        for k in range(int(steps)):
            t0, t1 = float(ts[k]), float(ts[k + 1])
            dt = t1 - t0
            v0 = _vel(x, t0)
            x_mid = x + (0.5 * dt) * v0
            v_mid = _vel(x_mid, t0 + 0.5 * dt)
            x = x + dt * v_mid
        return x


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False
