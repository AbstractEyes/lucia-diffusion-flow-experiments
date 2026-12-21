"""Dual-Frame In-Context Scene Edit Wrapper & 5D Camera Controller for `chicken-run-apache` (`UnifiedFlowDiT`).

Extends any pretrained `UnifiedFlowDiT` (`chicken-run-apache` v1.1 706M Option C) into a native
full-finetune instruction + SceneDoc + 5D-camera + 3D-blob image editor with ZERO trunk surgery
and bit-exact `0.0` T2I preservation:

1. `DualFrameAxialRoPE`:
   - Wraps `dit.axial_rope` (`Axial2DRotaryEmbedding`) cleanly.
   - When sequence length `L == gh * gw` (T2I mode): exact pass-through -> `0.0` diff.
   - When sequence length `L == 2 * gh * gw` (Edit mode `[h_noisy; h_ref]`): tiles exact `(y, x)`
     2D axial cos/sin coordinates identically onto both frames so pixel-locked edits have `0.0`
     RoPE phase lag while 3D camera orbits & 3D anatomical mobility freely cross-attend across
     all `N` reference patches in all 24 DiT layers via FlashAttention-2!

2. `RefContextEditOrgan` (100% zero-born, ~0.6% of trunk params):
   - Reuses pretrained `dit.patch_in` so `z_src` starts in the trunk's native latent space on Step 0.
   - Zero-born `ref_role_emb` / `tgt_role_emb` / `null_ref_emb` distinguish clean Frame 1 (`z_src`)
     from noisy Frame 0 (`x_t`) and clean image-CFG dropout (`ref_active == 0`).
   - Zero-born timestep modulation `ref_time_mod(t_emb)` lets the trunk read global palette/layout
     from `z_src` at high `t` and razor-sharp local pixel fidelity at low `t`.
   - Zero-born `Camera5DController` (`[sin(az), cos(az), sin(el), cos(el), dist_factor] -> D`)
     injects continuous 3D camera-orbit targets directly onto reference & target frames whenever
     `camera_active > 0` (exact `0.0` skip for non-camera edits!).

3. `DualFrameSceneEditDiT`:
   - Full unfrozen finetuning (NO LoRA!) via `DifferentialMuonAdamOptimizer` with zero unrouted params.
   - Supports Dual-Scale CFG (`cfg_img`, `cfg_text`) Midpoint ODE sampling matching `chicken-run`'s
     exact `flow_shift` schedule.
   - Supports warm-starting strictly from any `chicken-run-apache` safetensors checkpoint (`model.*`)
     as well as saving/resuming full edit checkpoints cleanly.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from geofractal.model.unified_flow_dit import build_core_imprint3d_param_groups
from geofractal.model.unified_flow_dit.flow_dit import RMSNorm, UnifiedFlowDiT, fp32_guard
from geofractal.model.unified_flow_dit.imprint_3d import looseness_sigma_gate
from geofractal.model.unified_flow_dit.rotary_find import Axial2DRotaryEmbedding, _rotate_half_with_cs

from ..imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d


class DualFrameAxialRoPE(nn.Module):
    """Exact-aligned Dual-Frame wrapper around `Axial2DRotaryEmbedding`.

    - Single frame (`L == height * width`): exact pass-through to `base_rope`.
    - Dual frame (`L == 2 * height * width`, `[h_noisy; h_ref]`): tiles exact `(y, x)` cos/sin
      tables across both frames so pixel `(y, x)` in target and pixel `(y, x)` in source share
      zero phase offset while permitting full global cross-frame attention for 3D camera rotations.
    """

    def __init__(self, base_rope: Axial2DRotaryEmbedding) -> None:
        super().__init__()
        self.base_rope = base_rope

    def cos_sin_dual(self, height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute tiled `[1, 1, 2*H*W, P]` `(cos, sin)` tables once per forward pass."""
        c1, s1 = self.base_rope.cos_sin_2d(height, width, device)
        return torch.cat((c1, c1), dim=2), torch.cat((s1, s1), dim=2)

    @staticmethod
    def apply_with_cs(
        q: torch.Tensor,
        k: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return Axial2DRotaryEmbedding.apply_with_cs(q, k, c, s)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        height: int,
        width: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n_single = int(height) * int(width)
        seq_len = int(q.shape[2])
        if seq_len == n_single:
            return self.base_rope(q, k, height, width)
        if seq_len != 2 * n_single:
            raise ValueError(
                f"DualFrameAxialRoPE expected seq_len={n_single} or {2 * n_single} "
                f"(for {height}x{width}), got {seq_len}"
            )
        c, s = self.cos_sin_dual(height, width, q.device)
        return self.apply_with_cs(q, k, c, s)


class RefContextEditOrgan(nn.Module):
    """Zero-born reference-frame conditioner + continuous 5D 3D camera orbit controller."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        time_dim: Optional[int] = None,
        camera_dim: int = 5,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim) if time_dim is not None else int(hidden_dim)
        self.camera_dim = int(camera_dim)

        # Zero-born frame role embeddings (Frame 0 = noisy target, Frame 1 = clean source, Null = img-CFG drop)
        self.tgt_role_emb = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.ref_role_emb = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.null_ref_emb = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))

        # Timestep-aware modulation on clean reference tokens (zero-born -> exact identity at step 0)
        self.ref_time_mod = nn.Linear(self.time_dim, 2 * self.hidden_dim, bias=True)
        nn.init.zeros_(self.ref_time_mod.weight)
        nn.init.zeros_(self.ref_time_mod.bias)

        # Lightweight zero-born residual adapter bridging clean z_src tokens from patch_in space
        self.ref_norm = RMSNorm(self.hidden_dim)
        self.ref_fc1 = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.ref_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.ref_fc2.weight)

        # Continuous 5D camera controller: [sin(az), cos(az), sin(el), cos(el), dist_factor] -> D
        # Emits separate zero-born residual shifts for target frame and reference frame!
        self.cam_fc1 = nn.Linear(self.camera_dim, self.hidden_dim, bias=True)
        self.cam_fc2 = nn.Linear(self.hidden_dim, 2 * self.hidden_dim, bias=True)
        nn.init.zeros_(self.cam_fc2.weight)
        nn.init.zeros_(self.cam_fc2.bias)

    def encode_frames(
        self,
        h_tgt: torch.Tensor,
        h_ref_raw: torch.Tensor,
        t_emb: torch.Tensor,
        *,
        ref_active: Optional[torch.Tensor] = None,
        camera_vec: Optional[torch.Tensor] = None,
        camera_active: Optional[torch.Tensor] = None,
        edit_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Condition target & reference patch tokens for dual-frame self-attention.

        Args:
            h_tgt: `[B, N, D]` noisy target tokens from `dit.patch_in(x_t)`.
            h_ref_raw: `[B, N, D]` clean source tokens from `dit.patch_in(x_ref)`.
            t_emb: `[B, time_dim]` timestep embedding from `dit.time_embed(t)`.
            ref_active: Optional `[B]` float mask (`1.0` = active reference, `0.0` = image-CFG drop).
            camera_vec: Optional `[B, 5]` continuous 3D camera target vector.
            camera_active: Optional `[B]` float mask (`1.0` = camera orbit active, `0.0` = disabled).
            edit_scale: Global scalar multiplier for reference/camera conditioning (`1.0` default).
        """
        B, N, D = h_tgt.shape
        dt = h_tgt.dtype
        s = float(edit_scale)

        # Reference refinement + timestep modulation (zero-born!)
        ref_res = self.ref_fc2(F.silu(self.ref_fc1(self.ref_norm(h_ref_raw))))
        shift_r, scale_r = self.ref_time_mod(F.silu(t_emb.to(self.ref_time_mod.weight.dtype))).chunk(2, dim=-1)
        h_ref = (h_ref_raw + s * ref_res.to(dt)) * (1.0 + s * scale_r.to(dt)[:, None, :]) + s * shift_r.to(dt)[:, None, :]

        if ref_active is not None:
            ra = ref_active.to(device=h_tgt.device, dtype=dt).reshape(B, 1, 1)
            # When image-CFG drops z_src (`ra == 0`), cleanly replace Frame 1 with learned null_ref_emb
            h_ref = ra * (h_ref + s * self.ref_role_emb.to(dt)) + (1.0 - ra) * (s * self.null_ref_emb.to(dt))
            h_tgt_out = h_tgt + (ra * s) * self.tgt_role_emb.to(dt)
        else:
            h_ref = h_ref + s * self.ref_role_emb.to(dt)
            h_tgt_out = h_tgt + s * self.tgt_role_emb.to(dt)

        if camera_vec is not None:
            cam_in = camera_vec.to(device=h_tgt.device, dtype=self.cam_fc1.weight.dtype)
            cam_delta = self.cam_fc2(F.silu(self.cam_fc1(cam_in))).to(dt)
            cam_tgt, cam_ref = cam_delta.chunk(2, dim=-1)
            if camera_active is not None:
                ca = camera_active.to(device=h_tgt.device, dtype=dt).reshape(B, 1)
                cam_tgt = cam_tgt * ca
                cam_ref = cam_ref * ca
            h_tgt_out = h_tgt_out + s * cam_tgt[:, None, :]
            h_ref = h_ref + s * cam_ref[:, None, :]

        return h_tgt_out, h_ref


class DualFrameSceneEditDiT(nn.Module):
    """Non-invasive Dual-Frame In-Context Scene Edit wrapper around `UnifiedFlowDiT`.

    - `x_ref is None` or `edit_scale == 0.0` -> bit-exact delegation to `self.dit.forward_with_imprint3d(...)`.
    - `x_ref is not None` -> concatenates `[h_tgt; h_ref]` with zero-lag `DualFrameAxialRoPE`,
      runs all `dit.blocks` + even-layer `scene_conditioners`, restricts 3D imprint injection and
      mid-layer 3D spine subprediction strictly to the target half `h[:, :N]`, and returns target
      velocity `v_pred [B, N, patch_dim]` + optional `pred_3d`.
    """

    def __init__(self, dit: UnifiedFlowDiT, *, camera_dim: int = 5) -> None:
        super().__init__()
        self.dit = dit
        hidden_dim = int(dit.config.hidden_dim)
        time_dim = int(dit.config.time_dim or hidden_dim)
        self.edit_organ = RefContextEditOrgan(hidden_dim=hidden_dim, time_dim=time_dim, camera_dim=camera_dim)
        self.dual_rope = DualFrameAxialRoPE(dit.axial_rope)

    @property
    def gradient_checkpointing(self) -> bool:
        return bool(self.dit.gradient_checkpointing)

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value: bool) -> None:
        self.dit.gradient_checkpointing = bool(value)

    def forward_edit(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        height: int,
        width: int,
        *,
        x_ref: Optional[torch.Tensor] = None,
        ref_active: Optional[torch.Tensor] = None,
        camera_vec: Optional[torch.Tensor] = None,
        camera_active: Optional[torch.Tensor] = None,
        edit_scale: float = 1.0,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        scene_cond: Optional[torch.Tensor] = None,
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        scene_scale: Optional[float] = None,
        cond_bridge_scale: Optional[float] = None,
        scene_fusion_scale: Optional[float] = None,
        imprint3d_undertone: Optional[torch.Tensor] = None,
        imprint3d_looseness: Optional[torch.Tensor | float] = None,
        imprint3d_scale: Optional[float] = None,
        imprint3d_active_mask: Optional[torch.Tensor] = None,
        imprint3d_use_taper: Optional[bool] = None,
        imprint3d_token_cluster_map: Optional[torch.Tensor] = None,
        scene_blob_assign_mask: Optional[torch.Tensor] = None,
        scene_blob_coop_scale: Optional[float] = None,
        find_enabled: bool = True,
        return_imprint3d_pred: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Predict Rectified Flow velocity `v_pred [B, H*W, patch_dim]` with optional dual-frame `x_ref`."""
        dit = self.dit

        # Bit-exact T2I pass-through when no reference image is supplied or edit_scale == 0.0
        if x_ref is None or float(edit_scale) == 0.0:
            v_pred, pred_3d, _ = dit.forward_with_imprint3d(
                x_t=x_t,
                t=t,
                height=height,
                width=width,
                cond=cond,
                cond_valid_mask=cond_valid_mask,
                find_enabled=find_enabled,
                scene_cond=scene_cond,
                scene_valid_mask=scene_valid_mask,
                scene_global=scene_global,
                scene_scale=scene_scale,
                cond_bridge_scale=cond_bridge_scale,
                scene_fusion_scale=scene_fusion_scale,
                imprint3d_undertone=imprint3d_undertone,
                imprint3d_looseness=imprint3d_looseness,
                imprint3d_scale=imprint3d_scale,
                imprint3d_active_mask=imprint3d_active_mask,
                imprint3d_use_taper=imprint3d_use_taper,
                imprint3d_token_cluster_map=imprint3d_token_cluster_map,
                scene_blob_assign_mask=scene_blob_assign_mask,
                scene_blob_coop_scale=scene_blob_coop_scale,
                return_imprint3d_pred=return_imprint3d_pred,
                return_imprint3d_writes=False,
            )
            return v_pred, pred_3d

        n_tok = int(height) * int(width)
        if x_t.shape[1] != n_tok:
            raise ValueError(f"x_t tokens ({x_t.shape[1]}) != height*width ({n_tok})")
        if x_ref.shape != x_t.shape:
            raise ValueError(f"x_ref shape ({tuple(x_ref.shape)}) != x_t shape ({tuple(x_t.shape)})")

        B = x_t.shape[0]
        h_tgt = dit.patch_in(x_t)
        h_ref_raw = dit.patch_in(x_ref.to(dtype=x_t.dtype))
        t_emb = dit.time_embed(t)

        # Condition both frames with zero-born role embeddings, ref timestep mod, and 5D camera controller
        h_tgt, h_ref = self.edit_organ.encode_frames(
            h_tgt,
            h_ref_raw,
            t_emb,
            ref_active=ref_active,
            camera_vec=camera_vec,
            camera_active=camera_active,
            edit_scale=float(edit_scale),
        )

        eff_scene_scale = dit.scene_scale if scene_scale is None else float(scene_scale)
        eff_fusion_scale = eff_scene_scale if scene_fusion_scale is None else float(scene_fusion_scale)
        eff_cb_scale = dit.cond_bridge_scale if cond_bridge_scale is None else float(cond_bridge_scale)
        eff_i3d_scale = dit.imprint3d_scale if imprint3d_scale is None else float(imprint3d_scale)
        eff_coop_scale = dit.scene_blob_coop_scale if scene_blob_coop_scale is None else float(scene_blob_coop_scale)

        # Optional Core 3D Imprint (target layout / 3D blobs) + Scene-Blob causal bridge
        use_i3d = dit.has_imprint3d and (imprint3d_undertone is not None) and (eff_i3d_scale != 0.0)
        feat_3d: Optional[torch.Tensor] = None
        cond_t_i3d: Optional[torch.Tensor] = None
        sigma_gate_i3d: Optional[torch.Tensor] = None

        if use_i3d:
            eff_loose = dit.imprint3d_looseness if imprint3d_looseness is None else imprint3d_looseness
            feat_3d = dit.imprint3d_encoder(imprint3d_undertone, height, width, looseness=eff_loose)
            if feat_3d.shape[0] == 1 and B > 1:
                feat_3d = feat_3d.expand(B, -1, -1)

            if (
                dit.scene_blob_bridge is not None
                and scene_cond is not None
                and eff_scene_scale != 0.0
                and eff_coop_scale != 0.0
            ):
                feat_3d, scene_cond, scene_global, _ = dit.scene_blob_bridge(
                    feat_3d,
                    scene_cond,
                    gh=height,
                    gw=width,
                    token_cluster_map=imprint3d_token_cluster_map,
                    undertone_fallback=imprint3d_undertone,
                    scene_valid_mask=scene_valid_mask,
                    scene_global=scene_global,
                    blob_to_scene_mask=scene_blob_assign_mask,
                    active_mask=imprint3d_active_mask,
                    coop_scale=eff_coop_scale,
                    return_attn=False,
                )

            cond_t_i3d = t_emb
            if dit.imprint3d_looseness_embed is not None:
                l_emb = dit.imprint3d_looseness_embed(eff_loose, B, x_t.device)
                cond_t_i3d = t_emb.to(l_emb.dtype) + l_emb
            cfg3d = dit.imprint3d_config
            want_taper = (
                bool(cfg3d.use_looseness_taper)
                if (imprint3d_use_taper is None and cfg3d is not None)
                else bool(imprint3d_use_taper)
            )
            if want_taper and cfg3d is not None:
                sigma_gate_i3d = looseness_sigma_gate(
                    t,
                    eff_loose,
                    lo_base=cfg3d.taper_lo_base,
                    lo_slope=cfg3d.taper_lo_slope,
                    hi_base=cfg3d.taper_hi_base,
                    hi_slope=cfg3d.taper_hi_slope,
                    amp_min=float(getattr(cfg3d, "taper_amp_min", 0.70)),
                )
            if imprint3d_active_mask is not None:
                am = imprint3d_active_mask.to(device=x_t.device, dtype=torch.float32).reshape(B, 1, 1)
                sigma_gate_i3d = am if sigma_gate_i3d is None else (sigma_gate_i3d * am)

        if dit.cond_bridge is not None and cond is not None and eff_cb_scale != 0.0:
            cond = dit.cond_bridge(
                cond,
                cond_valid_mask=cond_valid_mask,
                scale=eff_cb_scale,
                scene_cond=scene_cond,
                scene_valid_mask=scene_valid_mask,
                scene_global=scene_global,
                scene_fusion_scale=eff_fusion_scale,
            )

        # Early 3D Imprint applies ONLY to target frame tokens `h_tgt`
        if use_i3d and "early" in dit.imprint3d_injectors:
            h_tgt = dit.imprint3d_injectors["early"](
                h_tgt,
                feat_3d,
                cond_time_emb=cond_t_i3d,
                sigma_gate=sigma_gate_i3d,
                scale=eff_i3d_scale,
                return_delta=False,
            )

        # Dual-frame sequence `[h_tgt (0..N-1); h_ref (N..2N-1)]`
        h = torch.cat((h_tgt, h_ref), dim=1)
        dual_rope_cs = self.dual_rope.cos_sin_dual(height, width, x_t.device)
        use_scene = (scene_cond is not None) and (eff_scene_scale != 0.0) and (len(dit.scene_conditioners) > 0)
        use_ckpt = self.training and dit.gradient_checkpointing
        ckpt_every = max(1, int(getattr(dit, "gradient_checkpointing_every", 1)))

        h_mid_for_3d: Optional[torch.Tensor] = None
        for idx, blk in enumerate(dit.blocks):
            sidx = str(idx)
            sc_mod = dit.scene_conditioners[sidx] if (use_scene and sidx in dit.scene_conditioners) else None
            if use_ckpt and (idx % ckpt_every == 0):
                def _run_blk(
                    h_in: torch.Tensor,
                    t_in: torch.Tensor,
                    c_in: Optional[torch.Tensor],
                    cvm_in: Optional[torch.Tensor],
                    sc_in: Optional[torch.Tensor],
                    svm_in: Optional[torch.Tensor],
                    sg_in: Optional[torch.Tensor],
                    rc_in: torch.Tensor,
                    rs_in: torch.Tensor,
                    _blk: nn.Module = blk,
                    _sc_mod: Optional[nn.Module] = sc_mod,
                ) -> torch.Tensor:
                    out_h, _ = _blk(
                        h_in,
                        t_in,
                        self.dual_rope,
                        height,
                        width,
                        cond=c_in,
                        cond_valid_mask=cvm_in,
                        find_enabled=find_enabled,
                        return_find_attn=False,
                        rope_cs=(rc_in, rs_in),
                    )
                    if _sc_mod is not None and sc_in is not None:
                        out_h = _sc_mod(
                            out_h,
                            scene_cond=sc_in,
                            scene_valid_mask=svm_in,
                            scene_global=sg_in,
                            t_emb=t_in,
                            scale=eff_scene_scale,
                        )
                    return out_h

                h = torch.utils.checkpoint.checkpoint(
                    _run_blk,
                    h,
                    t_emb,
                    cond,
                    cond_valid_mask,
                    scene_cond,
                    scene_valid_mask,
                    scene_global,
                    dual_rope_cs[0],
                    dual_rope_cs[1],
                    use_reentrant=False,
                )
            else:
                h, _ = blk(
                    h,
                    t_emb,
                    self.dual_rope,
                    height,
                    width,
                    cond=cond,
                    cond_valid_mask=cond_valid_mask,
                    find_enabled=find_enabled,
                    return_find_attn=False,
                    rope_cs=dual_rope_cs,
                )
                if sc_mod is not None:
                    h = sc_mod(
                        h,
                        scene_cond=scene_cond,
                        scene_valid_mask=scene_valid_mask,
                        scene_global=scene_global,
                        t_emb=t_emb,
                        scale=eff_scene_scale,
                    )

            # Capture target-half mid-layer spine BEFORE mid-layer 3D injection
            if idx == dit.imprint3d_mid_layer_idx and return_imprint3d_pred and dit.imprint3d_subpredictor is not None:
                h_mid_for_3d = h[:, :n_tok, :]

            # Mid / Late 3D Imprint applies strictly to target half `h[:, :n_tok]`
            if use_i3d and sidx in dit.imprint3d_injectors:
                h_t_upd = dit.imprint3d_injectors[sidx](
                    h[:, :n_tok, :],
                    feat_3d,
                    cond_time_emb=cond_t_i3d,
                    sigma_gate=sigma_gate_i3d,
                    scale=eff_i3d_scale,
                    return_delta=False,
                )
                h = torch.cat((h_t_upd, h[:, n_tok:, :]), dim=1)

        # Target-half fp32 final velocity readout (matches flow_dit.py pure-bf16/fp32 dtype guard)
        with fp32_guard(h.device):
            w_dt = dit.final_ada.weight.dtype
            hf = h[:, :n_tok, :].to(dtype=w_dt)
            tf = t_emb.to(dtype=w_dt)
            shift_f, scale_f = dit.final_ada(F.silu(tf)).chunk(2, dim=-1)
            hf = dit.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
            v_pred = dit.patch_out(hf.to(dtype=dit.patch_out.weight.dtype))

        pred_3d: Optional[Dict[str, torch.Tensor]] = None
        if return_imprint3d_pred and dit.imprint3d_subpredictor is not None and h_mid_for_3d is not None:
            pred_3d = dit.imprint3d_subpredictor(h_mid_for_3d, height, width)
        return v_pred, pred_3d

    def forward(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        return self.forward_edit(*args, **kwargs)


# --------------------------------------------------------------------------- Optimizer Routing & Checkpoint IO

def build_scene_edit_param_groups(
    model: DualFrameSceneEditDiT,
    *,
    trunk_lr: float = 5e-5,
    edit_organ_lr: float = 1.5e-4,
    imprint3d_lr: Optional[float] = None,
    scene_lr: Optional[float] = None,
    coop_lr: Optional[float] = None,
    muon_lr_ratio: float = 6.0,
    weight_decay: float = 0.01,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build Differential Muon + Adam param groups covering 100% of `DualFrameSceneEditDiT` params.

    - All pretrained `dit` parameters route via `build_core_imprint3d_param_groups` (interior trunk
      matrices on Muon with `weight_decay`, readouts/organs on Adam `wd=0`).
    - `edit_organ` interior square matrix (`ref_fc1`) routes to Muon (`wd=0`), while ALL zero-born
      output projections (`ref_fc2`, `ref_time_mod`, `cam_fc2`), tiny 5-scalar camera input embedder
      (`cam_fc1`), norms, biases, and frame role embeddings (`tgt_role_emb`, `ref_role_emb`,
      `null_ref_emb`) stay strictly on Adam with `weight_decay = 0.0`!
    """
    eff_i3d = trunk_lr if imprint3d_lr is None else float(imprint3d_lr)
    eff_sc = trunk_lr if scene_lr is None else float(scene_lr)
    eff_coop = trunk_lr if coop_lr is None else float(coop_lr)

    groups, stats = build_core_imprint3d_param_groups(
        model.dit,
        trunk_lr=float(trunk_lr),
        imprint3d_lr=eff_i3d,
        scene_lr=eff_sc,
        coop_lr=eff_coop,
        train_find_gain=True,
        muon_lr_ratio=float(muon_lr_ratio),
        weight_decay=float(weight_decay),
    )
    for g in groups:
        if not (g.get("muon", False) and str(g.get("name", "")).startswith("trunk")):
            g["weight_decay"] = 0.0

    # Route edit_organ params cleanly: interior square matrices -> Muon (wd=0); zero-born/embedder/1D -> Adam (wd=0)
    organ_muon: List[nn.Parameter] = []
    organ_adam: List[nn.Parameter] = []
    adam_markers = ("ref_fc2", "ref_time_mod", "cam_fc1", "cam_fc2", "role_emb", "null_ref_emb", "norm", "bias")
    for n, p in model.edit_organ.named_parameters():
        if not p.requires_grad:
            continue
        is_adam_only = (p.ndim < 2) or any(tok in n for tok in adam_markers)
        if is_adam_only:
            organ_adam.append(p)
        else:
            organ_muon.append(p)

    if organ_muon:
        groups.append({
            "name": "edit_organ_muon",
            "params": organ_muon,
            "lr": float(edit_organ_lr) * float(muon_lr_ratio),
            "muon": True,
            "weight_decay": 0.0,
        })
    if organ_adam:
        groups.append({
            "name": "edit_organ_adam",
            "params": organ_adam,
            "lr": float(edit_organ_lr),
            "muon": False,
            "weight_decay": 0.0,
        })

    routed_ids = {id(p) for g in groups for p in g["params"]}
    missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in routed_ids]
    if missing:
        raise RuntimeError(f"Unrouted trainable parameters in DualFrameSceneEditDiT: {missing[:10]}")

    stats["edit_organ_muon_params"] = sum(int(p.numel()) for p in organ_muon)
    stats["edit_organ_adam_params"] = sum(int(p.numel()) for p in organ_adam)
    return groups, stats


def save_scene_edit_checkpoint(
    model: DualFrameSceneEditDiT,
    path: Path,
    *,
    phema_shadows: Optional[Dict[str, torch.Tensor]] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Save `DualFrameSceneEditDiT` weights cleanly (`model.<dit_key>` + `edit_organ.<key>`)."""
    sd: Dict[str, torch.Tensor] = {}
    for k, v in model.dit.state_dict().items():
        shadow_k = f"dit.{k}"
        t_src = phema_shadows[shadow_k] if (phema_shadows is not None and shadow_k in phema_shadows) else (
            phema_shadows[k] if (phema_shadows is not None and k in phema_shadows) else v
        )
        sd[f"model.{k}"] = t_src.detach().cpu().contiguous()
    for k, v in model.edit_organ.state_dict().items():
        shadow_k = f"edit_organ.{k}"
        t_src = phema_shadows[shadow_k] if (phema_shadows is not None and shadow_k in phema_shadows) else v
        sd[f"edit_organ.{k}"] = t_src.detach().cpu().contiguous()
    meta = {"format": "pt", "architecture": "DualFrameSceneEditDiT"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.save_file(sd, str(path), metadata=meta)
    return path


def _resolve_ckpt_path(ckpt_spec: str, hf_token: Optional[str] = None) -> str:
    rs = str(ckpt_spec).strip()
    if "::" in rs and not Path(rs).is_file():
        from huggingface_hub import hf_hub_download
        repo_id, sub_path = rs.split("::", 1)
        rs = hf_hub_download(repo_id.strip(), sub_path.strip(), token=hf_token or None)
    return rs


def load_scene_edit_checkpoint(
    model: DualFrameSceneEditDiT,
    ckpt_spec: str,
    *,
    init_edit_organ_ckpt: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> str:
    """Load a bare `chicken-run-apache` checkpoint (zero-born warm-start), a full edit checkpoint,
    or a hybrid warm-start (`ckpt_spec` pristine T2I trunk + `init_edit_organ_ckpt` trained `edit_organ`)."""
    rs = _resolve_ckpt_path(ckpt_spec, hf_token=hf_token)
    raw = st.load_file(rs, device="cpu")

    dit_sd: Dict[str, torch.Tensor] = {}
    org_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.startswith("edit_organ."):
            org_sd[k[len("edit_organ."):]] = v
        elif k.startswith("model."):
            dit_sd[k[len("model."):]] = v
        elif k.startswith("dit."):
            dit_sd[k[len("dit."):]] = v
        else:
            dit_sd[k] = v

    missing, unexpected = model.dit.load_state_dict(dit_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"DiT load mismatch from {ckpt_spec}: missing={missing[:5]}, unexpected={unexpected[:5]}")

    if init_edit_organ_ckpt and str(init_edit_organ_ckpt).strip():
        org_rs = _resolve_ckpt_path(str(init_edit_organ_ckpt), hf_token=hf_token)
        org_raw = st.load_file(org_rs, device="cpu")
        ext_org = {k[len("edit_organ."):]: v for k, v in org_raw.items() if k.startswith("edit_organ.")}
        if not ext_org:
            raise RuntimeError(f"init_edit_organ_ckpt {init_edit_organ_ckpt!r} contains zero 'edit_organ.*' keys!")
        om, ou = model.edit_organ.load_state_dict(ext_org, strict=True)
        if om or ou:
            raise RuntimeError(
                f"edit_organ load mismatch from {init_edit_organ_ckpt}: missing={om[:5]}, unexpected={ou[:5]}"
            )
        return "hybrid_trunk_plus_edit_organ"

    if org_sd:
        om, ou = model.edit_organ.load_state_dict(org_sd, strict=True)
        if om or ou:
            raise RuntimeError(f"edit_organ load mismatch from {ckpt_spec}: missing={om[:5]}, unexpected={ou[:5]}")
        return "resumed_edit"
    return "warmstart_t2i_zero_born"


# --------------------------------------------------------------------------- Dual-Scale CFG Midpoint ODE Sampler

@torch.no_grad()
def sample_edit_midpoint_ode(
    model: DualFrameSceneEditDiT,
    *,
    lat_h: int,
    lat_w: int,
    cond: torch.Tensor,
    cmask: torch.Tensor,
    uncond: torch.Tensor,
    umask: torch.Tensor,
    z_src: Optional[torch.Tensor] = None,
    scene_cond: Optional[torch.Tensor] = None,
    scene_mask: Optional[torch.Tensor] = None,
    scene_global: Optional[torch.Tensor] = None,
    scene_scale: float = 1.0,
    camera_vec: Optional[torch.Tensor] = None,
    camera_active: Optional[torch.Tensor] = None,
    u_in: Optional[torch.Tensor] = None,
    looseness: Optional[torch.Tensor] = None,
    active_3d: Optional[torch.Tensor] = None,
    cm_l2: Optional[torch.Tensor] = None,
    steps: int = 28,
    cfg_text: float = 4.5,
    cfg_img: float = 1.6,
    flow_shift: float = 2.5,
    seed: int = 1234,
) -> torch.Tensor:
    """Midpoint RK2 Rectified Flow ODE sampler supporting Dual-Scale CFG (`cfg_img`, `cfg_text`) & T2I."""
    dev = cond.device
    B = int(cond.shape[0])
    gh, gw = int(lat_h) // 2, int(lat_w) // 2
    g = torch.Generator(device=dev).manual_seed(int(seed))
    x = torch.randn((B, 32, int(lat_h), int(lat_w)), generator=g, device=dev, dtype=torch.float32)

    u_sched = torch.linspace(1.0, 0.0, int(steps) + 1, device=dev, dtype=torch.float32)
    sh = float(flow_shift)
    ts = (sh * u_sched) / (1.0 + (sh - 1.0) * u_sched)

    has_ref = z_src is not None
    x_ref_tok: Optional[torch.Tensor] = None
    x_ref_zero: Optional[torch.Tensor] = None
    ones_b = torch.ones((B,), device=dev, dtype=torch.float32)
    zeros_b = torch.zeros((B,), device=dev, dtype=torch.float32)
    if has_ref:
        x_ref_tok, _, _ = _patchify_4d(z_src.to(device=dev, dtype=torch.float32), 2)
        x_ref_zero = torch.zeros_like(x_ref_tok)

    # Ensure uncond matches B
    u_c = uncond.expand(B, -1, -1) if uncond.shape[0] == 1 else uncond
    u_m = umask.expand(B, -1) if umask.shape[0] == 1 else umask
    use_ac = dev.type == "cuda"

    def _vel(x_cur: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
        xt_tok, _, _ = _patchify_4d(x_cur, 2)
        t_b = t_val.expand(B)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            if not has_ref:
                vc_tok, _ = model.forward_edit(
                    xt_tok, t_b, gh, gw,
                    x_ref=None,
                    cond=cond, cond_valid_mask=cmask,
                    scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
                    scene_scale=scene_scale,
                    imprint3d_undertone=u_in, imprint3d_looseness=looseness,
                    imprint3d_active_mask=active_3d, imprint3d_token_cluster_map=cm_l2,
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                if float(cfg_text) <= 1.0:
                    return vc
                vu_tok, _ = model.forward_edit(
                    xt_tok, t_b, gh, gw,
                    x_ref=None,
                    cond=u_c, cond_valid_mask=u_m,
                    scene_cond=None, scene_scale=0.0,
                    imprint3d_undertone=None, imprint3d_scale=0.0,
                )
                vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=32, patch_size=2)
                return vu + float(cfg_text) * (vc - vu)

            # Edit Mode: Dual-Scale CFG = v_uncond + cfg_img*(v_img - v_uncond) + cfg_text*(v_full - v_img)
            vf_tok, _ = model.forward_edit(
                xt_tok, t_b, gh, gw,
                x_ref=x_ref_tok, ref_active=ones_b,
                camera_vec=camera_vec, camera_active=camera_active,
                cond=cond, cond_valid_mask=cmask,
                scene_cond=scene_cond, scene_valid_mask=scene_mask, scene_global=scene_global,
                scene_scale=scene_scale,
                imprint3d_undertone=u_in, imprint3d_looseness=looseness,
                imprint3d_active_mask=active_3d, imprint3d_token_cluster_map=cm_l2,
            )
            v_full = _unpatchify_4d(vf_tok.float(), gh, gw, channels=32, patch_size=2)
            if float(cfg_text) <= 1.0 and float(cfg_img) <= 1.0:
                return v_full

            vi_tok, _ = model.forward_edit(
                xt_tok, t_b, gh, gw,
                x_ref=x_ref_tok, ref_active=ones_b,
                camera_vec=None, camera_active=None,
                cond=u_c, cond_valid_mask=u_m,
                scene_cond=None, scene_scale=0.0,
                imprint3d_undertone=None, imprint3d_scale=0.0,
            )
            v_img = _unpatchify_4d(vi_tok.float(), gh, gw, channels=32, patch_size=2)

            if float(cfg_img) == 1.0:
                return v_img + float(cfg_text) * (v_full - v_img)

            vu_tok, _ = model.forward_edit(
                xt_tok, t_b, gh, gw,
                x_ref=x_ref_zero, ref_active=zeros_b,
                camera_vec=None, camera_active=None,
                cond=u_c, cond_valid_mask=u_m,
                scene_cond=None, scene_scale=0.0,
                imprint3d_undertone=None, imprint3d_scale=0.0,
            )
            v_uncond = _unpatchify_4d(vu_tok.float(), gh, gw, channels=32, patch_size=2)
            return v_uncond + float(cfg_img) * (v_img - v_uncond) + float(cfg_text) * (v_full - v_img)

    for i in range(int(steps)):
        t0, t1 = ts[i], ts[i + 1]
        dt_step = t1 - t0
        v0 = _vel(x, t0)
        x_mid = x + 0.5 * dt_step * v0
        v_mid = _vel(x_mid, 0.5 * (t0 + t1))
        x = x + dt_step * v_mid
    return x
