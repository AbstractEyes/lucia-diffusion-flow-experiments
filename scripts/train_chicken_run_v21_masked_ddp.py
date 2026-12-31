#!/usr/bin/env python3
"""Phase 2 & Phase 3 Direct Regularized Masked Finetune DDP Trainer for `chicken-run-v2.1` (1024px Native).

Upgrades `AbstractPowered/lucia-diffusion-chicken-run-v2-1024-polished` in place via direct
regularized masked velocity finetuning (NO edit-model A->B detour needed!) with 5 key upgrades:
  1. Strictly `patch_mask_ratio = 0.0` (100% full 4,096-token native 1024px visibility on EVERY step!)
     so global 2-arm/2-leg pose topology, hands, and left/right multi-entity boundaries are always seen whole.
  2. 50/50 Dual-Regime Low-`t` Sampling:
     - 50% `t ~ Uniform(0.005, 0.45)` (where fingers, irises, scars, vitiligo edges & OCR strokes form!)
     - 50% shifted `logit_normal(flow_shift=3.0)` (preserving global composition, pose & lighting!)
  3. Dual-Aligned 4,096-Token Masked Loss (`compute_v21_masked_flow_loss`):
     - `w_t = 1.0` spatial-weighted velocity MSE (`spatial_weight` mean-normalized to `1.0` from
       `ResolutionPotentialArbitrator`: `M_hand=4.0x`, `M_niche_ocr=3.0x`, `M_limbs_body=2.5x`,
       `M_face_skin=2.5x`, `M_contact_halo=2.5x`)
     - `(1 - t)^2`-weighted 2D spatial-gradient sharpness loss inside high-detail regions
     - Frozen-Teacher Preservation Anchor (`v2-1024-polished` `pHEMA g=8` in BF16, 1.41 GB VRAM!):
         * `0.0` inside weakness union on augmented rows (100% free to overwrite melted hands & extra limbs!)
         * `lambda_bg = 0.10` outside weakness union on augmented rows
         * `lambda_replay = 0.15` full-frame on the 30% Core v2 Preservation Replay stream!
  4. `SceneBlobBridge` Per-Entity Routing:
     - Feeds segmented `entity_cluster_map` (`1..8` left-to-right instances) into `imprint3d_token_cluster_map`
       on multi-entity rows + keeps blind 3D spine loss (`w_3d = 0.03`).
  5. Distributed Conditioning Mixture (`V21_CONDITIONING_REGIMES` x `Arm R1`) + Dynamic Phase 3 Leaf Reweighting
     (`--leaf-weight-json`) + Public Single-Hub Logging (`AbstractPhil/lucia-diffusion-chicken-run-v2/stages/<run_tag>/`)!
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    PostHocEMA,
    compute_subpredictor_3d_loss,
)
from lucia_flow_exp.chicken_run.core_v2_store import (  # noqa: E402
    CORE_V2_PRODUCTION_MIX,
    CoreV2WindowedStore,
    move_v2_microbatch_to_device,
)
from lucia_flow_exp.chicken_run.v21_trait_store import V21TraitWindowedStore  # noqa: E402
from lucia_flow_exp.chicken_run.svd_oplora import (  # noqa: E402
    VALID_MUON_BACKENDS,
    VALID_OPLORA_SCOPES,
    DifferentialSVDMuonAdamOptimizer,
    attach_oplora_to_dit,
    build_oplora_param_groups,
    extract_merged_phema_state_dict,
    extract_oplora_adapter_state_dict,
    measure_dit_weight_diagnostics,
    measure_oplora_diagnostics,
    parse_oplora_adapter_specs,
)
from lucia_flow_exp.chicken_run.sigma_oplora import (  # noqa: E402
    attach_sigma_oplora_to_dit,
    build_sigma_oplora_param_groups,
    extract_sigma_oplora_adapter_state_dict,
    measure_sigma_oplora_diagnostics,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
import hashlib  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import train_chicken_run_apache_ddp as td  # noqa: E402
import train_chicken_run_v2_ddp as v2t  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- Dual-Aligned Regularized Masked Flow Loss

def compute_v21_masked_flow_loss(
    v_pred_tok: torch.Tensor,
    v_tgt_tok: torch.Tensor,
    t: torch.Tensor,
    gh: int,
    gw: int,
    *,
    spatial_weight: torch.Tensor,
    v_teacher_tok: Optional[torch.Tensor] = None,
    teacher_anchor_mask: Optional[torch.Tensor] = None,
    channels: int = 32,
    patch_size: int = 2,
    x0_weight: float = 0.0,
    grad_weight: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict fp32 v2.1 masked velocity + optional x0_weight + (1-t)^2 spatial-gradient sharpness + frozen-teacher preservation anchor."""
    vp = v_pred_tok.float()
    vt = v_tgt_tok.float()
    sw = spatial_weight.float()  # [B, gh*gw, 1], mean-normalized to 1.0

    # 1) Velocity MSE with optional x0_weight (1 + x0_w * t^2) so low-t stays >= 1.0x while high-t stabilizes layout/pose
    if float(x0_weight) > 0.0:
        w_t = (1.0 + float(x0_weight) * (t.float() * t.float()))[:, None, None]
        l_vel = ((vp - vt).pow(2) * (sw * w_t)).mean()
    else:
        l_vel = ((vp - vt).pow(2) * sw).mean()

    # 2) (1 - t)^2 weighted 2D spatial-gradient sharpness (crystallizes fingers, irises, scars, OCR strokes at low t!)
    if grad_weight > 0.0 and int(vp.shape[1]) == int(gh * gw):
        vp_4d = _unpatchify_4d(vp, gh, gw, channels=channels, patch_size=patch_size)
        vt_4d = _unpatchify_4d(vt, gh, gw, channels=channels, patch_size=patch_size)
        # Upsample patch spatial weight [B, 1, gh, gw] -> [B, 1, gh*p, gw*p]
        sw_lat = (
            sw.transpose(1, 2)
            .reshape(vp.shape[0], 1, gh, gw)
            .repeat_interleave(patch_size, dim=2)
            .repeat_interleave(patch_size, dim=3)
        )
        low_t_w = (1.0 - t.float().clamp(0.0, 1.0)).pow(2)[:, None, None, None]
        w_grad = sw_lat * low_t_w
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2)
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2)
        l_grad = 0.5 * ((dx * w_grad[:, :, :, 1:]).mean() + (dy * w_grad[:, :, 1:, :]).mean())
    else:
        l_grad = l_vel.new_zeros(())

    # 3) Frozen-Teacher Preservation Anchor (0.0 inside weakness union, lambda_bg outside, lambda_replay on Core v2 replay!)
    if v_teacher_tok is not None and teacher_anchor_mask is not None:
        tm = teacher_anchor_mask.float()
        if bool((tm > 0.0).any().item()):
            l_anchor = ((vp - v_teacher_tok.float()).pow(2) * tm).mean()
        else:
            l_anchor = l_vel.new_zeros(())
    else:
        l_anchor = l_vel.new_zeros(())

    total = l_vel + float(grad_weight) * l_grad + l_anchor
    return total, l_vel, l_grad, l_anchor


def _verify_safetensors_quick(path: Path) -> Tuple[int, Dict[str, str]]:
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        assert len(keys) > 100, f"too few keys ({len(keys)}) in {path}"
        for k in (keys[0], keys[len(keys) // 2], keys[-1]):
            t_chk = f.get_tensor(k)
            assert torch.isfinite(t_chk).all(), f"non-finite tensor {k} in {path}"
    return len(keys), meta


def _save_v21_checkpoint_nvme_first(
    dit: Any,
    phema: Optional[PostHocEMA],
    dst_path: Path,
    *,
    gamma: float = 8.0,
    metadata: Optional[Dict[str, str]] = None,
    nvme_dir: Optional[Path] = None,
    hf_tok: str = "",
    hf_repo: str = "",
    hf_path_in_repo: str = "",
    keep_local_nvme: bool = False,
) -> Tuple[Path, Dict[str, Any], Dict[str, torch.Tensor]]:
    """Write clean merged checkpoint to local NVMe first, verify safetensors, upload to HF, then mirror to /workspace.

    Handles both full-trunk DiT and OPLoRA-wrapped DiT cleanly (exact fp64 merge -> 674-key AutoModel schema).
    Returns `(verified_path, merge_diagnostics, merged_sd_cpu)`.
    """
    import shutil
    from safetensors.torch import save_file

    local_dir = Path(nvme_dir) if nvme_dir is not None else dst_path.parent
    local_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt = local_dir / dst_path.name

    merged_sd, merge_diag = extract_merged_phema_state_dict(dit, phema, gamma=gamma, prefix="model.")
    meta_out = {str(k): str(v) for k, v in (metadata or {}).items()}
    if merge_diag.get("merged_oplora_layers", 0) > 0:
        meta_out["oplora_merged_layers"] = str(merge_diag["merged_oplora_layers"])
        meta_out["oplora_max_leak"] = f"{merge_diag['merged_max_subspace_leak']:.3e}"
    tmp_local = local_ckpt.with_suffix(local_ckpt.suffix + f".tmp.{os.getpid()}")
    save_file(merged_sd, str(tmp_local), metadata=meta_out)
    os.replace(tmp_local, local_ckpt)

    n_keys, _ = _verify_safetensors_quick(local_ckpt)
    print(f"  [NVME-CKPT] Verified {local_ckpt} ({n_keys} keys, {local_ckpt.stat().st_size / 1e9:.2f} GB, merge={merge_diag})", flush=True)

    uploaded_hf = False
    if hf_tok and hf_repo and hf_path_in_repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_tok)
            api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(local_ckpt),
                path_in_repo=hf_path_in_repo,
                repo_id=hf_repo,
                repo_type="model",
            )
            uploaded_hf = True
            print(f"  [HF-CKPT] Uploaded {local_ckpt.name} -> {hf_repo}/{hf_path_in_repo}", flush=True)
        except Exception as exc:
            print(f"  [HF-CKPT WARN] Failed uploading {local_ckpt.name}: {exc}", flush=True)

    final_ret = local_ckpt
    if local_ckpt.resolve() != dst_path.resolve():
        try:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_path.with_suffix(dst_path.suffix + f".cp.{os.getpid()}")
            shutil.copyfile(local_ckpt, tmp_dst)
            os.replace(tmp_dst, dst_path)
            print(f"  [WS-CKPT] Mirrored {local_ckpt.name} -> {dst_path}", flush=True)
            if not keep_local_nvme:
                final_ret = dst_path
                if uploaded_hf:
                    local_ckpt.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  [WS-CKPT WARN] Mirror to {dst_path} failed (safe on NVMe/HF): {exc}", flush=True)
            final_ret = local_ckpt
    return final_ret, merge_diag, merged_sd


def _save_oplora_adapter_nvme_first(
    dit: Any,
    phema: Optional[PostHocEMA],
    dst_path: Path,
    *,
    gamma: float = 8.0,
    dtype: torch.dtype = torch.float32,
    parent_ckpt: str = "",
    parent_ckpt_sha256: str = "",
    metadata: Optional[Dict[str, str]] = None,
    nvme_dir: Optional[Path] = None,
    hf_tok: str = "",
    hf_repo: str = "",
    hf_path_in_repo: str = "",
    keep_local_nvme: bool = False,
    is_sigma_oplora: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Write standalone pre-projected OP-LoRA or 3-band Sigma OP-LoRA adapter to NVMe,
    verify safetensors, upload to HF, and mirror to /workspace without duplicating base weights.
    """
    import shutil
    from safetensors.torch import save_file

    local_dir = Path(nvme_dir) if nvme_dir is not None else dst_path.parent
    local_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt = local_dir / dst_path.name

    if is_sigma_oplora:
        adapter_sd, meta_out, diag = extract_sigma_oplora_adapter_state_dict(
            dit,
            phema,
            gamma=gamma,
            dtype=dtype,
            parent_ckpt=parent_ckpt,
            parent_ckpt_sha256=parent_ckpt_sha256,
            extra_metadata=metadata,
        )
    else:
        adapter_sd, meta_out, diag = extract_oplora_adapter_state_dict(
            dit,
            phema,
            gamma=gamma,
            dtype=dtype,
            parent_ckpt=parent_ckpt,
            parent_ckpt_sha256=parent_ckpt_sha256,
            extra_metadata=metadata,
        )
    tmp_local = local_ckpt.with_suffix(local_ckpt.suffix + f".tmp.{os.getpid()}")
    save_file(adapter_sd, str(tmp_local), metadata=meta_out)
    os.replace(tmp_local, local_ckpt)

    n_keys, _ = _verify_safetensors_quick(local_ckpt)
    mb = local_ckpt.stat().st_size / 1e6
    if is_sigma_oplora:
        print(
            f"  [NVME-SIGMA-LORA] Verified {local_ckpt} ({n_keys} keys, {mb:.1f} MB, "
            f"j/l/r_leak={diag['max_joint_leak']:.2e}/{diag['max_left_leak']:.2e}/{diag['max_right_leak']:.2e}, "
            f"rel_dw={diag['mean_rel_dw_by_band']})",
            flush=True,
        )
    else:
        print(
            f"  [NVME-LORA] Verified {local_ckpt} ({n_keys} keys, {mb:.1f} MB, "
            f"leak={diag['max_subspace_leak']:.2e}, rel_dw={diag['mean_rel_dw_norm']})",
            flush=True,
        )

    uploaded_hf = False
    if hf_tok and hf_repo and hf_path_in_repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_tok)
            api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(local_ckpt),
                path_in_repo=hf_path_in_repo,
                repo_id=hf_repo,
                repo_type="model",
            )
            uploaded_hf = True
            print(f"  [HF-LORA] Uploaded {local_ckpt.name} -> {hf_repo}/{hf_path_in_repo}", flush=True)
        except Exception as exc:
            print(f"  [HF-LORA WARN] Failed uploading {local_ckpt.name}: {exc}", flush=True)

    final_ret = local_ckpt
    if local_ckpt.resolve() != dst_path.resolve():
        try:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_path.with_suffix(dst_path.suffix + f".cp.{os.getpid()}")
            shutil.copyfile(local_ckpt, tmp_dst)
            os.replace(tmp_dst, dst_path)
            print(f"  [WS-LORA] Mirrored {local_ckpt.name} -> {dst_path}", flush=True)
            if not keep_local_nvme:
                final_ret = dst_path
                if uploaded_hf:
                    local_ckpt.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  [WS-LORA WARN] Mirror to {dst_path} failed (safe on NVMe/HF): {exc}", flush=True)
            final_ret = local_ckpt
    return final_ret, diag


def sample_dual_regime_timesteps(
    batch_size: int,
    *,
    flow_shift: float,
    low_t_frac: float,
    low_t_min: float,
    low_t_max: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """50/50 Dual-Regime Low-t sampling: half Uniform(low_t_min, low_t_max) + half shifted logit-normal."""
    n_low = int(round(batch_size * float(low_t_frac)))
    n_low = max(0, min(batch_size, n_low))
    n_std = batch_size - n_low
    parts: List[torch.Tensor] = []
    if n_low > 0:
        t_low = torch.rand((n_low,), generator=generator, device=device, dtype=torch.float32)
        t_low = float(low_t_min) + (float(low_t_max) - float(low_t_min)) * t_low
        parts.append(t_low)
    if n_std > 0:
        u_t = torch.sigmoid(torch.randn((n_std,), generator=generator, device=device, dtype=torch.float32)).clamp(0.015, 0.985)
        t_std = (float(flow_shift) * u_t) / (1.0 + (float(flow_shift) - 1.0) * u_t)
        parts.append(t_std)
    t_all = torch.cat(parts, dim=0)
    if n_low > 0 and n_std > 0:
        perm = torch.randperm(batch_size, generator=generator, device=device)
        t_all = t_all[perm]
    return t_all


def _move_v21_batch_to_device(batch: Dict[str, Any], device: torch.device, *, replay_teacher_weight: float) -> Dict[str, Any]:
    out = move_v2_microbatch_to_device(batch, device)
    x0 = out["x0"]
    B, _, lat_h, lat_w = x0.shape
    gh, gw = lat_h // 2, lat_w // 2
    if "spatial_weight" in batch:
        out["spatial_weight"] = batch["spatial_weight"].to(device, non_blocking=True)
        out["teacher_anchor_mask"] = batch["teacher_anchor_mask"].to(device, non_blocking=True)
    else:
        # Core v2 Preservation Replay batch: uniform 1.0 spatial weight + full-frame replay teacher anchor!
        out["spatial_weight"] = torch.ones((B, gh * gw, 1), device=device, dtype=torch.float32)
        out["teacher_anchor_mask"] = torch.full((B, gh * gw, 1), float(replay_teacher_weight), device=device, dtype=torch.float32)
    return out


def _apply_scenedoc_sidecar_warmstart(
    dit: Any,
    sidecar_path: str,
    *,
    expected_parent_sha256: str = "",
) -> Dict[str, Any]:
    """Load a verified `geofractal_scenedoc_sidecar_v1` safetensors sidecar onto `dit` before OP-LoRA/finetune."""
    from safetensors import safe_open
    sp = Path(sidecar_path)
    if not sp.is_file():
        raise FileNotFoundError(f"--warmstart-scenedoc-sidecar not found: {sp}")
    sc_sha = _sha256_file(sp)
    sd_cur = dict(dit.named_parameters())
    applied = 0
    with safe_open(str(sp), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        declared_parent = str(meta.get("parent_ckpt_sha256") or "").strip().lower()
        exp_parent = str(expected_parent_sha256 or "").strip().lower()
        if exp_parent and declared_parent and declared_parent != exp_parent:
            raise ValueError(
                f"SceneDoc sidecar parent_ckpt_sha256 mismatch: {declared_parent[:16]} != {exp_parent[:16]}"
            )
        for raw_k in f.keys():
            k = raw_k[len("model."):] if raw_k.startswith("model.") else raw_k
            if k not in sd_cur:
                raise KeyError(f"SceneDoc sidecar key {k!r} not found in UnifiedFlowDiT")
            t_in = f.get_tensor(raw_k)
            p = sd_cur[k]
            if tuple(t_in.shape) != tuple(p.shape):
                raise ValueError(f"SceneDoc sidecar shape mismatch on {k}: {tuple(t_in.shape)} vs {tuple(p.shape)}")
            p.data.copy_(t_in.to(device=p.device, dtype=p.dtype))
            applied += 1
    return {"path": str(sp), "sha256": sc_sha, "applied_tensors": applied, "parent_ckpt_sha256": declared_parent}


def _promote_scenedoc_readouts_to_muon(
    dit: Any,
    groups: List[Dict[str, Any]],
    *,
    lr: float,
    muon_lr_ratio: float,
) -> Tuple[List[Dict[str, Any]], int]:
    """Promote 2D SceneDoc residual write-backs (`global_ada`, `xattn.out_proj`, `scene_fusers.out_proj`)
    from Adam into NorMuon at `0.5 * lr * muon_lr_ratio` (`wd = 0.0`) to prevent SceneDoc spectral collapse."""
    target_ids: set[int] = set()
    target_params: List[torch.nn.Parameter] = []
    for name, p in dit.named_parameters():
        if not p.requires_grad or p.ndim != 2:
            continue
        low = name.lower()
        is_sc_readout = (
            (low.startswith("scene_conditioners.") and (low.endswith(".global_ada.weight") or low.endswith(".out_proj.weight")))
            or ("scene_fusers." in low and low.endswith(".out_proj.weight"))
        )
        if is_sc_readout:
            target_ids.add(id(p))
            target_params.append(p)
    if not target_params:
        return groups, 0
    new_groups: List[Dict[str, Any]] = []
    for g in groups:
        kept = [p for p in g["params"] if id(p) not in target_ids]
        if kept:
            ng = dict(g)
            ng["params"] = kept
            new_groups.append(ng)
    new_groups.append({
        "name": "scene_readout_muon",
        "params": target_params,
        "lr": 0.5 * float(lr) * float(muon_lr_ratio),
        "weight_decay": 0.0,
        "muon": True,
    })
    return new_groups, len(target_params)


# --------------------------------------------------------------------------- Main Phase 2 / Phase 3 DDP Trainer

def run_v21_masked_finetune(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> int:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    run_tag = str(args.run_tag).strip()
    final_g8 = out_dir / f"chicken_run_v21_{args.arch}_{run_tag}_phema_g8.safetensors"
    final_g16 = out_dir / f"chicken_run_v21_{args.arch}_{run_tag}_phema_g16.safetensors"
    final_adapter_g8 = out_dir / f"chicken_run_v21_{args.arch}_{run_tag}_oplora_adapter_g8.safetensors"
    final_adapter_g16 = out_dir / f"chicken_run_v21_{args.arch}_{run_tag}_oplora_adapter_g16.safetensors"

    st_j = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
    mean_32 = torch.tensor(st_j.get("mean_32") or st_j["mean"], dtype=torch.float32)
    std_32 = torch.tensor(st_j.get("std_32") or st_j["std"], dtype=torch.float32)

    saved_g8_for_eval: Optional[Path] = None
    saved_adapter_g8_for_eval: Optional[Path] = None
    if args.mode in ("all", "train"):
        # Verify parent checkpoint SHA-256 identity when local file (per bmo d6e7d8f)
        resume_sha = ""
        resume_p = Path(args.resume_ckpt)
        if resume_p.is_file():
            resume_sha = _sha256_file(resume_p)
            if str(args.expected_resume_sha256 or "").strip():
                exp_sha = str(args.expected_resume_sha256).strip().lower()
                if resume_sha.lower() != exp_sha:
                    raise RuntimeError(f"Parent checkpoint SHA-256 mismatch: got {resume_sha}, expected {exp_sha}")

        # 1) Build trainable student DiT warm-started from v2-1024-polished (or R1/R3!)
        dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
        dit.scene_encoder.enable_reasoning_strength()
        dit.scene_encoder.to(device)
        if rank == 0:
            print(f"[V2.1 INIT] Student warm-start: {args.resume_ckpt} (sha256={resume_sha[:16] or 'remote'})", flush=True)
        td.load_resume_weights(dit, args.resume_ckpt, hf_token=hf_tok or None)

        scenedoc_ws_info: Dict[str, Any] = {}
        ws_sc_path = str(getattr(args, "warmstart_scenedoc_sidecar", "") or "").strip()
        if ws_sc_path:
            scenedoc_ws_info = _apply_scenedoc_sidecar_warmstart(
                dit, ws_sc_path, expected_parent_sha256=resume_sha,
            )
            if rank == 0:
                print(
                    f"[V2.1 SCENEDOC-WS] Loaded verified SceneDoc NorMuon sidecar {ws_sc_path} "
                    f"({scenedoc_ws_info['applied_tensors']} tensors, sha256={scenedoc_ws_info['sha256'][:16]})",
                    flush=True,
                )

        for p in dit.parameters():
            p.requires_grad_(True)

        # Snapshot CPU reference state_dict on rank 0 for exact relative Delta-W diagnostics
        base_ref_sd: Optional[Dict[str, torch.Tensor]] = None
        if rank == 0:
            base_ref_sd = {
                f"model.{k}": v.detach().cpu().clone()
                for k, v in dit.state_dict().items()
                if v.ndim == 2 and ("blocks." in k or "scene_conditioners." in k)
            }

        oplora_stats: Dict[str, Any] = {}
        sigma_ranks_raw = str(getattr(args, "sigma_oplora_ranks", "") or "").strip()
        use_sigma_oplora = bool(sigma_ranks_raw)
        use_oplora = use_sigma_oplora or (int(args.oplora_rank) > 0)
        energy_cfg: Any = float(args.oplora_energy_threshold)
        if str(getattr(args, "oplora_energy_map", "") or "").strip():
            energy_cfg = {str(k): float(v) for k, v in json.loads(str(args.oplora_energy_map)).items()}
        init_seed_opt = int(args.oplora_init_seed) if int(getattr(args, "oplora_init_seed", -1)) >= 0 else None

        if use_sigma_oplora:
            t_op0 = time.monotonic()
            s_ranks = tuple(int(x) for x in sigma_ranks_raw.split(","))
            if len(s_ranks) != 3:
                raise ValueError(f"--sigma-oplora-ranks expects 3 ints (low,mid,high), got {s_ranks}")
            s_edges = tuple(float(x) for x in str(args.sigma_oplora_edges).split(","))
            if len(s_edges) != 2:
                raise ValueError(f"--sigma-oplora-edges expects 2 floats (e1,e2), got {s_edges}")
            grp_ranks = None
            if str(getattr(args, "sigma_oplora_group_ranks", "") or "").strip():
                grp_ranks = {
                    str(k): tuple(int(x) for x in v)
                    for k, v in json.loads(str(args.sigma_oplora_group_ranks)).items()
                }
            _sigma_ctx, oplora_stats, _, _sigma_handles = attach_sigma_oplora_to_dit(
                dit,
                band_ranks=(s_ranks[0], s_ranks[1], s_ranks[2]),
                band_edges=(s_edges[0], s_edges[1]),
                xfade=float(args.sigma_oplora_xfade),
                energy_threshold=energy_cfg,
                target_scope=str(args.oplora_scope),
                per_group_band_ranks=grp_ranks,
                init_seed=init_seed_opt,
            )
            if rank == 0:
                print(
                    f"[V2.1 SIGMA-OPLORA] Attached in {time.monotonic()-t_op0:.1f}s: {oplora_stats}",
                    flush=True,
                )
        elif use_oplora:
            t_op0 = time.monotonic()
            oplora_stats, _ = attach_oplora_to_dit(
                dit,
                rank=int(args.oplora_rank),
                alpha=float(args.oplora_alpha),
                energy_threshold=energy_cfg,
                target_scope=str(args.oplora_scope),
                init_seed=init_seed_opt,
                fast_bf16_act=bool(getattr(args, "oplora_fast_bf16_act", True)),
                polar_a=bool(getattr(args, "oplora_polar_a", False)),
            )
            if rank == 0:
                print(
                    f"[V2.1 OPLORA] Attached in {time.monotonic()-t_op0:.1f}s: {oplora_stats}",
                    flush=True,
                )

        if dist.is_initialized():
            for p in dit.parameters():
                dist.broadcast(p.data, src=0)
            # Also broadcast registered buffers (including OPLoRA U_k / V_k SVD projectors) so all ranks are bit-identical!
            for b in dit.buffers():
                if b.is_floating_point() or b.dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
                    dist.broadcast(b.data, src=0)
            dist.barrier()

        # 2) Build Frozen BF16 Teacher Anchor (only when bg or replay teacher weight > 0!)
        teacher_ckpt = str(args.teacher_ckpt or "").strip() or args.resume_ckpt
        teacher_dit = None
        if float(args.bg_teacher_weight) > 0.0 or float(args.replay_teacher_weight) > 0.0:
            teacher_dit = td.build_chicken_run_dit(args.arch, flow_shift=float(args.flow_shift), fast_sdpa=True, device=device)
            teacher_dit.scene_encoder.enable_reasoning_strength()
            teacher_dit.scene_encoder.to(device)
            td.load_resume_weights(teacher_dit, teacher_ckpt, hf_token=hf_tok or None)
            if ws_sc_path and teacher_ckpt == args.resume_ckpt:
                _apply_scenedoc_sidecar_warmstart(teacher_dit, ws_sc_path, expected_parent_sha256=resume_sha)
            teacher_dit.to(device=device, dtype=torch.bfloat16).eval()
            for p in teacher_dit.parameters():
                p.requires_grad_(False)
            if rank == 0:
                print(f"[V2.1 ANCHOR] Frozen BF16 teacher loaded from {teacher_ckpt} (bg={args.bg_teacher_weight}, replay={args.replay_teacher_weight})", flush=True)

        # 3) Optimizer (SVD/Polar/NorMuon + Adam, with audited OPLoRA+NorMuon-A, Polar-SNR beta-annealing & Triton-SAMuon-16)
        oplora_use_normuon_a = bool(getattr(args, "oplora_use_normuon_a", False))
        promoted_scenedoc_readouts = 0
        if use_sigma_oplora:
            b_lr_m = tuple(float(x) for x in str(args.sigma_oplora_band_lr_mults).split(","))
            if len(b_lr_m) != 3:
                raise ValueError(f"--sigma-oplora-band-lr-mults expects 3 floats, got {b_lr_m}")
            grp_lr_m = None
            if str(getattr(args, "sigma_oplora_group_lr_mults", "") or "").strip():
                grp_lr_m = {str(k): float(v) for k, v in json.loads(str(args.sigma_oplora_group_lr_mults)).items()}
            groups = build_sigma_oplora_param_groups(
                dit,
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                band_lr_mults=(b_lr_m[0], b_lr_m[1], b_lr_m[2]),
                per_group_lr_mults=grp_lr_m,
                use_normuon_a=oplora_use_normuon_a,
                muon_lr_ratio=float(args.muon_lr_ratio),
            )
        elif use_oplora:
            groups = build_oplora_param_groups(
                dit,
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                use_normuon_a=oplora_use_normuon_a,
                muon_lr_ratio=float(args.muon_lr_ratio),
            )
        else:
            groups, _ = v2t.build_v2_param_groups(
                dit,
                lr=float(args.lr),
                muon_lr_ratio=float(args.muon_lr_ratio),
                toggle_lr_mult=float(args.toggle_lr_mult),
                weight_decay=float(args.weight_decay),
            )
            if bool(getattr(args, "scenedoc_normuon_routing", True)):
                groups, promoted_scenedoc_readouts = _promote_scenedoc_readouts_to_muon(
                    dit, groups, lr=float(args.lr), muon_lr_ratio=float(args.muon_lr_ratio),
                )
        all_params = [p for p in dit.parameters() if p.requires_grad]
        grad_sync: Any = (
            td.AsyncBucketedGradSync(all_params, dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
            if (str(args.grad_sync_mode) == "overlap" and dist.is_initialized() and not use_oplora)
            else td.FlatFp32GradSync(all_params, device=device, sync_dtype="fp32")
        )
        b_ann_s = getattr(args, "muon_beta_anneal_start", None)
        b_ann_e = getattr(args, "muon_beta_anneal_end", None)
        opt = DifferentialSVDMuonAdamOptimizer(
            groups,
            muon_backend=str(args.muon_backend),
            polar_lower_bound=float(args.polar_lower_bound),
            notch_c2=float(args.notch_c2),
            notch_c4=float(args.notch_c4),
            normuon_beta2=float(getattr(args, "normuon_beta2", 0.95)),
            beta_anneal_start=b_ann_s,
            beta_anneal_end=b_ann_e,
            beta_anneal_start_frac=float(getattr(args, "muon_beta_anneal_start_frac", 0.25)),
            beta_anneal_end_frac=float(getattr(args, "muon_beta_anneal_end_frac", 0.95)),
            total_steps=int(args.steps),
            samuon=bool(getattr(args, "muon_samuon", False)),
            samuon_gamma=float(getattr(args, "muon_samuon_gamma", 2.0)),
            samuon_rank=int(getattr(args, "muon_samuon_rank", 16)),
            samuon_warmup_steps=int(getattr(args, "muon_samuon_warmup_steps", 400)),
            samuon_preserve_norm=True,
        )
        phema = PostHocEMA(dit, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None

        # 4) Dual Windowed Stores: v2.1 Traits + Core v2 Preservation Replay
        split_mults = v2t.parse_split_weight_mults(args.split_weight_mults)
        replay_split_mults = v2t.parse_split_weight_mults(args.replay_split_weight_mults)
        leaf_mults: Dict[str, float] = {}
        if args.leaf_weight_json and Path(args.leaf_weight_json).is_file():
            leaf_mults = {str(k): float(v) for k, v in json.loads(Path(args.leaf_weight_json).read_text(encoding="utf-8")).items()}

        use_sync_rot = bool(args.sync_rotate)
        trait_store = V21TraitWindowedStore(
            Path(args.trait_cache_dir),
            uncond_pt=Path(args.uncond_pt),
            rank=rank,
            world_size=world,
            seed=int(args.seed),
            window_shards=int(args.trait_window_shards),
            rotate_count=int(args.trait_rotate_count),
            active_3d_prob=float(args.active_3d_prob),
            async_rotate=(not use_sync_rot),
            split_weight_mults=split_mults,
            leaf_weight_mults=leaf_mults,
            bg_teacher_weight=float(args.bg_teacher_weight),
            roi_power=float(args.roi_power),
        )
        # Fail-closed DDP quarantine digest verification (per bmo 20261231T045555Z): all ranks must share identical exclusions!
        if dist.is_initialized():
            q_digests: List[str] = ["" for _ in range(world)]
            dist.all_gather_object(q_digests, str(trait_store.quarantine_manifest_sha256))
            if len(set(q_digests)) != 1:
                raise RuntimeError(f"DDP quarantine_rows.json digest mismatch across ranks: {q_digests}")

        replay_store = CoreV2WindowedStore(
            Path(args.replay_cache_dir),
            stage="1024",
            rank=rank,
            world_size=world,
            seed=int(args.seed) + 777,
            window_shards=int(args.replay_window_shards),
            rotate_count=int(args.replay_rotate_count),
            modality_mix=CORE_V2_PRODUCTION_MIX,
            active_3d_prob=float(args.active_3d_prob),
            async_rotate=(not use_sync_rot),
            split_weight_mults=replay_split_mults or None,
        )

        micro_batch = int(args.micro_batch)
        grad_accum = int(args.grad_accum)
        steps = int(args.steps)
        eff_batch = micro_batch * grad_accum * world
        replay_frac = float(args.replay_frac)

        if rank == 0:
            print(
                f"\n=== CHICKEN-RUN-V2.1 DIRECT REGULARIZED MASKED FINETUNE ({run_tag} | {world} GPUs) ===\n"
                f"  patch_mask_ratio=0.00 (100% 4,096-token native 1024px) | low_t_frac={args.low_t_frac:.2f} [0.005..{args.low_t_max:.2f}] | roi_power={args.roi_power:.2f}\n"
                f"  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world} -> B_eff={eff_batch} | steps={steps:,} ({steps*eff_batch:,} views)\n"
                f"  optimizer: backend={args.muon_backend} (beta2={getattr(args,'normuon_beta2',0.95)}, anneal={b_ann_s}->{b_ann_e}, samuon={bool(getattr(args,'muon_samuon',False))}) | "
                f"oplora_rank={args.oplora_rank} (e={args.oplora_energy_threshold}, scope={args.oplora_scope}, normuon_a={oplora_use_normuon_a}) | scenedoc_muon_promoted={promoted_scenedoc_readouts}\n"
                f"  lr={args.lr:.1e} (muon {args.lr*args.muon_lr_ratio:.1e}, min_ratio={args.min_lr_ratio:.2f}) | x0_w={args.x0_weight} grad_w={args.grad_weight} | w_3d={args.w_3d} w_cf_scene={getattr(args,'w_cf_scene',0.0)}\n"
                f"  teacher_anchor: bg={args.bg_teacher_weight} replay={args.replay_teacher_weight} ({Path(teacher_ckpt).name if teacher_dit is not None else 'disabled'}) | replay_frac={replay_frac:.2f} | sync_rotate={use_sync_rot}\n"
                f"  trait_shards={trait_store.window_shards}/{len(trait_store.all_shard_ids)} (quarantine={trait_store.quarantine_manifest_sha256[:12] or 'none'}) | replay_shards={replay_store.window_shards}/{len(replay_store.all_shard_ids)}\n"
                f"  leaf_mults_active={len(leaf_mults)} | split_mults={split_mults or 'default'} | replay_split_mults={replay_split_mults or 'default'}\n"
                f"  nvme_ckpt_dir={args.nvme_ckpt_dir or 'disabled'} | upload_mid_ckpts={bool(args.upload_mid_ckpts)}",
                flush=True,
            )

        dit.train()
        if int(args.grad_ckpt_every) <= 0:
            dit.set_gradient_checkpointing(False)
        else:
            dit.set_gradient_checkpointing(True, every=int(args.grad_ckpt_every))
        compile_ok = bool(args.compile) and (
            (not use_oplora)
            or (bool(getattr(args, "compile_oplora", True)) and not use_sigma_oplora)
        )
        if compile_ok:
            try:
                import torch._dynamo as _dynamo
                _dynamo.config.cache_size_limit = max(64, int(getattr(_dynamo.config, "cache_size_limit", 8)))
            except Exception:
                pass
            n_cmp = td.compile_dit_modules(dit, dynamic=True, mode="default")
            if rank == 0:
                print(f"  [COMPILE] Compiled {n_cmp} student DiT submodules (dynamic=True, oplora={use_oplora})", flush=True)
        elif bool(args.compile) and rank == 0:
            print("  [COMPILE] Skipped torch.compile (sigma_oplora or --no-compile-oplora)", flush=True)

        # Rank-synchronized deterministic (is_replay, bucket_name) plan!
        plan: List[Tuple[bool, str]] = []
        for st_i in range(steps):
            for ga_i in range(grad_accum):
                rng_p = random.Random(int(args.seed) * 199 + st_i * 37 + ga_i)
                is_rep = rng_p.random() < replay_frac
                if is_rep:
                    bn = rng_p.choices(replay_store.bucket_names, weights=replay_store.bucket_probs, k=1)[0]
                else:
                    bn = rng_p.choices(trait_store.bucket_names, weights=trait_store.bucket_probs, k=1)[0]
                plan.append((is_rep, bn))

        rng_local = random.Random(int(args.seed) + rank * 10007)
        g_t = torch.Generator(device=device).manual_seed(int(args.seed) + rank * 31337 + 19)
        use_ac = (device.type == "cuda")
        rotate_every = int(args.rotate_every)
        plan_cursor = 0
        hist_vel, hist_grad, hist_anc, hist_l3d = [], [], [], []
        hist_cf, hist_cf_win_broad, hist_cf_win_elig = [], [], []
        cf_eligible_rows_total = 0
        cf_broad_rows_total = 0
        non_finite_skips = 0
        t0 = time.monotonic()

        try:
            rank_stagger = rank * max(1, rotate_every // max(1, world)) if rotate_every > 0 else 0
            half_rot = max(1, rotate_every // 2) if rotate_every > 0 else 0
            w_cf_scene = float(getattr(args, "w_cf_scene", 0.0))
            cf_scene_margin = float(getattr(args, "cf_scene_margin", 0.003))
            cf_t_lo = float(getattr(args, "cf_scene_t_lo", 0.25))
            cf_t_hi = max(cf_t_lo + 1e-3, float(getattr(args, "cf_scene_t_hi", 0.35)))
            for step in range(steps):
                if rotate_every > 0 and step > 0:
                    if use_sync_rot:
                        if (step % rotate_every) == 0:
                            trait_store.rotate_sync()
                        if ((step + half_rot) % rotate_every) == 0:
                            replay_store.rotate_sync()
                    else:
                        if ((step + rank_stagger) % rotate_every) == 0:
                            trait_store.start_async_rotation()
                        if ((step + rank_stagger + half_rot) % rotate_every) == 0:
                            replay_store.start_async_rotation()
                if not use_sync_rot:
                    trait_store.finish_rotation_if_ready(wait=False)
                    replay_store.finish_rotation_if_ready(wait=False)

                lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=int(args.warmup_steps), min_ratio=float(args.min_lr_ratio))
                opt.set_lr_scale(lr_mult)
                opt.zero_grad(set_to_none=True)

                acc_vel = torch.zeros((), device=device)
                acc_grad = torch.zeros((), device=device)
                acc_anc = torch.zeros((), device=device)
                acc_l3d = torch.zeros((), device=device)
                acc_cf = torch.zeros((), device=device)
                step_cf_cnt = 0
                step_cf_win_b = 0.0
                step_cf_win_e = 0.0
                step_cf_elig_cnt = 0
                step_finite = torch.ones((), device=device)
                last_bkt = ""

                for ga in range(grad_accum):
                    is_rep, bkt_name = plan[plan_cursor]
                    plan_cursor += 1
                    last_bkt = ("R:" if is_rep else "T:") + bkt_name

                    raw_b = (
                        replay_store.sample_microbatch_cpu(bkt_name, micro_batch, rng_local, pin_memory=False)
                        if is_rep
                        else trait_store.sample_microbatch_cpu(bkt_name, micro_batch, rng_local, pin_memory=False)
                    )
                    batch = _move_v21_batch_to_device(raw_b, device, replay_teacher_weight=float(args.replay_teacher_weight))
                    x0 = batch["x0"]
                    t = sample_dual_regime_timesteps(
                        micro_batch,
                        flow_shift=float(args.flow_shift),
                        low_t_frac=float(args.low_t_frac),
                        low_t_min=0.005,
                        low_t_max=float(args.low_t_max),
                        generator=g_t,
                        device=device,
                    )
                    eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
                    xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
                    v_tgt = eps - x0
                    x_tok, gh, gw = _patchify_4d(xt, 2)
                    v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

                    sc_scale = float(rng_local.uniform(0.25, 0.85)) if (rng_local.random() < float(args.continuous_scene_scale_prob)) else 1.0
                    v_mask = batch["valid_3d_spine"]
                    has_any_valid_3d = bool(v_mask.any().item())

                    # Frozen Teacher Anchor Forward (no grad, BF16, skipped automatically when anchor mask == 0!)
                    v_teacher_tok: Optional[torch.Tensor] = None
                    if teacher_dit is not None and bool((batch["teacher_anchor_mask"] > 0.0).any().item()):
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                            t_sc = teacher_dit.scene_encoder(
                                batch["sec_embs"], batch["sec_roles"], batch["sec_facets"], batch["sec_provs"], batch["sec_valid"],
                                reasoning_level=batch["reasoning_level"], facet_only_mask=batch["facet_only"],
                            )
                            v_teacher_tok, _, _ = teacher_dit.forward_with_imprint3d(
                                x_tok, t, gh, gw,
                                cond=batch["cond"], cond_valid_mask=batch["cmask"],
                                scene_cond=t_sc.scene_tokens, scene_valid_mask=t_sc.scene_mask,
                                scene_global=t_sc.scene_global, scene_scale=sc_scale,
                                imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                                imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_in"],
                                scene_blob_coop_scale=1.0, return_imprint3d_pred=False, return_imprint3d_writes=False,
                                token_indices=None,
                            )

                    # Trainable Student Forward (100% 4,096 tokens, token_indices=None ALWAYS!)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                        sc_enc = dit.scene_encoder(
                            batch["sec_embs"], batch["sec_roles"], batch["sec_facets"], batch["sec_provs"], batch["sec_valid"],
                            reasoning_level=batch["reasoning_level"], facet_only_mask=batch["facet_only"],
                        )
                        v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                            x_tok, t, gh, gw,
                            cond=batch["cond"], cond_valid_mask=batch["cmask"],
                            scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                            scene_global=sc_enc.scene_global, scene_scale=sc_scale,
                            imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                            imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_in"],
                            scene_blob_coop_scale=1.0, return_imprint3d_pred=has_any_valid_3d,
                            return_imprint3d_writes=False, token_indices=None,
                        )

                    l_flow, l_vel, l_grad, l_anc = compute_v21_masked_flow_loss(
                        v_pred_tok, v_tgt_tok, t, gh, gw,
                        spatial_weight=batch["spatial_weight"],
                        v_teacher_tok=v_teacher_tok,
                        teacher_anchor_mask=batch["teacher_anchor_mask"],
                        channels=32, patch_size=2,
                        x0_weight=float(args.x0_weight),
                        grad_weight=float(args.grad_weight),
                    )
                    l_cf_val = l_vel.new_zeros(())
                    if ga == 0 and w_cf_scene > 0.0 and sc_scale == 1.0 and int(x0.shape[0]) >= 2:
                        has_sc = batch["sec_valid"].any(dim=1)
                        if int(has_sc.sum().item()) >= 2:
                            # Roll SceneDoc conditioning across rows that actually carry SceneDoc!
                            sc_idx = torch.nonzero(has_sc, as_tuple=False).squeeze(-1)
                            roll_idx = torch.arange(int(x0.shape[0]), device=device)
                            roll_idx[sc_idx] = torch.roll(sc_idx, shifts=1, dims=0)
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                                v_shuf_tok, _, _ = dit.forward_with_imprint3d(
                                    x_tok, t, gh, gw,
                                    cond=batch["cond"], cond_valid_mask=batch["cmask"],
                                    scene_cond=sc_enc.scene_tokens[roll_idx],
                                    scene_valid_mask=sc_enc.scene_mask[roll_idx],
                                    scene_global=sc_enc.scene_global[roll_idx],
                                    scene_scale=1.0,
                                    imprint3d_undertone=batch["u_in"], imprint3d_looseness=batch["loose"],
                                    imprint3d_active_mask=batch["active"], imprint3d_token_cluster_map=batch["cm_in"],
                                    scene_blob_coop_scale=1.0, return_imprint3d_pred=False,
                                    return_imprint3d_writes=False, token_indices=None,
                                )
                            ps_true = (v_pred_tok.float() - v_tgt_tok.float()).pow(2).mean(dim=(1, 2))
                            ps_shuf = (v_shuf_tok.float() - v_tgt_tok.float()).pow(2).mean(dim=(1, 2))
                            w_hi = ((t.float() - cf_t_lo) / (cf_t_hi - cf_t_lo)).clamp(0.0, 1.0)
                            w_eff = w_hi * has_sc.float()
                            denom_w = w_eff.sum().clamp_min(1.0)
                            l_cf_val = (torch.relu(ps_true - ps_shuf + cf_scene_margin) * w_eff).sum() / denom_w
                            wins = (ps_true < ps_shuf).float()
                            n_sc_i = int(has_sc.sum().item())
                            step_cf_win_b += float((wins * has_sc.float()).sum().item()) / float(max(1, n_sc_i))
                            step_cf_cnt += 1
                            cf_broad_rows_total += n_sc_i
                            elig_mask = has_sc & (w_hi > 0.0)
                            n_el_i = int(elig_mask.sum().item())
                            if n_el_i > 0:
                                step_cf_win_e += float((wins * elig_mask.float()).sum().item()) / float(n_el_i)
                                step_cf_elig_cnt += 1
                                cf_eligible_rows_total += n_el_i

                    if pred_3d is not None and has_any_valid_3d:
                        if bool(v_mask.all().item()):
                            l3_val = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
                        else:
                            l3_val = compute_subpredictor_3d_loss({k: v[v_mask] for k, v in pred_3d.items()}, batch["u_gt"][v_mask])["loss_3d"]
                        loss_micro = (l_flow + float(args.w_3d) * l3_val + w_cf_scene * l_cf_val) / float(grad_accum)
                    else:
                        l3_val = l_vel.new_zeros(())
                        loss_micro = (l_flow + w_cf_scene * l_cf_val) / float(grad_accum)

                    step_finite = step_finite * torch.isfinite(loss_micro).float()
                    if ga == grad_accum - 1 and isinstance(grad_sync, td.AsyncBucketedGradSync):
                        grad_sync.prepare_final_backward()
                    loss_micro.backward()

                    acc_vel = acc_vel + l_vel.detach() / float(grad_accum)
                    acc_grad = acc_grad + l_grad.detach() / float(grad_accum)
                    acc_anc = acc_anc + l_anc.detach() / float(grad_accum)
                    acc_l3d = acc_l3d + l3_val.detach() / float(grad_accum)
                    acc_cf = acc_cf + l_cf_val.detach()

                grad_sync.sync()
                gnorm_t = torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                fin_local = (step_finite.item() > 0.5) and math.isfinite(float(gnorm_t.item()))
                if dist.is_initialized():
                    ft = torch.tensor([1 if fin_local else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(ft, op=dist.ReduceOp.MIN)
                    fin_all = int(ft.item()) == 1
                else:
                    fin_all = fin_local

                if not fin_all:
                    non_finite_skips += 1
                    opt.zero_grad(set_to_none=True)
                    if rank == 0:
                        print(f"  [WARN] Non-finite step={step} skipped safely (skips={non_finite_skips})", flush=True)
                    if non_finite_skips > 20:
                        raise RuntimeError(f"Aborted: exceeded 20 non-finite steps at step={step}")
                    continue

                opt.step()
                if phema is not None:
                    phema.update(dit)

                hist_vel.append(float(acc_vel.item()))
                hist_grad.append(float(acc_grad.item()))
                hist_anc.append(float(acc_anc.item()))
                hist_l3d.append(float(acc_l3d.item()))
                if step_cf_cnt > 0:
                    hist_cf.append(float(acc_cf.item()))
                    hist_cf_win_broad.append(step_cf_win_b / step_cf_cnt)
                if step_cf_elig_cnt > 0:
                    hist_cf_win_elig.append(step_cf_win_e / step_cf_elig_cnt)

                if rank == 0 and ((step + 1) % int(args.log_every) == 0 or (step + 1) == steps or step == 0):
                    el = max(time.monotonic() - t0, 1e-3)
                    sps = (step + 1) / el
                    vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                    eta_m = ((steps - (step + 1)) / max(sps, 1e-6)) / 60.0
                    mem_tag = ""
                    if step == 0 or ((step + 1) % 200 == 0) or (step + 1) == steps:
                        try:
                            cg_p = Path("/sys/fs/cgroup/memory.current")
                            cg_gib = (int(cg_p.read_text().strip()) / (1024 ** 3)) if cg_p.is_file() else -1.0
                            n_vma = sum(1 for _ in open("/proc/self/maps", "rb"))
                            mem_tag = f" | cg={cg_gib:.0f}G vma={n_vma}"
                        except Exception:
                            mem_tag = ""
                    cf_tag = f" cf={np.mean(hist_cf[-40:]):.4f}({np.mean(hist_cf_win_elig[-40:]):.0%})" if hist_cf_win_elig else ""
                    beta_tag = f" b={opt.last_muon_beta:.3f}" if (b_ann_s is not None and b_ann_e is not None) else ""
                    print(
                        f"  [v2.1 {run_tag} | st {step+1:4d}/{steps} | {last_bkt:11s}] "
                        f"vel={np.mean(hist_vel[-40:]):.4f} grad={np.mean(hist_grad[-40:]):.4f} "
                        f"anc={np.mean(hist_anc[-40:]):.4f} l3d={np.mean(hist_l3d[-40:]):.4f}{cf_tag} | "
                        f"gn={float(gnorm_t.item()):.2f} lr={lr_mult:.3f}{beta_tag} | {1.0/max(sps,1e-6):.2f}s/st VRAM={vram_gb:.1f}GB ETA={eta_m:.1f}m{mem_tag}",
                        flush=True,
                    )

                if int(args.save_every) > 0 and (step + 1) % int(args.save_every) == 0 and (step + 1) < steps:
                    if rank == 0:
                        nvme_d = Path(args.nvme_ckpt_dir) if str(args.nvme_ckpt_dir or "").strip() else None
                        if use_oplora and (use_sigma_oplora or not bool(args.oplora_save_merged)):
                            ad_dt = torch.bfloat16 if str(args.oplora_adapter_dtype) == "bf16" else torch.float32
                            tag_sfx = "sigma_oplora_adapter" if use_sigma_oplora else "oplora_adapter"
                            ckpt_mid = out_dir / f"{run_tag}_step{step+1:06d}_{tag_sfx}_g8.safetensors"
                            _save_oplora_adapter_nvme_first(
                                dit, phema, ckpt_mid, gamma=8.0, dtype=ad_dt,
                                parent_ckpt=str(args.resume_ckpt),
                                parent_ckpt_sha256=resume_sha,
                                metadata={"codename": "chicken-run-v2.1", "run_tag": run_tag, "step": str(step + 1), "energy_threshold": str(args.oplora_energy_threshold)},
                                nvme_dir=nvme_d,
                                hf_tok=(hf_tok if (args.upload_hf and args.upload_mid_ckpts) else ""),
                                hf_repo=args.hf_upload_repo,
                                hf_path_in_repo=f"loras/{run_tag}/{ckpt_mid.name}",
                                keep_local_nvme=False,
                                is_sigma_oplora=use_sigma_oplora,
                            )
                        else:
                            ckpt_mid = out_dir / f"{run_tag}_step{step+1:06d}_phema_g8.safetensors"
                            _save_v21_checkpoint_nvme_first(
                                dit, phema, ckpt_mid, gamma=8.0,
                                metadata={"codename": "chicken-run-v2.1", "run_tag": run_tag, "step": str(step + 1)},
                                nvme_dir=nvme_d,
                                hf_tok=(hf_tok if (args.upload_hf and args.upload_mid_ckpts) else ""),
                                hf_repo=args.hf_upload_repo,
                                hf_path_in_repo=f"stages/{run_tag}/{ckpt_mid.name}",
                                keep_local_nvme=False,
                            )
                        print(f"  [CKPT] Saved {ckpt_mid.name}", flush=True)
                    if dist.is_initialized():
                        dist.barrier()
        finally:
            trait_tel = trait_store.realized_telemetry()
            replay_tel = replay_store.realized_telemetry()
            trait_store.close()
            replay_store.close()
            if hasattr(grad_sync, "close"):
                grad_sync.close()

        dit.set_gradient_checkpointing(False, every=1)
        wall_s = time.monotonic() - t0
        if rank == 0:
            oplora_live_diag = (
                measure_sigma_oplora_diagnostics(dit)
                if use_sigma_oplora
                else (measure_oplora_diagnostics(dit) if use_oplora else {})
            )
            nvme_d = Path(args.nvme_ckpt_dir) if str(args.nvme_ckpt_dir or "").strip() else None
            ad_dt = torch.bfloat16 if str(args.oplora_adapter_dtype) == "bf16" else torch.float32
            saved_adapter_g8: Optional[Path] = None
            saved_adapter_g16_str = ""
            adapter_diag_g8: Dict[str, Any] = {}
            saved_g8: Optional[Path] = None
            saved_g16_str = ""
            merge_diag_g8: Dict[str, Any] = {}
            weight_diag: Dict[str, Any] = {}

            if use_oplora:
                ad_g8_dst = (
                    out_dir / f"chicken_run_v21_{args.arch}_{run_tag}_sigma_oplora_adapter_g8.safetensors"
                    if use_sigma_oplora
                    else final_adapter_g8
                )
                ad_g16_dst = (
                    out_dir / f"chicken_run_v21_{args.arch}_{run_tag}_sigma_oplora_adapter_g16.safetensors"
                    if use_sigma_oplora
                    else final_adapter_g16
                )
                saved_adapter_g8, adapter_diag_g8 = _save_oplora_adapter_nvme_first(
                    dit, phema, ad_g8_dst, gamma=8.0, dtype=ad_dt,
                    parent_ckpt=str(args.resume_ckpt),
                    parent_ckpt_sha256=resume_sha,
                    metadata={
                        "codename": "chicken-run-v2.1",
                        "run_tag": run_tag,
                        "step": str(steps),
                        "gamma": "8.0",
                        "energy_threshold": str(args.oplora_energy_threshold),
                        "target_scope": str(args.oplora_scope),
                    },
                    nvme_dir=nvme_d,
                    hf_tok=(hf_tok if args.upload_hf else ""),
                    hf_repo=args.hf_upload_repo,
                    hf_path_in_repo=f"loras/{run_tag}/{ad_g8_dst.name}",
                    keep_local_nvme=(args.mode == "all"),
                    is_sigma_oplora=use_sigma_oplora,
                )
                saved_adapter_g8_for_eval = saved_adapter_g8
                if not bool(args.skip_g16):
                    saved_ad16, _ = _save_oplora_adapter_nvme_first(
                        dit, phema, ad_g16_dst, gamma=16.0, dtype=ad_dt,
                        parent_ckpt=str(args.resume_ckpt),
                        parent_ckpt_sha256=resume_sha,
                        metadata={
                            "codename": "chicken-run-v2.1",
                            "run_tag": run_tag,
                            "step": str(steps),
                            "gamma": "16.0",
                            "energy_threshold": str(args.oplora_energy_threshold),
                            "target_scope": str(args.oplora_scope),
                        },
                        nvme_dir=nvme_d,
                        hf_tok=(hf_tok if args.upload_hf else ""),
                        hf_repo=args.hf_upload_repo,
                        hf_path_in_repo=f"loras/{run_tag}/{ad_g16_dst.name}",
                        keep_local_nvme=False,
                        is_sigma_oplora=use_sigma_oplora,
                    )
                    saved_adapter_g16_str = str(saved_ad16)

            if (not use_oplora) or (bool(args.oplora_save_merged) and not use_sigma_oplora):
                saved_g8, merge_diag_g8, merged_sd_g8 = _save_v21_checkpoint_nvme_first(
                    dit, phema, final_g8, gamma=8.0,
                    metadata={"codename": "chicken-run-v2.1", "run_tag": run_tag, "step": str(steps), "gamma": "8.0"},
                    nvme_dir=nvme_d,
                    hf_tok=(hf_tok if args.upload_hf else ""),
                    hf_repo=args.hf_upload_repo,
                    hf_path_in_repo=f"stages/{run_tag}/{final_g8.name}",
                    keep_local_nvme=(args.mode == "all"),
                )
                saved_g8_for_eval = saved_g8
                weight_diag = measure_dit_weight_diagnostics(merged_sd_g8, base_sd=base_ref_sd, device=device, prefix="model.")
                del merged_sd_g8
                if not bool(args.skip_g16):
                    saved_g16, _, _ = _save_v21_checkpoint_nvme_first(
                        dit, phema, final_g16, gamma=16.0,
                        metadata={"codename": "chicken-run-v2.1", "run_tag": run_tag, "step": str(steps), "gamma": "16.0"},
                        nvme_dir=nvme_d,
                        hf_tok=(hf_tok if args.upload_hf else ""),
                        hf_repo=args.hf_upload_repo,
                        hf_path_in_repo=f"stages/{run_tag}/{final_g16.name}",
                        keep_local_nvme=False,
                    )
                    saved_g16_str = str(saved_g16)
            elif not use_sigma_oplora:
                # Adapter-only OP-LoRA mode: compute spectral diagnostics in memory without writing a 2.85GB fused copy!
                merged_sd_mem, merge_diag_g8 = extract_merged_phema_state_dict(dit, phema, gamma=8.0, prefix="model.")
                weight_diag = measure_dit_weight_diagnostics(merged_sd_mem, base_sd=base_ref_sd, device=device, prefix="model.")
                del merged_sd_mem
            else:
                # Sigma OP-LoRA is timestep-gated (dynamic per-band, never statically merged)
                weight_diag = {"sigma_oplora_adapter": adapter_diag_g8}

            primary_saved_name = saved_g8.name if saved_g8 is not None else (saved_adapter_g8.name if saved_adapter_g8 is not None else "unknown")
            train_rec = {
                "codename": "chicken-run-v2.1",
                "run_tag": run_tag,
                "resume_ckpt": args.resume_ckpt,
                "parent_ckpt_sha256": resume_sha,
                "scenedoc_warmstart": scenedoc_ws_info,
                "quarantine_manifest_sha256": str(trait_tel.get("quarantine_manifest_sha256", "")),
                "teacher_ckpt": teacher_ckpt if teacher_dit is not None else "",
                "muon_backend": str(args.muon_backend),
                "normuon_beta2": float(getattr(args, "normuon_beta2", 0.95)),
                "muon_beta_anneal": {
                    "start": b_ann_s,
                    "end": b_ann_e,
                    "start_frac": float(getattr(args, "muon_beta_anneal_start_frac", 0.25)),
                    "end_frac": float(getattr(args, "muon_beta_anneal_end_frac", 0.95)),
                    "final_beta": round(float(opt.last_muon_beta), 5),
                },
                "muon_samuon": {
                    "enabled": bool(getattr(args, "muon_samuon", False)),
                    "gamma": float(getattr(args, "muon_samuon_gamma", 2.0)),
                    "rank": int(getattr(args, "muon_samuon_rank", 16)),
                    "warmup_steps": int(getattr(args, "muon_samuon_warmup_steps", 400)),
                    "preserve_norm": True,
                },
                "scenedoc_normuon_promoted_matrices": int(promoted_scenedoc_readouts),
                "oplora_use_normuon_a": bool(oplora_use_normuon_a),
                "polar_lower_bound": float(args.polar_lower_bound),
                "notch_c2": float(args.notch_c2),
                "notch_c4": float(args.notch_c4),
                "oplora_stats": oplora_stats,
                "oplora_save_merged": bool(args.oplora_save_merged),
                "oplora_adapter_dtype": str(args.oplora_adapter_dtype),
                "oplora_live_diagnostics": oplora_live_diag,
                "oplora_adapter_diagnostics": adapter_diag_g8,
                "oplora_merge_diagnostics": merge_diag_g8,
                "weight_diagnostics": weight_diag,
                "steps": steps,
                "effective_batch": eff_batch,
                "total_views": steps * eff_batch,
                "lr": float(args.lr),
                "min_lr_ratio": float(args.min_lr_ratio),
                "x0_weight": float(args.x0_weight),
                "grad_weight": float(args.grad_weight),
                "roi_power": float(args.roi_power),
                "low_t_frac": float(args.low_t_frac),
                "low_t_max": float(args.low_t_max),
                "bg_teacher_weight": float(args.bg_teacher_weight),
                "replay_teacher_weight": float(args.replay_teacher_weight),
                "cf_scene": {
                    "weight": w_cf_scene,
                    "margin": cf_scene_margin,
                    "effective_t_lo": cf_t_lo,
                    "effective_t_hi": cf_t_hi,
                    "broad_rows": cf_broad_rows_total,
                    "eligible_rows": cf_eligible_rows_total,
                    "loss_end": round(float(np.mean(hist_cf[-40:])), 5) if hist_cf else None,
                    "win_broad_end": round(float(np.mean(hist_cf_win_broad[-40:])), 4) if hist_cf_win_broad else None,
                    "win_eligible_end": round(float(np.mean(hist_cf_win_elig[-40:])), 4) if hist_cf_win_elig else None,
                },
                "replay_frac": replay_frac,
                "sync_rotate": use_sync_rot,
                "split_weight_mults": split_mults,
                "replay_split_weight_mults": replay_split_mults,
                "leaf_weight_json": str(args.leaf_weight_json or ""),
                "patch_mask_ratio": 0.0,
                "wall_sec": round(wall_s, 1),
                "sec_per_step": round(wall_s / max(1, steps), 4),
                "non_finite_skips": int(non_finite_skips),
                "vel_end": round(float(np.mean(hist_vel[-40:])), 5) if hist_vel else None,
                "grad_end": round(float(np.mean(hist_grad[-40:])), 5) if hist_grad else None,
                "anchor_end": round(float(np.mean(hist_anc[-40:])), 5) if hist_anc else None,
                "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
                "final_g8_ckpt": str(saved_g8) if saved_g8 is not None else "",
                "final_g8_sha256": (_sha256_file(saved_g8) if (saved_g8 is not None and saved_g8.is_file()) else ""),
                "final_g16_ckpt": saved_g16_str,
                "final_adapter_g8_ckpt": str(saved_adapter_g8) if saved_adapter_g8 is not None else "",
                "final_adapter_g8_sha256": (_sha256_file(saved_adapter_g8) if (saved_adapter_g8 is not None and saved_adapter_g8.is_file()) else ""),
                "final_adapter_g8_mb": round(saved_adapter_g8.stat().st_size / 1e6, 2) if (saved_adapter_g8 is not None and saved_adapter_g8.is_file()) else 0.0,
                "final_adapter_g16_ckpt": saved_adapter_g16_str,
                "realized_trait_telemetry": trait_tel,
                "realized_replay_telemetry": replay_tel,
            }
            rec_name = f"train_receipt_{run_tag}.json"
            rec_nvme = (nvme_d / rec_name) if nvme_d is not None else (out_dir / rec_name)
            rec_nvme.parent.mkdir(parents=True, exist_ok=True)
            rec_nvme.write_text(json.dumps(train_rec, indent=2), encoding="utf-8")
            print(
                f"[V2.1 TRAIN DONE] {primary_saved_name} saved in {wall_s/60.0:.1f}m ({wall_s/max(1,steps):.2f}s/st) | "
                f"erank={weight_diag.get('mean_block_erank')} rel_dw={weight_diag.get('mean_rel_dw_norm_vs_base')} "
                f"patch_out_sn={weight_diag.get('patch_out_spectral_norm')}",
                flush=True,
            )
            if hf_tok and args.upload_hf:
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=hf_tok)
                    api.create_repo(args.hf_upload_repo, repo_type="model", private=False, exist_ok=True)
                    api.upload_file(path_or_fileobj=str(rec_nvme), path_in_repo=f"stages/{run_tag}/{rec_name}", repo_id=args.hf_upload_repo, repo_type="model")
                    print(f"[HF] Uploaded {rec_name} -> {args.hf_upload_repo}/stages/{run_tag}/", flush=True)
                except Exception as exc:
                    print(f"[HF WARN] {exc}", flush=True)
            if rec_nvme.resolve() != (out_dir / rec_name).resolve():
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / rec_name).write_text(json.dumps(train_rec, indent=2), encoding="utf-8")
                except Exception as exc:
                    print(f"[WS WARN] Receipt mirror failed (safe on NVMe/HF): {exc}", flush=True)

        del dit, teacher_dit, opt, phema, base_ref_sd
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()

    # Tear down NCCL BEFORE rank-0 dual eval (~25m) so ranks 1..world-1 exit cleanly with zero barrier timeout risk!
    if dist.is_initialized():
        dist.destroy_process_group()

    # End-of-run Dual Evaluation Gate on Rank 0: Core v2 256-holdout + Unified v2.1 Trait Battery!
    if args.mode in ("all", "eval") and rank == 0:
        eval_adapter_specs = parse_oplora_adapter_specs(str(getattr(args, "eval_oplora_adapters", "") or ""))
        if args.eval_ckpt:
            eval_ckpt = Path(args.eval_ckpt)
        elif saved_g8_for_eval is not None and saved_g8_for_eval.is_file():
            # Per bmo f369820: in all-mode ALWAYS prefer the verified just-saved local NVMe g8 checkpoint!
            eval_ckpt = saved_g8_for_eval
        elif saved_adapter_g8_for_eval is not None and saved_adapter_g8_for_eval.is_file():
            # Adapter-only OP-LoRA mode: evaluate base checkpoint + standalone ~126MB adapter in memory!
            eval_ckpt = Path(args.resume_ckpt)
            if not eval_adapter_specs:
                eval_adapter_specs = [(str(saved_adapter_g8_for_eval), 1.0)]
        elif eval_adapter_specs:
            eval_ckpt = Path(args.resume_ckpt)
        else:
            eval_ckpt = final_g8
        if not eval_ckpt.is_file():
            from safetensors import safe_open
            rec_info: Dict[str, Any] = {"requested_ckpt": str(eval_ckpt), "recovered_from": None, "metadata": {}}
            cands = sorted(
                [p for p in out_dir.iterdir() if p.is_file() and p.stat().st_size > 2_000_000_000 and (".tmp" in p.name)],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            recovered = False
            for cand in cands:
                try:
                    with safe_open(str(cand), framework="pt", device="cpu") as f:
                        meta = dict(f.metadata() or {})
                        keys = list(f.keys())
                        assert len(keys) > 100, f"too few keys ({len(keys)})"
                        for k in (keys[0], keys[len(keys) // 2], keys[-1]):
                            t_chk = f.get_tensor(k)
                            assert torch.isfinite(t_chk).all(), f"non-finite tensor {k}"
                    os.replace(cand, eval_ckpt)
                    rec_info.update({"recovered_from": cand.name, "status": "recovered_tmp_intact", "n_keys": len(keys), "metadata": meta})
                    print(f"[RECOVER] Promoted intact tmp checkpoint {cand.name} -> {eval_ckpt.name} ({len(keys)} keys, meta={meta})", flush=True)
                    recovered = True
                    break
                except Exception as exc:
                    print(f"[RECOVER] Candidate {cand.name} invalid/incomplete: {exc}", flush=True)
            if not recovered:
                mid_cands = sorted(out_dir.glob("*_step*_phema_g8.safetensors"), reverse=True)
                if not mid_cands:
                    raise FileNotFoundError(f"No valid final or mid checkpoint found in {out_dir}")
                eval_ckpt = mid_cands[0]
                with safe_open(str(eval_ckpt), framework="pt", device="cpu") as f:
                    meta = dict(f.metadata() or {})
                    n_keys = len(list(f.keys()))
                rec_info.update({"recovered_from": eval_ckpt.name, "status": "fallback_mid_checkpoint", "n_keys": n_keys, "metadata": meta})
                print(f"[RECOVER] Falling back to verified mid-checkpoint {eval_ckpt.name} ({n_keys} keys, meta={meta})", flush=True)
            (out_dir / "recovered_ckpt_info.json").write_text(json.dumps(rec_info, indent=2), encoding="utf-8")
            if hf_tok and args.upload_hf:
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=hf_tok)
                    api.create_repo(args.hf_upload_repo, repo_type="model", private=False, exist_ok=True)
                    for fp in (eval_ckpt, out_dir / "recovered_ckpt_info.json"):
                        api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"stages/{run_tag}/{fp.name}", repo_id=args.hf_upload_repo, repo_type="model")
                    print(f"[HF] Uploaded recovered {eval_ckpt.name} -> {args.hf_upload_repo}/stages/{run_tag}/", flush=True)
                except Exception as exc:
                    print(f"[HF WARN] {exc}", flush=True)

        eval_adapters_cli = ",".join(f"{p}:{s}" for p, s in eval_adapter_specs)
        s_bs = tuple(float(x) for x in str(getattr(args, "eval_sigma_band_scales", "1.0,1.0,1.0")).split(","))
        if len(s_bs) != 3:
            raise ValueError(f"--eval-sigma-band-scales expects 3 floats, got {s_bs}")
        adapter_banner = f" + adapters=[{eval_adapters_cli}]" if eval_adapters_cli else ""
        if not args.skip_core_v2_eval:
            (out_dir / "eval_core_v2").mkdir(parents=True, exist_ok=True)
            print(f"\n=== [EVAL 1/2] Core v2 256-Holdout Zero-Regression Gate on {eval_ckpt.name}{adapter_banner} ===", flush=True)
            v2t.evaluate_v2_stage_gate(
                ckpt_path=eval_ckpt,
                cache_root=Path(args.replay_cache_dir),
                mean_32=mean_32,
                std_32=std_32,
                stage="1024",
                arch=args.arch,
                flow_shift=float(args.flow_shift),
                out_dir=out_dir / "eval_core_v2",
                device=device,
                hf_token=hf_tok,
                oplora_adapters=eval_adapter_specs,
                sigma_band_scales=(s_bs[0], s_bs[1], s_bs[2]),
            )
        if not args.skip_trait_eval:
            (out_dir / "eval_v21_traits").mkdir(parents=True, exist_ok=True)
            print(f"\n=== [EVAL 2/2] Unified v2.1 Master Trait Battery (156 imgs + Audit v2.3 {args.eval_judge_model}/{args.eval_judge_backend}){adapter_banner} ===", flush=True)
            eval_cmd = [
                sys.executable, "-u", str(_ROOT / "scripts" / "eval_v2_trait_weakness_battery.py"),
                "--ckpt", str(eval_ckpt),
                "--latent-stats-json", str(args.latent_stats_json),
                "--uncond-pt", str(args.uncond_pt),
                "--out-dir", str(out_dir / "eval_v21_traits"),
                "--mp-python", str(args.mp_python),
                "--steps", "20",
                "--cfg-scale", "4.0",
                "--guidance-mode", "apg",
                "--flow-shift", str(args.flow_shift),
                "--judge-model", str(args.eval_judge_model),
                "--judge-backend", str(args.eval_judge_backend),
                "--sigma-band-scales", str(args.eval_sigma_band_scales),
                "--include-v21-extended",
            ]
            if eval_adapters_cli:
                eval_cmd.extend(["--oplora-adapters", eval_adapters_cli])
            subprocess.check_call(eval_cmd)

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("all", "train", "eval"), default="all")
    ap.add_argument("--run-tag", default="stage_1024px_v21_r1")
    ap.add_argument("--arch", default="706m")
    ap.add_argument("--resume-ckpt", default="/workspace/runs/chicken_run_v2_stage_1024px_polished/chicken_run_v2_706m_stage_1024px_polished_phema_g8.safetensors")
    ap.add_argument("--expected-resume-sha256", default="")
    ap.add_argument("--warmstart-scenedoc-sidecar", default="", help="Optional verified geofractal_scenedoc_sidecar_v1 safetensors to load onto student before OP-LoRA/finetune.")
    ap.add_argument("--teacher-ckpt", default="", help="Optional teacher anchor ckpt (defaults to --resume-ckpt when teacher anchor weights > 0; never stale v2-1024-polished!).")
    ap.add_argument("--eval-ckpt", default="")
    ap.add_argument("--eval-oplora-adapters", default="", help="Comma-separated standalone OP-LoRA/Sigma-OPLoRA adapter specs (`path[:scale],...`) for --mode eval.")
    ap.add_argument("--eval-sigma-band-scales", default="1.0,1.0,1.0", help="Per-band inference scales `(low,mid,high)` for Sigma OP-LoRA evaluation.")
    ap.add_argument("--eval-judge-model", default="Qwen/Qwen3.5-27B-FP8", help="VLM judge model passed to trait battery eval.")
    ap.add_argument("--eval-judge-backend", default="auto", choices=("auto", "vllm", "hf"), help="VLM judge backend passed to trait battery eval (default auto -> vLLM).")
    ap.add_argument("--trait-cache-dir", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--replay-cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--uncond-pt", default="/workspace/caches/core_v2_unified/text_3depth/uncond.pt")
    ap.add_argument("--out-dir", default="/workspace/runs/chicken_run_v21_r1")
    ap.add_argument("--nvme-ckpt-dir", default="/content/v21_ckpts")
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-chicken-run-v2")
    ap.add_argument("--upload-hf", action="store_true", default=True)
    ap.add_argument("--no-upload-hf", dest="upload_hf", action="store_false")
    ap.add_argument("--upload-mid-ckpts", action="store_true", default=False)
    ap.add_argument("--skip-g16", action="store_true", default=False)
    ap.add_argument("--muon-backend", choices=VALID_MUON_BACKENDS, default="torch_ns5_bf16")
    ap.add_argument("--normuon-beta2", type=float, default=0.95, help="NorMuon neuron-wise second-moment beta2 (0.95 when pairing with SAMuon, 0.99 for standalone >=300M).")
    ap.add_argument("--muon-beta-anneal-start", type=float, default=None, help="Fast-to-Slow Polar-SNR start beta (e.g. 0.88) paired with pHEMA (SVD101 Law E).")
    ap.add_argument("--muon-beta-anneal-end", type=float, default=None, help="Fast-to-Slow Polar-SNR end beta (e.g. 0.975) paired with pHEMA (SVD101 Law E).")
    ap.add_argument("--muon-beta-anneal-start-frac", type=float, default=0.25)
    ap.add_argument("--muon-beta-anneal-end-frac", type=float, default=0.95)
    ap.add_argument("--muon-samuon", action="store_true", default=False, help="Enable Norm-Matched Triton-SAMuon-16 (pair with normuon_beta2=0.95, SVD088-091).")
    ap.add_argument("--muon-samuon-gamma", type=float, default=2.0)
    ap.add_argument("--muon-samuon-rank", type=int, default=16)
    ap.add_argument("--muon-samuon-warmup-steps", type=int, default=400)
    ap.add_argument("--scenedoc-normuon-routing", action="store_true", default=True, help="Promote 2D SceneDoc residual write-backs (global_ada, out_proj) to NorMuon during full-trunk finetuning.")
    ap.add_argument("--no-scenedoc-normuon-routing", dest="scenedoc_normuon_routing", action="store_false")
    ap.add_argument("--polar-lower-bound", type=float, default=2e-4)
    ap.add_argument("--notch-c2", type=float, default=0.35)
    ap.add_argument("--notch-c4", type=float, default=0.0)
    ap.add_argument("--oplora-rank", type=int, default=0)
    ap.add_argument("--oplora-alpha", type=float, default=64.0)
    ap.add_argument("--oplora-energy-threshold", type=float, default=0.55)
    ap.add_argument("--oplora-energy-map", default="", help="Optional JSON dict overriding energy_threshold per organ group (e.g. '{\"early_blocks\":0.45,\"late_blocks\":0.60,\"default\":0.55}').")
    ap.add_argument("--oplora-init-seed", type=int, default=-1, help="Deterministic lora_A init seed (paired ablation fairness per bmo 20261227T142020Z; -1 disables).")
    ap.add_argument("--oplora-scope", choices=VALID_OPLORA_SCOPES, default="blocks_and_scene")
    ap.add_argument("--oplora-use-normuon-a", action="store_true", default=False, help="Route OPLoRA lora_A through NorMuon NS_8 (wd=0.0) while keeping zero-born lora_B on Adam (wd=0.0) per v0.2.2 audit.")
    ap.add_argument("--oplora-fast-bf16-act", action="store_true", default=True, help="Keep (P_L B, A P_R) in fp32 while running activation matmuls in native BF16 Tensor Cores.")
    ap.add_argument("--no-oplora-fast-bf16-act", dest="oplora_fast_bf16_act", action="store_false")
    ap.add_argument("--oplora-polar-a", action="store_true", default=False, help="Enable differentiable polar orthogonalization on A_proj (recommended only for rank<=32).")
    ap.add_argument("--sigma-oplora-ranks", default="", help="Enable Asymmetric 3-Band Sigma-Gated Double-Sided OP-LoRA with `r_low,r_mid,r_high` (e.g. `64,48,16` or `64,32,0`).")
    ap.add_argument("--sigma-oplora-edges", default="0.35,0.75", help="Band boundaries `e1,e2` on shift-warped flow timestep `t in [0,1]`.")
    ap.add_argument("--sigma-oplora-xfade", type=float, default=0.06, help="Cosine crossfade half-width between adjacent sigma bands.")
    ap.add_argument("--sigma-oplora-group-ranks", default="", help="Optional JSON per-organ band ranks override (e.g. '{\"early_scene\":[0,0,0],\"mid_late_scene\":[24,24,16],\"w1\":[32,24,16]}').")
    ap.add_argument("--sigma-oplora-band-lr-mults", default="1.0,1.0,1.0", help="Per-band LR multipliers `(low,mid,high)` for Sigma OP-LoRA.")
    ap.add_argument("--sigma-oplora-group-lr-mults", default="", help="Optional JSON per-organ LR multipliers (e.g. '{\"w1\":0.5,\"mid_late_scene\":0.35}').")
    ap.add_argument("--oplora-adapter-dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument(
        "--oplora-save-merged",
        action="store_true",
        default=False,
        help="Opt-in: also save/upload a 2.85GB fused core checkpoint alongside the standalone OP-LoRA adapter (default False).",
    )
    ap.add_argument("--sync-rotate", action="store_true", default=False)
    ap.add_argument("--steps", type=int, default=3800)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--muon-lr-ratio", type=float, default=3.0)
    ap.add_argument("--toggle-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--low-t-frac", type=float, default=0.50)
    ap.add_argument("--low-t-max", type=float, default=0.45)
    ap.add_argument("--x0-weight", type=float, default=0.0)
    ap.add_argument("--grad-weight", type=float, default=0.25)
    ap.add_argument("--bg-teacher-weight", type=float, default=0.10)
    ap.add_argument("--replay-teacher-weight", type=float, default=0.15)
    ap.add_argument("--w-cf-scene", type=float, default=0.0, help="Optional sigma-gated SceneDoc counterfactual margin loss weight on ga==0.")
    ap.add_argument("--cf-scene-margin", type=float, default=0.003)
    ap.add_argument("--cf-scene-t-lo", type=float, default=0.25)
    ap.add_argument("--cf-scene-t-hi", type=float, default=0.35)
    ap.add_argument("--replay-frac", type=float, default=0.30)
    ap.add_argument("--w-3d", type=float, default=0.03)
    ap.add_argument("--roi-power", type=float, default=1.0)
    ap.add_argument("--active-3d-prob", type=float, default=0.25)
    ap.add_argument("--continuous-scene-scale-prob", type=float, default=0.10)
    ap.add_argument("--grad-ckpt-every", type=int, default=1)
    ap.add_argument("--grad-sync-mode", choices=("overlap", "flat"), default="overlap")
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--compile-oplora", action="store_true", default=True, help="Allow torch.compile on FastOPLoRALinear blocks (non-sigma).")
    ap.add_argument("--no-compile-oplora", dest="compile_oplora", action="store_false")
    ap.add_argument("--no-phema", action="store_true")
    ap.add_argument("--trait-window-shards", type=int, default=48)
    ap.add_argument("--trait-rotate-count", type=int, default=6)
    ap.add_argument("--replay-window-shards", type=int, default=32)
    ap.add_argument("--replay-rotate-count", type=int, default=4)
    ap.add_argument("--rotate-every", type=int, default=120)
    ap.add_argument("--save-every", type=int, default=1900)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--split-weight-mults", default="")
    ap.add_argument("--replay-split-weight-mults", default="")
    ap.add_argument("--leaf-weight-json", default="")
    ap.add_argument("--mp-python", default="/content/mp_venv/bin/python")
    ap.add_argument("--skip-core-v2-eval", action="store_true")
    ap.add_argument("--skip-trait-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2121)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        # Pure CPU mathematical unit test of dual-regime low-t + masked loss + x0_weight + frozen teacher anchor!
        g = torch.Generator().manual_seed(42)
        t = sample_dual_regime_timesteps(8, flow_shift=3.0, low_t_frac=0.55, low_t_min=0.005, low_t_max=0.40, generator=g, device=torch.device("cpu"))
        vp = torch.randn((2, 64, 128), requires_grad=True)
        vt = torch.randn((2, 64, 128))
        vte = torch.randn((2, 64, 128))
        sw = torch.ones((2, 64, 1))
        sw[:, :8, :] = 4.0
        sw = sw / sw.mean(dim=1, keepdim=True)
        tm = torch.full((2, 64, 1), 0.12)
        tm[:, :8, :] = 0.0  # 0.0 inside weakness union!
        tot, lv, lg, la = compute_v21_masked_flow_loss(
            vp, vt, t[:2], 8, 8, spatial_weight=sw, v_teacher_tok=vte, teacher_anchor_mask=tm,
            x0_weight=float(args.x0_weight), grad_weight=float(args.grad_weight),
        )
        tot.backward()
        assert vp.grad is not None and torch.isfinite(vp.grad).all()
        print(json.dumps({
            "dry_run": "PASSED",
            "t_sample": [round(float(x), 4) for x in t.tolist()],
            "n_low_t": int((t <= 0.40).sum().item()),
            "x0_weight": float(args.x0_weight),
            "loss_total": round(float(tot.item()), 4),
            "loss_vel": round(float(lv.item()), 4),
            "loss_grad": round(float(lg.item()), 4),
            "loss_anchor": round(float(la.item()), 4),
        }, indent=2))
        return 0

    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=dt.timedelta(minutes=45))
        device = torch.device("cuda", local_rank)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        rc = run_v21_masked_finetune(args, rank, world, device)
    except BaseException:
        import traceback
        print(f"[FATAL RANK {rank}] Unhandled exception in v2.1 trainer (failing fast without NCCL deadlock):", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
    if dist.is_initialized():
        dist.destroy_process_group()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
