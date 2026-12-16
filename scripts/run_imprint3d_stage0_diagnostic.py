#!/usr/bin/env python3
"""Stage 0 Zero-Training Diagnostic Probe on M031 (`hip3d_spectrum_v1.safetensors`).

Answers two architectural questions empirically BEFORE permanently wiring `CoreImprint3D` into `geofractal`:
  A. Sigma-Band Localization (H5): Which diffusion noise bands (`t in [0, 1]`) lock 3D structure vs
     constrain fine texture / shape morphing? Tests `full`, `high_only [0.66, 1.0]`, `mid_only [0.33, 0.66]`,
     `low_only [0.0, 0.33]`, `high_mid [0.33, 1.0]`, `t_ge_020 [0.20, 1.0]`, `smooth_taper (0.35->0.10)`, `off`.
  B. 16-Channel Group Load-Bearing Audit: Per-channel weight norms + per-layer write liveness & effective
     rank (`erank`) + leave-one-group-out & subset ablations (`depth`, `normals`, `grad_depth`, `masks`,
     `simplex_clusters`, `local_3d`, `clay_luma`) + Level-1 soft-blob baseline (`sigma=3.0`).
  C. Non-Cheat Real COCO `val2017` Baseline: Evaluates plane-detrended depth r (`r_detrend`), depth-gradient
     correlation (`r_grad`), and foreground relief IoU (`fg_iou`) across all conditions + logs exact
     COCO `val2017` image IDs and captions.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    extract_undertone_from_real_image,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_3d.hip_adapter import (  # noqa: E402
    Hip3DWrappedUnifiedFlowDiT,
    _patchify_4d,
)
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    CHANNEL_GROUPS,
    CHANNEL_NAMES,
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_laplacian_sharpness,
    compute_write_liveness_and_erank,
    make_sigma_band_schedule,
    mask_undertone_channels,
)
from lucia_flow_exp.imprint_3d.scene3d import (  # noqa: E402
    build_random_scene_spec,
    render_scene_3d,
)


def _expand_32_to_128(v: torch.Tensor) -> torch.Tensor:
    v = v.detach().float().reshape(-1)
    if v.numel() == 128:
        return v
    if v.numel() == 32:
        return v.view(32, 1).expand(32, 4).reshape(128)
    raise ValueError(f"Expected 32 or 128 stats, got {v.numel()}")


def _norm_lat(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    m32 = mean_128.view(32, 4)[:, 0].to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    s32 = std_128.view(32, 4)[:, 0].clamp_min(1e-5).to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    return (z - m32) / s32


def _denorm_lat(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    m32 = mean_128.view(32, 4)[:, 0].to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    s32 = std_128.view(32, 4)[:, 0].clamp_min(1e-5).to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    return z * s32 + m32


def _load_c007_dit_with_lora(device: torch.device, lora_rank: int = 32) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel
    from geofractal.model.unified_flow_dit.flow_dit import UnifiedFlowDiT, UnifiedFlowDiTConfig
    from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig

    repo = "AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007"
    hf_m = AutoModel.from_pretrained(repo, trust_remote_code=True)
    cfg = hf_m.config
    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=int(cfg.patch_dim),
        hidden_dim=int(cfg.hidden_dim),
        cond_dim=int(cfg.cond_dim),
        num_layers=int(cfg.num_layers),
        num_heads=int(cfg.num_heads),
        mlp_ratio=float(cfg.mlp_ratio),
        rotary_kind=str(cfg.rotary_kind),
        rotary_theta=float(cfg.rotary_theta),
        layer_modes=tuple(cfg.layer_modes) if cfg.layer_modes is not None else None,
        find_layers=tuple(cfg.find_layers),
        phase_pairs=int(cfg.phase_pairs),
        init_find_gain=float(cfg.init_find_gain),
        time_dim=int(cfg.time_dim) if cfg.time_dim is not None else None,
        fast_sdpa=True,
        flow_shift=2.5,
    )
    dit = UnifiedFlowDiT(dit_cfg)
    if getattr(cfg, "attached_scene_encoder", None):
        se = cfg.attached_scene_encoder
        dit.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**se),
            layer_indices=(cfg.attached_scene_conditioner or {}).get("layer_indices"),
        )
    if getattr(cfg, "attached_cond_bridge", None):
        cb = cfg.attached_cond_bridge
        dit.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    missing, unexpected = dit.load_state_dict(hf_m.model.state_dict(), strict=True)
    if missing or unexpected:
        raise RuntimeError(f"C007 strict load mismatch: missing={missing}, unexpected={unexpected}")
    l_mean = _expand_32_to_128(torch.tensor(cfg.latent_mean, dtype=torch.float32))
    l_std = _expand_32_to_128(torch.tensor(cfg.latent_std, dtype=torch.float32))
    del hf_m
    gc.collect()

    dit = dit.to(device=device, dtype=torch.bfloat16)
    lcfg = LoraConfig(
        r=int(lora_rank),
        lora_alpha=float(lora_rank),
        lora_dropout=0.0,
        target_modules=["qkv", "proj", "q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
        exclude_modules=r".*(?:^|\.)(?:scene_encoder|scene_conditioners|find_attn|scene_fusion)(?:\.|$).*",
    )
    peft_m = get_peft_model(dit, lcfg)
    for _, p in peft_m.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_m.base_model.model, l_mean, l_std


def _load_m031_checkpoint(wrapped: Hip3DWrappedUnifiedFlowDiT, ckpt_path: str) -> Dict[str, int]:
    sd = st.load_file(ckpt_path, device="cpu")
    loaded = 0
    missing_expected: List[str] = []
    param_map = dict(wrapped.named_parameters())
    buf_map = dict(wrapped.named_buffers())
    for k, v in sd.items():
        if k in param_map:
            param_map[k].data.copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))
            loaded += 1
        elif k in buf_map:
            buf_map[k].data.copy_(v.to(device=buf_map[k].device, dtype=buf_map[k].dtype))
            loaded += 1
        else:
            missing_expected.append(k)
    if missing_expected:
        raise RuntimeError(f"Unmatched keys in hip3d_spectrum_v1.safetensors ({len(missing_expected)}): {missing_expected[:8]}")
    # Verify every hip + subpredictor + lora param was covered
    expected = [
        n for n, _ in wrapped.named_parameters()
        if n.startswith(("hip_early.", "hip_mid.", "hip_late.", "subpredictor.")) or ("lora_" in n)
    ]
    uncovered = [n for n in expected if n not in sd]
    if uncovered:
        raise RuntimeError(f"Expected checkpoint keys missing ({len(uncovered)}): {uncovered[:8]}")
    return {"loaded_tensors": loaded, "expected_tensors": len(expected)}


def _encode_lucia2b_penultimate(
    prompts: Sequence[str],
    device: torch.device,
    max_length: int = 96,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        base_lm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16).to(device)
    except Exception:
        base_lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16).to(device)
    lm = PeftModel.from_pretrained(base_lm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload().eval()
    text_backbone = getattr(getattr(lm, "model", lm), "language_model", None) or getattr(lm, "model", lm)

    all_e, all_m = [], []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_p = list(prompts[i : i + batch_size])
            enc = tok(batch_p, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out = text_backbone(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            h = out.hidden_states[-2].to(torch.bfloat16)
            m = enc["attention_mask"].bool()
            h = h * m.unsqueeze(-1).to(h.dtype)
            all_e.append(h.cpu())
            all_m.append(m.cpu())
        enc_u = tok([""], padding="max_length", truncation=True, max_length=max_length, return_tensors="pt").to(device)
        out_u = text_backbone(
            input_ids=enc_u["input_ids"],
            attention_mask=enc_u["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        um = enc_u["attention_mask"].bool()
        ue = (out_u.hidden_states[-2].to(torch.bfloat16) * um.unsqueeze(-1).to(torch.bfloat16)).cpu()
        um = um.cpu()
    del lm, base_lm, text_backbone
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(all_e, dim=0), torch.cat(all_m, dim=0), ue, um


def _load_flux2_vae(device: torch.device) -> nn.Module:
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    vae.requires_grad_(False)
    return vae


@torch.no_grad()
def _vae_encode_pils(vae: nn.Module, pils: Sequence[Image.Image], device: torch.device, batch_size: int = 8) -> torch.Tensor:
    outs = []
    for i in range(0, len(pils), batch_size):
        arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0 for im in pils[i : i + batch_size]]
        x = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        z = vae.encode(x).latent_dist.mean
        outs.append(z.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def _vae_decode_latents(vae: nn.Module, z_norm: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor, device: torch.device, batch_size: int = 8) -> List[Image.Image]:
    pils: List[Image.Image] = []
    for i in range(0, z_norm.shape[0], batch_size):
        zb = _denorm_lat(z_norm[i : i + batch_size].to(device=device, dtype=torch.float32), mean_128, std_128)
        rgb = vae.decode(zb).sample.clamp(-1.0, 1.0)
        rgb_u8 = ((rgb + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        for k in range(rgb_u8.shape[0]):
            pils.append(Image.fromarray(rgb_u8[k]))
    return pils


class DepthAnythingEstimator:
    def __init__(self, device: torch.device) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device
        mid = "depth-anything/Depth-Anything-V2-Small-hf"
        self.proc = AutoImageProcessor.from_pretrained(mid)
        self.model = AutoModelForDepthEstimation.from_pretrained(mid).to(device).eval()

    @torch.no_grad()
    def predict_batch(self, pils: Sequence[Image.Image], out_h: int = 64, out_w: int = 64, batch_size: int = 16) -> torch.Tensor:
        outs = []
        for i in range(0, len(pils), batch_size):
            batch = list(pils[i : i + batch_size])
            inp = self.proc(images=batch, return_tensors="pt").to(self.device)
            pred = self.model(**inp).predicted_depth
            pred = F.interpolate(pred.unsqueeze(1).float(), size=(out_h, out_w), mode="bilinear", align_corners=False)[:, 0]
            pmin = pred.amin(dim=(-1, -2), keepdim=True)
            pmax = pred.amax(dim=(-1, -2), keepdim=True)
            norm = (pred - pmin) / (pmax - pmin).clamp_min(1e-6)
            outs.append(norm.cpu())
        return torch.cat(outs, dim=0)


def _load_coco_captions_map(coco_root: Path, split: str) -> Dict[int, str]:
    target = f"captions_{split}.json"
    for cand in (coco_root / "annotations" / target, coco_root / target):
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            out: Dict[int, str] = {}
            for ann in raw.get("annotations", []):
                iid = int(ann["image_id"])
                if iid not in out and ann.get("caption"):
                    out[iid] = str(ann["caption"]).strip()
            return out
    for zcand in sorted(coco_root.glob("*annotations*.zip")):
        try:
            with zipfile.ZipFile(str(zcand), "r") as zf:
                for nm in zf.namelist():
                    if nm.endswith(target):
                        raw = json.loads(zf.read(nm).decode("utf-8"))
                        out = {}
                        for ann in raw.get("annotations", []):
                            iid = int(ann["image_id"])
                            if iid not in out and ann.get("caption"):
                                out[iid] = str(ann["caption"]).strip()
                        return out
        except Exception:
            pass
    return {}


def _stream_coco_split(coco_root: Path, split: str, n_samples: int, resolution: int = 512, seed: int = 9090) -> Tuple[List[Image.Image], List[str], List[int]]:
    zip_path = coco_root / f"{split}.zip"
    if not zip_path.is_file() or n_samples <= 0:
        return [], [], []
    caps_map = _load_coco_captions_map(coco_root, split)
    pils, caps, iids = [], [], []
    rng = random.Random(int(seed))
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        jpgs = sorted(n for n in zf.namelist() if n.endswith(".jpg"))
        if caps_map:
            jpgs = [n for n in jpgs if int(Path(n).stem) in caps_map]
        rng.shuffle(jpgs)
        for nm in jpgs:
            if len(pils) >= n_samples:
                break
            try:
                im = Image.open(io.BytesIO(zf.read(nm))).convert("RGB")
                if min(im.size) < 256:
                    continue
                im_sq = ImageOps.fit(im, (resolution, resolution), method=Image.BICUBIC)
                iid = int(Path(nm).stem)
                pils.append(im_sq)
                caps.append(caps_map.get(iid, "A crisp natural photograph."))
                iids.append(iid)
            except Exception:
                continue
    return pils, caps, iids


@torch.no_grad()
def _sample_with_schedule(
    wrapped: Hip3DWrappedUnifiedFlowDiT,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    undertone: Optional[torch.Tensor],
    schedule_fn: Callable[[float], float],
    uncond_uses_hip: bool = False,
    undertone_mode: str = "true",
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 2.5,
    power: float = 1.0,
    seed: int = 4200,
    batch_size: int = 10,
) -> torch.Tensor:
    """Midpoint ODE sampler supporting arbitrary time-varying `schedule_fn(t) -> hip_scale`."""
    device = cond.device
    N = cond.shape[0]
    outs: List[torch.Tensor] = []
    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - (u_lin ** float(power))
    if float(shift) != 1.0:
        ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb = cond[start:end]
        cm = cond_mask[start:end]
        ub = undertone[start:end] if undertone is not None else None
        uc = uncond.expand(B, -1, -1)
        um = uncond_mask.expand(B, -1)

        # Per-sample deterministic seed so batch_size never changes initial noise
        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, 64, 64), generator=g, device=device, dtype=torch.float32))
        x = torch.cat(x_list, dim=0)

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            hs = float(schedule_fn(t_val))
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vc = wrapped(
                    x_in, tb, cb, cm,
                    undertone=(ub if hs != 0.0 else None),
                    hip_scale=hs,
                    undertone_mode=(undertone_mode if hs != 0.0 else "off"),
                ).float()
                u_hs = hs if uncond_uses_hip else 0.0
                vu = wrapped(
                    x_in, tb, uc, um,
                    undertone=(ub if u_hs != 0.0 else None),
                    hip_scale=u_hs,
                    undertone_mode=(undertone_mode if u_hs != 0.0 else "off"),
                ).float()
            return vu + float(cfg) * (vc - vu)

        for k in range(int(steps)):
            t0, t1 = float(ts[k]), float(ts[k + 1])
            dt = t1 - t0
            v0 = _vel(x, t0)
            x_mid = x + (0.5 * dt) * v0
            v_mid = _vel(x_mid, t0 + 0.5 * dt)
            x = x + dt * v_mid
        outs.append(x.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def _audit_weights_and_liveness(
    wrapped: Hip3DWrappedUnifiedFlowDiT,
    x0_eval: torch.Tensor,
    cond_eval: torch.Tensor,
    cmask_eval: torch.Tensor,
    u_eval: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Audit per-channel input stem weight norms + per-layer write liveness & effective rank."""
    channel_norms: Dict[str, Dict[str, float]] = {}
    group_norms: Dict[str, Dict[str, float]] = {}
    for tag, mod in (("hip_early", wrapped.hip_early), ("hip_mid", wrapped.hip_mid), ("hip_late", wrapped.hip_late)):
        if mod is None:
            continue
        w = mod.stem[0].weight.detach().float()  # [inner, 16, p, p]
        per_ch = w.pow(2).sum(dim=(0, 2, 3)).sqrt().cpu().tolist()
        channel_norms[tag] = {CHANNEL_NAMES[i]: round(float(per_ch[i]), 5) for i in range(16)}
        group_norms[tag] = {
            gname: round(float(math.sqrt(sum(per_ch[i] ** 2 for i in idxs) / len(idxs))), 5)
            for gname, idxs in CHANNEL_GROUPS.items()
        }

    # Measure live write-to-trunk RMS (liveness) & effective rank (erank) across t in {0.15, 0.50, 0.85}
    liveness_by_t: Dict[str, Dict[str, Dict[str, float]]] = {}
    B = min(10, x0_eval.shape[0])
    x0_b = x0_eval[:B].to(device)
    c_b = cond_eval[:B].to(device)
    cm_b = cmask_eval[:B].to(device)
    u_b = u_eval[:B].to(device)
    g = torch.Generator(device=device).manual_seed(777)
    eps = torch.randn(x0_b.shape, generator=g, device=device, dtype=torch.float32)

    dit = wrapped.dit
    for t_val in (0.15, 0.50, 0.85):
        xt = (1.0 - t_val) * x0_b + t_val * eps
        tb = torch.full((B,), t_val, device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x_tok, gh, gw = _patchify_4d(xt, wrapped.patch_size)
            h = dit.patch_in(x_tok.to(dit.patch_in.weight.dtype))
            t_emb = dit.time_embed(tb)
            cond_eff = dit.cond_bridge(c_b, cond_valid_mask=cm_b, scale=float(dit.cond_bridge_scale)) if dit.cond_bridge is not None else c_b

            h_after_e = wrapped.hip_early(h, u_b, gh, gw, t_emb=t_emb, scale=1.0)
            rec: Dict[str, Dict[str, float]] = {
                "hip_early": compute_write_liveness_and_erank(h_after_e - h, h)
            }
            h = h_after_e
            for idx, blk in enumerate(dit.blocks):
                h, _ = blk(h, t_emb, dit.axial_rope, gh, gw, cond=cond_eff, cond_valid_mask=cm_b, find_enabled=False, return_find_attn=False)
                if idx == wrapped.mid_layer_idx and wrapped.hip_mid is not None:
                    h_after_m = wrapped.hip_mid(h, u_b, gh, gw, t_emb=t_emb, scale=1.0)
                    rec["hip_mid"] = compute_write_liveness_and_erank(h_after_m - h, h)
                    h = h_after_m
                elif idx == wrapped.late_layer_idx and wrapped.hip_late is not None:
                    h_after_l = wrapped.hip_late(h, u_b, gh, gw, t_emb=t_emb, scale=1.0)
                    rec["hip_late"] = compute_write_liveness_and_erank(h_after_l - h, h)
                    h = h_after_l
        liveness_by_t[f"t={t_val:.2f}"] = {
            k: {mk: round(mv, 4) for mk, mv in v.items()} for k, v in rec.items()
        }

    return {
        "stem_channel_l2_norms": channel_norms,
        "stem_group_rms_norms": group_norms,
        "liveness_and_erank_by_t": liveness_by_t,
    }


def _make_contact_sheet(
    rows: List[List[Image.Image]],
    col_titles: Sequence[str],
    row_labels: Optional[Sequence[str]] = None,
    title: str = "",
    tile_size: int = 256,
) -> Image.Image:
    n_rows = len(rows)
    n_cols = len(col_titles)
    pad = 8
    header_h = 56 if title else 32
    label_w = 110 if row_labels else 0
    W = label_w + n_cols * tile_size + (n_cols + 1) * pad
    H = header_h + n_rows * tile_size + (n_rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad + label_w, 8), title, fill=(240, 244, 250))
    for c_i, ct in enumerate(col_titles):
        x0 = label_w + pad + c_i * (tile_size + pad)
        draw.text((x0 + 4, header_h - 22), ct, fill=(200, 214, 232))
    for r_i, r_imgs in enumerate(rows):
        y0 = header_h + pad + r_i * (tile_size + pad)
        if row_labels and r_i < len(row_labels):
            draw.text((8, y0 + tile_size // 2 - 12), row_labels[r_i], fill=(185, 200, 220))
        for c_i, im in enumerate(r_imgs):
            x0 = label_w + pad + c_i * (tile_size + pad)
            tile = im.convert("RGB").resize((tile_size, tile_size), Image.BICUBIC)
            canvas.paste(tile, (x0, y0))
    return canvas


def _clay_to_pil(clay_t: torch.Tensor) -> Image.Image:
    arr = (clay_t.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/stage0_diagnostic_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--hf-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--ckpt-path-in-repo", default="imprint_3d_full_spectrum_v1/hip3d_spectrum_v1.safetensors")
    ap.add_argument("--hf-dataset-repo", default="AbstractPhil/lucia-imprint3d-spectrum-200")
    ap.add_argument("--hf-upload-prefix", default="imprint_3d_stage0_diagnostic_v1")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--resolution", type=int, default=512)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    t_start = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    print("=== [1/6] LOADING HELD-OUT 20 3D SCENES + 16 COCO val2017 PHOTOS ===", flush=True)
    ev_pq = hf_hub_download(
        repo_id=args.hf_dataset_repo,
        repo_type="dataset",
        filename="data/eval-00000-of-00001.parquet",
        token=tok_hf or None,
    )
    t_ev = pq.read_table(ev_pq)
    n_3d = int(t_ev.num_rows)
    specs, snaps, bundles, teacher_pils = [], [], [], []
    for r_i in range(n_3d):
        sp = build_random_scene_spec(
            seed=int(t_ev["seed"][r_i].as_py()),
            archetype=str(t_ev["archetype"][r_i].as_py()),
            assembly=str(t_ev["assembly"][r_i].as_py()),
            camera_profile=str(t_ev["camera_profile"][r_i].as_py()),
        )
        sp.scene_prompt = str(t_ev["prompt"][r_i].as_py())
        sn = render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device)
        bu = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
        im = Image.open(io.BytesIO(t_ev["rgb"][r_i].as_py()["bytes"])).convert("RGB").resize((args.resolution, args.resolution), Image.BICUBIC)
        specs.append(sp)
        snaps.append(sn)
        bundles.append(bu)
        teacher_pils.append(im)

    u_3d = torch.stack([b.undertone for b in bundles], dim=0).cpu()  # [20, 16, 64, 64]
    gt_depth_3d = [((b.undertone[0] + 1.0) * 0.5).clamp(0.0, 1.0).cpu().numpy() for b in bundles]
    gt_fg_3d = [b.undertone[6].clamp(0.0, 1.0).cpu().numpy() for b in bundles]
    prompts_3d = [sp.scene_prompt for sp in specs]

    # Stream exact same 16 COCO val2017 photos (seed=9090) for non-cheat re-audit + caption check
    coco_root = Path(args.coco_root)
    coco_pils, coco_caps, coco_iids = _stream_coco_split(coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090)
    print(f"Loaded {n_3d} held-out 3D scenes + {len(coco_pils)} COCO val2017 photos", flush=True)
    coco_caption_audit = []
    for k, (iid, cap) in enumerate(zip(coco_iids, coco_caps)):
        coco_caption_audit.append({"row": k, "coco_image_id": iid, "caption": cap})
        if k < 8:
            print(f"  COCO val row {k} | id={iid:012d} | {cap}", flush=True)

    print("=== [2/6] ENCODING TEXT (LUCIA 2B PENULTIMATE) + VAE LATENTS + DA-V2 DEPTHS ===", flush=True)
    reskin_prompts = [
        "Photorealistic sun-drenched botanical conservatory made of wrought iron and warm limestone, lush ferns, soft daylight",
        "Dramatic dark volcanic basalt gallery illuminated by warm amber museum spotlights, matte bronze and carved stone textures",
    ]
    all_prompts = prompts_3d + coco_caps + reskin_prompts
    all_cond, all_cmask, uncond_emb, uncond_mask = _encode_lucia2b_penultimate(all_prompts, device=device)
    cond_3d, cmask_3d = all_cond[:n_3d].to(device), all_cmask[:n_3d].to(device)
    cond_coco = all_cond[n_3d : n_3d + len(coco_pils)].to(device)
    cmask_coco = all_cmask[n_3d : n_3d + len(coco_pils)].to(device)
    cond_rs = all_cond[n_3d + len(coco_pils) :].to(device)
    cmask_rs = all_cmask[n_3d + len(coco_pils) :].to(device)
    uncond_emb, uncond_mask = uncond_emb.to(device), uncond_mask.to(device)

    da_est = DepthAnythingEstimator(device=device)
    # Score Qwen teacher baseline with the new non-cheat gauges!
    teacher_da = da_est.predict_batch(teacher_pils, out_h=64, out_w=64)
    teacher_gauges_list = [compute_depth_gauges(teacher_da[i], gt_depth_3d[i], gt_fg_3d[i]) for i in range(n_3d)]
    teacher_gauges = {k: round(float(np.mean([g[k] for g in teacher_gauges_list])), 4) for k in teacher_gauges_list[0]}
    print(f"Teacher Qwen 2.1 non-cheat gauges: {teacher_gauges}", flush=True)

    coco_depths = da_est.predict_batch(coco_pils, out_h=64, out_w=64) if coco_pils else torch.empty(0)
    u_coco_list = []
    fg_coco_list = []
    for i in range(len(coco_pils)):
        bu_c = extract_undertone_from_real_image(coco_depths[i].to(device), out_h=64, out_w=64, patch_size=2)
        u_coco_list.append(bu_c.undertone.cpu())
        fg_coco_list.append(bu_c.undertone[6].clamp(0.0, 1.0).cpu().numpy())
    u_coco = torch.stack(u_coco_list, dim=0) if u_coco_list else torch.empty(0)

    print("=== [3/6] LOADING C007 + M031 CHECKPOINT (`hip3d_spectrum_v1.safetensors`) ===", flush=True)
    dit_core, mean_128, std_128 = _load_c007_dit_with_lora(device=device, lora_rank=32)
    wrapped = Hip3DWrappedUnifiedFlowDiT(
        dit_core,
        channels=32,
        patch_size=2,
        inner_dim=256,
        use_mid_injection=True,
        use_late_injection=True,
        with_subpredictor=True,
    ).to(device)
    for mod in (wrapped.hip_early, wrapped.hip_mid, wrapped.hip_late, wrapped.subpredictor):
        if mod is not None:
            mod.float()
    ckpt_local = hf_hub_download(repo_id=args.hf_repo, repo_type="model", filename=args.ckpt_path_in_repo, token=tok_hf or None)
    load_receipt = _load_m031_checkpoint(wrapped, ckpt_local)
    wrapped.eval()
    print(f"Loaded M031 checkpoint strictly: {load_receipt}", flush=True)

    vae = _load_flux2_vae(device=device)
    lat_3d = _norm_lat(_vae_encode_pils(vae, teacher_pils, device=device), mean_128, std_128)
    lat_coco = _norm_lat(_vae_encode_pils(vae, coco_pils, device=device), mean_128, std_128) if coco_pils else torch.empty(0)

    # Audit weight norms + per-layer liveness & effective rank!
    print("=== [4/6] DIAGNOSTIC 0: PER-CHANNEL WEIGHT NORMS + WRITE LIVENESS & ERANK ===", flush=True)
    weight_and_live = _audit_weights_and_liveness(wrapped, lat_3d, cond_3d, cmask_3d, u_3d, device=device)
    for tag, gdict in weight_and_live["stem_group_rms_norms"].items():
        print(f"  {tag} group RMS norms: {gdict}", flush=True)
    for t_key, ldict in weight_and_live["liveness_and_erank_by_t"].items():
        compact = {k: f"live={v['liveness']:.3f} erank={v['erank']:.1f}" for k, v in ldict.items()}
        print(f"  {t_key}: {compact}", flush=True)

    def _eval_3d_samples(z_out: torch.Tensor) -> Tuple[List[Image.Image], Dict[str, float]]:
        pils = _vae_decode_latents(vae, z_out, mean_128, std_128, device=device)
        da = da_est.predict_batch(pils, out_h=64, out_w=64)
        gs = [compute_depth_gauges(da[i], gt_depth_3d[i], gt_fg_3d[i]) for i in range(n_3d)]
        sh = [compute_laplacian_sharpness(p) for p in pils]
        # Also run blind SubPredictor3DHead on generated latents to measure model-internal fg IoU!
        t_low = torch.full((n_3d,), 0.10, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, p3d = wrapped(
                z_out.to(device), t_low,
                uncond_emb.expand(n_3d, -1, -1), uncond_mask.expand(n_3d, -1),
                undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=True,
            )
        sp_ious = []
        for i in range(n_3d):
            pm = (p3d["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5).astype(np.float64)
            gm = (gt_fg_3d[i] > 0.5).astype(np.float64)
            sp_ious.append(float((pm * gm).sum() / max(1.0, ((pm + gm) > 0.5).sum())))
        agg = {k: round(float(np.mean([g[k] for g in gs])), 4) for k in gs[0]}
        agg["subpred_fg_iou"] = round(float(np.mean(sp_ious)), 4)
        agg["laplacian_sharpness"] = round(float(np.mean(sh)), 6)
        return pils, agg

    print("=== [5/6] DIAGNOSTIC A: ZERO-TRAINING SIGMA-BAND LESION (H5) ===", flush=True)
    band_names = ["full", "high_mid", "t_ge_020", "smooth_taper", "high_only", "mid_only", "low_only", "off"]
    sigma_band_results: Dict[str, Dict[str, float]] = {}
    sigma_band_pils: Dict[str, List[Image.Image]] = {}
    u_3d_dev = u_3d.to(device)
    for bname in band_names:
        t0 = time.monotonic()
        z_b = _sample_with_schedule(
            wrapped, cond_3d, cmask_3d, uncond_emb, uncond_mask,
            undertone=u_3d_dev,
            schedule_fn=make_sigma_band_schedule(bname),
            uncond_uses_hip=False,
            steps=args.steps,
            seed=4200,
        )
        pils_b, metrics_b = _eval_3d_samples(z_b)
        sigma_band_results[bname] = metrics_b
        sigma_band_pils[bname] = pils_b
        print(
            f"  [BAND {bname:12s}] r_raw={metrics_b['r_raw']:.4f} | r_detrend={metrics_b['r_detrend']:.4f} | "
            f"r_grad={metrics_b['r_grad']:.4f} | fg_iou={metrics_b['fg_iou']:.4f} | "
            f"sp_iou={metrics_b['subpred_fg_iou']:.4f} | sharp={metrics_b['laplacian_sharpness']:.5f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    print("=== [6/6] DIAGNOSTIC B: 16-CHANNEL GROUP ABLATION + LEVEL-1 SOFT BLOB + COCO RE-AUDIT ===", flush=True)
    ablation_specs: List[Tuple[str, torch.Tensor, str]] = [
        ("drop_depth", mask_undertone_channels(u_3d_dev, drop_groups=("depth",)), "true"),
        ("drop_normals", mask_undertone_channels(u_3d_dev, drop_groups=("normals",)), "true"),
        ("drop_grad_depth", mask_undertone_channels(u_3d_dev, drop_groups=("grad_depth",)), "true"),
        ("drop_masks", mask_undertone_channels(u_3d_dev, drop_groups=("masks",)), "true"),
        ("drop_simplex_clusters", mask_undertone_channels(u_3d_dev, drop_groups=("simplex_clusters",)), "true"),
        ("drop_local_3d", mask_undertone_channels(u_3d_dev, drop_groups=("local_3d",)), "true"),
        ("drop_clay_luma", mask_undertone_channels(u_3d_dev, drop_groups=("clay_luma",)), "true"),
        ("only_depth", mask_undertone_channels(u_3d_dev, keep_only_groups=("depth",)), "true"),
        ("only_depth_normals_masks", mask_undertone_channels(u_3d_dev, keep_only_groups=("depth", "normals", "masks")), "true"),
        ("soft_blob_sigma3_level1", coarsen_undertone_to_soft_blob(u_3d_dev, sigma=3.0), "true"),
        ("wrong_scene", u_3d_dev, "wrong_scene"),
    ]
    channel_ablation_results: Dict[str, Dict[str, float]] = {"full_16ch": sigma_band_results["full"]}
    ablation_pils: Dict[str, List[Image.Image]] = {}
    full_sched = make_sigma_band_schedule("full")
    for aname, u_ab, u_mode in ablation_specs:
        t0 = time.monotonic()
        z_a = _sample_with_schedule(
            wrapped, cond_3d, cmask_3d, uncond_emb, uncond_mask,
            undertone=u_ab,
            schedule_fn=full_sched,
            uncond_uses_hip=False,
            undertone_mode=u_mode,
            steps=args.steps,
            seed=4200,
        )
        pils_a, metrics_a = _eval_3d_samples(z_a)
        channel_ablation_results[aname] = metrics_a
        if aname in ("only_depth", "drop_depth", "drop_masks", "drop_normals", "soft_blob_sigma3_level1", "wrong_scene"):
            ablation_pils[aname] = pils_a
        dr = metrics_a["r_detrend"] - sigma_band_results["full"]["r_detrend"]
        print(
            f"  [ABL {aname:24s}] r_raw={metrics_a['r_raw']:.4f} | r_detrend={metrics_a['r_detrend']:.4f} ({dr:+.4f}) | "
            f"r_grad={metrics_a['r_grad']:.4f} | fg_iou={metrics_a['fg_iou']:.4f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    # Diagnostic C: Non-cheat COCO val2017 audit (blind subpred + 3D-locked full vs smooth_taper vs bare)
    coco_noncheat: Dict[str, Any] = {"available": False}
    if len(coco_pils) > 0:
        t_low_c = torch.full((len(coco_pils),), 0.10, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, p3d_cb = wrapped(
                lat_coco.to(device), t_low_c,
                uncond_emb.expand(len(coco_pils), -1, -1), uncond_mask.expand(len(coco_pils), -1),
                undertone=None, hip_scale=0.0, undertone_mode="off", return_3d_pred=True,
            )
        cb_gs = [compute_depth_gauges(p3d_cb["depth_inv"][i, 0], coco_depths[i], fg_coco_list[i]) for i in range(len(coco_pils))]
        blind_agg = {k: round(float(np.mean([g[k] for g in cb_gs])), 4) for k in cb_gs[0]}

        n_c8 = min(8, len(coco_pils))
        u_c8 = u_coco[:n_c8].to(device)
        coco_gen_agg: Dict[str, Dict[str, float]] = {}
        for cname, sched_k in (("bare_off", "off"), ("hip_full", "full"), ("hip_t_ge_020", "t_ge_020"), ("hip_smooth_taper", "smooth_taper")):
            zc = _sample_with_schedule(
                wrapped, cond_coco[:n_c8], cmask_coco[:n_c8], uncond_emb, uncond_mask,
                undertone=u_c8,
                schedule_fn=make_sigma_band_schedule(sched_k),
                uncond_uses_hip=False,
                steps=args.steps,
                seed=6600,
                batch_size=8,
            )
            pc = _vae_decode_latents(vae, zc, mean_128, std_128, device=device)
            dc = da_est.predict_batch(pc, out_h=64, out_w=64)
            cg = [compute_depth_gauges(dc[i], coco_depths[i], fg_coco_list[i]) for i in range(n_c8)]
            sh_c = [compute_laplacian_sharpness(p) for p in pc]
            coco_gen_agg[cname] = {k: round(float(np.mean([g[k] for g in cg])), 4) for k in cg[0]}
            coco_gen_agg[cname]["laplacian_sharpness"] = round(float(np.mean(sh_c)), 6)
            print(f"  [COCO {cname:16s}] {coco_gen_agg[cname]}", flush=True)

        coco_noncheat = {
            "available": True,
            "num_photos": len(coco_pils),
            "blind_rgb_subpred_noncheat": blind_agg,
            "generation_8photo_noncheat": coco_gen_agg,
            "val2017_caption_audit": coco_caption_audit,
        }

    # Same-geometry re-skin comparison across full vs t_ge_020 vs smooth_taper (4 scenes x 1 new style)
    n_rs = 4
    rs_cond = cond_rs[0:1].expand(n_rs, -1, -1)
    rs_mask = cmask_rs[0:1].expand(n_rs, -1)
    reskin_band_metrics: Dict[str, Dict[str, float]] = {}
    reskin_band_pils: Dict[str, List[Image.Image]] = {}
    for bname in ("full", "t_ge_020", "smooth_taper", "high_mid"):
        z_r = _sample_with_schedule(
            wrapped, rs_cond, rs_mask, uncond_emb, uncond_mask,
            undertone=u_3d_dev[:n_rs],
            schedule_fn=make_sigma_band_schedule(bname),
            uncond_uses_hip=False,
            steps=args.steps,
            seed=7100,
            batch_size=4,
        )
        p_r = _vae_decode_latents(vae, z_r, mean_128, std_128, device=device)
        d_r = da_est.predict_batch(p_r, out_h=64, out_w=64)
        g_r = [compute_depth_gauges(d_r[i], gt_depth_3d[i], gt_fg_3d[i]) for i in range(n_rs)]
        reskin_band_metrics[bname] = {k: round(float(np.mean([g[k] for g in g_r])), 4) for k in g_r[0]}
        reskin_band_metrics[bname]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in p_r])), 6)
        reskin_band_pils[bname] = p_r

    # Build Visual Diagnostic Contact Sheets (pure 3D geometric scenes — zero human/minor prompts)
    sel_idx = [0, 3, 6, 10, 14, 18]
    sheet1_rows = []
    sheet1_labels = []
    for idx in sel_idx:
        sheet1_labels.append(f"eval #{idx}\n{specs[idx].assembly[:12]}")
        sheet1_rows.append([
            _clay_to_pil(bundles[idx].undertone[15]),
            sigma_band_pils["full"][idx],
            sigma_band_pils["t_ge_020"][idx],
            sigma_band_pils["smooth_taper"][idx],
            sigma_band_pils["high_mid"][idx],
            sigma_band_pils["high_only"][idx],
            sigma_band_pils["off"][idx],
        ])
    sheet1 = _make_contact_sheet(
        sheet1_rows,
        [
            "3D Clay Ref",
            f"Full (dt={sigma_band_results['full']['r_detrend']:.2f})",
            f"t>=0.20 (dt={sigma_band_results['t_ge_020']['r_detrend']:.2f})",
            f"Taper (dt={sigma_band_results['smooth_taper']['r_detrend']:.2f})",
            f"Hi+Mid (dt={sigma_band_results['high_mid']['r_detrend']:.2f})",
            f"HiOnly (dt={sigma_band_results['high_only']['r_detrend']:.2f})",
            f"Off (dt={sigma_band_results['off']['r_detrend']:.2f})",
        ],
        row_labels=sheet1_labels,
        title="Stage 0 Diagnostic A: Zero-Training Sigma-Band Lesion (Plane-Detrended Depth r = dt)",
        tile_size=224,
    )
    sheet1.save(out_dir / "sheet_s0_1_sigma_band_lesion.png")

    sheet2_rows = []
    sheet2_labels = []
    for idx in sel_idx[:5]:
        sheet2_labels.append(f"eval #{idx}\n{specs[idx].assembly[:12]}")
        sheet2_rows.append([
            _clay_to_pil(bundles[idx].undertone[15]),
            sigma_band_pils["full"][idx],
            ablation_pils["only_depth"][idx],
            ablation_pils["drop_depth"][idx],
            ablation_pils["drop_masks"][idx],
            ablation_pils["soft_blob_sigma3_level1"][idx],
            ablation_pils["wrong_scene"][idx],
        ])
    sheet2 = _make_contact_sheet(
        sheet2_rows,
        [
            "3D Clay Ref",
            f"Full 16ch ({channel_ablation_results['full_16ch']['r_detrend']:.2f})",
            f"Depth Only ({channel_ablation_results['only_depth']['r_detrend']:.2f})",
            f"No Depth ({channel_ablation_results['drop_depth']['r_detrend']:.2f})",
            f"No Masks ({channel_ablation_results['drop_masks']['r_detrend']:.2f})",
            f"Soft Blob L1 ({channel_ablation_results['soft_blob_sigma3_level1']['r_detrend']:.2f})",
            f"Wrong Scene ({channel_ablation_results['wrong_scene']['r_detrend']:.2f})",
        ],
        row_labels=sheet2_labels,
        title="Stage 0 Diagnostic B: 16-Channel Load-Bearing Ablation & Level-1 Soft-Blob Baseline",
        tile_size=224,
    )
    sheet2.save(out_dir / "sheet_s0_2_channel_ablation_and_soft_blob.png")

    # Quick decision synthesis directly in summary.json
    full_dt = sigma_band_results["full"]["r_detrend"]
    t20_dt = sigma_band_results["t_ge_020"]["r_detrend"]
    taper_dt = sigma_band_results["smooth_taper"]["r_detrend"]
    hm_dt = sigma_band_results["high_mid"]["r_detrend"]

    summary = {
        "experiment": "imprint_3d_stage0_diagnostic_v1",
        "wall_sec": round(time.monotonic() - t_start, 1),
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint": f"{args.hf_repo}/{args.ckpt_path_in_repo}",
        "checkpoint_load_receipt": load_receipt,
        "teacher_qwen21_noncheat_gauges": teacher_gauges,
        "weights_and_liveness_audit": weight_and_live,
        "diagnostic_a_sigma_band_lesion": sigma_band_results,
        "diagnostic_b_channel_ablation": channel_ablation_results,
        "diagnostic_b_reskin_by_band": reskin_band_metrics,
        "diagnostic_c_coco_val2017_noncheat": coco_noncheat,
        "design_takeaways": {
            "h5_t_ge_020_vs_full_detrend_delta": round(t20_dt - full_dt, 4),
            "h5_smooth_taper_vs_full_detrend_delta": round(taper_dt - full_dt, 4),
            "h5_high_mid_vs_full_detrend_delta": round(hm_dt - full_dt, 4),
            "only_depth_vs_full_16ch_detrend_delta": round(channel_ablation_results["only_depth"]["r_detrend"] - full_dt, 4),
            "soft_blob_level1_detrend_drop": round(channel_ablation_results["soft_blob_sigma3_level1"]["r_detrend"] - full_dt, 4),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== STAGE 0 DIAGNOSTIC COMPLETE in {summary['wall_sec']:.1f}s ===", flush=True)
    print(json.dumps(summary["design_takeaways"], indent=2), flush=True)

    if tok_hf:
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet_s0_1_sigma_band_lesion.png",
            "sheet_s0_2_channel_ablation_and_soft_blob.png",
        ):
            fp = out_dir / fname
            if fp.is_file():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{args.hf_upload_prefix}/{fname}",
                    repo_id=args.hf_repo,
                    repo_type="model",
                )
        print(f"Uploaded Stage 0 receipts to {args.hf_repo}/{args.hf_upload_prefix}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
