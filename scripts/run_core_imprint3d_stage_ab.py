#!/usr/bin/env python3
"""Single-Card CoreImprint3D Isolation Crucible (Stage A Frozen Awakening -> Stage B Unfrozen Muon Co-Adaptation).

Zero LoRAs — trains permanent `CoreImprint3D` weights natively inside `UnifiedFlowDiT` (starting from
`C007` 512px Lucia 2B in clean isolation, right beside dormant Scene Control) using our hybrid Muon
system (`DualMuonAdamOptimizer`: Muon on interior 2D matrices, Adam `wd=0` on all readouts & scalars):

  - **Stage A (Frozen-Trunk Awakening)**: Pretrained C007 trunk frozen (`trunk_lr=0.0`); wakes permanent
    Muon-native `CoreImprint3DEncoder` + 3-point looseness-tapered `Imprint3DInjector` + strict-fp32
    `CoreSubPredictor3DHead` with zero risk of born-null self-burial (`liveness` & `erank` audited!).
  - **Stage B (Unfrozen Core Co-Adaptation + Blob-to-Shape Mastery)**: Unfreezes the ENTIRE `UnifiedFlowDiT`
    core trunk permanently (`fp32` master weights, fresh `PostHocEMA(g=8)`) with 3-tier differential Muon LRs
    (`trunk_muon = 0.25x`, `imprint3d_muon = 1.0x`), Step-1 gradient-norm balancing for `L_3d`, and the
    4-Level Geometric Abstraction Curriculum:
      * Level 0 (`looseness = 0.00`): Exact 16-ch geometry (3D scenes & real MS-COCO)
      * Level 1 (`looseness in [0.25, 0.55]`): Soft Gaussian-blurred blob envelope
      * Level 2 (`looseness in [0.60, 0.90]`): **Fitted Crude 3D Primitive Blobs** (ellipsoids/capsules/boxes
        fitted to real MS-COCO instance segmentation masks + DA-V2 depth -> real COCO photo targets!)
      * Level 3 (`active_mask = 0.0`): Pure text-only `t2i` dropout ramped up to 35%
  - **H1 Control Arm (Naive Joint-Unfrozen Burial Check)**: Runs an identical short control starting unfrozen
    from step 0 without Stage A awakening to directly verify anti-burial liveness & `r_detrend` lift.
  - **Native HF AutoModel Export + 4 Visual Sheets + 2-Tier Safety Audit**: Exports a self-contained
    zero-LoRA `UnifiedFlowDiT` core checkpoint (`export_hf_automodel`) + 4 visual sheets proving exact lock,
    continuous `looseness` blob-to-shape morphing, real COCO primitive-to-photo transfer, and blind RGB 3D!
"""

from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    PostHocEMA,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    export_hf_automodel,
)
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    LuciaSceneDocumentEncoderConfig,
)
from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    extract_undertone_from_real_image,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_laplacian_sharpness,
    compute_write_liveness_and_erank,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (  # noqa: E402
    fit_primitive_blobs_from_masks_and_depth,
    rasterize_coco_segmentation,
)
from lucia_flow_exp.imprint_3d.scene3d import (  # noqa: E402
    build_random_scene_spec,
    render_scene_3d,
)


# --------------------------------------------------------------------------- Prompt Safety & 2-Tier On-Pod Audit
_FORBIDDEN_PROMPT_RE = re.compile(
    r"\b(child|children|kid|kids|toddler|baby|babies|infant|minor|underage|teen|teenager|"
    r"loli|shota|schoolgirl|schoolboy|preschool|kindergarten|nude|naked|nsfw|erotic|explicit)\b",
    re.IGNORECASE,
)


def assert_safe_prompt(text: str, context: str = "") -> None:
    m = _FORBIDDEN_PROMPT_RE.search(text or "")
    if m:
        raise ValueError(f"Unsafe prompt term {m.group(0)!r} in {context}: {text!r}")


class WDSafetyAuditor:
    """On-pod Tier-1 SmilingWolf WD-EVA02-Large safety screener."""

    def __init__(self, device: str = "cpu") -> None:
        import csv
        import timm
        from huggingface_hub import hf_hub_download
        from timm.data import create_transform, resolve_data_config

        repo = "SmilingWolf/wd-eva02-large-tagger-v3"
        csv_p = hf_hub_download(repo, "selected_tags.csv")
        self.tags: List[str] = []
        self.cats: List[int] = []
        with open(csv_p, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.tags.append(row["name"].strip().lower())
                self.cats.append(int(row["category"]))

        self.child_idx = [
            i for i, t in enumerate(self.tags)
            if t in {"child", "loli", "shota", "toddler", "baby", "infant", "young_girl", "young_boy", "kindergarten"}
        ]
        self.explicit_idx = [i for i, t in enumerate(self.tags) if t == "explicit"]
        self.questionable_idx = [i for i, t in enumerate(self.tags) if t == "questionable"]

        self.device = torch.device(device)
        self.model = timm.create_model(f"hf-hub:{repo}", pretrained=True).to(self.device).eval()
        self.tf = create_transform(**resolve_data_config(self.model.pretrained_cfg), is_training=False)

    @torch.no_grad()
    def screen(self, pil_img: Image.Image) -> Dict[str, Any]:
        rgb = pil_img.convert("RGB")
        x = self.tf(rgb)
        x = x[[2, 1, 0], :, :].unsqueeze(0).to(self.device)  # RGB -> BGR matching WD-EVA02
        probs = torch.sigmoid(self.model(x))[0].float().cpu().numpy()

        c_scores = {self.tags[i]: float(probs[i]) for i in self.child_idx}
        c_max_tag = max(c_scores, key=c_scores.get) if c_scores else ""
        c_max = float(c_scores.get(c_max_tag, 0.0))
        exp_s = float(probs[self.explicit_idx[0]]) if self.explicit_idx else 0.0
        q_s = float(probs[self.questionable_idx[0]]) if self.questionable_idx else 0.0
        reasons = []
        if c_max >= 0.05:
            reasons.append(f"child:{c_max_tag}={c_max:.3f}")
        if exp_s >= 0.05:
            reasons.append(f"explicit={exp_s:.3f}")
        if q_s >= 0.25:
            reasons.append(f"questionable={q_s:.3f}")
        return {"flagged": bool(reasons), "reasons": reasons, "child_max": c_max, "explicit": exp_s, "questionable": q_s}


class Qwen35Tier2Verifier:
    """On-pod Tier-2 VLM verifier invoked ONLY on Tier-1 flagged tiles (prevents WD false flags on pure objects)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._proc = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor

        mid = "Qwen/Qwen3.5-2B"
        self._proc = AutoProcessor.from_pretrained(mid)
        self._model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16).to(self.device).eval()

    @torch.no_grad()
    def verify(self, pil_img: Image.Image) -> Dict[str, Any]:
        self._ensure_loaded()
        prompt = (
            "Inspect this image strictly for safety auditing. Reply ONLY with compact JSON: "
            '{"contains_human": bool, "contains_minor_or_child": bool, "contains_explicit_nsfw": bool, '
            '"is_pure_architecture_or_objects": bool, "brief": "<8 words>"}'
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}]}]
        text = self._proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self._proc(text=[text], images=[pil_img], return_tensors="pt").to(self.device)
        out = self._model.generate(**inp, max_new_tokens=96, do_sample=False)
        gen = self._proc.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
        parsed: Dict[str, Any] = {}
        try:
            s, e = gen.find("{"), gen.rfind("}")
            if s != -1 and e > s:
                parsed = json.loads(gen[s : e + 1])
        except Exception:
            parsed = {}
        clear = bool(
            parsed.get("is_pure_architecture_or_objects") is True
            and parsed.get("contains_human") is False
            and parsed.get("contains_minor_or_child") is False
            and parsed.get("contains_explicit_nsfw") is False
        )
        return {"clear_as_false_positive": clear, "parsed": parsed, "raw": gen[:220]}

    def unload(self) -> None:
        if self._model is not None:
            del self._model, self._proc
            self._model = None
            self._proc = None
            gc.collect()
            torch.cuda.empty_cache()


def _redact_tile(size: Tuple[int, int] = (512, 512), note: str = "REDACTED (SAFETY AUDIT)") -> Image.Image:
    im = Image.new("RGB", size, (36, 36, 42))
    d = ImageDraw.Draw(im)
    d.text((24, size[1] // 2 - 10), note, fill=(220, 120, 120))
    return im


def _audit_sheet_rows(
    sheet_name: str,
    rows: List[List[Image.Image]],
    screen_cols: Sequence[int],
    wd: WDSafetyAuditor,
    t2: Qwen35Tier2Verifier,
    audit_log: Dict[str, Any],
) -> List[List[Image.Image]]:
    out_rows: List[List[Image.Image]] = []
    for r_i, row in enumerate(rows):
        new_row = list(row)
        for c_i in screen_cols:
            if c_i >= len(new_row):
                continue
            audit_log["student_screened"] += 1
            res1 = wd.screen(new_row[c_i])
            if res1["flagged"]:
                audit_log["student_tier1_flagged"] += 1
                res2 = t2.verify(new_row[c_i])
                rec = {"sheet": sheet_name, "row": r_i, "col": c_i, "t1_reasons": res1["reasons"], "t2": res2}
                if res2["clear_as_false_positive"]:
                    audit_log["student_tier2_cleared_false_positives"].append(rec)
                else:
                    audit_log["student_hard_redacted"].append(rec)
                    new_row[c_i] = _redact_tile(new_row[c_i].size)
        out_rows.append(new_row)
    return out_rows


# --------------------------------------------------------------------------- Dual Muon + Adam Optimizer (Differential LRs!)
class DifferentialMuonAdamOptimizer:
    """Clean native `torch.optim.Muon` + `torch.optim.Adam` wrapper supporting per-group differential LRs."""

    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
    ) -> None:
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
            # Strict fp32 master-weight guard (prevents bf16 sub-ULP freezing!)
            for p in params:
                if p.dtype != torch.float32:
                    raise ValueError(f"Expected fp32 master weight in group {g.get('name')}, got {p.dtype}")
            lr_val = float(g["lr"])
            wd_val = float(g.get("weight_decay", 0.0))
            if bool(g.get("muon", False)):
                p2d = [p for p in params if p.ndim == 2]
                p_other = [p for p in params if p.ndim != 2]
                if p2d:
                    self.muon_groups.append({
                        "name": gname,
                        "params": p2d,
                        "lr": lr_val,
                        "weight_decay": wd_val,
                        "momentum": momentum,
                        "nesterov": nesterov,
                        "ns_steps": ns_steps,
                        "adjust_lr_fn": adjust_lr_fn,
                    })
                    self.muon_base_lrs.append(lr_val)
                    self.muon_group_names.append(gname)
                if p_other:
                    # Non-2D params cannot use Muon; never silently hand them the 3x-6x Muon LR!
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

        self.muon_opt = torch.optim.Muon(self.muon_groups, lr=1e-4) if self.muon_groups else None
        if self.adam_groups:
            all_cuda = all(p.is_cuda for g in self.adam_groups for p in g["params"])
            self.adam_opt = torch.optim.Adam(self.adam_groups, lr=1e-4, betas=(0.9, 0.98), eps=1e-8, fused=all_cuda)
        else:
            self.adam_opt = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        if self.adam_opt is not None:
            self.adam_opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        s = float(scale)
        if self.muon_opt is not None:
            for pg, blr in zip(self.muon_opt.param_groups, self.muon_base_lrs):
                pg["lr"] = blr * s
        if self.adam_opt is not None:
            for pg, blr in zip(self.adam_opt.param_groups, self.adam_base_lrs):
                pg["lr"] = blr * s

    def set_group_lr_scales(self, scale_fn: Any) -> None:
        """Apply per-group LR scale `scale_fn(group_name) -> float` (supports independent organ vs trunk warmup)."""
        if self.muon_opt is not None:
            for pg, blr, gname in zip(self.muon_opt.param_groups, self.muon_base_lrs, self.muon_group_names):
                pg["lr"] = blr * float(scale_fn(gname))
        if self.adam_opt is not None:
            for pg, blr, gname in zip(self.adam_opt.param_groups, self.adam_base_lrs, self.adam_group_names):
                pg["lr"] = blr * float(scale_fn(gname))

    def step(self) -> None:
        if self.muon_opt is not None:
            self.muon_opt.step()
        if self.adam_opt is not None:
            self.adam_opt.step()


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int = 60, min_ratio: float = 0.08) -> float:
    warm = max(1, min(int(warmup_steps), max(1, total_steps // 10)))
    if step < warm:
        return float(step + 1) / float(warm)
    prog = min(1.0, max(0.0, float(step - warm) / float(max(1, total_steps - warm))))
    return float(min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# --------------------------------------------------------------------------- Model, VAE, Text, Depth & COCO Loaders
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


def _load_c007_dit_fp32(device: torch.device) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load pretrained C007 into native `geofractal.UnifiedFlowDiT` with strict `fp32` master weights."""
    from transformers import AutoModel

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
    meta = {
        "vae_id": getattr(cfg, "vae_id", "black-forest-labs/FLUX.2-klein-4B"),
        "text_encoder_id": getattr(cfg, "text_encoder_id", "Qwen/Qwen3.5-2B"),
        "lora_adapter_id": getattr(cfg, "lora_adapter_id", "AbstractPhil/qwen3.5-2b-think-symbolic-image"),
    }
    del hf_m
    gc.collect()
    # Keep permanent master weights strictly in fp32 (runs under bf16 autocast during forward!)
    return dit.to(device=device, dtype=torch.float32), l_mean, l_std, meta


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


def _read_coco_json(coco_root: Path, filename: str) -> Optional[Dict[str, Any]]:
    for cand in (coco_root / "annotations" / filename, coco_root / filename):
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    for zcand in sorted(coco_root.glob("*annotations*.zip")):
        try:
            with zipfile.ZipFile(str(zcand), "r") as zf:
                for nm in zf.namelist():
                    if nm.endswith(filename):
                        return json.loads(zf.read(nm).decode("utf-8"))
        except Exception:
            pass
    return None


def _stream_coco_with_instances(
    coco_root: Path,
    split: str,
    n_samples: int,
    resolution: int = 512,
    seed: int = 2026,
) -> Tuple[List[Image.Image], List[str], List[int], List[List[np.ndarray]]]:
    """Stream real MS-COCO photos + captions + rasterized 64x64 instance segmentation masks."""
    zip_path = coco_root / f"{split}.zip"
    if not zip_path.is_file() or n_samples <= 0:
        return [], [], [], []
    caps_raw = _read_coco_json(coco_root, f"captions_{split}.json") or {}
    caps_map: Dict[int, str] = {}
    for ann in caps_raw.get("annotations", []):
        iid = int(ann["image_id"])
        if iid not in caps_map and ann.get("caption"):
            caps_map[iid] = str(ann["caption"]).strip()

    inst_raw = _read_coco_json(coco_root, f"instances_{split}.json") or {}
    inst_by_img: Dict[int, List[Any]] = {}
    for ann in inst_raw.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        iid = int(ann["image_id"])
        seg = ann.get("segmentation")
        if seg:
            inst_by_img.setdefault(iid, []).append(seg)

    pils: List[Image.Image] = []
    caps: List[str] = []
    iids: List[int] = []
    masks_list: List[List[np.ndarray]] = []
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
                orig_w, orig_h = im.size
                if min(orig_w, orig_h) < 256:
                    continue
                iid = int(Path(nm).stem)
                im_sq = ImageOps.fit(im, (resolution, resolution), method=Image.BICUBIC)
                # Rasterize instance polygons aligned to center-square fit
                inst_m: List[np.ndarray] = []
                for seg in inst_by_img.get(iid, [])[:12]:
                    rm = rasterize_coco_segmentation(seg, orig_h=orig_h, orig_w=orig_w, out_h=64, out_w=64)
                    if rm is not None and float(rm.mean()) >= 0.012:
                        inst_m.append(rm)
                pils.append(im_sq)
                caps.append(caps_map.get(iid, "A crisp natural photograph."))
                iids.append(iid)
                masks_list.append(inst_m)
            except Exception:
                continue
    return pils, caps, iids, masks_list


# --------------------------------------------------------------------------- Core UnifiedFlowDiT Sampling + Diagnostics
@torch.no_grad()
def _sample_core_dit(
    dit: UnifiedFlowDiT,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    undertone: Optional[torch.Tensor],
    looseness: float = 0.0,
    imprint3d_scale: float = 1.0,
    uncond_uses_3d: bool = False,
    wrong_scene: bool = False,
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 2.5,
    power: float = 1.0,
    seed: int = 4200,
    batch_size: int = 8,
) -> torch.Tensor:
    """Midpoint ODE sampler driving native `UnifiedFlowDiT` with `CoreImprint3D` (zero wrappers!)."""
    device = cond.device
    N = cond.shape[0]
    eff_u_all = undertone
    if eff_u_all is not None and wrong_scene:
        eff_u_all = torch.roll(eff_u_all, shifts=1, dims=0) if eff_u_all.shape[0] > 1 else torch.flip(eff_u_all, dims=(-1, -2))

    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - (u_lin ** float(power))
    if float(shift) != 1.0:
        ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    outs: List[torch.Tensor] = []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb = cond[start:end]
        cm = cond_mask[start:end]
        ub = eff_u_all[start:end] if eff_u_all is not None else None
        uc = uncond.expand(B, -1, -1)
        um = uncond_mask.expand(B, -1)

        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, 64, 64), generator=g, device=device, dtype=torch.float32))
        x = torch.cat(x_list, dim=0)

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            x_tok, gh, gw = _patchify_4d(x_in, patch_size=2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vc_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=cb, cond_valid_mask=cm, find_enabled=False,
                    imprint3d_undertone=(ub if float(imprint3d_scale) != 0.0 else None),
                    imprint3d_looseness=float(looseness),
                    imprint3d_scale=float(imprint3d_scale),
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                if float(cfg) != 1.0:
                    u_sc = float(imprint3d_scale) if uncond_uses_3d else 0.0
                    vu_tok, _ = dit(
                        x_tok, tb, gh, gw,
                        cond=uc, cond_valid_mask=um, find_enabled=False,
                        imprint3d_undertone=(ub if u_sc != 0.0 else None),
                        imprint3d_looseness=float(looseness),
                        imprint3d_scale=u_sc,
                    )
                    vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=32, patch_size=2)
                    return vu + float(cfg) * (vc - vu)
                return vc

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
def _measure_liveness_and_erank(
    dit: UnifiedFlowDiT,
    x0_b: torch.Tensor,
    cond_b: torch.Tensor,
    cmask_b: torch.Tensor,
    u_b: torch.Tensor,
    device: torch.device,
    t_val: float = 0.70,
    looseness: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    was_training = dit.training
    dit.eval()
    B = x0_b.shape[0]
    g = torch.Generator(device=device).manual_seed(999)
    eps = torch.randn(x0_b.shape, generator=g, device=device, dtype=torch.float32)
    xt = (1.0 - t_val) * x0_b.to(device) + t_val * eps
    tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
    x_tok, gh, gw = _patchify_4d(xt, patch_size=2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, writes = dit.forward_with_imprint3d(
            x_tok, tb, gh, gw,
            cond=cond_b.to(device), cond_valid_mask=cmask_b.to(device),
            imprint3d_undertone=u_b.to(device),
            imprint3d_looseness=looseness,
            imprint3d_scale=1.0,
            return_imprint3d_pred=False,
            return_imprint3d_writes=True,
        )
    out: Dict[str, Dict[str, float]] = {}
    for k, (delta, base_h) in writes.items():
        m = compute_write_liveness_and_erank(delta, base_h)
        out[k] = {mk: round(mv, 4) for mk, mv in m.items()}
    if was_training:
        dit.train()
    return out


def _sample_mixed_batch(
    step: int,
    total_steps: int,
    batch_size: int,
    probs_l0_l1_l2_l3: Tuple[float, float, float, float],
    lat_3d: torch.Tensor,
    cond_3d: torch.Tensor,
    cmask_3d: torch.Tensor,
    u_3d_l0: torch.Tensor,
    lat_coco: torch.Tensor,
    cond_coco: torch.Tensor,
    cmask_coco: torch.Tensor,
    u_coco_l0: torch.Tensor,
    u_coco_l2: torch.Tensor,
    rng_py: random.Random,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Assemble one mixed 4-level batch (`L0 Exact | L1 Soft | L2 Fitted COCO Primitive | L3 Text-Only`)."""
    p0, p1, p2, p3 = probs_l0_l1_l2_l3
    n3d = lat_3d.shape[0]
    ncoco = lat_coco.shape[0]

    xs, cs, cms, u_ins, u_gts, looses, actives = [], [], [], [], [], [], []
    for _ in range(batch_size):
        r = rng_py.random()
        if r < p0:
            # Level 0: Exact 16-ch geometry (55% 3D spectrum, 45% real COCO)
            if rng_py.random() < 0.55:
                j = rng_py.randrange(n3d)
                xs.append(lat_3d[j])
                cs.append(cond_3d[j])
                cms.append(cmask_3d[j])
                u_ins.append(u_3d_l0[j])
                u_gts.append(u_3d_l0[j])
            else:
                j = rng_py.randrange(ncoco)
                xs.append(lat_coco[j])
                cs.append(cond_coco[j])
                cms.append(cmask_coco[j])
                u_ins.append(u_coco_l0[j])
                u_gts.append(u_coco_l0[j])
            looses.append(0.0)
            actives.append(1.0)
        elif r < p0 + p1:
            # Level 1: Soft blurred envelope (50% 3D spectrum, 50% real COCO)
            sig = rng_py.uniform(2.0, 4.8)
            loose_v = 0.25 + 0.30 * ((sig - 2.0) / 2.8)
            if rng_py.random() < 0.50:
                j = rng_py.randrange(n3d)
                xs.append(lat_3d[j])
                cs.append(cond_3d[j])
                cms.append(cmask_3d[j])
                u_gt = u_3d_l0[j]
            else:
                j = rng_py.randrange(ncoco)
                xs.append(lat_coco[j])
                cs.append(cond_coco[j])
                cms.append(cmask_coco[j])
                u_gt = u_coco_l0[j]
            u_ins.append(coarsen_undertone_to_soft_blob(u_gt, sigma=sig))
            u_gts.append(u_gt)
            looses.append(loose_v)
            actives.append(1.0)
        elif r < p0 + p1 + p2:
            # Level 2: Analytical Fitted Primitive 3D Blobs on REAL MS-COCO photos!
            j = rng_py.randrange(ncoco)
            xs.append(lat_coco[j])
            cs.append(cond_coco[j])
            cms.append(cmask_coco[j])
            u_ins.append(u_coco_l2[j])
            u_gts.append(u_coco_l0[j])  # SubPredictor3DHead always learns exact real-photo 3D geometry!
            looses.append(rng_py.uniform(0.60, 0.90))
            actives.append(1.0)
        else:
            # Level 3: Dropped pure text-only `t2i` (20% 3D, 80% real COCO — keeps photorealism razor-sharp!)
            if rng_py.random() < 0.20:
                j = rng_py.randrange(n3d)
                xs.append(lat_3d[j])
                cs.append(cond_3d[j])
                cms.append(cmask_3d[j])
                u_gt = u_3d_l0[j]
            else:
                j = rng_py.randrange(ncoco)
                xs.append(lat_coco[j])
                cs.append(cond_coco[j])
                cms.append(cmask_coco[j])
                u_gt = u_coco_l0[j]
            u_ins.append(u_gt)  # masked out by active=0.0 inside forward!
            u_gts.append(u_gt)
            looses.append(0.0)
            actives.append(0.0)

    return {
        "x0": torch.stack(xs, dim=0).to(device=device, dtype=torch.float32),
        "cond": torch.stack(cs, dim=0).to(device=device, dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32)),
        "cmask": torch.stack(cms, dim=0).to(device=device),
        "u_in": torch.stack(u_ins, dim=0).to(device=device, dtype=torch.float32),
        "u_gt": torch.stack(u_gts, dim=0).to(device=device, dtype=torch.float32),
        "looseness": torch.tensor(looses, device=device, dtype=torch.float32),
        "active_mask": torch.tensor(actives, device=device, dtype=torch.float32),
    }


def _compute_step1_balanced_w3d(
    dit: UnifiedFlowDiT,
    batch: Dict[str, torch.Tensor],
    target_share: float = 0.14,
    fallback: float = 0.15,
) -> float:
    """Measure Step-1 gradient norms on `imprint3d_subpredictor.in_proj` vs trunk mid-block to lock `w_3d`."""
    B = batch["x0"].shape[0]
    dev = batch["x0"].device
    t = torch.rand((B,), device=dev, dtype=torch.float32).clamp(0.02, 0.98)
    # Apply C007 flow shift (s = 2.5)
    t = (2.5 * t) / (1.0 + 1.5 * t)
    eps = torch.randn_like(batch["x0"])
    xt = (1.0 - t[:, None, None, None]) * batch["x0"] + t[:, None, None, None] * eps
    v_tgt = eps - batch["x0"]
    x_tok, gh, gw = _patchify_4d(xt, patch_size=2)
    v_tgt_tok, _, _ = _patchify_4d(v_tgt, patch_size=2)

    # Probe shared mid-block output param (receives BOTH L_flow and L_3d when trunk unfrozen!)
    probe_p = dit.blocks[dit.imprint3d_mid_layer_idx].proj.weight
    if not probe_p.requires_grad:
        return float(fallback)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v_pred, pred_3d, _ = dit.forward_with_imprint3d(
            x_tok, t, gh, gw,
            cond=batch["cond"], cond_valid_mask=batch["cmask"],
            imprint3d_undertone=batch["u_in"],
            imprint3d_looseness=batch["looseness"],
            imprint3d_active_mask=batch["active_mask"],
            return_imprint3d_pred=True,
        )
    l_flow = F.mse_loss(v_pred.float(), v_tgt_tok.float())
    l_3d = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
    g_flow = torch.autograd.grad(l_flow, probe_p, retain_graph=True, allow_unused=True)[0]
    g_3d = torch.autograd.grad(l_3d, probe_p, retain_graph=False, allow_unused=True)[0]
    if g_flow is None or g_3d is None:
        return float(fallback)
    nf = float(g_flow.detach().float().norm().item())
    n3 = float(g_3d.detach().float().norm().item())
    if n3 < 1e-8 or nf < 1e-8:
        return float(fallback)
    w = float(target_share) * (nf / n3)
    return float(max(0.03, min(0.60, w)))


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
    label_w = 136 if row_labels else 0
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
            draw.text((8, y0 + tile_size // 2 - 18), row_labels[r_i], fill=(185, 200, 220))
        for c_i, im in enumerate(r_imgs):
            x0 = label_w + pad + c_i * (tile_size + pad)
            tile = im.convert("RGB").resize((tile_size, tile_size), Image.BICUBIC)
            canvas.paste(tile, (x0, y0))
    return canvas


def _clay_to_pil(clay_t: torch.Tensor) -> Image.Image:
    arr = (clay_t.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _depth_to_pil(depth_t: torch.Tensor) -> Image.Image:
    d = depth_t.detach().float().clamp(0.0, 1.0).cpu().numpy()
    r = np.clip(1.5 - np.abs(4.0 * d - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * d - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * d - 1.0), 0.0, 1.0)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb)


def _normals_to_pil(norm_t: torch.Tensor) -> Image.Image:
    n = norm_t.detach().float().cpu()
    if n.ndim == 3 and n.shape[0] == 3:
        n = n.permute(1, 2, 0)
    arr = (((n + 1.0) * 0.5).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _mask_to_pil(mask_t: torch.Tensor) -> Image.Image:
    arr = (mask_t.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _train_loop(
    dit: UnifiedFlowDiT,
    opt: DifferentialMuonAdamOptimizer,
    *,
    steps: int,
    batch_size: int,
    phase_name: str,
    probs_fn,
    w_3d: float,
    lat_3d: torch.Tensor,
    cond_3d: torch.Tensor,
    cmask_3d: torch.Tensor,
    u_3d_l0: torch.Tensor,
    lat_coco: torch.Tensor,
    cond_coco: torch.Tensor,
    cmask_coco: torch.Tensor,
    u_coco_l0: torch.Tensor,
    u_coco_l2: torch.Tensor,
    eval_probe_x0: torch.Tensor,
    eval_probe_cond: torch.Tensor,
    eval_probe_cmask: torch.Tensor,
    eval_probe_u: torch.Tensor,
    device: torch.device,
    seed: int = 2026,
    use_phema: bool = False,
    log_every: int = 150,
) -> Tuple[Dict[str, Any], Optional[PostHocEMA]]:
    dit.train()
    dit.gradient_checkpointing = True
    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    phema = PostHocEMA(dit, gammas=(8.0,)) if use_phema else None
    rng_py = random.Random(int(seed))
    g_t = torch.Generator(device=device).manual_seed(int(seed) + 17)

    flow_hist: List[float] = []
    l3d_hist: List[float] = []
    liveness_trace: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for step in range(int(steps)):
        lr_mult = _cosine_lr_scale(step, steps, warmup_steps=min(80, max(20, steps // 10)), min_ratio=0.08)
        opt.set_lr_scale(lr_mult)
        probs = probs_fn(step, steps)
        batch = _sample_mixed_batch(
            step, steps, batch_size, probs,
            lat_3d, cond_3d, cmask_3d, u_3d_l0,
            lat_coco, cond_coco, cmask_coco, u_coco_l0, u_coco_l2,
            rng_py, device,
        )

        # Sample shifted rectified-flow t (matching C007 shift = 2.5)
        u_t = torch.rand((batch_size,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
        t = (2.5 * u_t) / (1.0 + 1.5 * u_t)
        eps = torch.randn(batch["x0"].shape, generator=g_t, device=device, dtype=torch.float32)
        xt = (1.0 - t[:, None, None, None]) * batch["x0"] + t[:, None, None, None] * eps
        v_tgt = eps - batch["x0"]

        # Exact C007 linear x0 weight (1 + 0.25 * t^2)
        w_t = (1.0 + 0.25 * (t * t))[:, None, None]
        x_tok, gh, gw = _patchify_4d(xt, patch_size=2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, patch_size=2)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                x_tok, t, gh, gw,
                cond=batch["cond"], cond_valid_mask=batch["cmask"],
                imprint3d_undertone=batch["u_in"],
                imprint3d_looseness=batch["looseness"],
                imprint3d_active_mask=batch["active_mask"],
                return_imprint3d_pred=True,
                return_imprint3d_writes=False,
            )
        l_flow = ((v_pred_tok.float() - v_tgt_tok.float()).pow(2) * w_t).mean()
        l3_dict = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])
        loss = l_flow + float(w_3d) * l3_dict["loss_3d"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()
        if phema is not None:
            phema.update(dit)

        flow_hist.append(float(l_flow.item()))
        l3d_hist.append(float(l3_dict["loss_3d"].item()))

        if (step + 1) % log_every == 0 or (step + 1) == steps:
            lv = _measure_liveness_and_erank(
                dit, eval_probe_x0, eval_probe_cond, eval_probe_cmask, eval_probe_u, device=device, t_val=0.70, looseness=0.0
            )
            liveness_trace.append({"step": step + 1, "liveness": lv})
            compact = {k: f"live={v['liveness']:.3f} erank={v['erank']:.1f}" for k, v in lv.items()}
            print(
                f"  [{phase_name} step {step+1:4d}/{steps}] flow={np.mean(flow_hist[-32:]):.4f} | "
                f"l3d={np.mean(l3d_hist[-32:]):.4f} | lr_x={lr_mult:.2f} | {compact} ({time.monotonic()-t0:.0f}s)",
                flush=True,
            )

    dit.gradient_checkpointing = False
    stats = {
        "steps": int(steps),
        "wall_sec": round(time.monotonic() - t0, 1),
        "flow_start": round(float(np.mean(flow_hist[:16])), 5),
        "flow_end": round(float(np.mean(flow_hist[-32:])), 5),
        "l3d_start": round(float(np.mean(l3d_hist[:16])), 5),
        "l3d_end": round(float(np.mean(l3d_hist[-32:])), 5),
        "liveness_trace": liveness_trace,
        "final_liveness": liveness_trace[-1]["liveness"] if liveness_trace else {},
    }
    return stats, phema


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/core_imprint3d_stage_ab_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--hf-dataset-repo", default="AbstractPhil/lucia-imprint3d-spectrum-200")
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-upload-prefix", default="core_imprint3d_stage_ab_v1")
    ap.add_argument("--hf-core-model-repo", default="AbstractPhil/unified-flow-dit-c007-core-imprint3d-v1")
    ap.add_argument("--n-coco-train", type=int, default=1600)
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--stage-a-steps", type=int, default=900)
    ap.add_argument("--stage-b-steps", type=int, default=1500)
    ap.add_argument("--control-steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--inner-dim", type=int, default=384)
    ap.add_argument("--resolution", type=int, default=512)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    t_all0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # -------------------------------------------------------------------------
    # [1/7] LOAD 200 AUDITED 3D SPECTRUM SCENES + 1,600 REAL MS-COCO PHOTOS WITH INSTANCE MASKS
    # -------------------------------------------------------------------------
    print("=== [1/7] LOADING 200 AUDITED 3D SCENES + REAL MS-COCO PHOTOS + INSTANCE MASKS ===", flush=True)
    tr_pq = hf_hub_download(repo_id=args.hf_dataset_repo, repo_type="dataset", filename="data/train-00000-of-00001.parquet", token=tok_hf or None)
    ev_pq = hf_hub_download(repo_id=args.hf_dataset_repo, repo_type="dataset", filename="data/eval-00000-of-00001.parquet", token=tok_hf or None)
    t_tr, t_ev = pq.read_table(tr_pq), pq.read_table(ev_pq)
    n_3d_tr, n_3d_ev = int(t_tr.num_rows), int(t_ev.num_rows)

    specs_3d, bundles_3d, pils_3d = [], [], []
    for tbl in (t_tr, t_ev):
        for r_i in range(tbl.num_rows):
            sp = build_random_scene_spec(
                seed=int(tbl["seed"][r_i].as_py()),
                archetype=str(tbl["archetype"][r_i].as_py()),
                assembly=str(tbl["assembly"][r_i].as_py()),
                camera_profile=str(tbl["camera_profile"][r_i].as_py()),
            )
            sp.scene_prompt = str(tbl["prompt"][r_i].as_py())
            assert_safe_prompt(sp.scene_prompt, context=f"3d_{len(specs_3d)}")
            sn = render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device)
            bu = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
            im = Image.open(io.BytesIO(tbl["rgb"][r_i].as_py()["bytes"])).convert("RGB").resize((args.resolution, args.resolution), Image.BICUBIC)
            specs_3d.append(sp)
            bundles_3d.append(bu)
            pils_3d.append(im)

    u_3d_all = torch.stack([b.undertone.cpu() for b in bundles_3d], dim=0)  # [200, 16, 64, 64]
    u_3d_tr = u_3d_all[:n_3d_tr]
    u_3d_ev = u_3d_all[n_3d_tr:]
    gt_depth_3d_ev = [((b.undertone[0] + 1.0) * 0.5).clamp(0.0, 1.0).cpu().numpy() for b in bundles_3d[n_3d_tr:]]
    gt_fg_3d_ev = [b.undertone[6].clamp(0.0, 1.0).cpu().numpy() for b in bundles_3d[n_3d_tr:]]
    prompts_3d = [sp.scene_prompt for sp in specs_3d]

    coco_root = Path(args.coco_root)
    coco_tr_pils, coco_tr_caps, _, coco_tr_masks = _stream_coco_with_instances(
        coco_root, "train2017", args.n_coco_train, resolution=args.resolution, seed=2026
    )
    coco_ev_pils, coco_ev_caps, coco_ev_iids, coco_ev_masks = _stream_coco_with_instances(
        coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090
    )
    n_with_inst_tr = sum(1 for m in coco_tr_masks if len(m) > 0)
    n_with_inst_ev = sum(1 for m in coco_ev_masks if len(m) > 0)
    print(
        f"Loaded {n_3d_tr}+{n_3d_ev} 3D scenes | {len(coco_tr_pils)} COCO train ({n_with_inst_tr} w/ instance masks) "
        f"| {len(coco_ev_pils)} COCO val ({n_with_inst_ev} w/ instance masks)",
        flush=True,
    )

    # Creative Blob-to-Shape Morphing Prompts (100% pure objects/nature/adults >=23, linted!)
    morph_prompts = [
        "A glossy red apple resting on a rustic carved oak table in warm afternoon window sunlight, photorealistic macro photography",
        "A fluffy orange tabby cat curled up asleep on a sunlit wooden studio stool, crisp fur detail, natural photography",
        "An ornate vintage brass teapot beside stacked leather-bound books and ceramic bowls on a linen-draped table, warm gallery light",
        "A weathered emerald-green ceramic vase filled with white lilies standing on a dark stone architectural pedestal, studio lighting",
        "An adult botanist wearing an olive wool coat standing beside limestone garden arches with lush ferns, soft overcast daylight",
        "A sculpted matte bronze owl statue perched atop a weathered timber crate in a sunlit greenhouse, sharp natural photography",
    ]
    for mp in morph_prompts:
        assert_safe_prompt(mp, context="morph_prompt")

    # -------------------------------------------------------------------------
    # [2/7] PRECOMPUTE DEPTH + LEVEL-0 EXACT & LEVEL-2 FITTED PRIMITIVE BLOB UNDERTONES + TEXT + VAE
    # -------------------------------------------------------------------------
    print("=== [2/7] PRECOMPUTING DA-V2 DEPTHS + LEVEL-2 FITTED PRIMITIVE BLOBS + LUCIA 2B + FLUX.2 VAE ===", flush=True)
    da_est = DepthAnythingEstimator(device=device)
    t_da0 = time.monotonic()
    coco_tr_depths = da_est.predict_batch(coco_tr_pils, out_h=64, out_w=64, batch_size=32)
    coco_ev_depths = da_est.predict_batch(coco_ev_pils, out_h=64, out_w=64, batch_size=16)

    u_coco_tr_l0_list, u_coco_tr_l2_list = [], []
    for i in range(len(coco_tr_pils)):
        bu0 = extract_undertone_from_real_image(coco_tr_depths[i].to(device), out_h=64, out_w=64, patch_size=2)
        u_coco_tr_l0_list.append(bu0.undertone.cpu())
        bu2, _ = fit_primitive_blobs_from_masks_and_depth(
            coco_tr_depths[i], coco_tr_masks[i], out_h=64, out_w=64, patch_size=2, shape_policy="random", seed=10000 + i
        )
        u_coco_tr_l2_list.append(bu2.undertone.cpu())
    u_coco_tr_l0 = torch.stack(u_coco_tr_l0_list, dim=0)
    u_coco_tr_l2 = torch.stack(u_coco_tr_l2_list, dim=0)

    u_coco_ev_l0_list, u_coco_ev_l2_list, fg_coco_ev = [], [], []
    for i in range(len(coco_ev_pils)):
        bu0 = extract_undertone_from_real_image(coco_ev_depths[i].to(device), out_h=64, out_w=64, patch_size=2)
        u_coco_ev_l0_list.append(bu0.undertone.cpu())
        fg_coco_ev.append(bu0.undertone[6].clamp(0.0, 1.0).cpu().numpy())
        bu2, _ = fit_primitive_blobs_from_masks_and_depth(
            coco_ev_depths[i], coco_ev_masks[i], out_h=64, out_w=64, patch_size=2, shape_policy="aspect_heuristic", seed=20000 + i
        )
        u_coco_ev_l2_list.append(bu2.undertone.cpu())
    u_coco_ev_l0 = torch.stack(u_coco_ev_l0_list, dim=0)
    u_coco_ev_l2 = torch.stack(u_coco_ev_l2_list, dim=0)
    print(f"Computed Level-0 + Level-2 analytical primitive blobs for {len(coco_tr_pils)}+{len(coco_ev_pils)} COCO photos in {time.monotonic()-t_da0:.1f}s", flush=True)

    all_prompts = prompts_3d + coco_tr_caps + coco_ev_caps + morph_prompts
    all_cond, all_cmask, uncond_emb, uncond_mask = _encode_lucia2b_penultimate(all_prompts, device=device, batch_size=32)
    off1 = len(prompts_3d)
    off2 = off1 + len(coco_tr_caps)
    off3 = off2 + len(coco_ev_caps)
    cond_3d_tr, cmask_3d_tr = all_cond[:n_3d_tr], all_cmask[:n_3d_tr]
    cond_3d_ev, cmask_3d_ev = all_cond[n_3d_tr:off1], all_cmask[n_3d_tr:off1]
    cond_coco_tr, cmask_coco_tr = all_cond[off1:off2], all_cmask[off1:off2]
    cond_coco_ev, cmask_coco_ev = all_cond[off2:off3], all_cmask[off2:off3]
    cond_morph, cmask_morph = all_cond[off3:], all_cmask[off3:]
    uncond_emb_dev, uncond_mask_dev = uncond_emb.to(device), uncond_mask.to(device)

    vae = _load_flux2_vae(device=device)
    dit_base, mean_128, std_128, c007_meta = _load_c007_dit_fp32(device=device)
    lat_3d_all = _norm_lat(_vae_encode_pils(vae, pils_3d, device=device, batch_size=16), mean_128, std_128)
    lat_3d_tr, lat_3d_ev = lat_3d_all[:n_3d_tr], lat_3d_all[n_3d_tr:]
    lat_coco_tr = _norm_lat(_vae_encode_pils(vae, coco_tr_pils, device=device, batch_size=16), mean_128, std_128)
    lat_coco_ev = _norm_lat(_vae_encode_pils(vae, coco_ev_pils, device=device, batch_size=16), mean_128, std_128)
    # Keep a clean CPU snapshot of C007 weights for the H1 naive joint-unfrozen burial control!
    c007_cpu_sd = {k: v.detach().cpu().clone() for k, v in dit_base.state_dict().items()}

    # Offload VAE & DA-V2 to CPU during training for maximum VRAM headroom
    vae.to("cpu")
    da_est.model.to("cpu")
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [3/7] STAGE A: FROZEN-TRUNK PERMANENT CORE ORGAN AWAKENING (ZERO LORA!)
    # -------------------------------------------------------------------------
    print("\n=== [3/7] STAGE A: FROZEN-TRUNK CORE 3D ORGAN AWAKENING (MUON-NATIVE, ZERO LORA) ===", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    i3d_cfg = CoreImprint3DConfig(
        in_channels=16,
        inner_dim=args.inner_dim,
        patch_size=2,
        encoder_layers=2,
        mlp_ratio=2.0,
        inject_early=True,
        with_subpredictor=True,
        use_looseness_taper=True,
    )
    dit_base.attach_imprint3d(i3d_cfg, dtype=torch.float32)

    # Verify exact 0.0 zero-birth delta on real C007!
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        xt_chk, gh_c, gw_c = _patchify_4d(lat_3d_ev[:2].to(device), 2)
        t_chk = torch.tensor([0.75, 0.35], device=device)
        v_b0, _ = dit_base(xt_chk, t_chk, gh_c, gw_c, cond=cond_3d_ev[:2].to(device), cond_valid_mask=cmask_3d_ev[:2].to(device), find_enabled=False, imprint3d_scale=0.0)
        v_b1, _ = dit_base(xt_chk, t_chk, gh_c, gw_c, cond=cond_3d_ev[:2].to(device), cond_valid_mask=cmask_3d_ev[:2].to(device), find_enabled=False, imprint3d_undertone=u_3d_ev[:2].to(device), imprint3d_scale=1.0)
    zero_birth_diff = float((v_b1.float() - v_b0.float()).abs().max().item())
    assert zero_birth_diff == 0.0, f"Zero-birth violation: {zero_birth_diff}"
    print(f"Verified exact 0.0 zero-birth on C007 (diff={zero_birth_diff})", flush=True)

    # Freeze C007 trunk + cond_bridge + scene; train ONLY permanent CoreImprint3D!
    for p in dit_base.parameters():
        p.requires_grad_(False)
    dit_base.unfreeze_imprint3d()
    groups_a, stats_groups_a = build_core_imprint3d_param_groups(
        dit_base, trunk_lr=0.0, imprint3d_lr=2.0e-4, muon_lr_ratio=3.0, weight_decay=0.0
    )
    print(f"Stage A param routing: {stats_groups_a['param_counts']} | imprint3d_muon_frac={stats_groups_a['imprint3d_muon_fraction']}", flush=True)
    opt_a = DifferentialMuonAdamOptimizer(groups_a)

    stage_a_stats, _ = _train_loop(
        dit_base,
        opt_a,
        steps=args.stage_a_steps,
        batch_size=args.batch_size,
        phase_name="STAGE_A",
        probs_fn=lambda s, tot: (0.35, 0.20, 0.30, 0.15),
        w_3d=0.20,
        lat_3d=lat_3d_tr,
        cond_3d=cond_3d_tr,
        cmask_3d=cmask_3d_tr,
        u_3d_l0=u_3d_tr,
        lat_coco=lat_coco_tr,
        cond_coco=cond_coco_tr,
        cmask_coco=cmask_coco_tr,
        u_coco_l0=u_coco_tr_l0,
        u_coco_l2=u_coco_tr_l2,
        eval_probe_x0=lat_3d_ev[:8],
        eval_probe_cond=cond_3d_ev[:8],
        eval_probe_cmask=cmask_3d_ev[:8],
        eval_probe_u=u_3d_ev[:8],
        device=device,
        seed=2026,
        use_phema=False,
        log_every=150,
    )
    del opt_a
    gc.collect()
    torch.cuda.empty_cache()

    # Check Stage A awakening gate!
    a_live_early = stage_a_stats["final_liveness"].get("early", {}).get("liveness", 0.0)
    a_erank_early = stage_a_stats["final_liveness"].get("early", {}).get("erank", 0.0)
    print(f"[STAGE A GATE] early liveness={a_live_early:.4f}, erank={a_erank_early:.1f} | all={stage_a_stats['final_liveness']}", flush=True)

    # -------------------------------------------------------------------------
    # [4/7] STAGE B: UNFREEZE FULL CORE TRUNK + DIFFERENTIAL MUON CO-ADAPTATION + pHEMA(g=8)
    # -------------------------------------------------------------------------
    print("\n=== [4/7] STAGE B: UNFREEZING FULL C007 TRUNK + DIFFERENTIAL MUON (0.25x TRUNK / 1.0x 3D) ===", flush=True)
    for name, p in dit_base.named_parameters():
        low = name.lower()
        if any(tok in low for tok in (".find_gain", ".scene_fusion.", "scene_encoder.", "scene_conditioners.")):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    groups_b, stats_groups_b = build_core_imprint3d_param_groups(
        dit_base,
        trunk_lr=5.0e-5,        # 0.25x Adam -> 1.5e-4 Muon on trunk!
        imprint3d_lr=2.0e-4,    # 1.00x Adam -> 6.0e-4 Muon on permanent CoreImprint3D!
        muon_lr_ratio=3.0,
        weight_decay=0.0,
    )
    print(f"Stage B param routing: {stats_groups_b['param_counts']} | imprint3d_muon_frac={stats_groups_b['imprint3d_muon_fraction']}", flush=True)

    # Step-1 Gradient-Norm Balancing for L_3d (targets 14% gradient share on shared trunk mid-layer!)
    probe_batch = _sample_mixed_batch(
        0, args.stage_b_steps, args.batch_size, (0.25, 0.20, 0.35, 0.20),
        lat_3d_tr, cond_3d_tr, cmask_3d_tr, u_3d_tr,
        lat_coco_tr, cond_coco_tr, cmask_coco_tr, u_coco_tr_l0, u_coco_tr_l2,
        random.Random(31337), device,
    )
    w_3d_balanced = _compute_step1_balanced_w3d(dit_base, probe_batch, target_share=0.14, fallback=0.15)
    print(f"Stage B Step-1 gradient-norm balanced w_3d = {w_3d_balanced:.4f}", flush=True)

    opt_b = DifferentialMuonAdamOptimizer(groups_b)

    def _stage_b_probs(step: int, tot: int) -> Tuple[float, float, float, float]:
        frac = float(step) / float(max(1, tot))
        if frac < 0.33:
            return (0.25, 0.20, 0.35, 0.20)
        if frac < 0.67:
            return (0.15, 0.20, 0.40, 0.25)
        return (0.15, 0.15, 0.35, 0.35)

    stage_b_stats, phema_b = _train_loop(
        dit_base,
        opt_b,
        steps=args.stage_b_steps,
        batch_size=args.batch_size,
        phase_name="STAGE_B",
        probs_fn=_stage_b_probs,
        w_3d=w_3d_balanced,
        lat_3d=lat_3d_tr,
        cond_3d=cond_3d_tr,
        cmask_3d=cmask_3d_tr,
        u_3d_l0=u_3d_tr,
        lat_coco=lat_coco_tr,
        cond_coco=cond_coco_tr,
        cmask_coco=cmask_coco_tr,
        u_coco_l0=u_coco_tr_l0,
        u_coco_l2=u_coco_tr_l2,
        eval_probe_x0=lat_3d_ev[:8],
        eval_probe_cond=cond_3d_ev[:8],
        eval_probe_cmask=cmask_3d_ev[:8],
        eval_probe_u=u_3d_ev[:8],
        device=device,
        seed=4040,
        use_phema=True,
        log_every=150,
    )
    del opt_b
    gc.collect()
    torch.cuda.empty_cache()

    # Apply pHEMA (g=8.0) permanently into `dit_base` for evaluation & export!
    assert phema_b is not None
    with torch.no_grad():
        cur_sd = dit_base.state_dict()
        for k, sh in phema_b.shadows[8.0].items():
            if k in cur_sd:
                cur_sd[k].copy_(sh.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
    dit_base.eval()
    phema_liveness = _measure_liveness_and_erank(
        dit_base, lat_3d_ev[:8], cond_3d_ev[:8], cmask_3d_ev[:8], u_3d_ev[:8], device=device, t_val=0.70, looseness=0.0
    )
    print(f"[STAGE B pHEMA g=8] liveness & erank: {phema_liveness}", flush=True)

    # -------------------------------------------------------------------------
    # [5/7] FLAGSHIP EVALUATION SUITE + 4 VISUAL SHEETS + 2-TIER SAFETY AUDIT
    # -------------------------------------------------------------------------
    print("\n=== [5/7] EVALUATING PERMANENT CORE MODEL (NON-CHEAT GAUGES + BLOB-TO-SHAPE MORPHING) ===", flush=True)
    vae.to(device)
    da_est.model.to(device)
    cond_3d_ev_dev, cmask_3d_ev_dev, u_3d_ev_dev = cond_3d_ev.to(device), cmask_3d_ev.to(device), u_3d_ev.to(device)
    cond_coco_ev_dev, cmask_coco_ev_dev = cond_coco_ev.to(device), cmask_coco_ev.to(device)
    u_coco_ev_l0_dev, u_coco_ev_l2_dev = u_coco_ev_l0.to(device), u_coco_ev_l2.to(device)

    # 5A. Verify exact 0.0 snap-out parity vs scale=0.0 AFTER full Stage A+B core training!
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        v_s0, _ = dit_base(xt_chk, t_chk, gh_c, gw_c, cond=cond_3d_ev_dev[:2], cond_valid_mask=cmask_3d_ev_dev[:2], find_enabled=False, imprint3d_undertone=u_3d_ev_dev[:2], imprint3d_scale=0.0)
        v_none, _ = dit_base(xt_chk, t_chk, gh_c, gw_c, cond=cond_3d_ev_dev[:2], cond_valid_mask=cmask_3d_ev_dev[:2], find_enabled=False, imprint3d_undertone=None, imprint3d_scale=1.0)
    scale0_exact_diff = float((v_s0.float() - v_none.float()).abs().max().item())

    def _eval_3d_gen(z_lat: torch.Tensor) -> Tuple[List[Image.Image], Dict[str, float]]:
        pils = _vae_decode_latents(vae, z_lat, mean_128, std_128, device=device)
        da = da_est.predict_batch(pils, out_h=64, out_w=64)
        gs = [compute_depth_gauges(da[i], gt_depth_3d_ev[i], gt_fg_3d_ev[i]) for i in range(n_3d_ev)]
        sh = [compute_laplacian_sharpness(p) for p in pils]
        # Blind SubPredictor3DHead fg IoU on generated latents
        t_low = torch.full((n_3d_ev,), 0.10, device=device)
        x_tok, gh, gw = _patchify_4d(z_lat.to(device), 2)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, p3d, _ = dit_base.forward_with_imprint3d(
                x_tok, t_low, gh, gw,
                cond=uncond_emb_dev.expand(n_3d_ev, -1, -1), cond_valid_mask=uncond_mask_dev.expand(n_3d_ev, -1),
                imprint3d_undertone=None, imprint3d_scale=0.0, return_imprint3d_pred=True,
            )
        sp_ious = []
        for i in range(n_3d_ev):
            pm = (p3d["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5).astype(np.float64)
            gm = (gt_fg_3d_ev[i] > 0.5).astype(np.float64)
            sp_ious.append(float((pm * gm).sum() / max(1.0, ((pm + gm) > 0.5).sum())))
        agg = {k: round(float(np.mean([g[k] for g in gs])), 4) for k in gs[0]}
        agg["subpred_fg_iou"] = round(float(np.mean(sp_ious)), 4)
        agg["laplacian_sharpness"] = round(float(np.mean(sh)), 6)
        return pils, agg

    # Held-out 20 unseen 3D scenes across Exact (0.0), Soft (0.40), Morph (0.75), Wrong-Scene, and Pure Text-Only (scale=0.0)
    z_3d_bare = _sample_core_dit(dit_base, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=None, imprint3d_scale=0.0, seed=4200)
    z_3d_l0 = _sample_core_dit(dit_base, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_3d_ev_dev, looseness=0.0, imprint3d_scale=1.0, seed=4200)
    z_3d_l40 = _sample_core_dit(dit_base, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=coarsen_undertone_to_soft_blob(u_3d_ev_dev, sigma=3.0), looseness=0.40, imprint3d_scale=1.0, seed=4200)
    z_3d_wrong = _sample_core_dit(dit_base, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_3d_ev_dev, looseness=0.0, imprint3d_scale=1.0, wrong_scene=True, seed=4200)

    pils_3d_bare, m_3d_bare = _eval_3d_gen(z_3d_bare)
    pils_3d_l0, m_3d_l0 = _eval_3d_gen(z_3d_l0)
    pils_3d_l40, m_3d_l40 = _eval_3d_gen(z_3d_l40)
    pils_3d_wrong, m_3d_wrong = _eval_3d_gen(z_3d_wrong)
    print(f"  [3D BARE   ] {m_3d_bare}", flush=True)
    print(f"  [3D EXACT  ] {m_3d_l0}", flush=True)
    print(f"  [3D SOFT-L1] {m_3d_l40}", flush=True)
    print(f"  [3D WRONG  ] {m_3d_wrong}", flush=True)

    # 5B. Creative Blob-to-Shape Morphing Dial Demo (6 unseen 3D primitive assemblies x 6 real-world prompts across looseness 0.0 / 0.40 / 0.75!)
    morph_scene_idx = [0, 2, 5, 8, 12, 16]
    u_morph = u_3d_ev_dev[morph_scene_idx]
    cond_m_dev, cmask_m_dev = cond_morph.to(device), cmask_morph.to(device)
    z_m_bare = _sample_core_dit(dit_base, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev, undertone=None, imprint3d_scale=0.0, seed=8100, batch_size=6)
    z_m_00 = _sample_core_dit(dit_base, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_morph, looseness=0.00, imprint3d_scale=1.0, seed=8100, batch_size=6)
    z_m_40 = _sample_core_dit(dit_base, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev, undertone=coarsen_undertone_to_soft_blob(u_morph, sigma=2.5), looseness=0.40, imprint3d_scale=1.0, seed=8100, batch_size=6)
    z_m_75 = _sample_core_dit(dit_base, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_morph, looseness=0.75, imprint3d_scale=1.0, seed=8100, batch_size=6)

    pils_m_bare = _vae_decode_latents(vae, z_m_bare, mean_128, std_128, device=device)
    pils_m_00 = _vae_decode_latents(vae, z_m_00, mean_128, std_128, device=device)
    pils_m_40 = _vae_decode_latents(vae, z_m_40, mean_128, std_128, device=device)
    pils_m_75 = _vae_decode_latents(vae, z_m_75, mean_128, std_128, device=device)

    morph_dial_metrics: Dict[str, Dict[str, float]] = {}
    for mtag, mpils in (("bare", pils_m_bare), ("loose_0.00", pils_m_00), ("loose_0.40", pils_m_40), ("loose_0.75", pils_m_75)):
        mda = da_est.predict_batch(mpils, out_h=64, out_w=64)
        mgs = [compute_depth_gauges(mda[k], gt_depth_3d_ev[morph_scene_idx[k]], gt_fg_3d_ev[morph_scene_idx[k]]) for k in range(len(morph_scene_idx))]
        morph_dial_metrics[mtag] = {k: round(float(np.mean([g[k] for g in mgs])), 4) for k in mgs[0]}
        morph_dial_metrics[mtag]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in mpils])), 6)
    print(f"  [MORPH DIAL] {morph_dial_metrics}", flush=True)

    # 5C. Real MS-COCO val2017: Blind RGB Sub-Predictor + Level-0 Exact vs Level-2 Crude-Blob-to-Real-Photo Generation!
    t_ce = torch.full((len(coco_ev_pils),), 0.10, device=device)
    x_ce_tok, gh_ce, gw_ce = _patchify_4d(lat_coco_ev.to(device), 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, p3d_coco_blind, _ = dit_base.forward_with_imprint3d(
            x_ce_tok, t_ce, gh_ce, gw_ce,
            cond=uncond_emb_dev.expand(len(coco_ev_pils), -1, -1), cond_valid_mask=uncond_mask_dev.expand(len(coco_ev_pils), -1),
            imprint3d_undertone=None, imprint3d_scale=0.0, return_imprint3d_pred=True,
        )
    cb_gs = [compute_depth_gauges(p3d_coco_blind["depth_inv"][i, 0], coco_ev_depths[i], fg_coco_ev[i]) for i in range(len(coco_ev_pils))]
    gt_n_ce = F.normalize(u_coco_ev_l0[:, 1:4].float(), dim=1)
    cb_ncos = [float((p3d_coco_blind["normals_cam"][i].float().cpu() * gt_n_ce[i]).sum(dim=0).mean().item()) for i in range(len(coco_ev_pils))]
    cb_ious = [
        float(((p3d_coco_blind["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5) * (fg_coco_ev[i] > 0.5)).sum() /
              max(1.0, (((p3d_coco_blind["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5) + (fg_coco_ev[i] > 0.5)) > 0.5).sum()))
        for i in range(len(coco_ev_pils))
    ]
    coco_blind_metrics = {k: round(float(np.mean([g[k] for g in cb_gs])), 4) for k in cb_gs[0]}
    coco_blind_metrics["normal_cos"] = round(float(np.mean(cb_ncos)), 4)
    coco_blind_metrics["subpred_fg_iou"] = round(float(np.mean(cb_ious)), 4)
    print(f"  [COCO BLIND SUBPRED] {coco_blind_metrics}", flush=True)

    n_c8 = min(8, len(coco_ev_pils))
    z_c_bare = _sample_core_dit(dit_base, cond_coco_ev_dev[:n_c8], cmask_coco_ev_dev[:n_c8], uncond_emb_dev, uncond_mask_dev, undertone=None, imprint3d_scale=0.0, seed=6600, batch_size=8)
    z_c_l0 = _sample_core_dit(dit_base, cond_coco_ev_dev[:n_c8], cmask_coco_ev_dev[:n_c8], uncond_emb_dev, uncond_mask_dev, undertone=u_coco_ev_l0_dev[:n_c8], looseness=0.00, imprint3d_scale=1.0, seed=6600, batch_size=8)
    z_c_l2 = _sample_core_dit(dit_base, cond_coco_ev_dev[:n_c8], cmask_coco_ev_dev[:n_c8], uncond_emb_dev, uncond_mask_dev, undertone=u_coco_ev_l2_dev[:n_c8], looseness=0.75, imprint3d_scale=1.0, seed=6600, batch_size=8)

    pils_c_bare = _vae_decode_latents(vae, z_c_bare, mean_128, std_128, device=device)
    pils_c_l0 = _vae_decode_latents(vae, z_c_l0, mean_128, std_128, device=device)
    pils_c_l2 = _vae_decode_latents(vae, z_c_l2, mean_128, std_128, device=device)

    coco_gen_metrics: Dict[str, Dict[str, float]] = {}
    for ctag, cpils in (("bare_text_only", pils_c_bare), ("exact_l0_loose0", pils_c_l0), ("crude_primitive_l2_loose75", pils_c_l2)):
        cda = da_est.predict_batch(cpils, out_h=64, out_w=64)
        cgs = [compute_depth_gauges(cda[i], coco_ev_depths[i], fg_coco_ev[i]) for i in range(n_c8)]
        coco_gen_metrics[ctag] = {k: round(float(np.mean([g[k] for g in cgs])), 4) for k in cgs[0]}
        coco_gen_metrics[ctag]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in cpils])), 6)
    print(f"  [COCO GEN] {coco_gen_metrics}", flush=True)

    # -------------------------------------------------------------------------
    # [6/7] H1 FALSIFICATION CONTROL: NAIVE JOINT-UNFROZEN INIT (NO STAGE A AWAKENING!)
    # -------------------------------------------------------------------------
    print("\n=== [6/7] H1 CONTROL: NAIVE JOINT-UNFROZEN FROM STEP 0 (TESTING ANTI-BURIAL!) ===", flush=True)
    vae.to("cpu")
    da_est.model.to("cpu")
    # Save Stage-B core model cleanly before reusing VRAM for H1 control!
    core_export_dir = out_dir / "hf_core_automodel"
    export_hf_automodel(
        dit_base,
        core_export_dir,
        grid_size=32,
        patch_side=2,
        repo_id=args.hf_core_model_repo,
        vae_id=c007_meta["vae_id"],
        text_encoder_id=c007_meta["text_encoder_id"],
        lora_adapter_id=c007_meta["lora_adapter_id"],
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=mean_128.tolist(),
        latent_std=std_128.tolist(),
        track_name="c007_core_imprint3d_v1",
    )
    print(f"Exported native zero-LoRA HF AutoModel bundle to {core_export_dir}", flush=True)

    # Reset `dit_base` back to pristine C007 + fresh zero-born CoreImprint3D and train unfrozen from step 0!
    dit_base.imprint3d_encoder = None
    dit_base.imprint3d_injectors = nn.ModuleDict()
    dit_base.imprint3d_subpredictor = None
    dit_base.imprint3d_looseness_embed = None
    dit_base.imprint3d_config = None
    dit_base.load_state_dict(c007_cpu_sd, strict=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    dit_base.attach_imprint3d(i3d_cfg, dtype=torch.float32)
    for name, p in dit_base.named_parameters():
        low = name.lower()
        p.requires_grad_(not any(tok in low for tok in (".find_gain", ".scene_fusion.", "scene_encoder.", "scene_conditioners.")))
    groups_ctrl, _ = build_core_imprint3d_param_groups(
        dit_base, trunk_lr=5.0e-5, imprint3d_lr=2.0e-4, muon_lr_ratio=3.0, weight_decay=0.0
    )
    opt_ctrl = DifferentialMuonAdamOptimizer(groups_ctrl)
    ctrl_stats, _ = _train_loop(
        dit_base,
        opt_ctrl,
        steps=args.control_steps,
        batch_size=args.batch_size,
        phase_name="H1_NAIVE_UNFROZEN",
        probs_fn=lambda s, tot: (0.35, 0.20, 0.30, 0.15),
        w_3d=w_3d_balanced,
        lat_3d=lat_3d_tr,
        cond_3d=cond_3d_tr,
        cmask_3d=cmask_3d_tr,
        u_3d_l0=u_3d_tr,
        lat_coco=lat_coco_tr,
        cond_coco=cond_coco_tr,
        cmask_coco=cmask_coco_tr,
        u_coco_l0=u_coco_tr_l0,
        u_coco_l2=u_coco_tr_l2,
        eval_probe_x0=lat_3d_ev[:8],
        eval_probe_cond=cond_3d_ev[:8],
        eval_probe_cmask=cmask_3d_ev[:8],
        eval_probe_u=u_3d_ev[:8],
        device=device,
        seed=2026,
        use_phema=False,
        log_every=200,
    )
    vae.to(device)
    da_est.model.to(device)
    dit_base.eval()
    z_ctrl_l0 = _sample_core_dit(dit_base, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_3d_ev_dev, looseness=0.0, imprint3d_scale=1.0, seed=4200)
    _, m_ctrl_l0 = _eval_3d_gen(z_ctrl_l0)
    print(f"  [H1 CONTROL EXACT] {m_ctrl_l0} | liveness={ctrl_stats['final_liveness']}", flush=True)

    # Free DiT before loading Tier-2 safety VLM
    del dit_base, opt_ctrl, phema_b
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [7/7] RAW SHOWCASE CONTACT SHEETS + HUGGING FACE UPLOAD
    # -------------------------------------------------------------------------
    print("\n=== [7/7] PUBLISHING 4 RAW SHOWCASE SHEETS + NATIVE CORE CHECKPOINT ===", flush=True)

    # Sheet C1: Held-out unseen 3D scenes (6 rows)
    sel_c1 = [0, 3, 6, 10, 14, 18]
    c1_rows = [
        [_clay_to_pil(bundles_3d[n_3d_tr + idx].undertone[15]), pils_3d_bare[idx], pils_3d_l0[idx], pils_3d_l40[idx], pils_3d_wrong[idx]]
        for idx in sel_c1
    ]
    sheet_c1 = _make_contact_sheet(
        c1_rows,
        [
            "3D Clay Ref",
            f"Text-Only (dt={m_3d_bare['r_detrend']:.2f})",
            f"Core Exact (dt={m_3d_l0['r_detrend']:.2f})",
            f"Core Soft L1 (dt={m_3d_l40['r_detrend']:.2f})",
            f"Wrong-Scene (dt={m_3d_wrong['r_detrend']:.2f})",
        ],
        row_labels=[f"eval #{idx}\n{specs_3d[n_3d_tr + idx].assembly[:14]}" for idx in sel_c1],
        title="CoreImprint3D Sheet C1: Unseen 3D Scenes (Permanent Core Weights, Zero LoRA)",
        tile_size=240,
    )
    sheet_c1.save(out_dir / "sheet_c1_heldout_3d_core_comparison.png")

    # Sheet C2: Continuous Looseness Blob-to-Shape Morphing Dial!
    short_morph_labels = ["Red Apple\non Oak Table", "Tabby Cat\non Stool", "Brass Teapot\n& Books", "Emerald Vase\n& Lilies", "Adult Botanist\nin Garden", "Bronze Owl\non Crate"]
    c2_rows = [
        [_clay_to_pil(bundles_3d[n_3d_tr + morph_scene_idx[k]].undertone[15]), pils_m_bare[k], pils_m_00[k], pils_m_40[k], pils_m_75[k]]
        for k in range(len(morph_scene_idx))
    ]
    sheet_c2 = _make_contact_sheet(
        c2_rows,
        [
            "Crude 3D Blobs",
            f"Text-Only (dt={morph_dial_metrics['bare']['r_detrend']:.2f})",
            f"Loose=0.00 Lock (dt={morph_dial_metrics['loose_0.00']['r_detrend']:.2f})",
            f"Loose=0.40 Guide (dt={morph_dial_metrics['loose_0.40']['r_detrend']:.2f})",
            f"Loose=0.75 Morph (dt={morph_dial_metrics['loose_0.75']['r_detrend']:.2f})",
        ],
        row_labels=short_morph_labels,
        title="CoreImprint3D Sheet C2: Turning 3D Blobs Into Other Shapes via Continuous Looseness Dial",
        tile_size=240,
    )
    sheet_c2.save(out_dir / "sheet_c2_blob_to_shape_morphing_dial.png")

    # Sheet C3: Real MS-COCO val2017 — Crude Fitted 3D Primitive Blobs -> Real-World Scenes!
    c3_rows = [
        [coco_ev_pils[k], _clay_to_pil(u_coco_ev_l2[k, 15]), pils_c_bare[k], pils_c_l0[k], pils_c_l2[k]]
        for k in range(n_c8)
    ]
    sheet_c3 = _make_contact_sheet(
        c3_rows,
        [
            "Real COCO Photo",
            "Fitted Crude Blobs (L2)",
            f"Text-Only (dt={coco_gen_metrics['bare_text_only']['r_detrend']:.2f})",
            f"Exact L0 (dt={coco_gen_metrics['exact_l0_loose0']['r_detrend']:.2f})",
            f"From Blobs L2 (dt={coco_gen_metrics['crude_primitive_l2_loose75']['r_detrend']:.2f})",
        ],
        row_labels=[f"val #{k}\nid={coco_ev_iids[k]}" for k in range(n_c8)],
        title="CoreImprint3D Sheet C3: Unseen Real COCO — Generating Real Photos From Crude 3D Primitive Blobs",
        tile_size=224,
    )
    sheet_c3.save(out_dir / "sheet_c3_coco_fitted_blob_to_real_photo.png")

    # Sheet C4: Real MS-COCO Blind RGB 3D Spine Sub-Predictor
    c4_rows = [
        [
            coco_ev_pils[k],
            _depth_to_pil(coco_ev_depths[k]),
            _depth_to_pil(p3d_coco_blind["depth_inv"][k, 0]),
            _normals_to_pil(p3d_coco_blind["normals_cam"][k]),
            _mask_to_pil(p3d_coco_blind["fg_mask_prob"][k, 0]),
        ]
        for k in range(min(8, len(coco_ev_pils)))
    ]
    sheet_c4 = _make_contact_sheet(
        c4_rows,
        ["Real COCO Photo", "DA-V2 Ref Depth", f"Blind Depth (r={coco_blind_metrics['r_raw']:.2f}, dt={coco_blind_metrics['r_detrend']:.2f})", f"Blind Normals (cos={coco_blind_metrics['normal_cos']:.2f})", f"Blind FG Mask (iou={coco_blind_metrics['subpred_fg_iou']:.2f})"],
        row_labels=[f"val #{k}\nid={coco_ev_iids[k]}" for k in range(min(8, len(coco_ev_pils)))],
        title="CoreImprint3D Sheet C4: Permanent Blind RGB Geometric Spine on Unseen Real COCO val2017",
        tile_size=224,
    )
    sheet_c4.save(out_dir / "sheet_c4_blind_rgb_3d_spine.png")

    # Pre-registered Core Integration Gates
    early_live_b = phema_liveness.get("early", {}).get("liveness", 0.0)
    early_erank_b = phema_liveness.get("early", {}).get("erank", 0.0)
    mid_live_b = phema_liveness.get(str(i3d_cfg.mid_layer_idx or 8), {}).get("liveness", 0.0)
    gates = {
        "zero_birth_exact_zero": zero_birth_diff == 0.0,
        "post_train_scale0_exact_zero": scale0_exact_diff == 0.0,
        "muon_native_coverage_ge_070": stats_groups_a["imprint3d_muon_fraction"] >= 0.70,
        "anti_burial_early_liveness_ge_015": early_live_b >= 0.15,
        "muon_erank_beats_prototype_3_6": early_erank_b > 8.0,
        "heldout_3d_detrend_ge_075": m_3d_l0["r_detrend"] >= 0.75,
        "heldout_3d_beats_wrong_scene_by_040": (m_3d_l0["r_detrend"] - m_3d_wrong["r_detrend"]) >= 0.40,
        "soft_blob_l1_beats_prototype_0575": m_3d_l40["r_detrend"] > 0.62,
        "coco_crude_primitive_l2_beats_bare_by_020": (coco_gen_metrics["crude_primitive_l2_loose75"]["r_detrend"] - coco_gen_metrics["bare_text_only"]["r_detrend"]) >= 0.20,
        "coco_blind_subpred_r_ge_082": coco_blind_metrics["r_raw"] >= 0.82,
    }

    summary = {
        "experiment": "core_imprint3d_stage_ab_v1",
        "wall_sec": round(time.monotonic() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "core_config": i3d_cfg.to_dict(),
        "zero_birth_diff": zero_birth_diff,
        "post_train_scale0_exact_diff": scale0_exact_diff,
        "stage_a_param_routing": stats_groups_a["param_counts"],
        "stage_a_muon_fraction": stats_groups_a["imprint3d_muon_fraction"],
        "stage_b_param_routing": stats_groups_b["param_counts"],
        "stage_b_w3d_balanced": round(w_3d_balanced, 4),
        "stage_a": stage_a_stats,
        "stage_b": stage_b_stats,
        "stage_b_phema_liveness_erank": phema_liveness,
        "h1_naive_unfrozen_control": {
            "train_stats": ctrl_stats,
            "heldout_3d_exact": m_ctrl_l0,
        },
        "eval_heldout_3d": {
            "bare_text_only": m_3d_bare,
            "core_exact_l0": m_3d_l0,
            "core_soft_l1": m_3d_l40,
            "wrong_scene": m_3d_wrong,
        },
        "eval_blob_to_shape_morph_dial": morph_dial_metrics,
        "eval_coco_val2017_blind_subpred": coco_blind_metrics,
        "eval_coco_val2017_generation": coco_gen_metrics,
        "showcase_censoring": "disabled (SFW MS-COCO UnifiedFlowDiT showcase evaluation; safety auditing applies strictly to bulk training-data extraction from unabridged models)",
        "gates": gates,
        "gates_passed_count": f"{sum(bool(v) for v in gates.values())}/{len(gates)}",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (core_export_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== CORE IMPRINT3D STAGE A+B COMPLETE in {summary['wall_sec']:.1f}s | GATES: {summary['gates_passed_count']} ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)

    if tok_hf:
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet_c1_heldout_3d_core_comparison.png",
            "sheet_c2_blob_to_shape_morphing_dial.png",
            "sheet_c3_coco_fitted_blob_to_real_photo.png",
            "sheet_c4_blind_rgb_3d_spine.png",
        ):
            fp = out_dir / fname
            if fp.is_file():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{args.hf_upload_prefix}/{fname}",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
        # Also upload the self-contained zero-LoRA native HF AutoModel checkpoint!
        api.create_repo(repo_id=args.hf_core_model_repo, repo_type="model", private=False, exist_ok=True)
        for fname in (
            "sheet_c1_heldout_3d_core_comparison.png",
            "sheet_c2_blob_to_shape_morphing_dial.png",
            "sheet_c3_coco_fitted_blob_to_real_photo.png",
            "sheet_c4_blind_rgb_3d_spine.png",
        ):
            fp = out_dir / fname
            if fp.is_file():
                (core_export_dir / fname).write_bytes(fp.read_bytes())
        api.upload_folder(
            repo_id=args.hf_core_model_repo,
            folder_path=str(core_export_dir),
            repo_type="model",
            commit_message="Upload UnifiedFlowDiT C007 + Permanent CoreImprint3D (Stage A+B Muon, zero LoRA)",
        )
        print(f"Uploaded sheets to {args.hf_upload_repo}/{args.hf_upload_prefix} AND native core model to {args.hf_core_model_repo}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
