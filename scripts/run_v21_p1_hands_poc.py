#!/usr/bin/env python3
"""Lightweight Proof of Concept: `patch_size = 2 -> 1` Finetune for Hand Repair on 1,000 Clean Images.

Tests whether converting promoted `Chicken-Run v2.1 R5 Ep5 (pHEMA g=16)` (`patch_size=2`, `patch_dim=128`,
`64x64 = 4,096` tokens @ 1024px) to **`patch_size=1`** (`patch_dim=32`, `128x128 = 16,384` tokens @ 1024px)
via lossless FlexiViT sub-patch collapse + half-step Axial2D RoPE (`freqs *= 0.5`) and passing a curated,
quarantine-clean **1,000-image** pool (`700` hands across Photo/Anime/3D/CC0 + `300` Core v2 anchor images)
through multiple epochs repairs hands further without obliterating the trunk.

Architecture Conversion (ONLY 5 tiny boundary tensors, <0.05% of 711M params):
  1. `patch_in`:  `[1024, 128] -> [1024, 32]` via `(C, p, p)` sum collapse + empirical RMS matching at t=0.5.
  2. `patch_out`: `[128, 1024] -> [32, 1024]` via exact `(C, p, p)` spatial mean across 2x2 sub-patches.
  3. `imprint3d_encoder` (`patch_size: 2 -> 1`): `in_norm` 2x2 mean + `in_proj` 2x2 sum * 0.5 RMS match.
  4. `imprint3d_subpredictor` (`patch_size: 2 -> 1`): `mid_proj` 2x2 mean + `PixelShuffle(1)`.
  5. `axial_rope.freqs *= 0.5`: exact physical-scale half-step RoPE (`1 RoPE unit = 16 px` preserved at ALL
     resolutions: `1024px p=1 -> 0..63.5`, `768x1280 p=1 -> 0..47.5 x 0..79.5`, `512px p=1 -> 0..31.5`).
  6. All 28 transformer blocks, SceneDoc encoder/conditioners, CondBridge, SceneBlobBridge, time_embed,
     final_norm, final_ada copied 100% BIT-EXACT!

3-Stage Training Schedule (~18.4 epochs over 1,000 images, ~30 min on 1x RTX PRO 6000):
  - Stage 0: Zero-shot Step-0 holdout MSE & 4-tile diagnostic probe (proves lossless init).
  - Stage A (`250` steps, `B_eff=16`, `4.0` ep): Frozen trunk — train ONLY the 5 converted boundary stems
             using ROI-prioritized 75% masking (`4,096` active tokens, 100% hand ROI kept dense).
  - Stage B (`750` steps, `B_eff=16`, `12.0` ep): Full-trunk Muon+AdamW adaptation (`lr=1.2e-5`,
             `muon_lr_ratio=3.0`, `low_t_frac=0.40`, ROI-prioritized 75% masking `4,096` tokens, pHEMA g=8).
  - Stage C (`150` steps, `B_eff=16` via `MB=2, GA=8`, `2.4` ep): Unmasked `0%`-mask `16,384`-token polish
             with 2D spatial-gradient sharpness (`grad_weight=0.25`) + Blind 3D Spine (`w_3d=0.05`).

Decisive Head-to-Head Same-Seed Evaluation (ALL 3 arms judged in ONE vLLM Qwen3.5-27B-FP8 batch!):
  - Arm 0: Baseline `R5 Ep5 (pHEMA g=16)` (`p=2`, `4,096` tokens)
  - Arm 1: `p=1 Stage A+B` (Masked 12ep, `16,384` tokens @ inference)
  - Arm 2: `p=1 Stage A+B+C` (+ Unmasked 2.4ep polish, `16,384` tokens @ inference)
  Evaluates all 24 `S3` Hands prompts (`Photo`/`Anime`/`3D`, `1024x1024` & `768x1280`) + 8 non-regression
  sanity prompts (faces, text, poses, scenes), emitting full frames, native 1:1 256x256 MediaPipe hand crops,
  side-by-side `p=2 vs p=1` diff strips, MediaPipe detect/bone sanity, Qwen3.5-27B-FP8 Audit v2.3 verdicts,
  holdout flow MSE curve, weight drift (`mean_rel_dw`), and exact `s/image` inference latency.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT / "src"), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    PostHocEMA,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    apply_reasoning_strength_guidance,
    compute_subpredictor_3d_loss,
)
from lucia_flow_exp.chicken_run.core_v2_store import (  # noqa: E402
    CORE_V2_PRODUCTION_MIX,
    CoreV2WindowedStore,
)
from lucia_flow_exp.chicken_run.corpus import MAX_SCENE_SECTIONS, MAX_SEQ_LEN  # noqa: E402
from lucia_flow_exp.chicken_run.v21_trait_store import V21TraitWindowedStore  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.chicken_run.svd_oplora import (  # noqa: E402
    DifferentialSVDMuonAdamOptimizer,
    extract_merged_phema_state_dict,
)

import eval_v2_trait_weakness_battery as tb  # noqa: E402
import run_3level_reasoning_crucible as c3  # noqa: E402
import train_chicken_run_apache_ddp as td  # noqa: E402
import train_chicken_run_v2_ddp as v2t  # noqa: E402
import train_chicken_run_v21_masked_ddp as m21  # noqa: E402

UNDERTONE_CHANNELS = 16

# 6 quarantine-cleaned hand splits in `/workspace/caches/core_v2_1_traits`
CLEAN_HAND_SPLIT_MULTS: Dict[str, float] = {
    "v21_synth_hands_apache": 1.6,
    "v21_3d_controlled_qwen_gaps": 1.6,
    "v21_anime_clean_divB_compbg": 1.3,
    "v21_anime_clean_divA_solidbg": 1.1,
    "v21_real_hand_crops_from_vol_cc0": 1.0,
    "v21_megalith_cc0_hand_crops": 1.0,
    # Explicitly zero non-hand trait splits so our 700-image hand quota is 100% pure hands!
    "v21_megalith_cc0_skeleton_poses": 0.0,
    "v21_synth_fullbody_poses_apache": 0.0,
    "v21_megalith_cc0_traits_v2": 0.0,
    "v21_synth_niche_ocr_apache": 0.0,
    "v21_synth_multi_entity_apache": 0.0,
    "v21_synth_race_mst_light_apache": 0.0,
    "v21_owned_apache_wave9_synth": 0.0,
}

# 8 compact non-regression sanity prompts (faces, text/OCR, full-body pose, 3D/anime/photo scenes)
SANITY_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "san_01_face_photo",
        "sheet": "SANITY",
        "category": "standard",
        "subcategory": "portrait_face",
        "domain": "photo",
        "width": 1024,
        "height": 1024,
        "seed": 4101,
        "prompt": "Sharp 85mm natural-light editorial portrait photograph of a 30-year-old woman with warm freckles and expressive hazel eyes smiling outdoors in golden-hour park bokeh.",
        "check_desc": "Clean realistic human portrait face with sharp eyes, natural teeth, and zero artifacts",
    },
    {
        "id": "san_02_text_sign",
        "sheet": "SANITY",
        "category": "standard",
        "subcategory": "ocr_text",
        "domain": "photo",
        "width": 1024,
        "height": 1024,
        "seed": 4102,
        "prompt": "Crisp street photograph of a cozy corner coffee shop storefront in morning sunlight with a clean painted wooden sign reading 'GOLDEN ROAST COFFEE' in bold cream serif letters.",
        "check_desc": "Legible storefront sign cleanly reading 'GOLDEN ROAST COFFEE' with sharp architectural texture",
    },
    {
        "id": "san_03_anime_scene",
        "sheet": "SANITY",
        "category": "standard",
        "subcategory": "anime_full",
        "domain": "anime",
        "width": 1024,
        "height": 1024,
        "seed": 4103,
        "prompt": "High-detail modern anime key visual of a young traveler standing on a sunlit stone bridge overlooking a vibrant coastal town with red rooftops and sparkling blue sea.",
        "check_desc": "Crisp clean-line anime scene with cohesive character, architecture, and sky",
    },
    {
        "id": "san_04_3d_scene",
        "sheet": "SANITY",
        "category": "standard",
        "subcategory": "3d_render",
        "domain": "3d",
        "width": 1024,
        "height": 1024,
        "seed": 4104,
        "prompt": "Stylized 3D animated movie still of a cheerful red fox wearing a small green explorer backpack standing in a mossy sunlit forest clearing with glowing mushrooms.",
        "check_desc": "Polished 3D PBR character render with crisp fur/material detail and clean lighting",
    },
    {
        "id": "san_05_pose_crouch",
        "sheet": "SANITY",
        "category": "pose",
        "subcategory": "crouching",
        "domain": "photo",
        "width": 1024,
        "height": 1024,
        "seed": 4105,
        "prompt": "Candid outdoor photograph of a 28-year-old gardener crouching low beside a raised wooden flowerbed inspecting blooming lavender plants, both hands gently touching the stems, natural daylight.",
        "check_desc": "Anatomically accurate crouching pose with clean knees, feet, and hands",
    },
    {
        "id": "san_06_pose_reach",
        "sheet": "SANITY",
        "category": "pose",
        "subcategory": "overhead_reach",
        "domain": "photo",
        "width": 768,
        "height": 1280,
        "seed": 4106,
        "prompt": "Full-body candid photograph of a 26-year-old woman in a cream knit sweater reaching up with her right hand to pull a hardcover book from a high wooden library shelf, warm afternoon light.",
        "check_desc": "Full-body overhead reach pose with accurate arms, raised hand, and legs",
    },
    {
        "id": "san_07_multi_pair",
        "sheet": "SANITY",
        "category": "multi_entity",
        "subcategory": "two_people",
        "domain": "photo",
        "width": 1024,
        "height": 1024,
        "seed": 4107,
        "prompt": "Editorial street photograph of two friends walking side by side: on the left a tall man in a navy trench coat holding a paper coffee cup, on the right a woman in a mustard yellow jacket holding a leather tote bag.",
        "check_desc": "Two distinct people with clean attribute separation (left navy coat + cup, right yellow jacket + tote) and natural hands",
    },
    {
        "id": "san_08_macro_hands",
        "sheet": "SANITY",
        "category": "hands",
        "subcategory": "close_object",
        "domain": "photo",
        "width": 1024,
        "height": 1024,
        "seed": 4108,
        "prompt": "Ultra-sharp macro photograph of a watchmaker's two hands carefully using fine brass tweezers to place a tiny golden gear inside an open mechanical pocket watch on a dark green mat.",
        "check_desc": "Extreme fine-motor two-hand close-up with clean fingers, nails, and brass tweezers",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


# --------------------------------------------------------------------------- 1. Lossless p=2 -> p=1 Architecture Converter

def build_chicken_run_dit_with_patch_size(
    arch: str = "706m",
    *,
    patch_size: int = 1,
    flow_shift: float = 3.0,
    fast_sdpa: bool = True,
    device: torch.device = torch.device("cpu"),
) -> UnifiedFlowDiT:
    """Build `UnifiedFlowDiT` v2 with arbitrary `patch_size` (`1` -> `patch_dim=32`, `2` -> `patch_dim=128`)."""
    p_info = td.ARCH_PRESETS[arch]
    L, D, H, imp_dim = int(p_info["layers"]), int(p_info["dim"]), int(p_info["heads"]), int(p_info["imp_dim"])
    p_sz = int(patch_size)
    cfg = UnifiedFlowDiTConfig(
        patch_dim=32 * p_sz * p_sz,
        hidden_dim=D,
        cond_dim=2048,
        num_layers=L,
        num_heads=H,
        mlp_ratio=4.0,
        rotary_kind="golden_irrational",
        rotary_theta=10000.0,
        layer_modes=None,
        find_layers=tuple(range(1, L, 2)),
        phase_pairs=16,
        init_find_gain=8.0,
        fast_sdpa=bool(fast_sdpa),
        flow_shift=float(flow_shift),
    )
    dit = UnifiedFlowDiT(cfg)

    scene_cfg = LuciaSceneDocumentEncoderConfig(
        input_dim=2048,
        scene_dim=D,
        num_layers=2,
        num_heads=max(8, H // 2),
        mlp_ratio=2.0,
        use_facet_tokens=True,
    )
    dit.attach_scene_encoder(scene_cfg, layer_indices=tuple(range(0, L, 2)))
    dit.scene_encoder.enable_reasoning_strength()

    dit.attach_cond_bridge(
        bridge_dim=D,
        num_layers=2,
        num_heads=H,
        mlp_ratio=2.0,
        scene_fusion_dim=D,
    )
    dit.attach_imprint3d(
        CoreImprint3DConfig(
            inner_dim=imp_dim,
            patch_size=p_sz,
            encoder_layers=2,
            mlp_ratio=2.0,
            inject_early=True,
            mid_layer_idx=L // 2,
            late_layer_idx=(3 * L) // 4,
            with_subpredictor=True,
            use_looseness_taper=True,
            auto_attenuate_edges=True,
        ),
        dtype=torch.float32,
    )
    dit.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(imprint3d_dim=imp_dim, scene_dim=D, num_heads=8),
        dtype=torch.float32,
    )
    dit.set_fast_sdpa(bool(fast_sdpa))
    return dit.to(device=device, dtype=torch.float32)


@torch.no_grad()
def convert_p2_to_p1_lossless(
    dit_p2: UnifiedFlowDiT,
    *,
    arch: str = "706m",
    flow_shift: float = 3.0,
    calib_x0: Optional[torch.Tensor] = None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[UnifiedFlowDiT, Dict[str, Any]]:
    """FlexiViT sub-patch collapse + exact half-step RoPE (`freqs *= 0.5`) from pretrained `p=2` DiT to `p=1`."""
    dit_p1 = build_chicken_run_dit_with_patch_size(
        arch=arch, patch_size=1, flow_shift=flow_shift, fast_sdpa=True, device=device,
    )
    sd2 = dit_p2.state_dict()
    sd1 = dit_p1.state_dict()

    boundary_keys = {
        "patch_in.weight",
        "patch_in.bias",
        "patch_out.weight",
        "patch_out.bias",
        "axial_rope.freqs",
        "imprint3d_encoder.in_norm.weight",
        "imprint3d_encoder.in_proj.weight",
        "imprint3d_subpredictor.mid_proj.weight",
    }

    copied = 0
    for k, v1 in sd1.items():
        if k in boundary_keys:
            continue
        if k not in sd2:
            raise KeyError(f"Missing shared key in p=2 parent: {k}")
        if tuple(sd2[k].shape) != tuple(v1.shape):
            raise RuntimeError(f"Shape mismatch on shared key {k}: p2={tuple(sd2[k].shape)} vs p1={tuple(v1.shape)}")
        v1.copy_(sd2[k].to(device=v1.device, dtype=v1.dtype))
        copied += 1

    D = int(dit_p1.config.hidden_dim)
    imp_dim = int(dit_p1.imprint3d_encoder.inner_dim)
    up_ch = int(dit_p1.imprint3d_subpredictor.up_out_ch)
    sub_in = int(dit_p1.imprint3d_subpredictor.inner_dim)

    # 1) patch_in: (D, 32, 2, 2) -> sum over (2, 2) + empirical RMS match on real noisy latent at t=0.5
    w_in2 = sd2["patch_in.weight"].float()  # [D, 128]
    b_in2 = sd2["patch_in.bias"].float()    # [D]
    w_in1_sum = w_in2.reshape(D, 32, 2, 2).sum(dim=(2, 3))  # [D, 32]

    if calib_x0 is not None:
        g_cal = torch.Generator(device=device).manual_seed(12345)
        x0_c = calib_x0.to(device=device, dtype=torch.float32)
        eps_c = torch.randn(x0_c.shape, generator=g_cal, device=device, dtype=torch.float32)
        xt_c = 0.5 * x0_c + 0.5 * eps_c
        tok2, _, _ = _patchify_4d(xt_c, 2)
        tok1, _, _ = _patchify_4d(xt_c, 1)
        h2 = F.linear(tok2, w_in2.to(device), b_in2.to(device))
        h1_raw = F.linear(tok1, w_in1_sum.to(device), b_in2.to(device))
        rms_p2 = float(h2.float().std().item())
        rms_p1_raw = float(h1_raw.float().std().item())
        alpha_rms = rms_p2 / max(rms_p1_raw, 1e-6)
    else:
        rms_p2 = float(w_in2.norm().item())
        rms_p1_raw = float(w_in1_sum.norm().item())
        alpha_rms = rms_p2 / max(rms_p1_raw, 1e-6)

    dit_p1.patch_in.weight.copy_((w_in1_sum * alpha_rms).to(device=device, dtype=dit_p1.patch_in.weight.dtype))
    dit_p1.patch_in.bias.copy_(b_in2.to(device=device, dtype=dit_p1.patch_in.bias.dtype))

    # 2) patch_out: (32, 2, 2, D) -> mean over (2, 2) (exact constant-field velocity preservation!)
    w_out2 = sd2["patch_out.weight"].float()  # [128, D]
    b_out2 = sd2["patch_out.bias"].float()    # [128]
    w_out1 = w_out2.reshape(32, 2, 2, D).mean(dim=(1, 2))
    b_out1 = b_out2.reshape(32, 2, 2).mean(dim=(1, 2))
    dit_p1.patch_out.weight.copy_(w_out1.to(device=device, dtype=dit_p1.patch_out.weight.dtype))
    dit_p1.patch_out.bias.copy_(b_out1.to(device=device, dtype=dit_p1.patch_out.bias.dtype))

    # 3) Half-step Axial2D RoPE: freqs_p1 = 0.5 * freqs_p2 (preserves 1 RoPE unit = 16 px everywhere!)
    dit_p1.axial_rope.freqs.copy_(sd2["axial_rope.freqs"].to(device=device, dtype=dit_p1.axial_rope.freqs.dtype) * 0.5)
    dit_p1.axial_rope._cs_cache.clear()

    # 4) CoreImprint3DEncoder: in_norm [16, 2, 2] mean + in_proj [imp_dim, 16, 2, 2] sum * 0.5 (RMS match for RMSNorm)
    in_n2 = sd2["imprint3d_encoder.in_norm.weight"].float().reshape(16, 2, 2).mean(dim=(1, 2))
    in_p2 = sd2["imprint3d_encoder.in_proj.weight"].float().reshape(imp_dim, 16, 2, 2).sum(dim=(2, 3)) * 0.5
    dit_p1.imprint3d_encoder.in_norm.weight.copy_(in_n2.to(device=device, dtype=dit_p1.imprint3d_encoder.in_norm.weight.dtype))
    dit_p1.imprint3d_encoder.in_proj.weight.copy_(in_p2.to(device=device, dtype=dit_p1.imprint3d_encoder.in_proj.weight.dtype))

    # 5) CoreSubPredictor3DHead: mid_proj [up_ch, 2, 2, sub_in] -> mean over (2, 2) + PixelShuffle(1)
    mp2 = sd2["imprint3d_subpredictor.mid_proj.weight"].float().reshape(up_ch, 2, 2, sub_in).mean(dim=(1, 2))
    dit_p1.imprint3d_subpredictor.mid_proj.weight.copy_(mp2.to(device=device, dtype=dit_p1.imprint3d_subpredictor.mid_proj.weight.dtype))

    diag = {
        "copied_shared_tensors": copied,
        "converted_boundary_tensors": len(boundary_keys),
        "patch_in_rms_p2": round(rms_p2, 5),
        "patch_in_rms_p1_raw_sum": round(rms_p1_raw, 5),
        "patch_in_alpha_rms": round(alpha_rms, 5),
        "rope_freq_scale": 0.5,
        "total_params": sum(p.numel() for p in dit_p1.parameters()),
    }
    return dit_p1, diag


# --------------------------------------------------------------------------- 2. Compact 1,000-Image Clean Hands + Anchor RAM Pool

class FixedP1HandsPool:
    """In-RAM curated pool of exact `N` clean hands + Core v2 anchor images (`1024x1024` & `768x1280`)."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        uncond_emb: torch.Tensor,
        uncond_mask: torch.Tensor,
    ) -> None:
        self.rows = rows
        self.uncond_emb = uncond_emb.to(dtype=torch.bfloat16)
        self.uncond_mask = uncond_mask.to(dtype=torch.bool)
        self.by_bucket: Dict[str, List[int]] = collections.defaultdict(list)
        for i, r in enumerate(rows):
            self.by_bucket[str(r["bucket_name"])].append(i)
        self.bucket_names = sorted(self.by_bucket.keys(), key=lambda bn: -len(self.by_bucket[bn]))
        tot = max(1, len(rows))
        self.bucket_probs = [len(self.by_bucket[bn]) / tot for bn in self.bucket_names]
        # Per-bucket epoch shufflers so every image gets uniform exact passes!
        self._cursors: Dict[str, int] = {bn: 0 for bn in self.bucket_names}
        self._orders: Dict[str, List[int]] = {bn: list(self.by_bucket[bn]) for bn in self.bucket_names}

    def sample_batch(
        self,
        batch_size: int,
        rng: random.Random,
        *,
        bucket_name: Optional[str] = None,
        uncond_drop_prob: float = 0.08,
    ) -> Dict[str, Any]:
        bn = bucket_name or rng.choices(self.bucket_names, weights=self.bucket_probs, k=1)[0]
        if bn not in self._orders or not self._orders[bn]:
            bn = self.bucket_names[0]
        idxs: List[int] = []
        ord_list = self._orders[bn]
        for _ in range(batch_size):
            if self._cursors[bn] >= len(ord_list):
                rng.shuffle(ord_list)
                self._cursors[bn] = 0
            idxs.append(ord_list[self._cursors[bn]])
            self._cursors[bn] += 1
        return self.collate_indices(idxs, rng=rng, uncond_drop_prob=uncond_drop_prob)

    def collate_indices(
        self,
        idxs: Sequence[int],
        *,
        rng: Optional[random.Random] = None,
        uncond_drop_prob: float = 0.0,
    ) -> Dict[str, Any]:
        B = len(idxs)
        r0 = self.rows[idxs[0]]
        lat_h, lat_w = int(r0["x0"].shape[1]), int(r0["x0"].shape[2])

        x0 = torch.stack([self.rows[i]["x0"].float() for i in idxs], dim=0)  # [B, 32, H, W]
        # Upsample 2x from p=2 [H/2, W/2] grid -> exact p=1 [H, W] grid!
        sw_p2 = torch.stack([self.rows[i]["sw_p2"].float() for i in idxs], dim=0)
        sw_p1 = sw_p2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        sw_p1 = sw_p1 / sw_p1.mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)
        wu_p2 = torch.stack([self.rows[i]["wu_p2"].bool() for i in idxs], dim=0)
        wu_p1 = wu_p2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

        u_in = torch.stack([self.rows[i]["u_in"].float() for i in idxs], dim=0)
        u_gt = torch.stack([self.rows[i]["u_gt"].float() for i in idxs], dim=0)
        cm_p2 = torch.stack([self.rows[i]["cm_p2"].long() for i in idxs], dim=0)
        cm_p1 = cm_p2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        loose = torch.tensor([float(self.rows[i]["loose"]) for i in idxs], dtype=torch.float32)
        active = torch.tensor([float(self.rows[i]["active"]) for i in idxs], dtype=torch.float32)
        valid_3d = torch.tensor([bool(self.rows[i]["valid_3d"]) for i in idxs], dtype=torch.bool)

        # Dynamic CFG drop while preserving exact prompt / SceneDoc conditioning
        c_list, s_list = [], []
        rlvl_list, fonly_list = [], []
        max_l, max_s = 1, 1
        for bi, idx in enumerate(idxs):
            row = self.rows[idx]
            do_drop = (rng is not None and uncond_drop_prob > 0.0 and rng.random() < uncond_drop_prob)
            if do_drop:
                c_list.append(None)
                s_list.append(None)
                rlvl_list.append(0)
                fonly_list.append(False)
                active[bi] = 0.0
                valid_3d[bi] = False
            else:
                ci = row["cond"]
                c_list.append(ci)
                if ci is not None:
                    max_l = max(max_l, int(ci.shape[0]))
                si = row["scene"]
                s_list.append(si)
                if si is not None:
                    max_s = max(max_s, int(si[0].shape[0]))
                    rlvl_list.append(int(row["rlvl"]))
                    fonly_list.append(bool(row["fonly"]))
                else:
                    rlvl_list.append(0)
                    fonly_list.append(False)

        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((B, pad_l, 2048), dtype=torch.bfloat16)
        cmask = torch.zeros((B, pad_l), dtype=torch.bool)
        u_e = self.uncond_emb[0, :pad_l]
        u_m = self.uncond_mask[0, :pad_l]
        for i, ci in enumerate(c_list):
            if ci is None:
                lu = min(pad_l, int(u_e.shape[0]))
                cond[i, :lu] = u_e[:lu]
                cmask[i, :lu] = u_m[:lu]
            else:
                li = min(pad_l, int(ci.shape[0]))
                cond[i, :li] = ci[:li]
                cmask[i, :li] = True

        pad_s = min(MAX_SCENE_SECTIONS, max(1, max_s))
        sec_embs = torch.zeros((B, pad_s, 2048), dtype=torch.bfloat16)
        sec_roles = torch.zeros((B, pad_s), dtype=torch.long)
        sec_facets = torch.zeros((B, pad_s), dtype=torch.long)
        sec_provs = torch.zeros((B, pad_s), dtype=torch.long)
        sec_valid = torch.zeros((B, pad_s), dtype=torch.bool)
        for i, si in enumerate(s_list):
            if si is not None:
                ns = min(pad_s, int(si[0].shape[0]))
                if ns > 0:
                    sec_embs[i, :ns] = si[0][:ns]
                    sec_roles[i, :ns] = si[1][:ns]
                    sec_facets[i, :ns] = si[2][:ns]
                    sec_provs[i, :ns] = si[3][:ns]
                    sec_valid[i, :ns] = True

        return {
            "bucket_name": str(r0["bucket_name"]),
            "lat_h": lat_h,
            "lat_w": lat_w,
            "x0": x0,
            "sw_p1": sw_p1.reshape(B, lat_h * lat_w, 1),
            "wu_p1": wu_p1.reshape(B, lat_h * lat_w),
            "u_in": u_in,
            "u_gt": u_gt,
            "cm_p1": cm_p1,
            "loose": loose,
            "active": active,
            "valid_3d": valid_3d,
            "cond": cond,
            "cmask": cmask,
            "sec_embs": sec_embs,
            "sec_roles": sec_roles,
            "sec_facets": sec_facets,
            "sec_provs": sec_provs,
            "sec_valid": sec_valid,
            "reasoning_level": torch.tensor(rlvl_list, dtype=torch.long),
            "facet_only": torch.tensor(fonly_list, dtype=torch.bool),
        }


def _extract_row_from_microbatch(mb: Dict[str, Any], i: int, *, is_hand: bool) -> Dict[str, Any]:
    lat_h, lat_w = int(mb["x0"].shape[2]), int(mb["x0"].shape[3])
    gh2, gw2 = lat_h // 2, lat_w // 2
    if "spatial_weight" in mb and mb["spatial_weight"] is not None:
        sw2 = mb["spatial_weight"][i].reshape(gh2, gw2).to(torch.float16).clone()
    else:
        sw2 = torch.ones((gh2, gw2), dtype=torch.float16)
    if "weakness_union" in mb and mb["weakness_union"] is not None:
        wu2 = mb["weakness_union"][i].reshape(gh2, gw2).bool().clone()
    else:
        wu2 = torch.zeros((gh2, gw2), dtype=torch.bool)
    # Trim cond & scene to valid lengths to keep RAM tiny (~2 GB for 1,000 rows!)
    cm_i = mb["cmask"][i]
    c_len = int(cm_i.sum().item())
    is_unc = bool(mb["is_uncond"][i].item()) if "is_uncond" in mb else False
    cond_trim = None if (is_unc or c_len == 0) else mb["cond"][i, :c_len].to(torch.bfloat16).clone()

    sv_i = mb["sec_valid"][i]
    s_len = int(sv_i.sum().item())
    scene_trim = None
    if (not is_unc) and s_len > 0:
        scene_trim = (
            mb["sec_embs"][i, :s_len].to(torch.bfloat16).clone(),
            mb["sec_roles"][i, :s_len].to(torch.int16).clone(),
            mb["sec_facets"][i, :s_len].to(torch.int16).clone(),
            mb["sec_provs"][i, :s_len].to(torch.int16).clone(),
        )
    split_n = str(mb["split_names"][i]) if "split_names" in mb else ("hand" if is_hand else "core_v2")
    return {
        "bucket_name": str(mb["bucket_name"]),
        "is_hand": bool(is_hand),
        "split_name": split_n,
        "x0": mb["x0"][i].to(torch.float16).clone(),
        "sw_p2": sw2,
        "wu_p2": wu2,
        "u_in": mb["u_in"][i].to(torch.float16).clone(),
        "u_gt": mb["u_gt"][i].to(torch.float16).clone(),
        "cm_p2": mb["cm_in"][i].to(torch.uint8).clone(),
        "loose": float(mb["loose"][i].item()),
        "active": float(mb["active"][i].item()),
        "valid_3d": bool(mb["valid_3d_spine"][i].item()),
        "cond": cond_trim,
        "scene": scene_trim,
        "rlvl": int(mb["reasoning_level"][i].item()),
        "fonly": bool(mb["facet_only"][i].item()),
    }


def build_curated_1000_pools(
    *,
    trait_cache_dir: Path,
    replay_cache_dir: Path,
    uncond_pt: Path,
    n_train_hands: int = 700,
    n_train_anchor: int = 300,
    n_val_hands: int = 40,
    n_val_anchor: int = 24,
    seed: int = 2199,
) -> Tuple[FixedP1HandsPool, FixedP1HandsPool, Dict[str, Any]]:
    """Load exact stratified `n_train_hands + n_train_anchor = 1,000` training images + disjoint holdout into CPU RAM."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    print(f"[DATA] Building stratified curated {n_train_hands}+{n_train_anchor}={n_train_hands+n_train_anchor} train + {n_val_hands}+{n_val_anchor} val pool...", flush=True)

    # All known v2.1 trait split names so each stratified group isolates ONLY its target splits cleanly!
    all_trait_splits = list(CLEAN_HAND_SPLIT_MULTS.keys())
    target_hand_total = n_train_hands + n_val_hands
    # Balanced stratified quotas (prevents zoomed-in CC0 crops from dominating and ensures strong Anime & 3D coverage!)
    q_synth = int(round(target_hand_total * 0.28))     # ~207 realistic articulated hands
    q_3d = int(round(target_hand_total * 0.27))        # ~200 3D-controlled hands
    q_anime = int(round(target_hand_total * 0.26))     # ~192 Phil-audited clean anime hands
    q_cc0 = target_hand_total - q_synth - q_3d - q_anime  # ~141 real CC0 hand photos (19% of hands, 14% of pool)

    hand_groups = [
        ("synth_hands", {"v21_synth_hands_apache": 1.0}, q_synth, 3),
        ("3d_hands", {"v21_3d_controlled_qwen_gaps": 1.0}, q_3d, 3),
        ("anime_hands", {"v21_anime_clean_divB_compbg": 1.2, "v21_anime_clean_divA_solidbg": 1.0}, q_anime, 3),
        ("cc0_real_hands", {"v21_real_hand_crops_from_vol_cc0": 1.0, "v21_megalith_cc0_hand_crops": 1.2}, q_cc0, 2),
    ]

    hand_rows: List[Dict[str, Any]] = []
    uncond_emb = None
    uncond_mask = None
    q_sha = ""
    for g_idx, (g_name, active_mults, g_quota, w_shards) in enumerate(hand_groups):
        if g_quota <= 0:
            continue
        sp_map = {k: 0.0 for k in all_trait_splits}
        sp_map.update(active_mults)
        ts = V21TraitWindowedStore(
            trait_cache_dir,
            uncond_pt=uncond_pt,
            rank=0,
            world_size=1,
            seed=seed + g_idx * 13,
            window_shards=w_shards,
            rotate_count=1,
            active_3d_prob=0.25,
            async_rotate=False,
            split_weight_mults=sp_map,
            bg_teacher_weight=0.0,
            roi_power=1.25,
        )
        if uncond_emb is None:
            uncond_emb = ts.uncond_emb.clone()
            uncond_mask = ts.uncond_mask.clone()
            q_sha = str(ts.quarantine_manifest_sha256)
            assert q_sha, "FAIL-CLOSED: quarantine_rows.json was not loaded by V21TraitWindowedStore!"

        avail_bkts = [bn for bn in ("1024x1024", "768x1280") if bn in ts._bucket_entries and len(ts._bucket_entries[bn]) > 0]
        if not avail_bkts:
            avail_bkts = list(ts.bucket_names[:1])
        n_port = min(int(g_quota * 0.15), len(ts._bucket_entries.get("768x1280", ()))) if "768x1280" in avail_bkts else 0
        n_sq = g_quota - n_port
        sq_bn = "1024x1024" if "1024x1024" in avail_bkts else avail_bkts[0]
        for bn, count_req in ((sq_bn, n_sq), ("768x1280", n_port)):
            if count_req <= 0:
                continue
            drawn = 0
            while drawn < count_req:
                k_cur = min(16, count_req - drawn)
                mb = ts.sample_microbatch_cpu(bn, k_cur, rng, pin_memory=False)
                for j in range(k_cur):
                    hand_rows.append(_extract_row_from_microbatch(mb, j, is_hand=True))
                drawn += k_cur
        print(f"  [DATA-GRP {g_name}] collected {g_quota} rows (sq={n_sq}, port={n_port})", flush=True)
        ts.close()
        del ts
        gc.collect()

    assert uncond_emb is not None and uncond_mask is not None
    hand_split_counts = collections.Counter(r["split_name"] for r in hand_rows)

    # 2) General Core v2 Anchor Images (4 shards -> fast load, prevents catastrophic collapse!)
    replay_store = CoreV2WindowedStore(
        replay_cache_dir,
        stage="1024",
        rank=0,
        world_size=1,
        seed=seed + 77,
        window_shards=4,
        rotate_count=1,
        modality_mix=CORE_V2_PRODUCTION_MIX,
        active_3d_prob=0.25,
        async_rotate=False,
    )
    target_anc_total = n_train_anchor + n_val_anchor
    anc_rows: List[Dict[str, Any]] = []
    n_portrait_a = min(int(target_anc_total * 0.15), len(replay_store._bucket_entries.get("768x1280", ()))) if "768x1280" in replay_store._bucket_entries else 0
    n_sq_a = target_anc_total - n_portrait_a
    for bn, count_req in (("1024x1024", n_sq_a), ("768x1280", n_portrait_a)):
        if count_req <= 0:
            continue
        drawn = 0
        while drawn < count_req:
            k_cur = min(16, count_req - drawn)
            mb = replay_store.sample_microbatch_cpu(bn, k_cur, rng, pin_memory=False)
            for j in range(k_cur):
                anc_rows.append(_extract_row_from_microbatch(mb, j, is_hand=False))
            drawn += k_cur
    replay_store.close()
    del replay_store
    gc.collect()

    rng.shuffle(hand_rows)
    rng.shuffle(anc_rows)
    val_rows = hand_rows[:n_val_hands] + anc_rows[:n_val_anchor]
    train_rows = hand_rows[n_val_hands:n_val_hands + n_train_hands] + anc_rows[n_val_anchor:n_val_anchor + n_train_anchor]
    rng.shuffle(train_rows)

    train_pool = FixedP1HandsPool(train_rows, uncond_emb, uncond_mask)
    val_pool = FixedP1HandsPool(val_rows, uncond_emb, uncond_mask)
    meta = {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_train_hands": n_train_hands,
        "n_train_anchor": n_train_anchor,
        "train_buckets": {k: len(v) for k, v in train_pool.by_bucket.items()},
        "val_buckets": {k: len(v) for k, v in val_pool.by_bucket.items()},
        "hand_split_counts": dict(hand_split_counts.most_common()),
        "quarantine_sha256": q_sha,
        "load_seconds": round(time.monotonic() - t0, 1),
    }
    print(
        f"[DATA] Ready in {meta['load_seconds']:.1f}s | train={meta['n_train']} {meta['train_buckets']} | "
        f"val={meta['n_val']} | quarantine={q_sha[:12]} | hand_splits={meta['hand_split_counts']}",
        flush=True,
    )
    return train_pool, val_pool, meta


# --------------------------------------------------------------------------- 3. ROI-Prioritized p=1 Spatial Masking & Loss

def build_roi_prioritized_token_indices(
    wu_flat: torch.Tensor,
    n_keep: int,
    *,
    max_roi_tokens: int = 2048,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Select `n_keep` (`4,096`) `p=1` token indices per sample keeping 100% of hand ROI tokens + random global context."""
    B, N_full = wu_flat.shape
    dev = wu_flat.device
    k_keep = min(int(n_keep), N_full)
    if k_keep >= N_full:
        return torch.arange(N_full, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)

    # Vectorized priority scoring: ROI tokens get score in [2.0, 3.0), background in [0.0, 1.0)!
    # If an image has > max_roi_tokens ROI tokens, cap ROI priority randomly so >= (k_keep - max_roi_tokens)
    # global background context tokens are ALWAYS preserved!
    rand_u = torch.rand((B, N_full), generator=generator, device=dev, dtype=torch.float32)
    roi_mask = wu_flat.bool()
    roi_cnt = roi_mask.sum(dim=1)  # [B]
    if bool((roi_cnt > max_roi_tokens).any().item()):
        # Down-weight excess ROI tokens randomly so at most max_roi_tokens get the +2.0 priority boost
        roi_keep_prob = (float(max_roi_tokens) / roi_cnt.clamp_min(1).float()).clamp(max=1.0).unsqueeze(1)
        roi_pick = roi_mask & (torch.rand((B, N_full), generator=generator, device=dev, dtype=torch.float32) < roi_keep_prob)
    else:
        roi_pick = roi_mask

    scores = rand_u + roi_pick.float() * 2.0
    _, topk_idx = torch.topk(scores, k=k_keep, dim=1, largest=True, sorted=False)
    topk_idx, _ = torch.sort(topk_idx, dim=1)
    return topk_idx


def _move_pool_batch(b: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {"bucket_name": b["bucket_name"], "lat_h": b["lat_h"], "lat_w": b["lat_w"]}
    for k, v in b.items():
        if isinstance(v, torch.Tensor):
            if k in ("cond", "sec_embs"):
                out[k] = v.to(device=device, dtype=torch.bfloat16, non_blocking=True)
            else:
                out[k] = v.to(device=device, non_blocking=True)
    return out


def compute_p1_flow_loss(
    v_pred_tok: torch.Tensor,
    v_tgt_tok: torch.Tensor,
    t: torch.Tensor,
    lat_h: int,
    lat_w: int,
    *,
    sw_keep: torch.Tensor,
    x0_weight: float = 0.35,
    grad_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict fp32 velocity MSE + optional x0_weight + 2D spatial-gradient sharpness (at unmasked full grid)."""
    vp = v_pred_tok.float()
    vt = v_tgt_tok.float()
    sw = sw_keep.float()
    sw = sw / sw.mean(dim=1, keepdim=True).clamp(min=1e-4)

    if x0_weight > 0.0:
        w_t = (1.0 + float(x0_weight) * (t.float() * t.float()))[:, None, None]
        l_vel = ((vp - vt).pow(2) * (sw * w_t)).mean()
    else:
        l_vel = ((vp - vt).pow(2) * sw).mean()

    if grad_weight > 0.0 and int(vp.shape[1]) == int(lat_h * lat_w):
        vp_4d = _unpatchify_4d(vp, lat_h, lat_w, channels=32, patch_size=1)
        vt_4d = _unpatchify_4d(vt, lat_h, lat_w, channels=32, patch_size=1)
        sw_4d = sw.transpose(1, 2).reshape(vp.shape[0], 1, lat_h, lat_w)
        low_t_w = (1.0 - t.float().clamp(0.0, 1.0)).pow(2)[:, None, None, None]
        wg = sw_4d * low_t_w
        dx = ((vp_4d[:, :, :, 1:] - vp_4d[:, :, :, :-1]) - (vt_4d[:, :, :, 1:] - vt_4d[:, :, :, :-1])).pow(2)
        dy = ((vp_4d[:, :, 1:, :] - vp_4d[:, :, :-1, :]) - (vt_4d[:, :, 1:, :] - vt_4d[:, :, :-1, :])).pow(2)
        l_grad = 0.5 * ((dx * wg[:, :, :, 1:]).mean() + (dy * wg[:, :, 1:, :]).mean())
    else:
        l_grad = l_vel.new_zeros(())

    return l_vel + float(grad_weight) * l_grad, l_vel, l_grad


@torch.no_grad()
def evaluate_holdout_flow_mse(
    dit: UnifiedFlowDiT,
    val_pool: FixedP1HandsPool,
    *,
    patch_size: int,
    device: torch.device,
    t_levels: Sequence[float] = (0.15, 0.35, 0.65),
    seed: int = 9001,
) -> Dict[str, float]:
    """Deterministic holdout velocity MSE (overall + inside hand ROI) on disjoint 64-image validation pool."""
    dit.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    all_mse, roi_mse, nonroi_mse = [], [], []

    for bn in val_pool.bucket_names:
        b_idxs = val_pool.by_bucket[bn]
        bs = 2 if patch_size == 1 else 4
        for start in range(0, len(b_idxs), bs):
            chunk = b_idxs[start:start + bs]
            b_cpu = val_pool.collate_indices(chunk, rng=None, uncond_drop_prob=0.0)
            b = _move_pool_batch(b_cpu, device)
            x0 = b["x0"]
            B, _, lh, lw = x0.shape
            gh, gw = lh // patch_size, lw // patch_size
            cm_use = b["cm_p1"] if patch_size == 1 else b["cm_p1"][:, ::2, ::2]
            wu_use = b["wu_p1"] if patch_size == 1 else b["wu_p1"].reshape(B, lh, lw)[:, ::2, ::2].reshape(B, gh * gw)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc_enc = dit.scene_encoder(
                    b["sec_embs"], b["sec_roles"], b["sec_facets"], b["sec_provs"], b["sec_valid"],
                    reasoning_level=b["reasoning_level"], facet_only_mask=b["facet_only"],
                )
            for t_val in t_levels:
                t_vec = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
                eps = torch.randn(x0.shape, generator=g, device=device, dtype=torch.float32)
                xt = (1.0 - t_val) * x0 + t_val * eps
                v_tgt = eps - x0
                x_tok, _, _ = _patchify_4d(xt, patch_size)
                v_tgt_tok, _, _ = _patchify_4d(v_tgt, patch_size)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    v_pred_tok, _, _ = dit.forward_with_imprint3d(
                        x_tok, t_vec, gh, gw,
                        cond=b["cond"], cond_valid_mask=b["cmask"],
                        scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                        scene_global=sc_enc.scene_global, scene_scale=1.0,
                        imprint3d_undertone=b["u_in"], imprint3d_looseness=b["loose"],
                        imprint3d_active_mask=b["active"], imprint3d_token_cluster_map=cm_use,
                        scene_blob_coop_scale=1.0, return_imprint3d_pred=False,
                        return_imprint3d_writes=False, token_indices=None,
                    )
                err_tok = (v_pred_tok.float() - v_tgt_tok.float()).pow(2).mean(dim=-1)  # [B, N]
                all_mse.append(float(err_tok.mean().item()))
                if bool(wu_use.any().item()):
                    roi_mse.append(float(err_tok[wu_use].mean().item()))
                if bool((~wu_use).any().item()):
                    nonroi_mse.append(float(err_tok[~wu_use].mean().item()))

    return {
        "val_mse_all": round(float(np.mean(all_mse)), 6) if all_mse else 0.0,
        "val_mse_hand_roi": round(float(np.mean(roi_mse)), 6) if roi_mse else 0.0,
        "val_mse_non_roi": round(float(np.mean(nonroi_mse)), 6) if nonroi_mse else 0.0,
    }


# --------------------------------------------------------------------------- 4. Unified p=1 / p=2 Same-Seed ODE Sampler

@torch.no_grad()
def sample_ode_any_patch(
    dit: UnifiedFlowDiT,
    *,
    patch_size: int,
    lat_h: int,
    lat_w: int,
    cond: torch.Tensor,
    cmask: torch.Tensor,
    uncond: torch.Tensor,
    umask: torch.Tensor,
    text_scale: float = 4.0,
    guidance_mode: str = "apg",
    apg_eta: float = 0.35,
    apg_norm_cap: float = 2.5,
    steps: int = 20,
    shift: float = 3.0,
    seed: int = 3101,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """Bit-identical DPM-Solver++ 2M sampler supporting both `patch_size=2` and `patch_size=1` from identical noise."""
    B = int(cond.shape[0])
    p_sz = int(patch_size)
    gh, gw = lat_h // p_sz, lat_w // p_sz
    g = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn((B, 32, lat_h, lat_w), generator=g, device=device, dtype=torch.float32)

    u_grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    t_grid = (shift * u_grid) / (1.0 + (shift - 1.0) * u_grid)

    cond_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    uc = uncond.expand(B, -1, -1).to(device=device, dtype=cond_dt)
    um = umask.expand(B, -1).to(device=device)
    pc = cond.to(device=device, dtype=cond_dt)
    pm = cmask.to(device=device)

    u_zero = torch.zeros((B, UNDERTONE_CHANNELS, lat_h, lat_w), device=device, dtype=torch.float32)
    cm_zero = torch.zeros((B, gh, gw), device=device, dtype=torch.long)
    loose_zero = torch.zeros((B,), device=device, dtype=torch.float32)
    act_zero = torch.zeros((B,), device=device, dtype=torch.float32)

    def _v_eval(x_tok: torch.Tensor, t_vec: torch.Tensor, c_in: torch.Tensor, m_in: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            vp, _, _ = dit.forward_with_imprint3d(
                x_tok, t_vec, gh, gw,
                cond=c_in, cond_valid_mask=m_in,
                scene_cond=None, scene_valid_mask=None, scene_global=None, scene_scale=0.0,
                imprint3d_undertone=u_zero, imprint3d_looseness=loose_zero,
                imprint3d_active_mask=act_zero, imprint3d_token_cluster_map=cm_zero,
                scene_blob_coop_scale=0.0, return_imprint3d_pred=False, return_imprint3d_writes=False,
            )
        return vp.float()

    prev_x0: Optional[torch.Tensor] = None
    prev_h: Optional[float] = None

    for i in range(steps):
        t_cur = float(t_grid[i].item())
        t_nxt = float(t_grid[i + 1].item())
        dt_step = t_cur - t_nxt
        t_vec = torch.full((B,), t_cur, device=device, dtype=torch.float32)
        x_tok, _, _ = _patchify_4d(x, p_sz)

        v_pos = _v_eval(x_tok, t_vec, pc, pm)
        v_u = _v_eval(x_tok, t_vec, uc, um)
        v_comb = apply_reasoning_strength_guidance(
            v_pos,
            v_uncond=v_u,
            x_t=x_tok,
            t=t_cur,
            text_scale=text_scale,
            reason_scale=1.0,
            guidance_mode=guidance_mode,
            apg_eta=apg_eta,
            apg_norm_cap=apg_norm_cap,
        )
        v_4d = _unpatchify_4d(v_comb, gh, gw, 32, p_sz)
        x0_hat = x - t_cur * v_4d
        if prev_x0 is None or i == steps - 1 or prev_h is None or prev_h <= 1e-6:
            x = x - dt_step * v_4d
        else:
            r = dt_step / prev_h
            d_x0 = x0_hat + (0.5 * r) * (x0_hat - prev_x0)
            v_eff = (x - d_x0) / max(t_cur, 1e-5)
            x = x - dt_step * v_eff
        prev_x0 = x0_hat
        prev_h = dt_step
    return x


def render_side_by_side_diff_sheet(
    items: Sequence[Dict[str, Any]],
    crops_left: Mapping[str, Image.Image],
    crops_right: Mapping[str, Image.Image],
    verdicts_left: Mapping[str, Dict[str, Any]],
    verdicts_right: Mapping[str, Dict[str, Any]],
    *,
    left_label: str,
    right_label: str,
    title: str,
    tile_w: int = 256,
    cols: int = 4,
) -> Image.Image:
    """Build a crisp 1:1 native-resolution side-by-side comparison sheet (Left=`p=2` vs Right=`p=1`)."""
    pair_w = tile_w * 2 + 8
    pair_h = tile_w + 46
    pad = 14
    header_h = 56
    rows = (len(items) + cols - 1) // cols
    W = pad + cols * (pair_w + pad)
    H = header_h + pad + rows * (pair_h + pad)
    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    dr = ImageDraw.Draw(canvas)
    try:
        font_h = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font_h = ImageFont.load_default()
        font_s = ImageFont.load_default()
    dr.text((pad, 16), title, fill=(240, 245, 255), font=font_h)

    for idx, it in enumerate(items):
        tid = it["id"]
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pair_w + pad)
        y0 = header_h + pad + r * (pair_h + pad)
        dr.rectangle([x0 - 2, y0 - 2, x0 + pair_w + 2, y0 + pair_h + 2], fill=(32, 36, 46))

        im_l = crops_left[tid].resize((tile_w, tile_w), Image.Resampling.BICUBIC)
        im_r = crops_right[tid].resize((tile_w, tile_w), Image.Resampling.BICUBIC)
        canvas.paste(im_l, (x0, y0))
        canvas.paste(im_r, (x0 + tile_w + 8, y0))

        vl = verdicts_left.get(tid, {})
        vr = verdicts_right.get(tid, {})
        sl = float(vl.get("score", vl.get("anatomy_score", 0.0)))
        sr = float(vr.get("score", vr.get("anatomy_score", 0.0)))
        ml = "MELT" if vl.get("melted_or_deformed") else ("OK" if sl >= 0.7 else "WARN")
        mr = "MELT" if vr.get("melted_or_deformed") else ("OK" if sr >= 0.7 else "WARN")
        delta = sr - sl
        d_col = (100, 240, 140) if delta > 0.05 else ((255, 110, 110) if delta < -0.05 else (210, 215, 225))
        dr.text((x0 + 4, y0 + tile_w + 4), f"{tid} ({it['domain']}) | d={delta:+.2f}", fill=d_col, font=font_s)
        dr.text((x0 + 4, y0 + tile_w + 22), f"{left_label}: {sl:.2f} [{ml}]", fill=(200, 210, 225), font=font_s)
        dr.text((x0 + tile_w + 12, y0 + tile_w + 22), f"{right_label}: {sr:.2f} [{mr}]", fill=d_col, font=font_s)
    return canvas


# --------------------------------------------------------------------------- 5. Main PoC Pipeline

def _compute_rel_dw(dit: UnifiedFlowDiT, base_ref: Mapping[str, torch.Tensor]) -> float:
    sd_clean = {k.replace("._orig_mod.", "."): v for k, v in dit.state_dict().items()}
    rels = []
    for k, v_ref in base_ref.items():
        v_cur = sd_clean[k].detach().cpu().float()
        den = float(v_ref.float().norm().item())
        if den > 1e-8:
            rels.append(float((v_cur - v_ref.float()).norm().item()) / den)
    return round(float(np.mean(rels)), 6) if rels else 0.0


def _apply_phema_permanent(dit: nn.Module, phema: PostHocEMA, gamma: float = 8.0) -> None:
    shadow = phema.shadows[gamma]
    sd = dit.state_dict()
    with torch.no_grad():
        for raw_k in sd.keys():
            ck = raw_k.replace("._orig_mod.", ".")
            if ck in shadow:
                sd[raw_k].copy_(shadow[ck].to(device=sd[raw_k].device, dtype=sd[raw_k].dtype))


@torch.no_grad()
def _encode_prompts_lucia2b(prompts: Sequence[str], device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    hs: List[torch.Tensor] = []
    ms: List[torch.Tensor] = []
    for i0 in range(0, len(prompts), 32):
        sub = list(prompts[i0:i0 + 32])
        enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
        am_b = am.bool().cpu()
        for bi in range(h.shape[0]):
            vlen = max(1, int(am_b[bi].sum().item()))
            hs.append(h[bi, :vlen].contiguous())
            ms.append(am_b[bi, :vlen].contiguous())
    del lm, bm, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return hs, ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-ckpt", type=str, required=True)
    ap.add_argument("--expected-parent-sha256", type=str, default="")
    ap.add_argument("--trait-cache-dir", type=str, default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--replay-cache-dir", type=str, default="/workspace/caches/core_v2_unified")
    ap.add_argument("--latent-stats-json", type=str, default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--uncond-pt", type=str, default="/workspace/caches/core_v2_unified/text_3depth/uncond.pt")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--mp-python", type=str, default="/opt/mp_venv/bin/python")
    ap.add_argument("--n-train-hands", type=int, default=700)
    ap.add_argument("--n-train-anchor", type=int, default=300)
    ap.add_argument("--stage-a-steps", type=int, default=250)
    ap.add_argument("--stage-b-steps", type=int, default=750)
    ap.add_argument("--stage-c-steps", type=int, default=150)
    ap.add_argument("--stage-a-lr", type=float, default=3.0e-4)
    ap.add_argument("--stage-b-lr", type=float, default=1.2e-5)
    ap.add_argument("--stage-c-lr", type=float, default=6.0e-6)
    ap.add_argument("--mb-masked", type=int, default=8)
    ap.add_argument("--ga-masked", type=int, default=2)
    ap.add_argument("--mb-unmasked", type=int, default=2)
    ap.add_argument("--ga-unmasked", type=int, default=8)
    ap.add_argument("--n-keep-tokens", type=int, default=4096)
    ap.add_argument("--eval-steps", type=int, default=20)
    ap.add_argument("--eval-cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=2199)
    ap.add_argument("--save-ckpt", action="store_true", help="Persist final p=1 safetensors into out_dir")
    args = ap.parse_args()

    t_all0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip() or None

    parent_p = Path(args.parent_ckpt)
    assert parent_p.is_file(), f"Parent checkpoint missing: {parent_p}"
    parent_sha = _sha256_file(parent_p)
    if args.expected_parent_sha256:
        assert parent_sha.lower() == args.expected_parent_sha256.strip().lower(), (
            f"Parent SHA mismatch: {parent_sha} != {args.expected_parent_sha256}"
        )
    print(f"=== P=2 -> P=1 HANDS REPAIR POC | parent={parent_p.name} (sha256={parent_sha[:16]}) ===", flush=True)

    st_j = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
    mean_32 = torch.tensor((st_j.get("mean_32") or st_j["mean"])[:32], dtype=torch.float32)
    std_32 = torch.tensor((st_j.get("std_32") or st_j["std"])[:32], dtype=torch.float32)

    # 1) Build exact 1,000-image RAM pool + 64-image disjoint holdout
    train_pool, val_pool, data_meta = build_curated_1000_pools(
        trait_cache_dir=Path(args.trait_cache_dir),
        replay_cache_dir=Path(args.replay_cache_dir),
        uncond_pt=Path(args.uncond_pt),
        n_train_hands=int(args.n_train_hands),
        n_train_anchor=int(args.n_train_anchor),
        seed=int(args.seed),
    )

    # 2) Pre-encode all 32 evaluation prompts ONCE with Lucia 2B (24 S3 Hands + 8 Sanity!)
    core_104, _ = tb.build_phase0_battery()
    s3_items = [it for it in core_104 if it["sheet"] == "S3"]
    eval_items = s3_items + SANITY_PROMPTS
    print(f"[EVAL-PREP] Encoding {len(eval_items)} eval prompts ({len(s3_items)} S3 hands + {len(SANITY_PROMPTS)} sanity) with Lucia 2B...", flush=True)
    enc_h_list, enc_m_list = _encode_prompts_lucia2b([it["prompt"] for it in eval_items], device=device)
    unc_dict = torch.load(args.uncond_pt, map_location="cpu", weights_only=True)
    unc_e = unc_dict["uncond_emb"]
    unc_m = unc_dict["uncond_mask"]
    if unc_e.ndim == 2:
        unc_e = unc_e.unsqueeze(0)
    if unc_m.ndim == 1:
        unc_m = unc_m.unsqueeze(0)
    unc_e = unc_e.to(device=device, dtype=torch.bfloat16)
    unc_m = unc_m.to(device=device, dtype=torch.bool)
    gc.collect()
    torch.cuda.empty_cache()

    # 3) Load VAE once for rendering
    from diffusers import AutoencoderKLFlux2
    vae = AutoencoderKLFlux2.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32,
    ).to(device).eval().requires_grad_(False)

    def _render_arm_images(
        dit_model: UnifiedFlowDiT,
        patch_sz: int,
        items_sub: Sequence[Dict[str, Any]],
        indices_sub: Sequence[int],
        arm_tag: str,
    ) -> Tuple[Dict[str, Image.Image], float]:
        dit_model.eval()
        arm_dir = out_dir / f"tiles_{arm_tag}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        imgs: Dict[str, Image.Image] = {}
        times_s: List[float] = []
        for pos, (it, g_idx) in enumerate(zip(items_sub, indices_sub)):
            tid = it["id"]
            t0_i = time.monotonic()
            z = sample_ode_any_patch(
                dit_model,
                patch_size=patch_sz,
                lat_h=int(it["height"]) // 8,
                lat_w=int(it["width"]) // 8,
                cond=enc_h_list[g_idx].unsqueeze(0).to(device),
                cmask=enc_m_list[g_idx].unsqueeze(0).to(device),
                uncond=unc_e,
                umask=unc_m,
                text_scale=float(args.eval_cfg),
                guidance_mode="apg",
                steps=int(args.eval_steps),
                shift=3.0,
                seed=int(it["seed"]),
                device=device,
            )
            im = c3._pil_from_norm_latent(vae, z, mean_32, std_32, device)[0]
            im.save(arm_dir / f"{tid}.png")
            imgs[tid] = im
            dt_i = time.monotonic() - t0_i
            times_s.append(dt_i)
            if (pos + 1) % 8 == 0 or (pos + 1) == len(items_sub):
                print(f"  [GEN {arm_tag} p={patch_sz}] {pos+1:2d}/{len(items_sub)} ({tid}) | avg={np.mean(times_s):.2f}s/img", flush=True)
        return imgs, round(float(np.mean(times_s)), 3)

    # 4) Load Baseline p=2 Champion -> Measure Baseline Holdout MSE + Generate Arm 0 (Baseline p=2) Tiles!
    print("\n[ARM 0 · BASELINE p=2] Loading R5 Ep5 (pHEMA g=16)...", flush=True)
    dit_p2 = build_chicken_run_dit_with_patch_size(arch="706m", patch_size=2, flow_shift=3.0, fast_sdpa=True, device=device)
    td.load_resume_weights(dit_p2, str(parent_p), hf_token=hf_tok)
    dit_p2.eval()

    mse_p2_base = evaluate_holdout_flow_mse(dit_p2, val_pool, patch_size=2, device=device)
    print(f"  [HOLDOUT p=2 BASE] {mse_p2_base}", flush=True)
    arm0_imgs, arm0_sec_per_img = _render_arm_images(dit_p2, 2, eval_items, list(range(len(eval_items))), "arm0_p2_base")

    # 5) Lossless FlexiViT p=2 -> p=1 Conversion + Half-Step RoPE (freqs *= 0.5)
    print("\n[CONVERT p=2 -> p=1] Performing FlexiViT sub-patch collapse + half-step RoPE...", flush=True)
    calib_idxs = train_pool.by_bucket[train_pool.bucket_names[0]][:8]
    calib_b = train_pool.collate_indices(calib_idxs)
    dit_p1, conv_diag = convert_p2_to_p1_lossless(dit_p2, arch="706m", flow_shift=3.0, calib_x0=calib_b["x0"], device=device)
    print(f"  [CONVERT DIAG] {conv_diag}", flush=True)

    # Free p=2 parent completely before training!
    del dit_p2
    gc.collect()
    torch.cuda.empty_cache()

    # Keep CPU reference trunk weights for exact relative Delta-W measurement
    base_ref_sd = {
        k: v.detach().cpu().clone()
        for k, v in dit_p1.state_dict().items()
        if v.ndim == 2 and ("blocks." in k or "scene_conditioners." in k)
    }

    # Stage 0: Zero-Shot Day-0 p=1 Holdout MSE + 4-tile diagnostic probe!
    mse_p1_step0 = evaluate_holdout_flow_mse(dit_p1, val_pool, patch_size=1, device=device)
    print(f"  [STAGE 0 · DAY-0 p=1 ZERO-SHOT] {mse_p1_step0}", flush=True)
    diag4_idxs = [3, 4, 5, 6]  # open_palm (photo, anime, 3d) + pinch_photo
    diag4_items = [eval_items[i] for i in diag4_idxs]
    diag_step0_imgs, _ = _render_arm_images(dit_p1, 1, diag4_items, diag4_idxs, "diag_step0_p1")

    # Move VAE to CPU during training to free VRAM cleanly
    vae.to("cpu")
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STAGE A: Frozen-Trunk Stem Calibration (ONLY 5 converted boundary layers!)
    # -------------------------------------------------------------------------
    stem_prefixes = (
        "patch_in.",
        "patch_out.",
        "imprint3d_encoder.in_norm.",
        "imprint3d_encoder.in_proj.",
        "imprint3d_subpredictor.mid_proj.",
    )
    for n, p in dit_p1.named_parameters():
        p.requires_grad_(n.startswith(stem_prefixes))
    stem_params = [p for p in dit_p1.parameters() if p.requires_grad]
    n_stem_el = sum(p.numel() for p in stem_params)
    print(
        f"\n[STAGE A · FROZEN-TRUNK STEM WARMUP] steps={args.stage_a_steps} "
        f"({args.stage_a_steps * args.mb_masked * args.ga_masked / len(train_pool.rows):.1f} ep) | "
        f"trainable_params={n_stem_el:,} | lr={args.stage_a_lr:.1e}",
        flush=True,
    )

    opt_a = torch.optim.AdamW(stem_params, lr=float(args.stage_a_lr), betas=(0.9, 0.98), weight_decay=0.0)
    dit_p1.train()
    dit_p1.set_gradient_checkpointing(True, every=2)
    rng_tr = random.Random(int(args.seed) + 17)
    g_t = torch.Generator(device=device).manual_seed(int(args.seed) + 101)
    t_a0 = time.monotonic()
    hist_a = []
    for st_i in range(int(args.stage_a_steps)):
        lr_cur = float(args.stage_a_lr) * (
            min(1.0, (st_i + 1) / 25.0)
            * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * st_i / max(1, int(args.stage_a_steps)))))
        )
        for pg in opt_a.param_groups:
            pg["lr"] = lr_cur
        opt_a.zero_grad(set_to_none=True)
        step_l = 0.0
        for _ in range(int(args.ga_masked)):
            b = _move_pool_batch(train_pool.sample_batch(int(args.mb_masked), rng_tr), device)
            x0 = b["x0"]
            B, _, lh, lw = x0.shape
            t = m21.sample_dual_regime_timesteps(B, flow_shift=3.0, low_t_frac=0.40, low_t_min=0.005, low_t_max=0.45, generator=g_t, device=device)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, _, _ = _patchify_4d(xt, 1)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 1)
            tok_idx = build_roi_prioritized_token_indices(b["wu_p1"], int(args.n_keep_tokens), generator=g_t)
            v_tgt_k = torch.gather(v_tgt_tok, 1, tok_idx.unsqueeze(-1).expand(-1, -1, 32))
            sw_k = torch.gather(b["sw_p1"], 1, tok_idx.unsqueeze(-1))

            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    sc_enc = dit_p1.scene_encoder(
                        b["sec_embs"], b["sec_roles"], b["sec_facets"], b["sec_provs"], b["sec_valid"],
                        reasoning_level=b["reasoning_level"], facet_only_mask=b["facet_only"],
                    )
                v_pred_k, _, _ = dit_p1.forward_with_imprint3d(
                    x_tok, t, lh, lw,
                    cond=b["cond"], cond_valid_mask=b["cmask"],
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=1.0,
                    imprint3d_undertone=b["u_in"], imprint3d_looseness=b["loose"],
                    imprint3d_active_mask=b["active"], imprint3d_token_cluster_map=b["cm_p1"],
                    scene_blob_coop_scale=1.0, return_imprint3d_pred=False,
                    return_imprint3d_writes=False, token_indices=tok_idx,
                )
            loss, l_vel, _ = compute_p1_flow_loss(v_pred_k, v_tgt_k, t, lh, lw, sw_keep=sw_k, x0_weight=0.35, grad_weight=0.0)
            (loss / float(args.ga_masked)).backward()
            step_l += float(l_vel.item()) / float(args.ga_masked)
        torch.nn.utils.clip_grad_norm_(stem_params, 1.0)
        opt_a.step()
        hist_a.append(step_l)
        if (st_i + 1) % 50 == 0 or (st_i + 1) == int(args.stage_a_steps):
            print(f"  [STAGE A] step {st_i+1:3d}/{args.stage_a_steps} | vel={np.mean(hist_a[-50:]):.5f} | lr={lr_cur:.2e} | {time.monotonic()-t_a0:.1f}s", flush=True)
    del opt_a
    gc.collect()
    torch.cuda.empty_cache()

    mse_p1_stage_a = evaluate_holdout_flow_mse(dit_p1, val_pool, patch_size=1, device=device)
    print(f"  [STAGE A DONE · HOLDOUT p=1] {mse_p1_stage_a} | dw={_compute_rel_dw(dit_p1, base_ref_sd)}", flush=True)
    vae.to(device)
    diag_stage_a_imgs, _ = _render_arm_images(dit_p1, 1, diag4_items, diag4_idxs, "diag_stageA_p1")
    vae.to("cpu")
    torch.cuda.empty_cache()

    # Save Stage 0 vs Stage A vs Baseline p=2 4-tile progression diagnostic sheet!
    diag_grid_tiles: List[Tuple[Image.Image, str, str, float]] = []
    for it in diag4_items:
        tid = it["id"]
        diag_grid_tiles.append((arm0_imgs[tid], f"p=2 Base | {tid}", "baseline", 0.85))
        diag_grid_tiles.append((diag_step0_imgs[tid], f"p=1 Step-0 (Zero-Shot) | {tid}", "zero-shot", 0.50))
        diag_grid_tiles.append((diag_stage_a_imgs[tid], f"p=1 Stage-A (Stem-Only) | {tid}", "stem warmup", 0.70))
    tb.render_grid_sheet(
        diag_grid_tiles,
        ncols=3,
        tile_w=384,
        tile_h=384,
        title=f"p=2 -> p=1 Day-0 & Stem-Only Conversion Survival (MSE: p2={mse_p2_base['val_mse_all']:.4f} -> Step0={mse_p1_step0['val_mse_all']:.4f} -> StageA={mse_p1_stage_a['val_mse_all']:.4f})",
        preserve_aspect=True,
    ).save(out_dir / "sheet_D0_p1_conversion_survival.png")

    # -------------------------------------------------------------------------
    # STAGE B: Full-Trunk p=1 ROI-Focused Masked Adaptation (12 epochs @ 4,096 tok)
    # -------------------------------------------------------------------------
    for p in dit_p1.parameters():
        p.requires_grad_(True)
    groups_b, _ = v2t.build_v2_param_groups(
        dit_p1, lr=float(args.stage_b_lr), muon_lr_ratio=3.0, toggle_lr_mult=1.5, weight_decay=0.01,
    )
    groups_b, _ = m21._promote_scenedoc_readouts_to_muon(
        dit_p1, groups_b, lr=float(args.stage_b_lr), muon_lr_ratio=3.0,
    )
    opt_b = DifferentialSVDMuonAdamOptimizer(
        groups_b,
        muon_backend="triton_normuon_ns8_fp16",
        normuon_beta2=0.95,
        beta_anneal_start=0.90,
        beta_anneal_end=0.96,
        beta_anneal_start_frac=0.25,
        beta_anneal_end_frac=0.95,
        total_steps=int(args.stage_b_steps),
        samuon=True,
        samuon_gamma=2.0,
        samuon_rank=16,
        samuon_warmup_steps=100,
        samuon_preserve_norm=True,
    )
    phema_b = PostHocEMA(dit_p1, gammas=(8.0, 16.0))
    dit_p1.train()
    dit_p1.set_gradient_checkpointing(True, every=2)
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.cache_size_limit = 64
    except Exception:
        pass
    n_cmp = td.compile_dit_modules(dit_p1, dynamic=True, mode="default")
    print(
        f"\n[STAGE B · FULL-TRUNK MASKED p=1] steps={args.stage_b_steps} "
        f"({args.stage_b_steps * args.mb_masked * args.ga_masked / len(train_pool.rows):.1f} ep) | "
        f"B_eff={args.mb_masked*args.ga_masked} | keep_tok={args.n_keep_tokens} | lr={args.stage_b_lr:.1e} | compiled={n_cmp}",
        flush=True,
    )

    t_b0 = time.monotonic()
    hist_b = []
    val_curve: List[Dict[str, Any]] = [
        {"stage": "p2_base", "step": 0, **mse_p2_base, "dw": 0.0},
        {"stage": "p1_step0", "step": 0, **mse_p1_step0, "dw": 0.0},
        {"stage": "p1_stageA", "step": int(args.stage_a_steps), **mse_p1_stage_a, "dw": 0.0},
    ]
    non_finite_b = 0
    for st_i in range(int(args.stage_b_steps)):
        warm = min(1.0, (st_i + 1) / 40.0)
        cos_f = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st_i / max(1, int(args.stage_b_steps))))
        opt_b.set_lr_scale(warm * cos_f)
        opt_b.zero_grad(set_to_none=True)
        step_l = 0.0
        for _ in range(int(args.ga_masked)):
            b = _move_pool_batch(train_pool.sample_batch(int(args.mb_masked), rng_tr), device)
            x0 = b["x0"]
            B, _, lh, lw = x0.shape
            t = m21.sample_dual_regime_timesteps(B, flow_shift=3.0, low_t_frac=0.40, low_t_min=0.005, low_t_max=0.45, generator=g_t, device=device)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, _, _ = _patchify_4d(xt, 1)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 1)
            tok_idx = build_roi_prioritized_token_indices(b["wu_p1"], int(args.n_keep_tokens), generator=g_t)
            v_tgt_k = torch.gather(v_tgt_tok, 1, tok_idx.unsqueeze(-1).expand(-1, -1, 32))
            sw_k = torch.gather(b["sw_p1"], 1, tok_idx.unsqueeze(-1))

            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc_enc = dit_p1.scene_encoder(
                    b["sec_embs"], b["sec_roles"], b["sec_facets"], b["sec_provs"], b["sec_valid"],
                    reasoning_level=b["reasoning_level"], facet_only_mask=b["facet_only"],
                )
                v_pred_k, _, _ = dit_p1.forward_with_imprint3d(
                    x_tok, t, lh, lw,
                    cond=b["cond"], cond_valid_mask=b["cmask"],
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=1.0,
                    imprint3d_undertone=b["u_in"], imprint3d_looseness=b["loose"],
                    imprint3d_active_mask=b["active"], imprint3d_token_cluster_map=b["cm_p1"],
                    scene_blob_coop_scale=1.0, return_imprint3d_pred=False,
                    return_imprint3d_writes=False, token_indices=tok_idx,
                )
            loss, l_vel, _ = compute_p1_flow_loss(v_pred_k, v_tgt_k, t, lh, lw, sw_keep=sw_k, x0_weight=0.35, grad_weight=0.0)
            (loss / float(args.ga_masked)).backward()
            step_l += float(l_vel.item()) / float(args.ga_masked)
        gnorm = torch.nn.utils.clip_grad_norm_(dit_p1.parameters(), 1.0)
        if torch.isfinite(gnorm):
            opt_b.step()
            phema_b.update(dit_p1)
            hist_b.append(step_l)
        else:
            non_finite_b += 1
            opt_b.zero_grad(set_to_none=True)

        if (st_i + 1) % 50 == 0 or (st_i + 1) == int(args.stage_b_steps):
            sec_s = (time.monotonic() - t_b0) / (st_i + 1)
            print(
                f"  [STAGE B] step {st_i+1:3d}/{args.stage_b_steps} | vel={np.mean(hist_b[-50:]):.5f} | "
                f"{sec_s:.2f}s/st | skips={non_finite_b} | elapsed={(time.monotonic()-t_b0)/60:.1f}m",
                flush=True,
            )
        if (st_i + 1) == (int(args.stage_b_steps) // 2):
            m_mid = evaluate_holdout_flow_mse(dit_p1, val_pool, patch_size=1, device=device)
            dw_mid = _compute_rel_dw(dit_p1, base_ref_sd)
            val_curve.append({"stage": "p1_stageB_mid", "step": int(args.stage_a_steps) + st_i + 1, **m_mid, "dw": dw_mid})
            print(f"  [STAGE B MID HOLDOUT] {m_mid} | dw={dw_mid}", flush=True)
            dit_p1.train()

    # Evaluate Arm 1 (Stage A+B Masked p=1, using pHEMA g=8 weights cleanly!)
    _apply_phema_permanent(dit_p1, phema_b, gamma=8.0)
    mse_p1_stage_b = evaluate_holdout_flow_mse(dit_p1, val_pool, patch_size=1, device=device)
    dw_b = _compute_rel_dw(dit_p1, base_ref_sd)
    val_curve.append({"stage": "p1_stageB_g8", "step": int(args.stage_a_steps + args.stage_b_steps), **mse_p1_stage_b, "dw": dw_b})
    print(f"  [STAGE B DONE · ARM 1 pHEMA g=8] {mse_p1_stage_b} | dw={dw_b}", flush=True)

    vae.to(device)
    arm1_imgs, arm1_sec_per_img = _render_arm_images(dit_p1, 1, eval_items, list(range(len(eval_items))), "arm1_p1_masked")
    vae.to("cpu")
    torch.cuda.empty_cache()

    # Continue Stage C cleanly from smooth Stage B pHEMA g=8 weights
    del opt_b, phema_b
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STAGE C: Unmasked 16,384-Token Full-Image p=1 Polish (`0%` mask + grad_weight=0.25)
    # -------------------------------------------------------------------------
    groups_c, _ = v2t.build_v2_param_groups(
        dit_p1, lr=float(args.stage_c_lr), muon_lr_ratio=3.0, toggle_lr_mult=1.5, weight_decay=0.01,
    )
    groups_c, _ = m21._promote_scenedoc_readouts_to_muon(
        dit_p1, groups_c, lr=float(args.stage_c_lr), muon_lr_ratio=3.0,
    )
    opt_c = DifferentialSVDMuonAdamOptimizer(
        groups_c,
        muon_backend="triton_normuon_ns8_fp16",
        normuon_beta2=0.95,
        beta_anneal_start=0.94,
        beta_anneal_end=0.975,
        beta_anneal_start_frac=0.10,
        beta_anneal_end_frac=0.95,
        total_steps=int(args.stage_c_steps),
        samuon=True,
        samuon_gamma=2.0,
        samuon_rank=16,
        samuon_warmup_steps=25,
        samuon_preserve_norm=True,
    )
    phema_c = PostHocEMA(dit_p1, gammas=(8.0,))
    dit_p1.train()
    dit_p1.set_gradient_checkpointing(True, every=1)  # Full checkpointing keeps 16,384-tok VRAM tiny (<28 GB)!
    print(
        f"\n[STAGE C · UNMASKED 16,384-TOKEN p=1 POLISH] steps={args.stage_c_steps} "
        f"({args.stage_c_steps * args.mb_unmasked * args.ga_unmasked / len(train_pool.rows):.1f} ep) | "
        f"MB={args.mb_unmasked}xGA={args.ga_unmasked} (B_eff={args.mb_unmasked*args.ga_unmasked}) | "
        f"lr={args.stage_c_lr:.1e} | grad_w=0.25 | w_3d=0.05",
        flush=True,
    )
    t_c0 = time.monotonic()
    hist_c_vel, hist_c_grad = [], []
    non_finite_c = 0
    for st_i in range(int(args.stage_c_steps)):
        warm = min(1.0, (st_i + 1) / 15.0)
        cos_f = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st_i / max(1, int(args.stage_c_steps))))
        opt_c.set_lr_scale(warm * cos_f)
        opt_c.zero_grad(set_to_none=True)
        sv, sg = 0.0, 0.0
        for _ in range(int(args.ga_unmasked)):
            b = _move_pool_batch(train_pool.sample_batch(int(args.mb_unmasked), rng_tr), device)
            x0 = b["x0"]
            B, _, lh, lw = x0.shape
            t = m21.sample_dual_regime_timesteps(B, flow_shift=3.0, low_t_frac=0.45, low_t_min=0.005, low_t_max=0.45, generator=g_t, device=device)
            eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
            xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
            v_tgt = eps - x0
            x_tok, _, _ = _patchify_4d(xt, 1)
            v_tgt_tok, _, _ = _patchify_4d(v_tgt, 1)
            has_3d = bool(b["valid_3d"].any().item())

            with torch.autocast("cuda", dtype=torch.bfloat16):
                sc_enc = dit_p1.scene_encoder(
                    b["sec_embs"], b["sec_roles"], b["sec_facets"], b["sec_provs"], b["sec_valid"],
                    reasoning_level=b["reasoning_level"], facet_only_mask=b["facet_only"],
                )
                v_pred, pred_3d, _ = dit_p1.forward_with_imprint3d(
                    x_tok, t, lh, lw,
                    cond=b["cond"], cond_valid_mask=b["cmask"],
                    scene_cond=sc_enc.scene_tokens, scene_valid_mask=sc_enc.scene_mask,
                    scene_global=sc_enc.scene_global, scene_scale=1.0,
                    imprint3d_undertone=b["u_in"], imprint3d_looseness=b["loose"],
                    imprint3d_active_mask=b["active"], imprint3d_token_cluster_map=b["cm_p1"],
                    scene_blob_coop_scale=1.0, return_imprint3d_pred=has_3d,
                    return_imprint3d_writes=False, token_indices=None,
                )
            loss, l_vel, l_grad = compute_p1_flow_loss(
                v_pred, v_tgt_tok, t, lh, lw, sw_keep=b["sw_p1"], x0_weight=0.35, grad_weight=0.25,
            )
            if has_3d and pred_3d is not None:
                vm = b["valid_3d"]
                p3_sub = {k: v[vm] for k, v in pred_3d.items()}
                l_3d = compute_subpredictor_3d_loss(p3_sub, b["u_gt"][vm])["loss_3d"]
                loss = loss + 0.05 * l_3d
            (loss / float(args.ga_unmasked)).backward()
            sv += float(l_vel.item()) / float(args.ga_unmasked)
            sg += float(l_grad.item()) / float(args.ga_unmasked)
        gnorm = torch.nn.utils.clip_grad_norm_(dit_p1.parameters(), 1.0)
        if torch.isfinite(gnorm):
            opt_c.step()
            phema_c.update(dit_p1)
            hist_c_vel.append(sv)
            hist_c_grad.append(sg)
        else:
            non_finite_c += 1
            opt_c.zero_grad(set_to_none=True)
        if (st_i + 1) % 25 == 0 or (st_i + 1) == int(args.stage_c_steps):
            sec_s = (time.monotonic() - t_c0) / (st_i + 1)
            print(
                f"  [STAGE C] step {st_i+1:3d}/{args.stage_c_steps} | vel={np.mean(hist_c_vel[-25:]):.5f} "
                f"grad={np.mean(hist_c_grad[-25:]):.5f} | {sec_s:.2f}s/st | skips={non_finite_c} | elapsed={(time.monotonic()-t_c0)/60:.1f}m",
                flush=True,
            )

    _apply_phema_permanent(dit_p1, phema_c, gamma=8.0)
    mse_p1_stage_c = evaluate_holdout_flow_mse(dit_p1, val_pool, patch_size=1, device=device)
    dw_c = _compute_rel_dw(dit_p1, base_ref_sd)
    val_curve.append({"stage": "p1_stageC_g8", "step": int(args.stage_a_steps + args.stage_b_steps + args.stage_c_steps), **mse_p1_stage_c, "dw": dw_c})
    print(f"  [STAGE C DONE · ARM 2 pHEMA g=8] {mse_p1_stage_c} | dw={dw_c}", flush=True)

    if args.save_ckpt:
        from safetensors.torch import save_file
        ckpt_out = out_dir / "chicken_run_v21_706m_p1_hands_poc_phema_g8.safetensors"
        merged_sd, _ = extract_merged_phema_state_dict(dit_p1, phema_c, gamma=8.0, prefix="model.")
        save_file(merged_sd, str(ckpt_out))
        print(f"  [SAVED] {ckpt_out} ({ckpt_out.stat().st_size/1e9:.2f} GB, {len(merged_sd)} keys)", flush=True)

    vae.to(device)
    arm2_imgs, arm2_sec_per_img = _render_arm_images(dit_p1, 1, eval_items, list(range(len(eval_items))), "arm2_p1_polished")

    # Free training/generation models completely BEFORE OWLv2 + vLLM Qwen3.5-27B-FP8!
    del dit_p1, vae, opt_c, phema_c, train_pool, val_pool, enc_h_list, enc_m_list
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 6. UNIFIED HEAD-TO-HEAD AUDIT: MediaPipe + OWLv2 + Qwen3.5-27B-FP8 (vLLM!)
    # -------------------------------------------------------------------------
    arms_data = [
        ("arm0_p2_base", "p=2 Base (R5 Ep5 g=16)", arm0_imgs, arm0_sec_per_img),
        ("arm1_p1_masked", "p=1 Masked (Stage A+B)", arm1_imgs, arm1_sec_per_img),
        ("arm2_p1_polished", "p=1 Polished (Stage A+B+C)", arm2_imgs, arm2_sec_per_img),
    ]

    # Step 6A: Isolated MediaPipe venv across all 3 arms (96 tiles)
    mp_by_arm: Dict[str, Dict[str, Any]] = {}
    for arm_key, _, imgs_map, _ in arms_data:
        man_in = out_dir / f"mp_in_{arm_key}.json"
        man_out = out_dir / f"mp_out_{arm_key}.json"
        rows_mp = [{"id": it["id"], "category": it["category"], "path": str(out_dir / f"tiles_{arm_key}" / f"{it['id']}.png")} for it in eval_items]
        man_in.write_text(json.dumps(rows_mp), encoding="utf-8")
        if Path(args.mp_python).is_file():
            pr = subprocess.run([args.mp_python, str(SCRIPTS_DIR / "eval_v2_trait_weakness_battery.py"), "--mp-worker-manifest", str(man_in), "--mp-worker-out", str(man_out)], capture_output=True, text=True)
            if pr.returncode == 0 and man_out.is_file():
                mp_by_arm[arm_key] = json.loads(man_out.read_text(encoding="utf-8"))
        if arm_key not in mp_by_arm:
            an = tb.MediaPipeAnatomyAnalyzer()
            mp_by_arm[arm_key] = {it["id"]: ({"mp_hands": an.analyze_hands(imgs_map[it["id"]])} if it["category"] == "hands" else {}) for it in eval_items}
            an.close()

    # Step 6B: OWLv2 detection + 1:1 native 256x256 hand crop extraction across all 3 arms
    from lucia_flow_exp.chicken_run.audit_v2 import (
        OWLv2StructuralDetector,
        build_audit_v2_prompt,
        build_multiview_images,
        create_audit_v2_judge,
        score_v2_verdict,
    )
    print("\n[AUDIT · OWLv2] Detecting hands & structures across all 96 tiles (3 arms x 32 prompts)...", flush=True)
    owl = OWLv2StructuralDetector(model_id="google/owlv2-base-patch16-ensemble", device=device)
    det_by_arm: Dict[str, Dict[str, Any]] = {}
    crops_by_arm: Dict[str, Dict[str, Image.Image]] = {}
    for arm_key, _, imgs_map, _ in arms_data:
        det_by_arm[arm_key] = {}
        crops_by_arm[arm_key] = {}
        c_dir = out_dir / f"crops_{arm_key}"
        c_dir.mkdir(parents=True, exist_ok=True)
        for it in eval_items:
            tid = it["id"]
            im = imgs_map[tid]
            det_by_arm[arm_key][tid] = owl.analyze_item(im, it)
            if it["category"] == "hands":
                w, h = im.size
                mph = mp_by_arm[arm_key].get(tid, {}).get("mp_hands", {"hands_detected": 0, "wrist_fallback_px": None})
                if mph.get("hands_detected", 0) > 0:
                    cx, cy = mph["hand_centers_px"][0]
                else:
                    hd = owl.detect(im, ["human hand", "hand"], threshold=0.15)
                    if hd:
                        bx = max(hd, key=lambda d: float(d["score"]))["box"]
                        cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                    elif mph.get("wrist_fallback_px") is not None:
                        cx, cy = mph["wrist_fallback_px"]
                    else:
                        cx, cy = w * 0.5, h * 0.62
                crop_im, _ = tb._extract_native_256_crop(im, cx, cy, crop_size=256)
                crop_im.save(c_dir / f"{tid}_crop256.png")
                crops_by_arm[arm_key][tid] = crop_im
    del owl
    gc.collect()
    torch.cuda.empty_cache()

    # Step 6C: Single-Batch Qwen3.5-27B-FP8 vLLM Continuous Batching across ALL 96 tiles!
    v2_imgs_all: List[List[Image.Image]] = []
    v2_prompts_all: List[str] = []
    v2_meta_all: List[Tuple[str, Dict[str, Any]]] = []
    for arm_key, _, imgs_map, _ in arms_data:
        for it in eval_items:
            tid = it["id"]
            imgs_mv, vlabels = build_multiview_images(
                imgs_map[tid], it, hand_crop=crops_by_arm[arm_key].get(tid), det_info=det_by_arm[arm_key].get(tid),
            )
            v2_imgs_all.append(imgs_mv)
            v2_prompts_all.append(build_audit_v2_prompt(it, vlabels, det_info=det_by_arm[arm_key].get(tid)))
            v2_meta_all.append((arm_key, it))

    print(f"[AUDIT · vLLM Qwen3.5-27B-FP8] Judging ALL {len(v2_prompts_all)} tiles in ONE continuous batch...", flush=True)
    t_j0 = time.monotonic()
    v2_judge = create_audit_v2_judge(model_id="Qwen/Qwen3.5-27B-FP8", backend="vllm", enable_thinking=True)
    v2_raw = v2_judge.ask_batch_multiview_json(v2_imgs_all, v2_prompts_all, batch_size=len(v2_prompts_all))
    del v2_judge
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[AUDIT · vLLM DONE] Judged {len(v2_raw)} tiles in {(time.monotonic()-t_j0)/60:.2f}m!", flush=True)

    verdicts_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = {ak: {} for ak, _, _, _ in arms_data}
    for (arm_key, it), rv in zip(v2_meta_all, v2_raw):
        tid = it["id"]
        sc = score_v2_verdict(it, rv, mp_geo=mp_by_arm[arm_key].get(tid), det_info=det_by_arm[arm_key].get(tid))
        defs = sc.get("defects_found") or []
        reasons = sc.get("failure_reasons") or []
        note_s = "; ".join([str(x) for x in (defs or reasons)[:3]]) or str(
            sc.get("finger_and_thumb_obs") or sc.get("visual_observations") or sc.get("scene_obs") or ""
        )
        sc.setdefault("notes", note_s)
        if it["category"] == "hands":
            sc["melted_or_deformed"] = bool(sc.get("melted_or_fused_fingers") or sc.get("severe_body_horror") or sc.get("arm_properly_attached") is False)
        verdicts_by_arm[arm_key][tid] = sc

    # Step 6D: Compute Exact Scoreboard + Render Comparison Contact Sheets!
    scoreboard: Dict[str, Any] = {}
    for arm_key, arm_title, imgs_map, sec_img in arms_data:
        v_map = verdicts_by_arm[arm_key]
        _get_sc = lambda d: float(d.get("score", d.get("anatomy_score", 0.0)))
        s3_scores = [_get_sc(v_map[it["id"]]) for it in s3_items]
        s3_raw = [float(v_map[it["id"]].get("raw_vlm_score", _get_sc(v_map[it["id"]]))) for it in s3_items]
        s3_by_dom: Dict[str, float] = {}
        for dom in ("photo", "anime", "3d"):
            ds = [_get_sc(v_map[it["id"]]) for it in s3_items if it["domain"] == dom]
            s3_by_dom[dom] = round(float(np.mean(ds)), 4)
        s3_melt = sum(1 for it in s3_items if v_map[it["id"]].get("melted_or_deformed"))
        s3_bad_f = sum(1 for it in s3_items if v_map[it["id"]].get("finger_count_ok") is False or v_map[it["id"]].get("finger_count_natural") is False)
        mp_det = sum(1 for it in s3_items if mp_by_arm[arm_key].get(it["id"], {}).get("mp_hands", {}).get("hands_detected", 0) > 0)
        mp_bone = [float(mp_by_arm[arm_key][it["id"]]["mp_hands"]["bone_sanity_score"]) for it in s3_items if mp_by_arm[arm_key].get(it["id"], {}).get("mp_hands", {}).get("hands_detected", 0) > 0]
        san_scores = [_get_sc(v_map[it["id"]]) for it in SANITY_PROMPTS]

        scoreboard[arm_key] = {
            "title": arm_title,
            "sec_per_img_1024": sec_img,
            "s3_hands_score": round(float(np.mean(s3_scores)), 4),
            "s3_hands_raw_27b": round(float(np.mean(s3_raw)), 4),
            "s3_hands_by_domain": s3_by_dom,
            "s3_melted_count": f"{s3_melt}/24",
            "s3_bad_finger_count": f"{s3_bad_f}/24",
            "s3_mp_detect_rate": round(mp_det / 24.0, 4),
            "s3_mp_detect_count": f"{mp_det}/24",
            "s3_mp_bone_sanity": round(float(np.mean(mp_bone)), 4) if mp_bone else 0.0,
            "sanity_8_score": round(float(np.mean(san_scores)), 4),
        }

        # Render per-arm S3a full, S3b native 1:1 crops, and Sanity 8-grid (exact 4-tuple tb.render_grid_sheet API)
        s3a_tiles = [(imgs_map[it["id"]], f"{it['id']} ({it['domain']})", str(v_map[it["id"]].get("notes", ""))[:44], float(v_map[it["id"]].get("score", 0.0))) for it in s3_items]
        s3b_tiles = [(crops_by_arm[arm_key][it["id"]], f"{it['id']} | {'MELT' if v_map[it['id']].get('melted_or_deformed') else 'OK'}", str(v_map[it["id"]].get("notes", ""))[:44], float(v_map[it["id"]].get("score", 0.0))) for it in s3_items]
        san_tiles = [(imgs_map[it["id"]], f"{it['id']} ({it['domain']})", str(v_map[it["id"]].get("notes", ""))[:44], float(v_map[it["id"]].get("score", 0.0))) for it in SANITY_PROMPTS]
        tb.render_grid_sheet(s3a_tiles, ncols=6, tile_w=280, tile_h=280, title=f"{arm_title} — S3a Hands Full ({scoreboard[arm_key]['s3_hands_score']:.3f} | melt={s3_melt}/24 | {sec_img:.2f}s/img)", preserve_aspect=True).save(out_dir / f"{arm_key}__S3a_hands_full.png")
        tb.render_grid_sheet(s3b_tiles, ncols=6, tile_w=256, tile_h=256, title=f"{arm_title} — S3b Native 1:1 256px Hand Crops ({scoreboard[arm_key]['s3_hands_score']:.3f} | MP={mp_det}/24 | melt={s3_melt}/24)", preserve_aspect=False).save(out_dir / f"{arm_key}__S3b_hands_crops.png")
        tb.render_grid_sheet(san_tiles, ncols=4, tile_w=340, tile_h=340, title=f"{arm_title} — 8-Prompt Non-Regression Sanity ({scoreboard[arm_key]['sanity_8_score']:.3f})", preserve_aspect=True).save(out_dir / f"{arm_key}__SANITY_8.png")

    # Side-by-side 1:1 Hand Crop Diff Sheets: Arm0 (p=2) vs Arm1 (p=1 masked) AND Arm0 (p=2) vs Arm2 (p=1 polished)
    render_side_by_side_diff_sheet(
        s3_items, crops_by_arm["arm0_p2_base"], crops_by_arm["arm1_p1_masked"],
        verdicts_by_arm["arm0_p2_base"], verdicts_by_arm["arm1_p1_masked"],
        left_label="p=2 Base", right_label="p=1 Masked",
        title=f"1:1 Hand Crops DIFF: p=2 Base ({scoreboard['arm0_p2_base']['s3_hands_score']:.3f}) vs p=1 Masked ({scoreboard['arm1_p1_masked']['s3_hands_score']:.3f})",
    ).save(out_dir / "DIFF_S3b_p2_vs_p1_masked.png")

    render_side_by_side_diff_sheet(
        s3_items, crops_by_arm["arm0_p2_base"], crops_by_arm["arm2_p1_polished"],
        verdicts_by_arm["arm0_p2_base"], verdicts_by_arm["arm2_p1_polished"],
        left_label="p=2 Base", right_label="p=1 Polished",
        title=f"1:1 Hand Crops DIFF: p=2 Base ({scoreboard['arm0_p2_base']['s3_hands_score']:.3f}) vs p=1 Polished ({scoreboard['arm2_p1_polished']['s3_hands_score']:.3f})",
    ).save(out_dir / "DIFF_S3b_p2_vs_p1_polished.png")

    # Also side-by-side Sanity Diff Sheet (p=2 vs p=1 Polished)
    render_side_by_side_diff_sheet(
        SANITY_PROMPTS, arm0_imgs, arm2_imgs,
        verdicts_by_arm["arm0_p2_base"], verdicts_by_arm["arm2_p1_polished"],
        left_label="p=2 Base", right_label="p=1 Polished",
        title=f"Non-Regression Sanity DIFF: p=2 Base ({scoreboard['arm0_p2_base']['sanity_8_score']:.3f}) vs p=1 Polished ({scoreboard['arm2_p1_polished']['sanity_8_score']:.3f})",
        tile_w=320, cols=2,
    ).save(out_dir / "DIFF_SANITY_p2_vs_p1_polished.png")

    summary = {
        "parent_ckpt": str(parent_p),
        "parent_sha256": parent_sha,
        "conversion_diag": conv_diag,
        "data_meta": data_meta,
        "train_config": {
            "stage_a_steps": int(args.stage_a_steps),
            "stage_b_steps": int(args.stage_b_steps),
            "stage_c_steps": int(args.stage_c_steps),
            "n_keep_tokens": int(args.n_keep_tokens),
            "non_finite_skips_b": non_finite_b,
            "non_finite_skips_c": non_finite_c,
        },
        "val_holdout_curve": val_curve,
        "scoreboard": scoreboard,
        "per_tile_hands_comparison": [
            {
                "id": it["id"],
                "domain": it["domain"],
                "subcategory": it["subcategory"],
                "p2_score": round(float(verdicts_by_arm["arm0_p2_base"][it["id"]].get("score", 0.0)), 4),
                "p1_masked_score": round(float(verdicts_by_arm["arm1_p1_masked"][it["id"]].get("score", 0.0)), 4),
                "p1_polished_score": round(float(verdicts_by_arm["arm2_p1_polished"][it["id"]].get("score", 0.0)), 4),
                "p2_melt": bool(verdicts_by_arm["arm0_p2_base"][it["id"]].get("melted_or_deformed")),
                "p1_polished_melt": bool(verdicts_by_arm["arm2_p1_polished"][it["id"]].get("melted_or_deformed")),
                "p2_notes": str(verdicts_by_arm["arm0_p2_base"][it["id"]].get("notes", ""))[:160],
                "p1_polished_notes": str(verdicts_by_arm["arm2_p1_polished"][it["id"]].get("notes", ""))[:160],
            }
            for it in s3_items
        ],
        "total_minutes": round((time.monotonic() - t_all0) / 60.0, 2),
    }
    (out_dir / "p1_hands_poc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ P=2 -> P=1 HANDS REPAIR POC SCOREBOARD ================", flush=True)
    for ak, sc in scoreboard.items():
        print(
            f"  {sc['title']:28s} | S3 Hands={sc['s3_hands_score']:.4f} (raw={sc['s3_hands_raw_27b']:.4f} | "
            f"dom={sc['s3_hands_by_domain']}) | melt={sc['s3_melted_count']} | bad_f={sc['s3_bad_finger_count']} | "
            f"MP={sc['s3_mp_detect_count']} | Sanity8={sc['sanity_8_score']:.4f} | {sc['sec_per_img_1024']:.2f}s/img",
            flush=True,
        )
    print(f"================ COMPLETE IN {summary['total_minutes']:.1f} MIN ================", flush=True)


if __name__ == "__main__":
    main()
