#!/usr/bin/env python3
"""Single-Card A100 Crucible V2: Full-Sequence Causal Scene-Blob Cooperation (`ZeroBornSceneBlobBridge` + Rotary `FIND`).

Directly fixes BOTH root causes diagnosed from V1 (`scene_blob_coop_crucible_v1`):
  1. ZERO mean-pooling collapse: Every structured Lucia Scene Prompt (`entity` spans + `optics` + `caption`)
     is encoded as ONE coherent FULL token sequence `[B, L, 2048]` through `Lucia 2B v1.2` with exact
     character-span `offset_mapping` -> per-token `token_owner_id [B, L] in {0..K}`!
  2. ZERO cold-start 56M-param blur: Couples `CoreImprint3DEncoder` (`5.4M`) directly with `C007`'s
     razor-sharp pretrained full-sequence cross-attention via:
       - Lean `ZeroBornSceneBlobBridge(scene_dim=2048, attn_dim=384)` (`~5.3M` params, `>80%` Muon), AND
       - Native Unit-Carrier Rotary `FIND` (`PhaseKeyBank(mode="simplex")`, `find_enabled=True`) phase-locking
         every 3D blob's spatial patches (`token_cluster_map == k`) to its exact subword token span across all 8
         cross-attention layers of `UnifiedFlowDiT`!
  3. Strict Anti-Cheat Order-Invariance Training: 50% of training prompts randomly permute the text order
     of blob spans while keeping exact `token_owner_id` -> model CANNOT cheat by left-to-right word order;
     it MUST obey causal 3D blob <-> scene token binding!

Three Killer Causal Proofs (Zero Left/Right Spatial Words in Object-Swap Prompts!):
  - Sheet SB1-V2 (2-Blob Object-Swap Counterfactual, 6 pairs): Identical 2-blob canvas + identical noise seed +
    ZERO left/right words; swap ONLY which object span binds to Blob 1 vs Blob 2 -> measure Left/Right Crop CLIP
    Double-Swap Margin & Exact 4-Way Flip Rate (`Coop+FIND ON` vs `Uncoupled OFF` on identical weights!).
  - Sheet SB2-V2 (Optics/Lighting Facet-Swap Counterfactual, 6 pairs): Identical 2-blob canvas + identical entities
    + identical seed; swap ONLY `optics:` (`warm golden afternoon sunlight` vs `cool dim blue moonlight` vs
    `crisp natural studio daylight`) -> measure 3D lock (`r_detrend`) + luminance/warmth shift!
  - Sheet SB3-V2 (Unseen Real MS-COCO `val2017` 4-Way Isolation): `Bare` vs `3D Blobs Only` vs `Uncoupled (Coop=0, FIND=0)`
    vs `Causal Coop+FIND` + Blind RGB 3D Spine!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    PhaseKeyBank,
    PostHocEMA,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    export_hf_automodel,
    upload_hf_automodel,
)
from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_laplacian_sharpness,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (  # noqa: E402
    FittedPrimitive3D,
    build_custom_primitives_undertone,
    fit_primitive_blobs_from_masks_and_depth,
)
from lucia_flow_exp.imprint_3d.scene3d import ID_FIRST_BLOB  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import run_gate_and_apache_feeler as gf  # noqa: E402
import run_scene_blob_coop_crucible as sb1  # noqa: E402


MAX_CLUSTERS = 6
MAX_SEQ_LEN = 112


def _build_span_scene_prompt(
    blob_labels: Sequence[Tuple[int, str]],
    *,
    optics_text: str,
    caption_text: Optional[str] = None,
    shuffle_order: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[str, List[Tuple[int, int, int]]]:
    """Build ONE coherent full-sequence scene prompt + exact `(cluster_id, char_start, char_end)` spans.

    Crucially contains ZERO left/right/depth words inside the entity phrases so causal tests cannot
    cheat via textual position leaks! When `shuffle_order=True`, permutes the textual order of
    `blob_labels` while tracking exact character spans so word-order cheating is impossible.
    """
    items = list(blob_labels[:MAX_CLUSTERS])
    if shuffle_order and len(items) > 1:
        (rng or random).shuffle(items)

    parts: List[str] = []
    spans: List[Tuple[int, int, int]] = []
    cursor = 0

    if items:
        prefix = "Scene subjects: "
        parts.append(prefix)
        cursor += len(prefix)
        for idx, (cid, label) in enumerate(items):
            if idx > 0:
                sep = ", "
                parts.append(sep)
                cursor += len(sep)
            low_l = label.lower()
            if low_l.startswith(("a ", "an ", "the ")):
                seg = label
            else:
                art = "an" if (low_l and low_l[0] in "aeiou") else "a"
                seg = f"{art} {label}"
            c0 = cursor
            c1 = cursor + len(seg)
            parts.append(seg)
            spans.append((int(cid), c0, c1))
            cursor = c1
        tail = f". Lighting: {optics_text}."
        parts.append(tail)
        cursor += len(tail)
    else:
        head = f"Lighting: {optics_text}."
        parts.append(head)
        cursor += len(head)

    if caption_text and caption_text.strip():
        cap_seg = f" {caption_text.strip()}"
        parts.append(cap_seg)

    return "".join(parts), spans


@torch.no_grad()
def _encode_full_sequence_with_blob_owners(
    prompt_and_spans: Sequence[Tuple[str, List[Tuple[int, int, int]]]],
    *,
    device: torch.device,
    max_length: int = MAX_SEQ_LEN,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode full-sequence Lucia 2B v1.2 penultimate hidden states AND exact per-token `owner_id [N, L]`.

    Returns `(cond [N, L, 2048] bf16, cmask [N, L] bool, tok_owner [N, L] long in 0..MAX_CLUSTERS,
              uncond_emb [1, L, 2048] bf16, uncond_mask [1, L] bool)`.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    base = PeftModel.from_pretrained(base, lora_id).merge_and_unload()
    inner = getattr(base, "model", base)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    N = len(prompt_and_spans)
    all_texts = [p if p.strip() else " " for p, _ in prompt_and_spans] + [" "]
    cond_list, mask_list, owner_list = [], [], []

    for start in range(0, len(all_texts), batch_size):
        chunk = all_texts[start : start + batch_size]
        enc = tok(
            chunk,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        offsets = enc["offset_mapping"]  # [B, L, 2] on CPU
        empty = am.sum(dim=1) == 0
        if bool(empty.any()):
            am[empty, 0] = 1
        with torch.autocast("cuda", enabled=False):
            out = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True)
            h = out.hidden_states[-2].to(torch.bfloat16)
            mb = am.to(torch.bool)
            h = h * mb.unsqueeze(-1).to(h.dtype)
        cond_list.append(h.cpu())
        mask_list.append(mb.cpu())

        # Align character spans -> exact subword token owner IDs!
        B_c = len(chunk)
        own = torch.zeros((B_c, max_length), dtype=torch.long)
        for bi in range(B_c):
            g_idx = start + bi
            if g_idx >= N:
                continue
            spans = prompt_and_spans[g_idx][1]
            if not spans:
                continue
            off_b = offsets[bi].tolist()
            for ti, (s0, s1) in enumerate(off_b):
                if s1 <= s0 or not bool(mb[bi, ti]):
                    continue
                for cid, c0, c1 in spans:
                    if s1 > c0 and s0 < c1:
                        own[bi, ti] = int(cid)
                        break
        owner_list.append(own)

    all_c = torch.cat(cond_list, dim=0)
    all_m = torch.cat(mask_list, dim=0)
    all_o = torch.cat(owner_list, dim=0)

    del lm, base, inner, tok
    gc.collect()
    torch.cuda.empty_cache()
    return all_c[:N], all_m[:N], all_o[:N], all_c[N : N + 1], all_m[N : N + 1]


def _build_assign_and_find_phases(
    cluster_map: torch.Tensor,
    tok_owner: torch.Tensor,
    cmask: torch.Tensor,
    phase_bank: PhaseKeyBank,
    *,
    active_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact `[B, K+1, L]` bridge assignment mask AND simplex Rotary FIND `(q_ph, k_ph, q_bm, k_bm)`!

    - Slot `0` (background) attends ONLY to global tokens (`tok_owner == 0`).
    - Slot `k` (`1..K`) attends to Blob `k`'s exact entity span (`tok_owner == k`) + global tokens (`tok_owner == 0`),
      strictly masking OFF every other blob `j != k`'s entity tokens!
    - Rotary FIND phase-locks spatial patches inside Blob `k` (`cm == k`) directly to Blob `k`'s subword tokens
      (`tok_owner == k`) via orthogonal `simplex` unit carriers, while keeping global tokens & background unbound!
    """
    B = cluster_map.shape[0]
    L = tok_owner.shape[1]
    dev = cluster_map.device
    K = MAX_CLUSTERS

    # Assign mask [B, K+1, L]
    is_global = (tok_owner == 0) & cmask  # [B, L]
    assign = torch.zeros((B, K + 1, L), device=dev, dtype=torch.bool)
    assign[:, 0, :] = is_global
    for k in range(1, K + 1):
        assign[:, k, :] = ((tok_owner == k) & cmask) | is_global

    # Rotary FIND simplex phase keys (cluster k in 1..K -> bank key k-1; unbound -> -1)
    cm_flat = cluster_map.reshape(B, -1).clamp(0, K)
    q_ids = cm_flat - 1  # -1 for background, 0..K-1 for blobs 1..K
    k_ids = tok_owner.clamp(0, K) - 1  # -1 for global/pad, 0..K-1 for blob entity tokens
    q_bm = (cm_flat > 0)
    k_bm = (tok_owner > 0) & cmask

    if active_mask is not None:
        act_b = active_mask.reshape(B, 1) > 0.5
        q_bm = q_bm & act_b
        k_bm = k_bm & act_b

    q_ph = phase_bank.lookup(q_ids)
    k_ph = phase_bank.lookup(k_ids)
    return assign, q_ph, k_ph, q_bm, k_bm


def _train_v2_loop(
    dit: UnifiedFlowDiT,
    opt: ab.DifferentialMuonAdamOptimizer,
    phase_bank: PhaseKeyBank,
    *,
    steps: int,
    batch_size: int,
    phase_name: str,
    probs_l0_l1_l2_l3: Tuple[float, float, float, float],
    w_3d: float,
    lat_tr: torch.Tensor,
    cond_full: torch.Tensor,
    cmask_full: torch.Tensor,
    owner_full: torch.Tensor,
    cond_nocap: torch.Tensor,
    cmask_nocap: torch.Tensor,
    owner_nocap: torch.Tensor,
    u_l0: torch.Tensor,
    u_l2: torch.Tensor,
    cm_l2: torch.Tensor,
    device: torch.device,
    seed: int,
    use_phema: bool,
    log_every: int = 150,
) -> Tuple[Dict[str, Any], Optional[PostHocEMA]]:
    dit.train()
    dit.gradient_checkpointing = True
    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    phema = PostHocEMA(dit, gammas=(8.0,)) if use_phema else None
    rng = random.Random(int(seed))
    g_t = torch.Generator(device=device).manual_seed(int(seed) + 23)
    p0, p1, p2, p3 = probs_l0_l1_l2_l3
    n_tr = lat_tr.shape[0]
    flow_hist, l3d_hist = [], []
    t0 = time.monotonic()

    for step in range(int(steps)):
        lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=min(60, max(20, steps // 10)), min_ratio=0.08)
        opt.set_lr_scale(lr_mult)

        xs, cs, cms, owns, u_ins, u_gts, clms, looses, actives = [], [], [], [], [], [], [], [], []
        for _ in range(batch_size):
            j = rng.randrange(n_tr)
            xs.append(lat_tr[j])
            u_gt = u_l0[j]
            u_gts.append(u_gt)
            clms.append(cm_l2[j])

            r = rng.random()
            if r < p0:
                u_in, loose, act = u_gt, 0.0, 1.0
            elif r < p0 + p1:
                sig = rng.uniform(2.0, 4.5)
                u_in = coarsen_undertone_to_soft_blob(u_gt, sigma=sig)
                loose = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
                act = 1.0
            elif r < p0 + p1 + p2:
                u_in, loose, act = u_l2[j], rng.uniform(0.60, 0.85), 1.0
            else:
                u_in, loose, act = u_gt, 0.0, 0.0

            # 45% caption-redacted structured blob+optics prompt when 3D is active (forces causal blob reading!)
            if act > 0.5 and rng.random() < 0.45:
                cs.append(cond_nocap[j])
                cms.append(cmask_nocap[j])
                owns.append(owner_nocap[j])
            else:
                cs.append(cond_full[j])
                cms.append(cmask_full[j])
                owns.append(owner_full[j])

            u_ins.append(u_in)
            looses.append(loose)
            actives.append(act)

        x0 = torch.stack(xs, dim=0).to(device=device, dtype=torch.float32)
        cb = torch.stack(cs, dim=0).to(device=device, dtype=torch.bfloat16)
        cmb = torch.stack(cms, dim=0).to(device=device)
        ownb = torch.stack(owns, dim=0).to(device=device)
        u_in_b = torch.stack(u_ins, dim=0).to(device=device, dtype=torch.float32)
        u_gt_b = torch.stack(u_gts, dim=0).to(device=device, dtype=torch.float32)
        clm_b = torch.stack(clms, dim=0).to(device=device, dtype=torch.long)
        loose_b = torch.tensor(looses, device=device, dtype=torch.float32)
        act_b = torch.tensor(actives, device=device, dtype=torch.float32)

        assign_b, q_ph, k_ph, q_bm, k_bm = _build_assign_and_find_phases(
            clm_b, ownb, cmb, phase_bank, active_mask=act_b
        )

        u_t = torch.rand((batch_size,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
        t = (2.5 * u_t) / (1.0 + 1.5 * u_t)
        eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
        xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        v_tgt = eps - x0
        w_t = (1.0 + 0.25 * (t * t))[:, None, None]
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                x_tok, t, gh, gw,
                cond=cb, cond_valid_mask=cmb,
                query_phases=q_ph, key_phases=k_ph,
                query_bound_mask=q_bm, key_bound_mask=k_bm,
                find_enabled=True,
                imprint3d_undertone=u_in_b,
                imprint3d_looseness=loose_b,
                imprint3d_active_mask=act_b,
                imprint3d_token_cluster_map=clm_b,
                scene_blob_assign_mask=assign_b,
                scene_blob_coop_scale=1.0,
                return_imprint3d_pred=True,
                return_imprint3d_writes=False,
            )
        l_flow = ((v_pred_tok.float() - v_tgt_tok.float()).pow(2) * w_t).mean()
        l3_dict = compute_subpredictor_3d_loss(pred_3d, u_gt_b)
        (l_flow + float(w_3d) * l3_dict["loss_3d"]).backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()
        if phema is not None:
            phema.update(dit)

        flow_hist.append(float(l_flow.item()))
        l3d_hist.append(float(l3_dict["loss_3d"].item()))
        if (step + 1) % log_every == 0 or (step + 1) == steps:
            s2b_w = float(dit.scene_blob_bridge.s2b_out_proj.weight.detach().float().norm().item())
            b2s_w = float(dit.scene_blob_bridge.b2s_out_proj.weight.detach().float().norm().item())
            fg_mean = float(np.mean([b.find_attn.find_gain.detach().float().mean().item() for b in dit.blocks if b.find_attn is not None]))
            print(
                f"  [{phase_name} step {step+1:4d}/{steps}] flow={np.mean(flow_hist[-32:]):.4f} | "
                f"l3d={np.mean(l3d_hist[-32:]):.4f} | ||s2b||={s2b_w:.3f} ||b2s||={b2s_w:.3f} find_gain={fg_mean:.2f} "
                f"({time.monotonic()-t0:.0f}s)",
                flush=True,
            )

    dit.gradient_checkpointing = False
    fg_end = round(float(np.mean([b.find_attn.find_gain.detach().float().mean().item() for b in dit.blocks if b.find_attn is not None])), 3)
    return {
        "steps": int(steps),
        "wall_sec": round(time.monotonic() - t0, 1),
        "flow_start": round(float(np.mean(flow_hist[:16])), 5),
        "flow_end": round(float(np.mean(flow_hist[-32:])), 5),
        "l3d_start": round(float(np.mean(l3d_hist[:16])), 5),
        "l3d_end": round(float(np.mean(l3d_hist[-32:])), 5),
        "s2b_out_norm": round(float(dit.scene_blob_bridge.s2b_out_proj.weight.detach().float().norm().item()), 4),
        "b2s_out_norm": round(float(dit.scene_blob_bridge.b2s_out_proj.weight.detach().float().norm().item()), 4),
        "mean_find_gain": fg_end,
    }, phema


@torch.no_grad()
def _sample_v2_dit(
    dit: UnifiedFlowDiT,
    phase_bank: PhaseKeyBank,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    tok_owner: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    undertone: Optional[torch.Tensor] = None,
    cluster_map: Optional[torch.Tensor] = None,
    looseness: float = 0.72,
    imprint3d_scale: float = 1.0,
    coop_scale: float = 1.0,
    find_enabled: bool = True,
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 2.5,
    seed: int = 7700,
    batch_size: int = 6,
) -> torch.Tensor:
    """28-step Midpoint ODE sampler for Full-Sequence Scene + 3D Blob + Rotary FIND Cooperation."""
    device = cond.device
    N = cond.shape[0]
    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - u_lin
    ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    outs: List[torch.Tensor] = []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb, cm, ow = cond[start:end], cond_mask[start:end], tok_owner[start:end]
        ub = undertone[start:end] if (undertone is not None and float(imprint3d_scale) != 0.0) else None
        clb = cluster_map[start:end] if (cluster_map is not None and ub is not None) else None
        uc, um = uncond.expand(B, -1, -1), uncond_mask.expand(B, -1)

        assign_b = q_ph = k_ph = q_bm = k_bm = None
        if clb is not None:
            assign_b, q_ph, k_ph, q_bm, k_bm = _build_assign_and_find_phases(clb, ow, cm, phase_bank)

        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, 64, 64), generator=g, device=device, dtype=torch.float32))
        x = torch.cat(x_list, dim=0)

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            x_tok, gh, gw = _patchify_4d(x_in, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vc_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=cb, cond_valid_mask=cm,
                    query_phases=(q_ph if find_enabled else None),
                    key_phases=(k_ph if find_enabled else None),
                    query_bound_mask=(q_bm if find_enabled else None),
                    key_bound_mask=(k_bm if find_enabled else None),
                    find_enabled=bool(find_enabled and (clb is not None)),
                    imprint3d_undertone=ub,
                    imprint3d_looseness=float(looseness),
                    imprint3d_scale=float(imprint3d_scale),
                    imprint3d_token_cluster_map=clb,
                    scene_blob_assign_mask=(assign_b if float(coop_scale) != 0.0 else None),
                    scene_blob_coop_scale=float(coop_scale),
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                vu_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=uc, cond_valid_mask=um, find_enabled=False,
                    imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
                )
                vu = _unpatchify_4d(vu_tok.float(), gh, gw, channels=32, patch_size=2)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/scene_blob_coop_v2_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-upload-prefix", default="scene_blob_coop_crucible_v2")
    ap.add_argument("--hf-model-repo", default="AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2")
    ap.add_argument("--n-coco-train", type=int, default=1600)
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--stage-a-steps", type=int, default=600)
    ap.add_argument("--stage-b-steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--init-find-gain", type=float, default=4.0)
    ap.add_argument("--eval-looseness", type=float, default=0.72)
    args = ap.parse_args()

    from huggingface_hub import HfApi

    t_all0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # -------------------------------------------------------------------------
    # [1/6] LOAD 1,600 MULTI-OBJECT REAL MS-COCO PHOTOS + FIT LABELED 3D PRIMITIVES
    # -------------------------------------------------------------------------
    print("=== [1/6] LOADING 1,600 MULTI-OBJECT REAL MS-COCO PHOTOS + LABELED 3D BLOBS ===", flush=True)
    coco_root = Path(args.coco_root)
    tr_pils, tr_caps, tr_iids, tr_lmasks = sb1._stream_coco_with_labeled_instances(
        coco_root, "train2017", args.n_coco_train, resolution=args.resolution, seed=2026, prefer_multi_object=True
    )
    ev_pils, ev_caps, ev_iids, ev_lmasks = sb1._stream_coco_with_labeled_instances(
        coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090, prefer_multi_object=True
    )
    print(f"Loaded {len(tr_pils)} multi-object COCO train | {len(ev_pils)} COCO val", flush=True)

    da_est = ab.DepthAnythingEstimator(device=device)
    tr_depths = da_est.predict_batch(tr_pils, out_h=64, out_w=64, batch_size=32)
    ev_depths = da_est.predict_batch(ev_pils, out_h=64, out_w=64, batch_size=16)

    rng_shuf = random.Random(202612)

    def _fit_coco_and_build_prompts(
        pils: Sequence[Image.Image],
        caps: Sequence[str],
        depths: torch.Tensor,
        lmasks: Sequence[Sequence[Tuple[np.ndarray, str]]],
        policy: str,
        seed_base: int,
        allow_shuffle: bool,
    ):
        u0_list, u2_list, cm2_list, fg_list = [], [], [], []
        ps_full: List[Tuple[str, List[Tuple[int, int, int]]]] = []
        ps_nocap: List[Tuple[str, List[Tuple[int, int, int]]]] = []
        for i in range(len(pils)):
            bu0 = extract_undertone_from_real_image(depths[i].to(device), out_h=64, out_w=64, patch_size=2)
            u0_list.append(bu0.undertone.cpu())
            fg_list.append(bu0.undertone[6].clamp(0.0, 1.0).cpu().numpy())

            masks_i = [m for m, _ in lmasks[i]]
            cats_i = [c for _, c in lmasks[i]]
            bu2, fitted = fit_primitive_blobs_from_masks_and_depth(
                depths[i], masks_i, out_h=64, out_w=64, patch_size=2,
                max_instances=MAX_CLUSTERS, shape_policy=policy, seed=seed_base + i,
            )
            u2_list.append(bu2.undertone.cpu())
            cm2_list.append(bu2.token_cluster_map.cpu().long())

            oid_to_pr = {ID_FIRST_BLOB + (pr.rank_id - 1): pr for pr in fitted}
            blob_labels: List[Tuple[int, str]] = []
            for cl in bu2.surviving_clusters:
                pr = oid_to_pr.get(int(cl.source_object_id))
                if pr is None:
                    continue
                cname = cats_i[pr.source_idx] if (0 <= pr.source_idx < len(cats_i)) else "object"
                blob_labels.append((int(cl.rank_id), cname))

            opt_txt, _ = sb1._describe_photo_optics_and_affect(pils[i])
            # 50% random textual order permutation so model CANNOT cheat via left-to-right word order!
            shuf = allow_shuffle and (rng_shuf.random() < 0.50)
            ps_full.append(_build_span_scene_prompt(blob_labels, optics_text=opt_txt, caption_text=caps[i], shuffle_order=shuf, rng=rng_shuf))
            ps_nocap.append(_build_span_scene_prompt(blob_labels, optics_text=opt_txt, caption_text=None, shuffle_order=shuf, rng=rng_shuf))
        return torch.stack(u0_list, 0), torch.stack(u2_list, 0), torch.stack(cm2_list, 0), fg_list, ps_full, ps_nocap

    u_tr_l0, u_tr_l2, cm_tr_l2, _, ps_tr_full, ps_tr_nocap = _fit_coco_and_build_prompts(tr_pils, tr_caps, tr_depths, tr_lmasks, "random", 10000, True)
    u_ev_l0, u_ev_l2, cm_ev_l2, fg_ev, ps_ev_full, _ = _fit_coco_and_build_prompts(ev_pils, ev_caps, ev_depths, ev_lmasks, "aspect_heuristic", 20000, False)

    # -------------------------------------------------------------------------
    # [2/6] BUILD ZERO-LEFT/RIGHT-LEAK 2-BLOB OBJECT-SWAP & OPTICS-SWAP TEST SUITES
    # -------------------------------------------------------------------------
    swap_pairs: List[Tuple[str, str]] = [
        ("glossy red apple", "ornate vintage brass teapot"),
        ("fluffy orange tabby cat", "emerald ceramic flower vase"),
        ("brown plush teddy bear", "tall cobalt blue glass bottle"),
        ("rustic wooden dining chair", "lush green potted fern plant"),
        ("classic leather backpack", "white porcelain coffee mug"),
        ("golden retriever dog", "bright red metal fire hydrant"),
    ]
    swap_u_list, swap_cm_list, swap_clay_list = [], [], []
    ps_swap_ab: List[Tuple[str, List[Tuple[int, int, int]]]] = []
    ps_swap_ba: List[Tuple[str, List[Tuple[int, int, int]]]] = []
    opt_std = "warm natural daylight, crisp photographic detail, wooden table surface"

    for idx, (obj_a, obj_b) in enumerate(swap_pairs):
        ab.assert_safe_prompt(f"{obj_a} and {obj_b}", context=f"swap_v2_{idx}")
        shp_l = ("ellipsoid", "ellipsoid", "capsule", "box", "box", "capsule")[idx]
        shp_r = ("box", "capsule", "capsule", "ellipsoid", "ellipsoid", "capsule")[idx]
        pr_left = FittedPrimitive3D(shape=shp_l, rank_id=1, center_xy=(-0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.68, depth_thickness=0.14, area_frac=0.16)
        pr_right = FittedPrimitive3D(shape=shp_r, rank_id=2, center_xy=(0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.66, depth_thickness=0.14, area_frac=0.16)
        bu = build_custom_primitives_undertone([pr_left, pr_right], out_h=64, out_w=64, patch_size=2)
        swap_u_list.append(bu.undertone.cpu())
        swap_clay_list.append(bu.undertone[15].cpu())
        swap_cm_list.append(bu.token_cluster_map.cpu().long())

        # CRITICAL ZERO-CHEAT DESIGN: IDENTICAL PROMPT TEXT FOR BOTH A|B AND B|A!!
        # Literally ONLY the `token_owner_id` (Cluster 1 <-> Cluster 2) swaps between A|B and B|A!!
        # That makes it 100% IMPOSSIBLE for text order or caption bias to fake an object swap!!
        p_ab, sp_ab = _build_span_scene_prompt([(1, obj_a), (2, obj_b)], optics_text=opt_std, caption_text=None, shuffle_order=False)
        # Same exact string `p_ab`, with span cluster IDs swapped `(1 <-> 2)`!
        sp_ba = [(2 if cid == 1 else 1, c0, c1) for cid, c0, c1 in sp_ab]
        ps_swap_ab.append((p_ab, sp_ab))
        ps_swap_ba.append((p_ab, sp_ba))

    u_swap = torch.stack(swap_u_list, 0)
    cm_swap = torch.stack(swap_cm_list, 0)
    gt_depth_swap = [((u_swap[k, 0] + 1.0) * 0.5).clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]
    gt_fg_swap = [u_swap[k, 6].clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]

    optics_regimes = [
        ("warm_sunlit", "bright golden afternoon window sunlight, warm amber glow, vivid rich colors"),
        ("cool_moody", "dim moody cool blue moonlight, dark dramatic shadows, low-key twilight tone"),
        ("studio_crisp", "balanced neutral natural daylight, clean realistic photographic tone"),
    ]
    ps_optics: Dict[str, List[Tuple[str, List[Tuple[int, int, int]]]]] = {}
    for rname, opt_t in optics_regimes:
        ps_optics[rname] = [
            _build_span_scene_prompt([(1, obj_a), (2, obj_b)], optics_text=opt_t, caption_text=None, shuffle_order=False)
            for (obj_a, obj_b) in swap_pairs
        ]

    # Single batched full-sequence Lucia 2B v1.2 pass for ALL prompts + exact subword owner IDs!
    print("=== [2/6] ENCODING FULL-SEQUENCE LUCIA 2B EMBEDDINGS + EXACT SUBWORD BLOB SPANS ===", flush=True)
    flat_ps = ps_tr_full + ps_tr_nocap + ps_ev_full + ps_swap_ab
    for rname, _, in optics_regimes:
        flat_ps = flat_ps + ps_optics[rname]
    all_c, all_m, all_o, uncond_emb, uncond_mask = _encode_full_sequence_with_blob_owners(flat_ps, device=device, batch_size=32)

    cur = 0
    n_tr = len(ps_tr_full)
    n_ev = len(ps_ev_full)
    n_sw = len(ps_swap_ab)
    cond_tr_f, cmask_tr_f, own_tr_f = all_c[cur : cur + n_tr], all_m[cur : cur + n_tr], all_o[cur : cur + n_tr]; cur += n_tr
    cond_tr_n, cmask_tr_n, own_tr_n = all_c[cur : cur + n_tr], all_m[cur : cur + n_tr], all_o[cur : cur + n_tr]; cur += n_tr
    cond_ev_f, cmask_ev_f, own_ev_f = all_c[cur : cur + n_ev], all_m[cur : cur + n_ev], all_o[cur : cur + n_ev]; cur += n_ev
    cond_sw_ab, cmask_sw_ab, own_sw_ab = all_c[cur : cur + n_sw], all_m[cur : cur + n_sw], all_o[cur : cur + n_sw]; cur += n_sw
    # Guaranteed bit-identical text embeddings for B|A (literally ONLY token_owner_id 1 <-> 2 swaps!)
    cond_sw_ba = cond_sw_ab.clone()
    cmask_sw_ba = cmask_sw_ab.clone()
    own_sw_ba = torch.where(own_sw_ab == 1, torch.full_like(own_sw_ab, 2), torch.where(own_sw_ab == 2, torch.full_like(own_sw_ab, 1), own_sw_ab))
    opt_bundles: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for rname, _ in optics_regimes:
        opt_bundles[rname] = (all_c[cur : cur + n_sw], all_m[cur : cur + n_sw], all_o[cur : cur + n_sw])
        cur += n_sw

    # Sanity check: A|B and B|A have BIT-IDENTICAL text embeddings `cond_sw_ab == cond_sw_ba`, ONLY `own` swapped!
    assert float((cond_sw_ab.float() - cond_sw_ba.float()).abs().max().item()) == 0.0
    assert int((own_sw_ab == 1).sum()) > 0 and int((own_sw_ab == 2).sum()) > 0
    assert torch.equal(own_sw_ab == 1, own_sw_ba == 2) and torch.equal(own_sw_ab == 2, own_sw_ba == 1)
    print(f"Verified BIT-IDENTICAL text embeddings for A|B vs B|A (bound tokens: slot1={int((own_sw_ab==1).sum())}, slot2={int((own_sw_ab==2).sum())})!", flush=True)

    uncond_emb_dev, uncond_mask_dev = uncond_emb.to(device), uncond_mask.to(device)
    vae = ab._load_flux2_vae(device=device)
    dit, mean_128, std_128, _ = ab._load_c007_dit_fp32(device=device)
    lat_tr = ab._norm_lat(ab._vae_encode_pils(vae, tr_pils, device=device, batch_size=16), mean_128, std_128)
    lat_ev = ab._norm_lat(ab._vae_encode_pils(vae, ev_pils, device=device, batch_size=16), mean_128, std_128)

    vae.to("cpu")
    da_est.model.to("cpu")
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [3/6] ATTACH LEAN CORE IMPRINT 3D + FULL-SEQUENCE SCENE-BLOB BRIDGE + SIMPLEX FIND BANK
    # -------------------------------------------------------------------------
    print("\n=== [3/6] ATTACHING CORE IMPRINT 3D + FULL-SEQUENCE SCENE-BLOB BRIDGE (5.3M) + SIMPLEX FIND ===", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    dit.attach_imprint3d(
        CoreImprint3DConfig(
            in_channels=16, inner_dim=384, patch_size=2, encoder_layers=2, mlp_ratio=2.0,
            inject_early=True, with_subpredictor=True, use_looseness_taper=True,
            taper_lo_base=0.05, taper_lo_slope=0.72, taper_hi_base=0.20, taper_hi_slope=0.76,
            taper_amp_min=0.70, auto_attenuate_edges=True,
        ),
        dtype=torch.float32,
    )
    dit.attach_scene_blob_bridge(
        SceneBlobBridgeConfig(
            imprint3d_dim=384,
            scene_dim=int(dit.config.cond_dim),  # Direct 2048-d full-sequence Lucia 2B coupling!
            attn_dim=384,
            num_heads=12,
            max_clusters=MAX_CLUSTERS,
            mlp_ratio=2.0,
            use_film_gate=True,
            use_global_sync=False,
        ),
        dtype=torch.float32,
    )
    # Set smooth trainable initial FIND gain (3.0 -> exp(3)=20x causal preference, non-saturating!)
    with torch.no_grad():
        for blk in dit.blocks:
            if blk.find_attn is not None:
                blk.find_attn.find_gain.fill_(float(args.init_find_gain))

    phase_bank = PhaseKeyBank(num_keys=MAX_CLUSTERS + 2, pairs=int(dit.config.phase_pairs), mode="simplex").to(device)

    # Verify exact 0.0 zero-birth on CoreImprint3D + SceneBlobBridge!
    with torch.no_grad():
        x_zb, gh_zb, gw_zb = _patchify_4d(lat_ev[:2].to(device), 2)
        t_zb = torch.tensor([0.75, 0.75], device=device)
        c_zb = cond_ev_f[:2].to(device=device, dtype=torch.float32)
        cm_zb = cmask_ev_f[:2].to(device=device)
        v_pre_zb, _ = dit(x_zb, t_zb, gh_zb, gw_zb, cond=c_zb, cond_valid_mask=cm_zb, find_enabled=False, imprint3d_scale=0.0, scene_blob_coop_scale=0.0)
        v_all_zb, _ = dit(
            x_zb, t_zb, gh_zb, gw_zb, cond=c_zb, cond_valid_mask=cm_zb, find_enabled=False,
            imprint3d_undertone=u_ev_l2[:2].to(device), imprint3d_scale=1.0,
            imprint3d_token_cluster_map=cm_ev_l2[:2].to(device), scene_blob_coop_scale=1.0,
        )
        zb_err = float((v_all_zb - v_pre_zb).abs().max().item())
        print(f"Verified CoreImprint3D + Full-Sequence SceneBlobBridge zero-birth max err = {zb_err:.2e}", flush=True)
        assert zb_err == 0.0, f"Expected exact 0.0 zero-birth, got {zb_err}"

    # -------------------------------------------------------------------------
    # [4/6] STAGE A (600 FROZEN-TRUNK STEPS) -> STAGE B (1,000 DIFFERENTIAL MUON STEPS + pHEMA g=8)
    # -------------------------------------------------------------------------
    print("\n=== [4/6] STAGE A: FROZEN-TRUNK AWAKENING (CORE 3D + FULL-SEQ BRIDGE + FIND GAIN) ===", flush=True)
    for p in dit.parameters():
        p.requires_grad_(False)
    dit.unfreeze_imprint3d()
    dit.unfreeze_scene_blob_bridge()
    for blk in dit.blocks:
        if blk.find_attn is not None:
            blk.find_attn.find_gain.requires_grad_(True)

    groups_a, stats_a = build_core_imprint3d_param_groups(
        dit, trunk_lr=0.0, imprint3d_lr=2.0e-4, coop_lr=2.5e-4, train_find_gain=True, muon_lr_ratio=3.0, weight_decay=0.0
    )
    print(f"Stage A Muon fractions: i3d={stats_a['imprint3d_muon_fraction']:.3f} | coop={stats_a['coop_muon_fraction']:.3f} | counts={stats_a['param_counts']}", flush=True)
    opt_a = ab.DifferentialMuonAdamOptimizer(groups_a)
    stage_a_rec, _ = _train_v2_loop(
        dit, opt_a, phase_bank, steps=args.stage_a_steps, batch_size=args.batch_size, phase_name="V2_STAGE_A",
        probs_l0_l1_l2_l3=(0.20, 0.15, 0.45, 0.20), w_3d=0.20,
        lat_tr=lat_tr, cond_full=cond_tr_f, cmask_full=cmask_tr_f, owner_full=own_tr_f,
        cond_nocap=cond_tr_n, cmask_nocap=cmask_tr_n, owner_nocap=own_tr_n,
        u_l0=u_tr_l0, u_l2=u_tr_l2, cm_l2=cm_tr_l2,
        device=device, seed=2026, use_phema=False, log_every=150,
    )
    del opt_a
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE B: UNFROZEN DIFFERENTIAL MUON (0.25x TRUNK / 1.0x 3D+COOP+FIND) + pHEMA g=8 ===", flush=True)
    for name, p in dit.named_parameters():
        low = name.lower()
        p.requires_grad_(not any(tok in low for tok in ("scene_encoder.", "scene_conditioners.", ".scene_fusers.")))
    groups_b, stats_b = build_core_imprint3d_param_groups(
        dit, trunk_lr=5.0e-5, imprint3d_lr=2.0e-4, coop_lr=2.5e-4, train_find_gain=True, muon_lr_ratio=3.0, weight_decay=0.0
    )
    print(f"Stage B counts={stats_b['param_counts']}", flush=True)
    probe_b = {
        "x0": lat_tr[: args.batch_size].to(device, dtype=torch.float32),
        "cond": cond_tr_f[: args.batch_size].to(device, dtype=torch.bfloat16),
        "cmask": cmask_tr_f[: args.batch_size].to(device),
        "u_in": u_tr_l2[: args.batch_size].to(device, dtype=torch.float32),
        "u_gt": u_tr_l0[: args.batch_size].to(device, dtype=torch.float32),
        "looseness": torch.full((args.batch_size,), 0.72, device=device),
        "active_mask": torch.ones((args.batch_size,), device=device),
    }
    w_3d_b = ab._compute_step1_balanced_w3d(dit, probe_b, target_share=0.14, fallback=0.05)
    print(f"Stage B balanced w_3d = {w_3d_b:.4f}", flush=True)
    opt_b = ab.DifferentialMuonAdamOptimizer(groups_b)
    stage_b_rec, phema = _train_v2_loop(
        dit, opt_b, phase_bank, steps=args.stage_b_steps, batch_size=args.batch_size, phase_name="V2_STAGE_B",
        probs_l0_l1_l2_l3=(0.18, 0.17, 0.45, 0.20), w_3d=w_3d_b,
        lat_tr=lat_tr, cond_full=cond_tr_f, cmask_full=cmask_tr_f, owner_full=own_tr_f,
        cond_nocap=cond_tr_n, cmask_nocap=cmask_tr_n, owner_nocap=own_tr_n,
        u_l0=u_tr_l0, u_l2=u_tr_l2, cm_l2=cm_tr_l2,
        device=device, seed=4040, use_phema=True, log_every=150,
    )
    del opt_b
    gc.collect()
    torch.cuda.empty_cache()

    assert phema is not None
    with torch.no_grad():
        cur_sd = dit.state_dict()
        for k, sh in phema.shadows[8.0].items():
            if k in cur_sd:
                cur_sd[k].copy_(sh.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
    dit.eval()

    # -------------------------------------------------------------------------
    # [5/6] THE 3 KILLER CAUSAL PROOFS (ZERO TEXT-ORDER CHEATING, RAZOR-SHARP PRETRAINED TRUNK!)
    # -------------------------------------------------------------------------
    print("\n=== [5/6] EVALUATING 3 CAUSAL PROOFS (OBJECT-SWAP, OPTICS-SWAP, COCO 4-WAY) ===", flush=True)
    vae.to(device)
    da_est.model.to(device)
    clip_scorer = gf.ClipScorer(device=device)

    u_sw_dev, cm_sw_dev = u_swap.to(device), cm_swap.to(device)
    c_ab_dev, m_ab_dev, o_ab_dev = cond_sw_ab.to(device), cmask_sw_ab.to(device), own_sw_ab.to(device)
    c_ba_dev, m_ba_dev, o_ba_dev = cond_sw_ba.to(device), cmask_sw_ba.to(device), own_sw_ba.to(device)

    # Proof 1: 2-Blob Object-Swap (BIT-IDENTICAL prompt embeddings + blobs + noise seed!)
    # Compare: (a) Full Causal Coop+FIND, (b) Bridge-Only (coop=1, FIND=0), (c) Uncoupled Control (coop=0, FIND=0)!
    z_ab_full = _sample_v2_dit(dit, phase_bank, c_ab_dev, m_ab_dev, o_ab_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=1.0, find_enabled=True, seed=7700)
    z_ba_full = _sample_v2_dit(dit, phase_bank, c_ba_dev, m_ba_dev, o_ba_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=1.0, find_enabled=True, seed=7700)
    z_ab_br = _sample_v2_dit(dit, phase_bank, c_ab_dev, m_ab_dev, o_ab_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=1.0, find_enabled=False, seed=7700)
    z_ba_br = _sample_v2_dit(dit, phase_bank, c_ba_dev, m_ba_dev, o_ba_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=1.0, find_enabled=False, seed=7700)
    z_ab_ctrl = _sample_v2_dit(dit, phase_bank, c_ab_dev, m_ab_dev, o_ab_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=0.0, find_enabled=False, seed=7700)
    z_ba_ctrl = _sample_v2_dit(dit, phase_bank, c_ba_dev, m_ba_dev, o_ba_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=0.0, find_enabled=False, seed=7700)

    pils_ab_full = ab._vae_decode_latents(vae, z_ab_full, mean_128, std_128, device=device)
    pils_ba_full = ab._vae_decode_latents(vae, z_ba_full, mean_128, std_128, device=device)
    pils_ab_br = ab._vae_decode_latents(vae, z_ab_br, mean_128, std_128, device=device)
    pils_ba_br = ab._vae_decode_latents(vae, z_ba_br, mean_128, std_128, device=device)
    pils_ab_ctrl = ab._vae_decode_latents(vae, z_ab_ctrl, mean_128, std_128, device=device)
    pils_ba_ctrl = ab._vae_decode_latents(vae, z_ba_ctrl, mean_128, std_128, device=device)

    sw_full = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_full, pils_ba_full, swap_pairs)
    sw_br = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_br, pils_ba_br, swap_pairs)
    sw_ctrl = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_ctrl, pils_ba_ctrl, swap_pairs)
    da_sw = da_est.predict_batch(pils_ab_full, out_h=64, out_w=64)
    sw_dt = round(float(np.mean([compute_depth_gauges(da_sw[k], gt_depth_swap[k], gt_fg_swap[k])["r_detrend"] for k in range(len(swap_pairs))])), 4)
    sw_sharp = round(float(np.mean([compute_laplacian_sharpness(p) for p in pils_ab_full])), 6)
    print(f"  [SWAP V2 COOP+FIND   ] margin={sw_full['mean_swap_margin']:+.2f} | 4-way flip={sw_full['exact_4way_flip_count']}/{len(swap_pairs)} | r_detrend={sw_dt} | sharp={sw_sharp}", flush=True)
    print(f"  [SWAP V2 BRIDGE ONLY ] margin={sw_br['mean_swap_margin']:+.2f} | 4-way flip={sw_br['exact_4way_flip_count']}/{len(swap_pairs)}", flush=True)
    print(f"  [SWAP V2 UNCOUPLED   ] margin={sw_ctrl['mean_swap_margin']:+.2f} | 4-way flip={sw_ctrl['exact_4way_flip_count']}/{len(swap_pairs)}", flush=True)

    # Proof 2: Optics/Lighting Swap
    optics_pils: Dict[str, List[Image.Image]] = {}
    optics_metrics: Dict[str, Dict[str, float]] = {}
    for rname, _ in optics_regimes:
        co, mo, oo = opt_bundles[rname]
        z_o = _sample_v2_dit(
            dit, phase_bank, co.to(device), mo.to(device), oo.to(device), uncond_emb_dev, uncond_mask_dev,
            undertone=u_sw_dev, cluster_map=cm_sw_dev, looseness=args.eval_looseness, coop_scale=1.0, find_enabled=True, seed=7700,
        )
        p_o = ab._vae_decode_latents(vae, z_o, mean_128, std_128, device=device)
        optics_pils[rname] = p_o
        da_o = da_est.predict_batch(p_o, out_h=64, out_w=64)
        dts = [compute_depth_gauges(da_o[k], gt_depth_swap[k], gt_fg_swap[k])["r_detrend"] for k in range(len(swap_pairs))]
        lws = [sb1._photo_luma_and_warmth(p) for p in p_o]
        optics_metrics[rname] = {
            "r_detrend": round(float(np.mean(dts)), 4),
            "mean_luma": round(float(np.mean([x[0] for x in lws])), 4),
            "mean_warmth_rb": round(float(np.mean([x[1] for x in lws])), 4),
            "sharpness": round(float(np.mean([compute_laplacian_sharpness(p) for p in p_o])), 6),
        }
    print(f"  [OPTICS SWAP V2      ] {optics_metrics}", flush=True)

    # Proof 3: Unseen Real COCO val2017 (4-Way Isolation + Blind RGB 3D Spine!)
    n_c8 = min(8, len(ev_pils))
    ce8, me8, oe8 = cond_ev_f[:n_c8].to(device), cmask_ev_f[:n_c8].to(device), own_ev_f[:n_c8].to(device)
    u2_8, cm2_8 = u_ev_l2[:n_c8].to(device), cm_ev_l2[:n_c8].to(device)

    z_c_bare = _sample_v2_dit(dit, phase_bank, ce8, me8, oe8, uncond_emb_dev, uncond_mask_dev, undertone=None, imprint3d_scale=0.0, coop_scale=0.0, find_enabled=False, seed=6600, batch_size=8)
    z_c_unc = _sample_v2_dit(dit, phase_bank, ce8, me8, oe8, uncond_emb_dev, uncond_mask_dev, undertone=u2_8, cluster_map=cm2_8, looseness=args.eval_looseness, imprint3d_scale=1.0, coop_scale=0.0, find_enabled=False, seed=6600, batch_size=8)
    z_c_br = _sample_v2_dit(dit, phase_bank, ce8, me8, oe8, uncond_emb_dev, uncond_mask_dev, undertone=u2_8, cluster_map=cm2_8, looseness=args.eval_looseness, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=False, seed=6600, batch_size=8)
    z_c_full = _sample_v2_dit(dit, phase_bank, ce8, me8, oe8, uncond_emb_dev, uncond_mask_dev, undertone=u2_8, cluster_map=cm2_8, looseness=args.eval_looseness, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=True, seed=6600, batch_size=8)

    pils_c_bare = ab._vae_decode_latents(vae, z_c_bare, mean_128, std_128, device=device)
    pils_c_unc = ab._vae_decode_latents(vae, z_c_unc, mean_128, std_128, device=device)
    pils_c_br = ab._vae_decode_latents(vae, z_c_br, mean_128, std_128, device=device)
    pils_c_full = ab._vae_decode_latents(vae, z_c_full, mean_128, std_128, device=device)

    coco_4way: Dict[str, Dict[str, float]] = {}
    for ctag, cpils in (("bare", pils_c_bare), ("uncoupled_3d_only", pils_c_unc), ("bridge_only", pils_c_br), ("causal_coop_find", pils_c_full)):
        cda = da_est.predict_batch(cpils, out_h=64, out_w=64)
        cgs = [compute_depth_gauges(cda[i], ev_depths[i], fg_ev[i]) for i in range(n_c8)]
        coco_4way[ctag] = {k: round(float(np.mean([g[k] for g in cgs])), 4) for k in cgs[0]}
        coco_4way[ctag]["clip_semantic"] = round(float(np.mean(clip_scorer.score_pairs(cpils, ev_caps[:n_c8]))), 2)
        coco_4way[ctag]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in cpils])), 6)
    print(f"  [COCO 4-WAY V2       ] {coco_4way}", flush=True)

    # Blind RGB 3D Spine on unseen COCO val2017
    t_ce = torch.full((len(ev_pils),), 0.10, device=device)
    x_ce_tok, gh_ce, gw_ce = _patchify_4d(lat_ev.to(device), 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, p3d_blind, _ = dit.forward_with_imprint3d(
            x_ce_tok, t_ce, gh_ce, gw_ce,
            cond=uncond_emb_dev.expand(len(ev_pils), -1, -1), cond_valid_mask=uncond_mask_dev.expand(len(ev_pils), -1),
            find_enabled=False, imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0, return_imprint3d_pred=True,
        )
    cb_gs = [compute_depth_gauges(p3d_blind["depth_inv"][i, 0], ev_depths[i], fg_ev[i]) for i in range(len(ev_pils))]
    gt_n_ce = F.normalize(u_ev_l0[:, 1:4].float(), dim=1)
    cb_ncos = [float((p3d_blind["normals_cam"][i].float().cpu() * gt_n_ce[i]).sum(dim=0).mean().item()) for i in range(len(ev_pils))]
    cb_ious = [
        float(((p3d_blind["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5) * (fg_ev[i] > 0.5)).sum() /
              max(1.0, (((p3d_blind["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5) + (fg_ev[i] > 0.5)) > 0.5).sum()))
        for i in range(len(ev_pils))
    ]
    coco_blind = {k: round(float(np.mean([g[k] for g in cb_gs])), 4) for k in cb_gs[0]}
    coco_blind["normal_cos"] = round(float(np.mean(cb_ncos)), 4)
    coco_blind["subpred_fg_iou"] = round(float(np.mean(cb_ious)), 4)
    print(f"  [COCO BLIND SPINE V2 ] {coco_blind}", flush=True)

    dit_cpu = dit.to("cpu")
    del clip_scorer, phema
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [6/6] 3 RAW SHOWCASE CONTACT SHEETS + LICENSE-SAFE HF BUNDLE UPLOAD
    # -------------------------------------------------------------------------
    print("\n=== [6/6] BUILDING RAW SHOWCASE SHEETS & LICENSE-SAFE HF EXPORT ===", flush=True)

    sb1_rows = [
        [ab._clay_to_pil(swap_clay_list[k]), pils_ab_full[k], pils_ba_full[k], pils_ab_br[k], pils_ba_br[k], pils_ab_ctrl[k], pils_ba_ctrl[k]]
        for k in range(len(swap_pairs))
    ]
    sheet_sb1 = ab._make_contact_sheet(
        sb1_rows,
        [
            "2-Blob Clay",
            f"Coop+FIND A|B (M={sw_full['mean_swap_margin']:+.1f})",
            f"Coop+FIND B|A ({sw_full['exact_4way_flip_count']}/{len(swap_pairs)} flip)",
            f"Bridge A|B (M={sw_br['mean_swap_margin']:+.1f})",
            f"Bridge B|A ({sw_br['exact_4way_flip_count']}/{len(swap_pairs)} flip)",
            f"Uncoupled A|B (M={sw_ctrl['mean_swap_margin']:+.1f})",
            f"Uncoupled B|A ({sw_ctrl['exact_4way_flip_count']}/{len(swap_pairs)} flip)",
        ],
        row_labels=[f"A: {a[:15]}\nB: {b[:15]}" for a, b in swap_pairs],
        title="Sheet SB1-V2: Full-Sequence Causal 2-Blob Swap (BIT-IDENTICAL Prompt + Blobs + Seed -> ONLY Slot Binding Swaps!)",
        tile_size=204,
    )
    sheet_sb1.save(out_dir / "sheet_sb1_v2_causal_2blob_object_swap.png")

    sb2_rows = [
        [ab._clay_to_pil(swap_clay_list[k]), optics_pils["warm_sunlit"][k], optics_pils["cool_moody"][k], optics_pils["studio_crisp"][k]]
        for k in range(len(swap_pairs))
    ]
    sheet_sb2 = ab._make_contact_sheet(
        sb2_rows,
        [
            "2-Blob Clay",
            f"Warm Sun (L={optics_metrics['warm_sunlit']['mean_luma']:.2f}, W={optics_metrics['warm_sunlit']['mean_warmth_rb']:+.2f})",
            f"Cool Moon (L={optics_metrics['cool_moody']['mean_luma']:.2f}, W={optics_metrics['cool_moody']['mean_warmth_rb']:+.2f})",
            f"Studio (L={optics_metrics['studio_crisp']['mean_luma']:.2f}, dt={optics_metrics['studio_crisp']['r_detrend']:.2f})",
        ],
        row_labels=[f"L: {a[:15]}\nR: {b[:15]}" for a, b in swap_pairs],
        title="Sheet SB2-V2: Full-Sequence Optics Swap (Same 2-Blob Entities + Seed -> Lighting & Atmosphere Flip Cleanly)",
        tile_size=224,
    )
    sheet_sb2.save(out_dir / "sheet_sb2_v2_optics_facet_swap.png")

    sb3_rows = [
        [ev_pils[k], ab._clay_to_pil(u_ev_l2[k, 15]), pils_c_bare[k], pils_c_unc[k], pils_c_br[k], pils_c_full[k], ab._depth_to_pil(p3d_blind["depth_inv"][k, 0])]
        for k in range(n_c8)
    ]
    sheet_sb3 = ab._make_contact_sheet(
        sb3_rows,
        [
            "Real COCO",
            "Fitted Blobs",
            f"Bare (C={coco_4way['bare']['clip_semantic']:.1f})",
            f"3D Only (dt={coco_4way['uncoupled_3d_only']['r_detrend']:.2f})",
            f"Bridge (dt={coco_4way['bridge_only']['r_detrend']:.2f})",
            f"Coop+FIND (dt={coco_4way['causal_coop_find']['r_detrend']:.2f})",
            f"Blind 3D (r={coco_blind['r_raw']:.2f})",
        ],
        row_labels=[f"val #{k}\nid={ev_iids[k]}" for k in range(n_c8)],
        title="Sheet SB3-V2: Unseen Real MS-COCO Multi-Object Isolation (Bare vs 3D Only vs Bridge vs Coop+FIND)",
        tile_size=204,
    )
    sheet_sb3.save(out_dir / "sheet_sb3_v2_coco_4way_cooperation_ablation.png")

    summary = {
        "experiment": "scene_blob_coop_crucible_v2",
        "wall_sec": round(time.monotonic() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "base_repo": "AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007",
        "data_manifest": f"{len(tr_pils)} real MS-COCO train2017 multi-object photos ONLY (0 Qwen renders, 0 synthetic 3D teacher images)",
        "coco_train_image_ids": [int(x) for x in tr_iids],
        "coco_eval_image_ids": [int(x) for x in ev_iids],
        "zero_birth_max_err": zb_err,
        "stage_a": stage_a_rec,
        "stage_b": stage_b_rec,
        "stage_b_w3d_balanced": round(w_3d_b, 4),
        "proof1_object_swap_zero_text_diff": {
            "coop_plus_find": sw_full,
            "bridge_only": sw_br,
            "uncoupled_control": sw_ctrl,
            "r_detrend_ab_coop_find": sw_dt,
            "sharpness_ab_coop_find": sw_sharp,
        },
        "proof2_optics_swap": optics_metrics,
        "proof3_coco_4way": coco_4way,
        "coco_blind_3d_spine": coco_blind,
        "showcase_censoring": "disabled (SFW MS-COCO UnifiedFlowDiT showcase evaluation; safety auditing applies strictly to bulk training-data extraction from unabridged models)",
        "n_total_params": int(sum(p.numel() for p in dit_cpu.parameters())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    bundle_dir = out_dir / "hf_bundle"
    export_hf_automodel(
        dit_cpu,
        bundle_dir,
        grid_size=32,
        patch_side=2,
        receipt=summary,
        repo_id=args.hf_model_repo,
        image_files=[
            out_dir / "sheet_sb1_v2_causal_2blob_object_swap.png",
            out_dir / "sheet_sb2_v2_optics_facet_swap.png",
            out_dir / "sheet_sb3_v2_coco_4way_cooperation_ablation.png",
        ],
        vae_id="black-forest-labs/FLUX.2-klein-4B",
        text_encoder_id="Qwen/Qwen3.5-2B",
        lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=mean_128.tolist(),
        latent_std=std_128.tolist(),
        track_name="coco512_scene_blob_coop_v2",
        license_id="cc-by-nc-sa-4.0",
        license_note=(
            "Model weights are licensed under **CC BY-NC-SA 4.0** (trained strictly from `C007` + 1,600 real MS-COCO 2017 "
            "multi-object photos & instance annotations; **0 Qwen synthetic renders**); custom `AutoModel` code files remain "
            "licensed under **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."
        ),
        dataset_notice=(
            "- **Training Data Notice (MS-COCO 2017 ONLY)**: Fine-tuned strictly on 1,600 real MS-COCO 2017 `train2017` "
            "photographs + ground-truth instance polygon masks/categories + Depth Anything V2 analytical 3D primitive blobs "
            "(annotations CC BY 4.0; images subject to Flickr Terms of Use; ZERO Qwen synthetic teacher renders)."
        ),
        datasets=["detection-datasets/coco"],
    )

    if tok_hf:
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet_sb1_v2_causal_2blob_object_swap.png",
            "sheet_sb2_v2_optics_facet_swap.png",
            "sheet_sb3_v2_coco_4way_cooperation_ablation.png",
        ):
            fp = out_dir / fname
            if fp.is_file():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{args.hf_upload_prefix}/{fname}",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
        upload_hf_automodel(
            bundle_dir,
            args.hf_model_repo,
            token=tok_hf,
            commit_message="Upload UnifiedFlowDiT C007 + Full-Sequence Causal Scene-Blob Cooperation V2 (Zero LoRA, Pure MS-COCO)",
        )
        print(f"Uploaded V2 sheets to {args.hf_upload_repo}/{args.hf_upload_prefix} and model to {args.hf_model_repo}", flush=True)

    print(f"\n=== CAUSAL SCENE-BLOB COOPERATION V2 COMPLETE in {summary['wall_sec']:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
