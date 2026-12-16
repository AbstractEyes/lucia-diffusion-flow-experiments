#!/usr/bin/env python3
"""Combined Single-Card A100 Experiment:
  - PART 1 (Zero-Training Gate Probe): Tests shifted high-noise looseness gates + edge attenuation
    on the already-trained `AbstractPhil/unified-flow-dit-c007-core-imprint3d-v1` across Sheet C2's
    6 cross-prompt morphing scenes, measuring BOTH 3D placement (`r_detrend`) AND CLIP semantic match!
  - PART 2 (Pure Apache-2.0 MS-COCO-Only Rapid-Coalescence Feeler): Trains permanent `CoreImprint3D`
    (zero LoRA) from pristine `C007` using ONLY 1,600 real MS-COCO photos + analytical Level-2 fitted
    primitive blobs (ZERO Qwen renders, ZERO synthetic 3D training scenes!) for 600 Stage-A + 900 Stage-B
    steps, measuring ZERO-SHOT transfer to unseen procedural 3D scenes + COCO blob morphing + blind 3D spine!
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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    PostHocEMA,
    UnifiedFlowDiT,
    UnifiedFlowDiTConfig,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
)
from geofractal.model.unified_flow_dit.lucia_scene import LuciaSceneDocumentEncoderConfig  # noqa: E402
from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    extract_undertone_from_real_image,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d, _unpatchify_4d  # noqa: E402
from lucia_flow_exp.imprint_3d.metrics_3d import (  # noqa: E402
    coarsen_undertone_to_soft_blob,
    compute_depth_gauges,
    compute_laplacian_sharpness,
)
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import (  # noqa: E402
    fit_primitive_blobs_from_masks_and_depth,
)
from lucia_flow_exp.imprint_3d.scene3d import (  # noqa: E402
    build_random_scene_spec,
    render_scene_3d,
)
import run_core_imprint3d_stage_ab as ab  # noqa: E402


class ClipScorer:
    """Fast ViT-B/32 CLIP text-image cosine similarity scorer (measures semantic morph fidelity)."""

    def __init__(self, device: torch.device) -> None:
        from transformers import CLIPModel, CLIPProcessor
        mid = "openai/clip-vit-base-patch32"
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(mid)
        self.model = CLIPModel.from_pretrained(mid).to(device).eval()

    @torch.no_grad()
    def score_pairs(self, pils: Sequence[Image.Image], prompts: Sequence[str]) -> List[float]:
        inp = self.proc(text=list(prompts), images=list(pils), return_tensors="pt", padding=True, truncation=True).to(self.device)
        out = self.model(**inp)
        # Diagonal cosine similarity * 100 (standard CLIP score scale)
        ie = F.normalize(out.image_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        sims = (ie * te).sum(dim=-1) * 100.0
        return [float(x) for x in sims.cpu().tolist()]


def _load_core_imprint3d_checkpoint(repo_id: str, device: torch.device) -> Tuple[UnifiedFlowDiT, torch.Tensor, torch.Tensor]:
    """Load `AbstractPhil/unified-flow-dit-c007-core-imprint3d-v1` directly into local `geofractal.UnifiedFlowDiT`."""
    from huggingface_hub import hf_hub_download

    cfg_p = hf_hub_download(repo_id, "config.json")
    wt_p = hf_hub_download(repo_id, "model.safetensors")
    cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))

    dit_cfg = UnifiedFlowDiTConfig(
        patch_dim=int(cfg["patch_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        cond_dim=int(cfg["cond_dim"]),
        num_layers=int(cfg["num_layers"]),
        num_heads=int(cfg["num_heads"]),
        mlp_ratio=float(cfg["mlp_ratio"]),
        rotary_kind=str(cfg["rotary_kind"]),
        rotary_theta=float(cfg["rotary_theta"]),
        layer_modes=tuple(cfg["layer_modes"]) if cfg.get("layer_modes") is not None else None,
        find_layers=tuple(cfg["find_layers"]),
        phase_pairs=int(cfg["phase_pairs"]),
        init_find_gain=float(cfg["init_find_gain"]),
        time_dim=int(cfg["time_dim"]) if cfg.get("time_dim") is not None else None,
        fast_sdpa=True,
        flow_shift=2.5,
    )
    dit = UnifiedFlowDiT(dit_cfg)
    if cfg.get("attached_scene_encoder"):
        dit.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(**cfg["attached_scene_encoder"]),
            layer_indices=(cfg.get("attached_scene_conditioner") or {}).get("layer_indices"),
        )
    if cfg.get("attached_cond_bridge"):
        cb = cfg["attached_cond_bridge"]
        dit.attach_cond_bridge(
            bridge_dim=int(cb["bridge_dim"]),
            num_layers=int(cb["num_layers"]),
            num_heads=int(cb["num_heads"]),
            mlp_ratio=float(cb.get("mlp_ratio", 2.0)),
            scene_fusion_dim=int(cb["scene_fusion_dim"]) if cb.get("scene_fusion_dim") is not None else None,
        )
    if cfg.get("attached_imprint3d"):
        i3d = dict(cfg["attached_imprint3d"])
        i3d.pop("scale", None)
        i3d.pop("looseness", None)
        dit.attach_imprint3d(CoreImprint3DConfig(**i3d), dtype=torch.float32)

    raw_sd = st.load_file(wt_p, device="cpu")
    clean_sd = {k[len("model.") :]: v for k, v in raw_sd.items() if k.startswith("model.")}
    missing, unexpected = dit.load_state_dict(clean_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"CoreImprint3D strict load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    l_mean = ab._expand_32_to_128(torch.tensor(cfg["latent_mean"], dtype=torch.float32))
    l_std = ab._expand_32_to_128(torch.tensor(cfg["latent_std"], dtype=torch.float32))
    return dit.to(device=device, dtype=torch.float32).eval(), l_mean, l_std


def _cosine_band_gate(t_val: float, t_lo: float, t_hi: float, amp: float = 1.0) -> float:
    if t_val <= t_lo:
        return 0.0
    if t_val >= t_hi:
        return float(amp)
    u = (t_val - t_lo) / max(1e-4, t_hi - t_lo)
    return float(amp) * 0.5 * (1.0 - math.cos(math.pi * u))


@torch.no_grad()
def _sample_with_custom_gate(
    dit: UnifiedFlowDiT,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    undertone: Optional[torch.Tensor],
    looseness_emb_val: float,
    gate_fn: Callable[[float], float],
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 2.5,
    power: float = 1.0,
    seed: int = 8100,
    batch_size: int = 6,
) -> torch.Tensor:
    """Midpoint ODE sampler bypassing internal taper to test arbitrary `(t_lo, t_hi, amp)` gate curves cleanly."""
    device = cond.device
    N = cond.shape[0]
    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - (u_lin ** float(power))
    if float(shift) != 1.0:
        ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    outs: List[torch.Tensor] = []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb, cm = cond[start:end], cond_mask[start:end]
        ub = undertone[start:end] if undertone is not None else None
        uc, um = uncond.expand(B, -1, -1), uncond_mask.expand(B, -1)

        x_list = []
        for bi in range(B):
            g = torch.Generator(device=device).manual_seed(int(seed) + start + bi)
            x_list.append(torch.randn((1, 32, 64, 64), generator=g, device=device, dtype=torch.float32))
        x = torch.cat(x_list, dim=0)

        def _vel(x_in: torch.Tensor, t_val: float) -> torch.Tensor:
            sc = float(gate_fn(t_val))
            tb = torch.full((B,), float(t_val), device=device, dtype=torch.float32)
            x_tok, gh, gw = _patchify_4d(x_in, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vc_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=cb, cond_valid_mask=cm, find_enabled=False,
                    imprint3d_undertone=(ub if sc != 0.0 else None),
                    imprint3d_looseness=float(looseness_emb_val),
                    imprint3d_scale=sc,
                    imprint3d_use_taper=False,
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                vu_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=uc, cond_valid_mask=um, find_enabled=False,
                    imprint3d_undertone=None,
                    imprint3d_scale=0.0,
                    imprint3d_use_taper=False,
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


def _sample_coco_only_batch(
    batch_size: int,
    probs_l0_l1_l2_l3: Tuple[float, float, float, float],
    lat_coco: torch.Tensor,
    cond_coco: torch.Tensor,
    cmask_coco: torch.Tensor,
    u_coco_l0: torch.Tensor,
    u_coco_l2: torch.Tensor,
    rng_py: random.Random,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Pure MS-COCO-only batch sampler (ZERO synthetic / Qwen renders — 100% real photographs!)."""
    p0, p1, p2, p3 = probs_l0_l1_l2_l3
    ncoco = lat_coco.shape[0]
    xs, cs, cms, u_ins, u_gts, looses, actives = [], [], [], [], [], [], []
    for _ in range(batch_size):
        j = rng_py.randrange(ncoco)
        xs.append(lat_coco[j])
        cs.append(cond_coco[j])
        cms.append(cmask_coco[j])
        u_gt = u_coco_l0[j]
        u_gts.append(u_gt)
        r = rng_py.random()
        if r < p0:
            u_ins.append(u_gt)
            looses.append(0.0)
            actives.append(1.0)
        elif r < p0 + p1:
            sig = rng_py.uniform(2.0, 4.8)
            u_ins.append(coarsen_undertone_to_soft_blob(u_gt, sigma=sig))
            looses.append(0.25 + 0.30 * ((sig - 2.0) / 2.8))
            actives.append(1.0)
        elif r < p0 + p1 + p2:
            u_ins.append(u_coco_l2[j])
            looses.append(rng_py.uniform(0.60, 0.90))
            actives.append(1.0)
        else:
            u_ins.append(u_gt)
            looses.append(0.0)
            actives.append(0.0)
    return {
        "x0": torch.stack(xs, dim=0).to(device=device, dtype=torch.float32),
        "cond": torch.stack(cs, dim=0).to(device=device, dtype=torch.bfloat16),
        "cmask": torch.stack(cms, dim=0).to(device=device),
        "u_in": torch.stack(u_ins, dim=0).to(device=device, dtype=torch.float32),
        "u_gt": torch.stack(u_gts, dim=0).to(device=device, dtype=torch.float32),
        "looseness": torch.tensor(looses, device=device, dtype=torch.float32),
        "active_mask": torch.tensor(actives, device=device, dtype=torch.float32),
    }


def _train_coco_only_loop(
    dit: UnifiedFlowDiT,
    opt: ab.DifferentialMuonAdamOptimizer,
    *,
    steps: int,
    batch_size: int,
    phase_name: str,
    probs_fn,
    w_3d: float,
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
    seed: int,
    use_phema: bool,
    log_every: int = 150,
) -> Tuple[Dict[str, Any], Optional[PostHocEMA]]:
    dit.train()
    dit.gradient_checkpointing = True
    trainable_params = [p for p in dit.parameters() if p.requires_grad]
    phema = PostHocEMA(dit, gammas=(8.0,)) if use_phema else None
    rng_py = random.Random(int(seed))
    g_t = torch.Generator(device=device).manual_seed(int(seed) + 17)
    flow_hist, l3d_hist, liveness_trace = [], [], []
    t0 = time.monotonic()

    for step in range(int(steps)):
        lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=min(60, max(20, steps // 10)), min_ratio=0.08)
        opt.set_lr_scale(lr_mult)
        batch = _sample_coco_only_batch(
            batch_size, probs_fn(step, steps),
            lat_coco, cond_coco, cmask_coco, u_coco_l0, u_coco_l2, rng_py, device,
        )
        u_t = torch.rand((batch_size,), generator=g_t, device=device, dtype=torch.float32).clamp(0.015, 0.985)
        t = (2.5 * u_t) / (1.0 + 1.5 * u_t)
        eps = torch.randn(batch["x0"].shape, generator=g_t, device=device, dtype=torch.float32)
        xt = (1.0 - t[:, None, None, None]) * batch["x0"] + t[:, None, None, None] * eps
        v_tgt = eps - batch["x0"]
        w_t = (1.0 + 0.25 * (t * t))[:, None, None]
        x_tok, gh, gw = _patchify_4d(xt, 2)
        v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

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
        (l_flow + float(w_3d) * l3_dict["loss_3d"]).backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()
        if phema is not None:
            phema.update(dit)

        flow_hist.append(float(l_flow.item()))
        l3d_hist.append(float(l3_dict["loss_3d"].item()))
        if (step + 1) % log_every == 0 or (step + 1) == steps:
            lv = ab._measure_liveness_and_erank(
                dit, eval_probe_x0, eval_probe_cond, eval_probe_cmask, eval_probe_u, device=device, t_val=0.70, looseness=0.0
            )
            liveness_trace.append({"step": step + 1, "liveness": lv})
            compact = {k: f"live={v['liveness']:.3f} erank={v['erank']:.1f}" for k, v in lv.items()}
            print(
                f"  [{phase_name} step {step+1:4d}/{steps}] flow={np.mean(flow_hist[-32:]):.4f} | "
                f"l3d={np.mean(l3d_hist[-32:]):.4f} | {compact} ({time.monotonic()-t0:.0f}s)",
                flush=True,
            )

    dit.gradient_checkpointing = False
    return {
        "steps": int(steps),
        "wall_sec": round(time.monotonic() - t0, 1),
        "flow_start": round(float(np.mean(flow_hist[:16])), 5),
        "flow_end": round(float(np.mean(flow_hist[-32:])), 5),
        "l3d_start": round(float(np.mean(l3d_hist[:16])), 5),
        "l3d_end": round(float(np.mean(l3d_hist[-32:])), 5),
        "final_liveness": liveness_trace[-1]["liveness"] if liveness_trace else {},
    }, phema


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/gate_and_apache_feeler_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--hf-m032-repo", default="AbstractPhil/unified-flow-dit-c007-core-imprint3d-v1")
    ap.add_argument("--hf-dataset-repo", default="AbstractPhil/lucia-imprint3d-spectrum-200")
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-upload-prefix", default="imprint_3d_gate_and_apache_feeler_v1")
    ap.add_argument("--n-coco-train", type=int, default=1600)
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--stage-a-steps", type=int, default=600)
    ap.add_argument("--stage-b-steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=512)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    t_all0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # -------------------------------------------------------------------------
    # [1/5] LOAD 20 HELD-OUT PROCEDURAL 3D SCENES (EVAL ONLY!) + 1,600 COCO TRAIN + 16 VAL
    # -------------------------------------------------------------------------
    print("=== [1/5] LOADING 20 EVAL 3D SCENES + 1,600 REAL MS-COCO PHOTOS (ZERO QWEN IN PART 2!) ===", flush=True)
    ev_pq = hf_hub_download(repo_id=args.hf_dataset_repo, repo_type="dataset", filename="data/eval-00000-of-00001.parquet", token=tok_hf or None)
    t_ev = pq.read_table(ev_pq)
    n_3d_ev = int(t_ev.num_rows)
    specs_ev, bundles_ev = [], []
    for r_i in range(n_3d_ev):
        sp = build_random_scene_spec(
            seed=int(t_ev["seed"][r_i].as_py()),
            archetype=str(t_ev["archetype"][r_i].as_py()),
            assembly=str(t_ev["assembly"][r_i].as_py()),
            camera_profile=str(t_ev["camera_profile"][r_i].as_py()),
        )
        sp.scene_prompt = str(t_ev["prompt"][r_i].as_py())
        ab.assert_safe_prompt(sp.scene_prompt, context=f"ev3d_{r_i}")
        sn = render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device)
        bu = undertone_from_scene_snap(sn, out_h=64, out_w=64, patch_size=2, min_tokens=2)
        specs_ev.append(sp)
        bundles_ev.append(bu)

    u_3d_ev = torch.stack([b.undertone.cpu() for b in bundles_ev], dim=0)
    gt_depth_3d_ev = [((b.undertone[0] + 1.0) * 0.5).clamp(0.0, 1.0).cpu().numpy() for b in bundles_ev]
    gt_fg_3d_ev = [b.undertone[6].clamp(0.0, 1.0).cpu().numpy() for b in bundles_ev]
    prompts_3d_ev = [sp.scene_prompt for sp in specs_ev]

    morph_scene_idx = [0, 2, 5, 8, 12, 16]
    morph_prompts = [
        "A glossy red apple resting on a rustic carved oak table in warm afternoon window sunlight, photorealistic macro photography",
        "A fluffy orange tabby cat curled up asleep on a sunlit wooden studio stool, crisp fur detail, natural photography",
        "An ornate vintage brass teapot beside stacked leather-bound books and ceramic bowls on a linen-draped table, warm gallery light",
        "A weathered emerald-green ceramic vase filled with white lilies standing on a dark stone architectural pedestal, studio lighting",
        "An adult botanist wearing an olive wool coat standing beside limestone garden arches with lush ferns, soft overcast daylight",
        "A sculpted matte bronze owl statue perched atop a weathered timber crate in a sunlit greenhouse, sharp natural photography",
    ]
    for mp in morph_prompts:
        ab.assert_safe_prompt(mp, context="morph")

    coco_root = Path(args.coco_root)
    coco_tr_pils, coco_tr_caps, _, coco_tr_masks = ab._stream_coco_with_instances(coco_root, "train2017", args.n_coco_train, resolution=args.resolution, seed=2026)
    coco_ev_pils, coco_ev_caps, coco_ev_iids, coco_ev_masks = ab._stream_coco_with_instances(coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090)
    print(f"Loaded {n_3d_ev} eval 3D scenes | {len(coco_tr_pils)} COCO train | {len(coco_ev_pils)} COCO val", flush=True)

    # Precompute Lucia 2B penultimate text embeddings, DA-V2 depth, Level-0 & Level-2 fitted primitive blobs, and VAE latents
    all_prompts = prompts_3d_ev + morph_prompts + coco_tr_caps + coco_ev_caps
    all_cond, all_cmask, uncond_emb, uncond_mask = ab._encode_lucia2b_penultimate(all_prompts, device=device, batch_size=32)
    off1 = len(prompts_3d_ev)
    off2 = off1 + len(morph_prompts)
    off3 = off2 + len(coco_tr_caps)
    cond_3d_ev, cmask_3d_ev = all_cond[:off1], all_cmask[:off1]
    cond_morph, cmask_morph = all_cond[off1:off2], all_cmask[off1:off2]
    cond_coco_tr, cmask_coco_tr = all_cond[off2:off3], all_cmask[off2:off3]
    cond_coco_ev, cmask_coco_ev = all_cond[off3:], all_cmask[off3:]
    uncond_emb_dev, uncond_mask_dev = uncond_emb.to(device), uncond_mask.to(device)

    da_est = ab.DepthAnythingEstimator(device=device)
    clip_scorer = ClipScorer(device=device)
    coco_tr_depths = da_est.predict_batch(coco_tr_pils, out_h=64, out_w=64, batch_size=32)
    coco_ev_depths = da_est.predict_batch(coco_ev_pils, out_h=64, out_w=64, batch_size=16)

    u_coco_tr_l0 = torch.stack([extract_undertone_from_real_image(coco_tr_depths[i].to(device), out_h=64, out_w=64, patch_size=2).undertone.cpu() for i in range(len(coco_tr_pils))], dim=0)
    u_coco_tr_l2 = torch.stack([fit_primitive_blobs_from_masks_and_depth(coco_tr_depths[i], coco_tr_masks[i], out_h=64, out_w=64, patch_size=2, shape_policy="random", seed=10000 + i)[0].undertone.cpu() for i in range(len(coco_tr_pils))], dim=0)
    u_coco_ev_l0_list, u_coco_ev_l2_list, fg_coco_ev = [], [], []
    for i in range(len(coco_ev_pils)):
        bu0 = extract_undertone_from_real_image(coco_ev_depths[i].to(device), out_h=64, out_w=64, patch_size=2)
        u_coco_ev_l0_list.append(bu0.undertone.cpu())
        fg_coco_ev.append(bu0.undertone[6].clamp(0.0, 1.0).cpu().numpy())
        u_coco_ev_l2_list.append(fit_primitive_blobs_from_masks_and_depth(coco_ev_depths[i], coco_ev_masks[i], out_h=64, out_w=64, patch_size=2, shape_policy="aspect_heuristic", seed=20000 + i)[0].undertone.cpu())
    u_coco_ev_l0 = torch.stack(u_coco_ev_l0_list, dim=0)
    u_coco_ev_l2 = torch.stack(u_coco_ev_l2_list, dim=0)

    vae = ab._load_flux2_vae(device=device)

    # -------------------------------------------------------------------------
    # [2/5] PART 1: ZERO-TRAINING LOOSENESS GATE + EDGE-ATTENUATION PROBE ON M032 CHECKPOINT
    # -------------------------------------------------------------------------
    print("\n=== [2/5] PART 1: ZERO-TRAINING LOOSENESS GATE & EDGE-ATTENUATION PROBE (SHEET C2 SCENES) ===", flush=True)
    dit_m032, mean_128, std_128 = _load_core_imprint3d_checkpoint(args.hf_m032_repo, device=device)

    u_morph_sharp = u_3d_ev[morph_scene_idx].to(device)
    u_morph_soft = coarsen_undertone_to_soft_blob(u_morph_sharp, sigma=3.5)
    # Also refit each procedural scene's foreground mask + depth into a pure Level-2 crude primitive (strips room walls!)
    u_morph_prim_list = []
    for idx in morph_scene_idx:
        bu_p, _ = fit_primitive_blobs_from_masks_and_depth(
            gt_depth_3d_ev[idx], [gt_fg_3d_ev[idx]], out_h=64, out_w=64, patch_size=2, shape_policy="aspect_heuristic", seed=500 + idx
        )
        u_morph_prim_list.append(bu_p.undertone)
    u_morph_prim = torch.stack(u_morph_prim_list, dim=0).to(device)

    gate_modes: List[Tuple[str, Optional[torch.Tensor], float, Callable[[float], float]]] = [
        ("bare_off", None, 0.0, lambda t: 0.0),
        ("old_gate_sharp", u_morph_sharp, 0.75, lambda t: _cosine_band_gate(t, 0.425, 0.6125, 1.0)),
        ("drop_edges_old_gate", u_morph_soft, 0.75, lambda t: _cosine_band_gate(t, 0.425, 0.6125, 1.0)),
        ("high_gate_70_86_amp75", u_morph_sharp, 0.75, lambda t: _cosine_band_gate(t, 0.70, 0.86, 0.75)),
        ("combo_soft_gate_68_84_amp70", u_morph_soft, 0.75, lambda t: _cosine_band_gate(t, 0.68, 0.84, 0.70)),
        ("combo_soft_gate_78_92_amp50", u_morph_soft, 0.85, lambda t: _cosine_band_gate(t, 0.78, 0.92, 0.50)),
        ("refit_prim_gate_70_86_amp70", u_morph_prim, 0.75, lambda t: _cosine_band_gate(t, 0.70, 0.86, 0.70)),
    ]

    gate_results: Dict[str, Dict[str, float]] = {}
    gate_pils: Dict[str, List[Image.Image]] = {}
    cond_m_dev, cmask_m_dev = cond_morph.to(device), cmask_morph.to(device)
    for gname, u_in, l_val, g_fn in gate_modes:
        z_g = _sample_with_custom_gate(
            dit_m032, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev,
            undertone=u_in, looseness_emb_val=l_val, gate_fn=g_fn, seed=8100, batch_size=6,
        )
        pils_g = ab._vae_decode_latents(vae, z_g, mean_128, std_128, device=device)
        da_g = da_est.predict_batch(pils_g, out_h=64, out_w=64)
        gs = [compute_depth_gauges(da_g[k], gt_depth_3d_ev[morph_scene_idx[k]], gt_fg_3d_ev[morph_scene_idx[k]]) for k in range(len(morph_scene_idx))]
        clips = clip_scorer.score_pairs(pils_g, morph_prompts)
        sh = [compute_laplacian_sharpness(p) for p in pils_g]
        rec = {k: round(float(np.mean([g[k] for g in gs])), 4) for k in gs[0]}
        rec["clip_semantic"] = round(float(np.mean(clips)), 2)
        rec["laplacian_sharpness"] = round(float(np.mean(sh)), 6)
        gate_results[gname] = rec
        gate_pils[gname] = pils_g
        print(
            f"  [GATE {gname:28s}] CLIP={rec['clip_semantic']:5.2f} | r_detrend={rec['r_detrend']:.4f} | "
            f"r_grad={rec['r_grad']:.4f} | fg_iou={rec['fg_iou']:.4f} | sharp={rec['laplacian_sharpness']:.5f}",
            flush=True,
        )

    del dit_m032
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [3/5] PART 2: PURE APACHE-2.0 MS-COCO-ONLY RAPID-COALESCENCE FEELER (ZERO QWEN RENDERS!)
    # -------------------------------------------------------------------------
    print("\n=== [3/5] PART 2: PURE APACHE-2.0 MS-COCO-ONLY FEELER (600 STAGE-A + 900 STAGE-B, ZERO QWEN!) ===", flush=True)
    lat_coco_tr = ab._norm_lat(ab._vae_encode_pils(vae, coco_tr_pils, device=device, batch_size=16), mean_128, std_128)
    lat_coco_ev = ab._norm_lat(ab._vae_encode_pils(vae, coco_ev_pils, device=device, batch_size=16), mean_128, std_128)

    vae.to("cpu")
    da_est.model.to("cpu")
    clip_scorer.model.to("cpu")
    torch.cuda.empty_cache()

    dit_ap, _, _, _ = ab._load_c007_dit_fp32(device=device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    # Bake the sharper high-noise taper directly into the Apache feeler config!
    i3d_ap_cfg = CoreImprint3DConfig(
        in_channels=16,
        inner_dim=384,
        patch_size=2,
        encoder_layers=2,
        mlp_ratio=2.0,
        inject_early=True,
        with_subpredictor=True,
        use_looseness_taper=True,
        taper_lo_base=0.05,
        taper_lo_slope=0.72,
        taper_hi_base=0.20,
        taper_hi_slope=0.76,
    )
    dit_ap.attach_imprint3d(i3d_ap_cfg, dtype=torch.float32)

    # Stage A: 600 steps frozen trunk (pure real MS-COCO ONLY!)
    for p in dit_ap.parameters():
        p.requires_grad_(False)
    dit_ap.unfreeze_imprint3d()
    groups_a, _ = build_core_imprint3d_param_groups(dit_ap, trunk_lr=0.0, imprint3d_lr=2.0e-4, muon_lr_ratio=3.0, weight_decay=0.0)
    opt_a = ab.DifferentialMuonAdamOptimizer(groups_a)
    ap_stage_a, _ = _train_coco_only_loop(
        dit_ap, opt_a, steps=args.stage_a_steps, batch_size=args.batch_size, phase_name="APACHE_A",
        probs_fn=lambda s, tot: (0.25, 0.20, 0.35, 0.20), w_3d=0.20,
        lat_coco=lat_coco_tr, cond_coco=cond_coco_tr, cmask_coco=cmask_coco_tr,
        u_coco_l0=u_coco_tr_l0, u_coco_l2=u_coco_tr_l2,
        eval_probe_x0=lat_coco_ev[:8], eval_probe_cond=cond_coco_ev[:8], eval_probe_cmask=cmask_coco_ev[:8], eval_probe_u=u_coco_ev_l0[:8],
        device=device, seed=2026, use_phema=False, log_every=150,
    )
    del opt_a
    gc.collect()
    torch.cuda.empty_cache()

    # Stage B: 900 steps unfrozen differential Muon (0.25x trunk / 1.0x 3D) + pHEMA g=8 (pure MS-COCO ONLY!)
    for name, p in dit_ap.named_parameters():
        low = name.lower()
        p.requires_grad_(not any(tok in low for tok in (".find_gain", ".scene_fusion.", "scene_encoder.", "scene_conditioners.")))
    groups_b, _ = build_core_imprint3d_param_groups(dit_ap, trunk_lr=5.0e-5, imprint3d_lr=2.0e-4, muon_lr_ratio=3.0, weight_decay=0.0)
    probe_b = _sample_coco_only_batch(args.batch_size, (0.20, 0.20, 0.35, 0.25), lat_coco_tr, cond_coco_tr, cmask_coco_tr, u_coco_tr_l0, u_coco_tr_l2, random.Random(77), device)
    w_3d_ap = ab._compute_step1_balanced_w3d(dit_ap, probe_b, target_share=0.14, fallback=0.15)
    print(f"Apache Feeler Stage B balanced w_3d = {w_3d_ap:.4f}", flush=True)
    opt_b = ab.DifferentialMuonAdamOptimizer(groups_b)
    ap_stage_b, phema_ap = _train_coco_only_loop(
        dit_ap, opt_b, steps=args.stage_b_steps, batch_size=args.batch_size, phase_name="APACHE_B",
        probs_fn=lambda s, tot: (0.20, 0.20, 0.35, 0.25) if s < tot // 2 else (0.15, 0.15, 0.35, 0.35),
        w_3d=w_3d_ap,
        lat_coco=lat_coco_tr, cond_coco=cond_coco_tr, cmask_coco=cmask_coco_tr,
        u_coco_l0=u_coco_tr_l0, u_coco_l2=u_coco_tr_l2,
        eval_probe_x0=lat_coco_ev[:8], eval_probe_cond=cond_coco_ev[:8], eval_probe_cmask=cmask_coco_ev[:8], eval_probe_u=u_coco_ev_l0[:8],
        device=device, seed=4040, use_phema=True, log_every=150,
    )
    del opt_b
    gc.collect()
    torch.cuda.empty_cache()

    assert phema_ap is not None
    with torch.no_grad():
        cur_sd = dit_ap.state_dict()
        for k, sh in phema_ap.shadows[8.0].items():
            if k in cur_sd:
                cur_sd[k].copy_(sh.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
    dit_ap.eval()

    # -------------------------------------------------------------------------
    # [4/5] EVALUATE APACHE-ONLY FEELER: ZERO-SHOT PROCEDURAL 3D + REAL COCO BLOBS + BLIND SPINE + MORPH!
    # -------------------------------------------------------------------------
    print("\n=== [4/5] EVALUATING APACHE-ONLY FEELER (ZERO-SHOT 3D + REAL COCO BLOBS + MORPH) ===", flush=True)
    vae.to(device)
    da_est.model.to(device)
    clip_scorer.model.to(device)
    cond_3d_ev_dev, cmask_3d_ev_dev, u_3d_ev_dev = cond_3d_ev.to(device), cmask_3d_ev.to(device), u_3d_ev.to(device)
    cond_coco_ev_dev, cmask_coco_ev_dev = cond_coco_ev.to(device), cmask_coco_ev.to(device)
    u_coco_ev_l0_dev, u_coco_ev_l2_dev = u_coco_ev_l0.to(device), u_coco_ev_l2.to(device)

    def _eval_3d(z_lat: torch.Tensor) -> Tuple[List[Image.Image], Dict[str, float]]:
        pils = ab._vae_decode_latents(vae, z_lat, mean_128, std_128, device=device)
        da = da_est.predict_batch(pils, out_h=64, out_w=64)
        gs = [compute_depth_gauges(da[i], gt_depth_3d_ev[i], gt_fg_3d_ev[i]) for i in range(n_3d_ev)]
        agg = {k: round(float(np.mean([g[k] for g in gs])), 4) for k in gs[0]}
        agg["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in pils])), 6)
        return pils, agg

    # 4A. 100% Zero-Shot Procedural 3D Scenes (never seen during training!)
    z_ap_3d_bare = ab._sample_core_dit(dit_ap, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=None, imprint3d_scale=0.0, seed=4200)
    z_ap_3d_l0 = ab._sample_core_dit(dit_ap, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_3d_ev_dev, looseness=0.0, imprint3d_scale=1.0, seed=4200)
    z_ap_3d_l1 = ab._sample_core_dit(dit_ap, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=coarsen_undertone_to_soft_blob(u_3d_ev_dev, sigma=3.0), looseness=0.40, imprint3d_scale=1.0, seed=4200)
    z_ap_3d_wrong = ab._sample_core_dit(dit_ap, cond_3d_ev_dev, cmask_3d_ev_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_3d_ev_dev, looseness=0.0, imprint3d_scale=1.0, wrong_scene=True, seed=4200)

    pils_ap_3d_bare, m_ap_3d_bare = _eval_3d(z_ap_3d_bare)
    pils_ap_3d_l0, m_ap_3d_l0 = _eval_3d(z_ap_3d_l0)
    pils_ap_3d_l1, m_ap_3d_l1 = _eval_3d(z_ap_3d_l1)
    pils_ap_3d_wrong, m_ap_3d_wrong = _eval_3d(z_ap_3d_wrong)
    print(f"  [APACHE ZERO-SHOT 3D BARE  ] {m_ap_3d_bare}", flush=True)
    print(f"  [APACHE ZERO-SHOT 3D EXACT ] {m_ap_3d_l0}", flush=True)
    print(f"  [APACHE ZERO-SHOT 3D SOFT  ] {m_ap_3d_l1}", flush=True)
    print(f"  [APACHE ZERO-SHOT 3D WRONG ] {m_ap_3d_wrong}", flush=True)

    # 4B. Real COCO val2017: Blind RGB Spine + Exact L0 + Crude Primitive L2
    t_ce = torch.full((len(coco_ev_pils),), 0.10, device=device)
    x_ce_tok, gh_ce, gw_ce = _patchify_4d(lat_coco_ev.to(device), 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, p3d_ap_blind, _ = dit_ap.forward_with_imprint3d(
            x_ce_tok, t_ce, gh_ce, gw_ce,
            cond=uncond_emb_dev.expand(len(coco_ev_pils), -1, -1), cond_valid_mask=uncond_mask_dev.expand(len(coco_ev_pils), -1),
            imprint3d_undertone=None, imprint3d_scale=0.0, return_imprint3d_pred=True,
        )
    cb_gs = [compute_depth_gauges(p3d_ap_blind["depth_inv"][i, 0], coco_ev_depths[i], fg_coco_ev[i]) for i in range(len(coco_ev_pils))]
    gt_n_ce = F.normalize(u_coco_ev_l0[:, 1:4].float(), dim=1)
    cb_ncos = [float((p3d_ap_blind["normals_cam"][i].float().cpu() * gt_n_ce[i]).sum(dim=0).mean().item()) for i in range(len(coco_ev_pils))]
    cb_ious = [
        float(((p3d_ap_blind["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5) * (fg_coco_ev[i] > 0.5)).sum() /
              max(1.0, (((p3d_ap_blind["fg_mask_prob"][i, 0].float().cpu().numpy() > 0.5) + (fg_coco_ev[i] > 0.5)) > 0.5).sum()))
        for i in range(len(coco_ev_pils))
    ]
    ap_coco_blind = {k: round(float(np.mean([g[k] for g in cb_gs])), 4) for k in cb_gs[0]}
    ap_coco_blind["normal_cos"] = round(float(np.mean(cb_ncos)), 4)
    ap_coco_blind["subpred_fg_iou"] = round(float(np.mean(cb_ious)), 4)
    print(f"  [APACHE COCO BLIND SPINE   ] {ap_coco_blind}", flush=True)

    n_c8 = min(8, len(coco_ev_pils))
    z_ap_cbare = ab._sample_core_dit(dit_ap, cond_coco_ev_dev[:n_c8], cmask_coco_ev_dev[:n_c8], uncond_emb_dev, uncond_mask_dev, undertone=None, imprint3d_scale=0.0, seed=6600, batch_size=8)
    z_ap_cl0 = ab._sample_core_dit(dit_ap, cond_coco_ev_dev[:n_c8], cmask_coco_ev_dev[:n_c8], uncond_emb_dev, uncond_mask_dev, undertone=u_coco_ev_l0_dev[:n_c8], looseness=0.0, imprint3d_scale=1.0, seed=6600, batch_size=8)
    z_ap_cl2 = ab._sample_core_dit(dit_ap, cond_coco_ev_dev[:n_c8], cmask_coco_ev_dev[:n_c8], uncond_emb_dev, uncond_mask_dev, undertone=u_coco_ev_l2_dev[:n_c8], looseness=0.75, imprint3d_scale=1.0, seed=6600, batch_size=8)
    pils_ap_cbare = ab._vae_decode_latents(vae, z_ap_cbare, mean_128, std_128, device=device)
    pils_ap_cl0 = ab._vae_decode_latents(vae, z_ap_cl0, mean_128, std_128, device=device)
    pils_ap_cl2 = ab._vae_decode_latents(vae, z_ap_cl2, mean_128, std_128, device=device)
    ap_coco_gen: Dict[str, Dict[str, float]] = {}
    for ctag, cpils in (("bare", pils_ap_cbare), ("exact_l0", pils_ap_cl0), ("crude_blob_l2", pils_ap_cl2)):
        cda = da_est.predict_batch(cpils, out_h=64, out_w=64)
        cgs = [compute_depth_gauges(cda[i], coco_ev_depths[i], fg_coco_ev[i]) for i in range(n_c8)]
        ap_coco_gen[ctag] = {k: round(float(np.mean([g[k] for g in cgs])), 4) for k in cgs[0]}
        ap_coco_gen[ctag]["clip_semantic"] = round(float(np.mean(clip_scorer.score_pairs(cpils, coco_ev_caps[:n_c8]))), 2)
        ap_coco_gen[ctag]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in cpils])), 6)
    print(f"  [APACHE COCO GEN           ] {ap_coco_gen}", flush=True)

    # 4C. Cross-Prompt Morph Check on Pure Apache-Only Model (with shifted high-noise gate + refit primitive!)
    z_ap_m00 = ab._sample_core_dit(dit_ap, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_morph_sharp, looseness=0.0, imprint3d_scale=1.0, seed=8100, batch_size=6)
    z_ap_m75 = ab._sample_core_dit(dit_ap, cond_m_dev, cmask_m_dev, uncond_emb_dev, uncond_mask_dev, undertone=u_morph_prim, looseness=0.75, imprint3d_scale=1.0, seed=8100, batch_size=6)
    pils_ap_m00 = ab._vae_decode_latents(vae, z_ap_m00, mean_128, std_128, device=device)
    pils_ap_m75 = ab._vae_decode_latents(vae, z_ap_m75, mean_128, std_128, device=device)
    ap_morph_metrics: Dict[str, Dict[str, float]] = {}
    for mtag, mpils in (("exact_l0", pils_ap_m00), ("prim_morph_75", pils_ap_m75)):
        mda = da_est.predict_batch(mpils, out_h=64, out_w=64)
        mgs = [compute_depth_gauges(mda[k], gt_depth_3d_ev[morph_scene_idx[k]], gt_fg_3d_ev[morph_scene_idx[k]]) for k in range(len(morph_scene_idx))]
        ap_morph_metrics[mtag] = {k: round(float(np.mean([g[k] for g in mgs])), 4) for k in mgs[0]}
        ap_morph_metrics[mtag]["clip_semantic"] = round(float(np.mean(clip_scorer.score_pairs(mpils, morph_prompts))), 2)
    print(f"  [APACHE MORPH DIAL         ] {ap_morph_metrics}", flush=True)

    del dit_ap, phema_ap, clip_scorer
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [5/5] 2-TIER SAFETY AUDIT + 3 VISUAL SHEETS + HF UPLOAD
    # -------------------------------------------------------------------------
    print("\n=== [5/5] 2-TIER SAFETY AUDIT & PUBLISHING 3 VISUAL SHEETS + RECEIPTS ===", flush=True)
    wd = ab.WDSafetyAuditor(device="cpu")
    t2 = ab.Qwen35Tier2Verifier(device=device)
    safety_audit: Dict[str, Any] = {
        "prompt_linter_passed": True,
        "student_screened": 0,
        "student_tier1_flagged": 0,
        "student_tier2_cleared_false_positives": [],
        "student_hard_redacted": [],
    }
    short_morph_labels = ["Red Apple\non Oak Table", "Tabby Cat\non Stool", "Brass Teapot\n& Books", "Emerald Vase\n& Lilies", "Adult Botanist\nin Garden", "Bronze Owl\non Crate"]

    # Sheet G1: Zero-Training Gate Probe across the 6 Sheet C2 scenes!
    g1_cols = ["bare_off", "old_gate_sharp", "drop_edges_old_gate", "combo_soft_gate_68_84_amp70", "combo_soft_gate_78_92_amp50", "refit_prim_gate_70_86_amp70"]
    g1_rows_raw = [
        [ab._clay_to_pil(bundles_ev[morph_scene_idx[k]].undertone[15])] + [gate_pils[c][k] for c in g1_cols]
        for k in range(len(morph_scene_idx))
    ]
    g1_rows = ab._audit_sheet_rows("sheet_g1", g1_rows_raw, [1, 2, 3, 4, 5, 6], wd, t2, safety_audit)
    sheet_g1 = ab._make_contact_sheet(
        g1_rows,
        [
            "3D Clay Ref",
            f"Bare (C={gate_results['bare_off']['clip_semantic']:.1f})",
            f"Old Gate (C={gate_results['old_gate_sharp']['clip_semantic']:.1f}, dt={gate_results['old_gate_sharp']['r_detrend']:.2f})",
            f"SoftEdges (C={gate_results['drop_edges_old_gate']['clip_semantic']:.1f}, dt={gate_results['drop_edges_old_gate']['r_detrend']:.2f})",
            f"Soft+68..84 (C={gate_results['combo_soft_gate_68_84_amp70']['clip_semantic']:.1f}, dt={gate_results['combo_soft_gate_68_84_amp70']['r_detrend']:.2f})",
            f"Soft+78..92 (C={gate_results['combo_soft_gate_78_92_amp50']['clip_semantic']:.1f}, dt={gate_results['combo_soft_gate_78_92_amp50']['r_detrend']:.2f})",
            f"RefitPrim (C={gate_results['refit_prim_gate_70_86_amp70']['clip_semantic']:.1f}, dt={gate_results['refit_prim_gate_70_86_amp70']['r_detrend']:.2f})",
        ],
        row_labels=short_morph_labels,
        title="Part 1 (Zero-Training Gate Probe on M032): Breaking Clay Lock via Edge-Drop + High-Noise Cutoff",
        tile_size=216,
    )
    sheet_g1.save(out_dir / "sheet_g1_looseness_gate_morph_probe.png")

    # Sheet A1: Apache-2.0 COCO-Only Feeler -> Zero-Shot Procedural 3D + Cross-Prompt Morph!
    sel_a1 = [0, 3, 6, 10, 14, 18]
    a1_rows_raw = [
        [ab._clay_to_pil(bundles_ev[idx].undertone[15]), pils_ap_3d_bare[idx], pils_ap_3d_l0[idx], pils_ap_3d_l1[idx], pils_ap_3d_wrong[idx]]
        for idx in sel_a1
    ]
    a1_rows = ab._audit_sheet_rows("sheet_a1", a1_rows_raw, [1, 2, 3, 4], wd, t2, safety_audit)
    sheet_a1 = ab._make_contact_sheet(
        a1_rows,
        [
            "Unseen 3D Clay",
            f"Bare (dt={m_ap_3d_bare['r_detrend']:.2f})",
            f"Zero-Shot L0 (dt={m_ap_3d_l0['r_detrend']:.2f})",
            f"Zero-Shot Soft (dt={m_ap_3d_l1['r_detrend']:.2f})",
            f"Wrong-Scene (dt={m_ap_3d_wrong['r_detrend']:.2f})",
        ],
        row_labels=[f"eval #{idx}\n{specs_ev[idx].assembly[:14]}" for idx in sel_a1],
        title="Part 2 (Apache-2.0 COCO-Only Feeler, ZERO Qwen Renders): Zero-Shot Transfer to Procedural 3D!",
        tile_size=224,
    )
    sheet_a1.save(out_dir / "sheet_a1_apache_coco_only_zeroshot_3d.png")

    # Sheet A2: Apache-2.0 COCO-Only Feeler -> Real COCO Crude Blobs + Blind Spine!
    a2_rows_raw = [
        [coco_ev_pils[k], ab._clay_to_pil(u_coco_ev_l2[k, 15]), pils_ap_cbare[k], pils_ap_cl0[k], pils_ap_cl2[k], ab._depth_to_pil(p3d_ap_blind["depth_inv"][k, 0])]
        for k in range(n_c8)
    ]
    a2_rows = ab._audit_sheet_rows("sheet_a2", a2_rows_raw, [2, 3, 4], wd, t2, safety_audit)
    sheet_a2 = ab._make_contact_sheet(
        a2_rows,
        [
            "Real COCO",
            "Fitted Crude Blobs",
            f"Bare (dt={ap_coco_gen['bare']['r_detrend']:.2f})",
            f"Exact L0 (dt={ap_coco_gen['exact_l0']['r_detrend']:.2f})",
            f"From Blobs L2 (dt={ap_coco_gen['crude_blob_l2']['r_detrend']:.2f})",
            f"Blind Depth (r={ap_coco_blind['r_raw']:.2f})",
        ],
        row_labels=[f"val #{k}\nid={coco_ev_iids[k]}" for k in range(n_c8)],
        title="Part 2 (Apache-2.0 COCO-Only Feeler): Unseen Real COCO Crude-Blob Generation & Blind 3D Spine",
        tile_size=216,
    )
    sheet_a2.save(out_dir / "sheet_a2_apache_coco_only_blobs_and_spine.png")

    # Sheet A3: Apache-2.0 COCO-Only Feeler -> Cross-Prompt Morphing (Exact vs Refit Prim + Shifted Gate!)
    a3_rows_raw = [
        [ab._clay_to_pil(bundles_ev[morph_scene_idx[k]].undertone[15]), ab._clay_to_pil(u_morph_prim[k, 15]), gate_pils["bare_off"][k], pils_ap_m00[k], pils_ap_m75[k]]
        for k in range(len(morph_scene_idx))
    ]
    a3_rows = ab._audit_sheet_rows("sheet_a3", a3_rows_raw, [2, 3, 4], wd, t2, safety_audit)
    sheet_a3 = ab._make_contact_sheet(
        a3_rows,
        [
            "3D Clay Scene",
            "Refit Prim Blob",
            "Bare Text-Only",
            f"Apache L0 (C={ap_morph_metrics['exact_l0']['clip_semantic']:.1f}, dt={ap_morph_metrics['exact_l0']['r_detrend']:.2f})",
            f"Apache Prim75 (C={ap_morph_metrics['prim_morph_75']['clip_semantic']:.1f}, dt={ap_morph_metrics['prim_morph_75']['r_detrend']:.2f})",
        ],
        row_labels=short_morph_labels,
        title="Part 2 (Apache-2.0 COCO-Only Feeler, Shifted Gate): Zero-Shot Cross-Prompt Blob-to-Shape Morphing",
        tile_size=224,
    )
    sheet_a3.save(out_dir / "sheet_a3_apache_coco_only_morph.png")
    t2.unload()

    summary = {
        "experiment": "imprint_3d_gate_and_apache_feeler_v1",
        "wall_sec": round(time.monotonic() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "part1_zero_training_gate_probe": gate_results,
        "part2_apache_coco_only_feeler": {
            "data_manifest": f"{len(coco_tr_pils)} real MS-COCO train2017 photos ONLY (0 Qwen renders, 0 synthetic 3D scenes)",
            "stage_a": ap_stage_a,
            "stage_b": ap_stage_b,
            "stage_b_w3d_balanced": round(w_3d_ap, 4),
            "zeroshot_3d_eval": {
                "bare": m_ap_3d_bare,
                "exact_l0": m_ap_3d_l0,
                "soft_l1": m_ap_3d_l1,
                "wrong_scene": m_ap_3d_wrong,
            },
            "coco_val2017_blind_subpred": ap_coco_blind,
            "coco_val2017_generation": ap_coco_gen,
            "zeroshot_morph_dial": ap_morph_metrics,
        },
        "safety_audit": safety_audit,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PART 1 + PART 2 COMPLETE in {summary['wall_sec']:.1f}s ===", flush=True)

    if tok_hf:
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet_g1_looseness_gate_morph_probe.png",
            "sheet_a1_apache_coco_only_zeroshot_3d.png",
            "sheet_a2_apache_coco_only_blobs_and_spine.png",
            "sheet_a3_apache_coco_only_morph.png",
        ):
            fp = out_dir / fname
            if fp.is_file():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{args.hf_upload_prefix}/{fname}",
                    repo_id=args.hf_upload_repo,
                    repo_type="model",
                )
        print(f"Uploaded sheets + summary.json to {args.hf_upload_repo}/{args.hf_upload_prefix}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
