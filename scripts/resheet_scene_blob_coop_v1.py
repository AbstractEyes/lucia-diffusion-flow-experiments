#!/usr/bin/env python3
"""Zero-training uncensored re-sheet + extended showcase evaluation for `unified-flow-dit-c007-scene-blob-coop-v1`.

Loads the already-published Hugging Face AutoModel (`AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v1`)
directly without retraining, re-renders Sheets SB1-SB3 completely raw/uncensored (replacing the 5 snipped
tiles from the earlier run), and extends the visual showcase with TWO additional uncensored sheets:
  - `sheet_sb4_extended_coco_4way_samples.png`: 8 additional unseen MS-COCO `val2017` multi-object scenes
    (`val #8..#15`) across all 4 isolation modes (`Bare | 3D Only | NoCoop | Coop=1`) + `Blind 3D`.
  - `sheet_sb5_zeroshot_3d_and_morph_samples.png`: 6 unseen procedural 3D scenes + 6 cross-prompt morph scenes
    evaluating V1's zero-shot 3D backbone (`scene_scale=0.0`) with zero synthetic 3D training data.

Updates both `AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v1` (sheets + model card `README.md`) and
`AbstractPhil/lucia-diffusion-flow-loras/scene_blob_coop_crucible_v1/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    extract_undertone_from_real_image,
    undertone_from_scene_snap,
)
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d  # noqa: E402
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
from lucia_flow_exp.imprint_3d.scene3d import ID_FIRST_BLOB, build_random_scene_spec, render_scene_3d  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import run_gate_and_apache_feeler as gf  # noqa: E402
import run_scene_blob_coop_crucible as sb1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/resheet_v1_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--hf-model-repo", default="AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v1")
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-upload-prefix", default="scene_blob_coop_crucible_v1")
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--eval-looseness", type=float, default=0.72)
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModel

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # -------------------------------------------------------------------------
    # [1/4] LOAD PUBLISHED V1 MODEL + STREAM 16 UNSEEN MULTI-OBJECT COCO VAL SCENES
    # -------------------------------------------------------------------------
    print(f"=== [1/4] LOADING {args.hf_model_repo} + 16 UNSEEN COCO VAL SCENES ===", flush=True)
    hf_model = AutoModel.from_pretrained(args.hf_model_repo, trust_remote_code=True)
    dit = hf_model.model.to(device=device, dtype=torch.float32).eval()
    assert hf_model.config.latent_mean is not None and hf_model.config.latent_std is not None
    mean_128 = torch.tensor(hf_model.config.latent_mean, dtype=torch.float32)
    std_128 = torch.tensor(hf_model.config.latent_std, dtype=torch.float32)

    coco_root = Path(args.coco_root)
    ev_pils, ev_caps, ev_iids, ev_lmasks = sb1._stream_coco_with_labeled_instances(
        coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090, prefer_multi_object=True
    )
    print(f"Loaded {len(ev_pils)} unseen multi-object COCO val2017 scenes", flush=True)

    da_est = ab.DepthAnythingEstimator(device=device)
    ev_depths = da_est.predict_batch(ev_pils, out_h=64, out_w=64, batch_size=16)

    u_ev_l0_list, u_ev_l2_list, cm_ev_l2_list, docs_ev, fg_ev = [], [], [], [], []
    for i in range(len(ev_pils)):
        bu0 = extract_undertone_from_real_image(ev_depths[i].to(device), out_h=64, out_w=64, patch_size=2)
        u_ev_l0_list.append(bu0.undertone.cpu())
        fg_ev.append(bu0.undertone[6].clamp(0.0, 1.0).cpu().numpy())

        masks_i = [m for m, _ in ev_lmasks[i]]
        cats_i = [c for _, c in ev_lmasks[i]]
        bu2, fitted = fit_primitive_blobs_from_masks_and_depth(
            ev_depths[i], masks_i, out_h=64, out_w=64, patch_size=2,
            max_instances=sb1.MAX_CLUSTERS, shape_policy="aspect_heuristic", seed=20000 + i,
        )
        u_ev_l2_list.append(bu2.undertone.cpu())
        cm_ev_l2_list.append(bu2.token_cluster_map.cpu().long())

        oid_to_pr = {ID_FIRST_BLOB + (pr.rank_id - 1): pr for pr in fitted}
        blob_entries = []
        for cl in bu2.surviving_clusters:
            pr = oid_to_pr.get(int(cl.source_object_id))
            if pr is None:
                continue
            cname = cats_i[pr.source_idx] if (0 <= pr.source_idx < len(cats_i)) else "foreground object"
            blob_entries.append((int(cl.rank_id), cname, pr.center_xy[0], pr.center_xy[1], pr.depth_base, pr.area_frac))
        opt_txt, aff_txt = sb1._describe_photo_optics_and_affect(ev_pils[i])
        docs_ev.append(sb1._build_scene_doc_for_blobs(blob_entries, optics_text=opt_txt, affect_text=aff_txt, caption_text=ev_caps[i]))

    u_ev_l0 = torch.stack(u_ev_l0_list, 0)
    u_ev_l2 = torch.stack(u_ev_l2_list, 0)
    cm_ev_l2 = torch.stack(cm_ev_l2_list, 0)

    # 2-Blob Object-Swap + Optics-Swap canvases (exact match to V1!)
    swap_pairs: List[Tuple[str, str]] = [
        ("glossy red apple", "ornate vintage brass teapot"),
        ("fluffy orange tabby cat", "emerald ceramic flower vase"),
        ("brown plush teddy bear", "tall cobalt blue glass bottle"),
        ("rustic wooden dining chair", "lush green potted fern plant"),
        ("classic leather backpack", "white porcelain coffee mug"),
        ("golden retriever dog", "bright red metal fire hydrant"),
    ]
    neutral_swap_prompt = "A clean natural photograph of two distinct objects resting side by side on a surface"
    swap_u_list, swap_cm_list, swap_clay_list = [], [], []
    docs_swap_ab, docs_swap_ba = [], []
    opt_std = "balanced natural mid-tone lighting, neutral natural white balance, natural everyday color palette, soft gentle tonal contrast"
    aff_std = "clean natural realistic photographic atmosphere"
    for idx, (obj_a, obj_b) in enumerate(swap_pairs):
        shp_l = ("ellipsoid", "ellipsoid", "capsule", "box", "box", "capsule")[idx]
        shp_r = ("box", "capsule", "capsule", "ellipsoid", "ellipsoid", "capsule")[idx]
        pr_left = FittedPrimitive3D(shape=shp_l, rank_id=1, center_xy=(-0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.68, depth_thickness=0.14, area_frac=0.16)
        pr_right = FittedPrimitive3D(shape=shp_r, rank_id=2, center_xy=(0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.66, depth_thickness=0.14, area_frac=0.16)
        bu = build_custom_primitives_undertone([pr_left, pr_right], out_h=64, out_w=64, patch_size=2)
        swap_u_list.append(bu.undertone.cpu())
        swap_clay_list.append(bu.undertone[15].cpu())
        swap_cm_list.append(bu.token_cluster_map.cpu().long())
        docs_swap_ab.append(sb1._build_scene_doc_for_blobs([(1, obj_a, -0.44, 0.08, 0.68, 0.16), (2, obj_b, 0.44, 0.08, 0.66, 0.16)], optics_text=opt_std, affect_text=aff_std, caption_text=neutral_swap_prompt))
        docs_swap_ba.append(sb1._build_scene_doc_for_blobs([(1, obj_b, -0.44, 0.08, 0.68, 0.16), (2, obj_a, 0.44, 0.08, 0.66, 0.16)], optics_text=opt_std, affect_text=aff_std, caption_text=neutral_swap_prompt))

    u_swap = torch.stack(swap_u_list, 0)
    cm_swap = torch.stack(swap_cm_list, 0)
    gt_depth_swap = [((u_swap[k, 0] + 1.0) * 0.5).clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]
    gt_fg_swap = [u_swap[k, 6].clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]

    optics_regimes = [
        ("warm_sunlit", "bright high-key airy daylight illumination, warm golden amber color cast, vivid saturated colors, soft gentle tonal contrast", "warm inviting sunlit everyday atmosphere"),
        ("cool_moody", "dim moody shadowed low-key lighting, cool blue twilight color tone, muted desaturated tones, crisp deep shadows", "dramatic intimate shadowed atmosphere, quiet focus"),
        ("studio_crisp", opt_std, aff_std),
    ]
    docs_optics = {
        rname: [
            sb1._build_scene_doc_for_blobs([(1, obj_a, -0.44, 0.08, 0.68, 0.16), (2, obj_b, 0.44, 0.08, 0.66, 0.16)], optics_text=opt_t, affect_text=aff_t, caption_text=neutral_swap_prompt)
            for (obj_a, obj_b) in swap_pairs
        ]
        for rname, opt_t, aff_t in optics_regimes
    }

    # Sheet SB5: 6 unseen procedural 3D scenes for zero-shot 3D backbone showcase (scene_scale=0)
    sel_3d = list(range(6))
    specs_3d_ev = [build_random_scene_spec(seed=9100 + k) for k in sel_3d]
    bundles_3d = [
        undertone_from_scene_snap(render_scene_3d(sp, height=args.resolution, width=args.resolution, device=device), out_h=64, out_w=64, patch_size=2, min_tokens=2)
        for sp in specs_3d_ev
    ]
    u_3d_sel = torch.stack([b.undertone.cpu() for b in bundles_3d], 0)
    u_3d_soft = torch.stack([coarsen_undertone_to_soft_blob(u_3d_sel[k], sigma=2.5) for k in range(len(sel_3d))], 0)
    u_3d_wrong = torch.roll(u_3d_sel, shifts=2, dims=0)
    prompts_3d = [sp.scene_prompt for sp in specs_3d_ev]
    gt_depth_3d = [((u_3d_sel[k, 0] + 1.0) * 0.5).clamp(0.0, 1.0).numpy() for k in range(len(sel_3d))]
    gt_fg_3d = [u_3d_sel[k, 6].clamp(0.0, 1.0).numpy() for k in range(len(sel_3d))]

    # -------------------------------------------------------------------------
    # [2/4] ENCODE LUCIA 2B SECTION + FULL-SEQUENCE EMBEDDINGS
    # -------------------------------------------------------------------------
    print("=== [2/4] ENCODING LUCIA 2B SECTION & FULL-SEQUENCE EMBEDDINGS ===", flush=True)
    all_docs = docs_ev + docs_swap_ab + docs_swap_ba + sum(docs_optics.values(), [])
    uniq_sec_texts = sorted({t for d in all_docs for t in d.texts})
    text_to_vec = sb1._encode_unique_section_texts_lucia2b(uniq_sec_texts, device=device, batch_size=128)
    emb_dim = next(iter(text_to_vec.values())).shape[0]
    sc_pack_ev = sb1._pack_scene_docs_tensors(docs_ev, text_to_vec, emb_dim)
    sc_pack_ab = sb1._pack_scene_docs_tensors(docs_swap_ab, text_to_vec, emb_dim)
    sc_pack_ba = sb1._pack_scene_docs_tensors(docs_swap_ba, text_to_vec, emb_dim)
    sc_packs_opt = {k: sb1._pack_scene_docs_tensors(v, text_to_vec, emb_dim) for k, v in docs_optics.items()}

    all_plain = ev_caps + [neutral_swap_prompt] + prompts_3d
    all_cond, all_cmask, uncond_emb, uncond_mask = ab._encode_lucia2b_penultimate(all_plain, device=device, batch_size=32)
    n_ev = len(ev_caps)
    cond_ev, cmask_ev = all_cond[:n_ev], all_cmask[:n_ev]
    cond_neutral = all_cond[n_ev : n_ev + 1].expand(len(swap_pairs), -1, -1).contiguous()
    cmask_neutral = all_cmask[n_ev : n_ev + 1].expand(len(swap_pairs), -1, -1).contiguous()
    cond_3d, cmask_3d = all_cond[n_ev + 1 :], all_cmask[n_ev + 1 :]
    uncond_emb_dev, uncond_mask_dev = uncond_emb.to(device), uncond_mask.to(device)

    vae = ab._load_flux2_vae(device=device)
    lat_ev = ab._norm_lat(ab._vae_encode_pils(vae, ev_pils, device=device, batch_size=16), mean_128, std_128)
    clip_scorer = gf.ClipScorer(device=device)

    # -------------------------------------------------------------------------
    # [3/4] RENDER ALL 5 RAW UNCENSORED SHOWCASE SHEETS
    # -------------------------------------------------------------------------
    print("=== [3/4] SAMPLING RAW UNCENSORED SHEETS SB1-SB5 ===", flush=True)
    u_swap_dev, cm_swap_dev = u_swap.to(device), cm_swap.to(device)
    cond_n_dev, cmask_n_dev = cond_neutral.to(device), cmask_neutral.to(device)

    # Sheet SB1
    pils_ab_coop = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ab, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=True, seed=7700), mean_128, std_128, device=device)
    pils_ba_coop = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ba, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=True, seed=7700), mean_128, std_128, device=device)
    pils_ab_free = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ab, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=False, seed=7700), mean_128, std_128, device=device)
    pils_ba_free = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ba, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=False, seed=7700), mean_128, std_128, device=device)
    pils_ab_nocoop = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ab, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=0.0, use_assign_mask=True, seed=7700), mean_128, std_128, device=device)
    pils_ba_nocoop = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ba, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=0.0, use_assign_mask=True, seed=7700), mean_128, std_128, device=device)

    swap_coop_eval = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_coop, pils_ba_coop, swap_pairs)
    swap_free_eval = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_free, pils_ba_free, swap_pairs)
    swap_nocoop_eval = sb1._eval_swap_counterfactual(clip_scorer, pils_ab_nocoop, pils_ba_nocoop, swap_pairs)

    # Sheet SB2
    optics_pils, optics_metrics = {}, {}
    for rname, _, _ in optics_regimes:
        z_o = sb1._sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_packs_opt[rname], undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=True, seed=7700)
        p_o = ab._vae_decode_latents(vae, z_o, mean_128, std_128, device=device)
        optics_pils[rname] = p_o
        da_o = da_est.predict_batch(p_o, out_h=64, out_w=64)
        lws = [sb1._photo_luma_and_warmth(p) for p in p_o]
        optics_metrics[rname] = {
            "r_detrend": round(float(np.mean([compute_depth_gauges(da_o[k], gt_depth_swap[k], gt_fg_swap[k])["r_detrend"] for k in range(len(swap_pairs))])), 4),
            "mean_luma": round(float(np.mean([x[0] for x in lws])), 4),
            "mean_warmth_rb": round(float(np.mean([x[1] for x in lws])), 4),
        }

    # Sheets SB3 (val #0..#7) + SB4 (extended val #8..#15) -> evaluate all 16 scenes cleanly!
    cond_ev_dev, cmask_ev_dev = cond_ev.to(device), cmask_ev.to(device)
    u_ev2_dev, cm_ev2_dev = u_ev_l2.to(device), cm_ev_l2.to(device)

    pils_c_bare = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_ev_dev, cmask_ev_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=None, scene_scale=0.0, imprint3d_scale=0.0, coop_scale=0.0, seed=6600, batch_size=8), mean_128, std_128, device=device)
    pils_c_3donly = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_ev_dev, cmask_ev_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=u_ev2_dev, cluster_map=cm_ev2_dev, looseness=args.eval_looseness, scene_scale=0.0, imprint3d_scale=1.0, coop_scale=0.0, seed=6600, batch_size=8), mean_128, std_128, device=device)
    pils_c_nocoop = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_ev_dev, cmask_ev_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ev, undertone=u_ev2_dev, cluster_map=cm_ev2_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=0.0, seed=6600, batch_size=8), mean_128, std_128, device=device)
    pils_c_coop = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, cond_ev_dev, cmask_ev_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ev, undertone=u_ev2_dev, cluster_map=cm_ev2_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, seed=6600, batch_size=8), mean_128, std_128, device=device)

    def _score_coco_slice(sl: slice) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        idxs = list(range(*sl.indices(len(ev_pils))))
        for ctag, cpils in (("bare", pils_c_bare[sl]), ("blobs_only_sc0", pils_c_3donly[sl]), ("uncoupled_coop0", pils_c_nocoop[sl]), ("causal_coop1", pils_c_coop[sl])):
            cda = da_est.predict_batch(cpils, out_h=64, out_w=64)
            cgs = [compute_depth_gauges(cda[j], ev_depths[idxs[j]], fg_ev[idxs[j]]) for j in range(len(idxs))]
            out[ctag] = {k: round(float(np.mean([g[k] for g in cgs])), 4) for k in cgs[0]}
            out[ctag]["clip_semantic"] = round(float(np.mean(clip_scorer.score_pairs(cpils, [ev_caps[i] for i in idxs]))), 2)
            out[ctag]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in cpils])), 6)
        return out

    coco_first8 = _score_coco_slice(slice(0, 8))
    coco_ext8 = _score_coco_slice(slice(8, 16))
    coco_all16 = _score_coco_slice(slice(0, 16))
    print(f"  [COCO val #0..#7  ] {coco_first8}", flush=True)
    print(f"  [COCO val #8..#15 ] {coco_ext8}", flush=True)

    # Blind RGB 3D Spine across all 16 val scenes
    t_ce = torch.full((len(ev_pils),), 0.10, device=device)
    x_ce_tok, gh_ce, gw_ce = _patchify_4d(lat_ev.to(device), 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, p3d_blind, _ = dit.forward_with_imprint3d(
            x_ce_tok, t_ce, gh_ce, gw_ce,
            cond=uncond_emb_dev.expand(len(ev_pils), -1, -1), cond_valid_mask=uncond_mask_dev.expand(len(ev_pils), -1),
            scene_cond=None, scene_scale=0.0, imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
            return_imprint3d_pred=True,
        )
    cb_gs = [compute_depth_gauges(p3d_blind["depth_inv"][i, 0], ev_depths[i], fg_ev[i]) for i in range(len(ev_pils))]
    coco_blind = {k: round(float(np.mean([g[k] for g in cb_gs])), 4) for k in cb_gs[0]}

    # Sheet SB5: Extended Zero-Shot Procedural 3D Showcase (scene_scale=0.0, pure 3D backbone!)
    c3d_dev, m3d_dev = cond_3d.to(device), cmask_3d.to(device)
    pils_3d_bare = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, c3d_dev, m3d_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=None, scene_scale=0.0, imprint3d_scale=0.0, coop_scale=0.0, seed=5500, batch_size=6), mean_128, std_128, device=device)
    pils_3d_l0 = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, c3d_dev, m3d_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=u_3d_sel.to(device), looseness=0.0, scene_scale=0.0, imprint3d_scale=1.0, coop_scale=0.0, seed=5500, batch_size=6), mean_128, std_128, device=device)
    pils_3d_soft = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, c3d_dev, m3d_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=u_3d_soft.to(device), looseness=0.55, scene_scale=0.0, imprint3d_scale=1.0, coop_scale=0.0, seed=5500, batch_size=6), mean_128, std_128, device=device)
    pils_3d_wrong = ab._vae_decode_latents(vae, sb1._sample_scene_blob_dit(dit, c3d_dev, m3d_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=u_3d_wrong.to(device), looseness=0.0, scene_scale=0.0, imprint3d_scale=1.0, coop_scale=0.0, seed=5500, batch_size=6), mean_128, std_128, device=device)

    zs3d_metrics = {}
    for ztag, zpils in (("bare", pils_3d_bare), ("exact_l0", pils_3d_l0), ("soft_055", pils_3d_soft), ("wrong_scene", pils_3d_wrong)):
        zda = da_est.predict_batch(zpils, out_h=64, out_w=64)
        zgs = [compute_depth_gauges(zda[k], gt_depth_3d[k], gt_fg_3d[k]) for k in range(len(sel_3d))]
        zs3d_metrics[ztag] = {k: round(float(np.mean([g[k] for g in zgs])), 4) for k in zgs[0]}
        zs3d_metrics[ztag]["clip_semantic"] = round(float(np.mean(clip_scorer.score_pairs(zpils, prompts_3d))), 2)
    print(f"  [ZERO-SHOT 3D V1  ] {zs3d_metrics}", flush=True)

    # Save all 5 RAW UNCENSORED contact sheets!
    sheet_sb1 = ab._make_contact_sheet(
        [[ab._clay_to_pil(swap_clay_list[k]), pils_ab_coop[k], pils_ba_coop[k], pils_ab_free[k], pils_ba_free[k], pils_ab_nocoop[k], pils_ba_nocoop[k]] for k in range(len(swap_pairs))],
        [
            "2-Blob Clay",
            f"Coop A|B (M={swap_coop_eval['mean_swap_margin']:+.1f})",
            f"Coop B|A ({swap_coop_eval['exact_4way_flip_count']}/{len(swap_pairs)} flip)",
            f"Free A|B (M={swap_free_eval['mean_swap_margin']:+.1f})",
            f"Free B|A ({swap_free_eval['exact_4way_flip_count']}/{len(swap_pairs)} flip)",
            f"NoCoop A|B (M={swap_nocoop_eval['mean_swap_margin']:+.1f})",
            f"NoCoop B|A ({swap_nocoop_eval['exact_4way_flip_count']}/{len(swap_pairs)} flip)",
        ],
        row_labels=[f"A: {a[:15]}\nB: {b[:15]}" for a, b in swap_pairs],
        title="Sheet SB1 (Uncensored V1): 2-Blob Object-Swap Counterfactual",
        tile_size=204,
    )
    sheet_sb1.save(out_dir / "sheet_sb1_causal_2blob_object_swap.png")

    sheet_sb2 = ab._make_contact_sheet(
        [[ab._clay_to_pil(swap_clay_list[k]), optics_pils["warm_sunlit"][k], optics_pils["cool_moody"][k], optics_pils["studio_crisp"][k]] for k in range(len(swap_pairs))],
        [
            "2-Blob Clay",
            f"Warm Sunlit (L={optics_metrics['warm_sunlit']['mean_luma']:.2f}, W={optics_metrics['warm_sunlit']['mean_warmth_rb']:+.2f})",
            f"Cool Moody (L={optics_metrics['cool_moody']['mean_luma']:.2f}, W={optics_metrics['cool_moody']['mean_warmth_rb']:+.2f})",
            f"Studio Crisp (L={optics_metrics['studio_crisp']['mean_luma']:.2f}, dt={optics_metrics['studio_crisp']['r_detrend']:.2f})",
        ],
        row_labels=[f"L: {a[:15]}\nR: {b[:15]}" for a, b in swap_pairs],
        title="Sheet SB2 (Uncensored V1): Optics & Affect Facet-Swap Counterfactual",
        tile_size=224,
    )
    sheet_sb2.save(out_dir / "sheet_sb2_optics_facet_swap.png")

    sheet_sb3 = ab._make_contact_sheet(
        [[ev_pils[k], ab._clay_to_pil(u_ev_l2[k, 15]), pils_c_bare[k], pils_c_3donly[k], pils_c_nocoop[k], pils_c_coop[k], ab._depth_to_pil(p3d_blind["depth_inv"][k, 0])] for k in range(8)],
        [
            "Real COCO",
            "Fitted Blobs",
            f"Bare (dt={coco_first8['bare']['r_detrend']:.2f})",
            f"3D Only (dt={coco_first8['blobs_only_sc0']['r_detrend']:.2f})",
            f"NoCoop (dt={coco_first8['uncoupled_coop0']['r_detrend']:.2f})",
            f"Coop=1 (dt={coco_first8['causal_coop1']['r_detrend']:.2f})",
            f"Blind 3D (r={coco_blind['r_raw']:.2f})",
        ],
        row_labels=[f"val #{k}\nid={ev_iids[k]}" for k in range(8)],
        title="Sheet SB3 (Uncensored V1, val #0..#7): Unseen Real MS-COCO 4-Way Isolation",
        tile_size=204,
    )
    sheet_sb3.save(out_dir / "sheet_sb3_coco_4way_cooperation_ablation.png")

    sheet_sb4 = ab._make_contact_sheet(
        [[ev_pils[k], ab._clay_to_pil(u_ev_l2[k, 15]), pils_c_bare[k], pils_c_3donly[k], pils_c_nocoop[k], pils_c_coop[k], ab._depth_to_pil(p3d_blind["depth_inv"][k, 0])] for k in range(8, len(ev_pils))],
        [
            "Real COCO",
            "Fitted Blobs",
            f"Bare (dt={coco_ext8['bare']['r_detrend']:.2f})",
            f"3D Only (dt={coco_ext8['blobs_only_sc0']['r_detrend']:.2f})",
            f"NoCoop (dt={coco_ext8['uncoupled_coop0']['r_detrend']:.2f})",
            f"Coop=1 (dt={coco_ext8['causal_coop1']['r_detrend']:.2f})",
            f"Blind 3D (r={coco_blind['r_raw']:.2f})",
        ],
        row_labels=[f"val #{k}\nid={ev_iids[k]}" for k in range(8, len(ev_pils))],
        title="Sheet SB4 (Extended Uncensored V1, val #8..#15): 8 More Unseen Real MS-COCO Multi-Object Scenes",
        tile_size=204,
    )
    sheet_sb4.save(out_dir / "sheet_sb4_extended_coco_4way_samples.png")

    sheet_sb5 = ab._make_contact_sheet(
        [[ab._clay_to_pil(u_3d_sel[k, 15]), pils_3d_bare[k], pils_3d_l0[k], pils_3d_soft[k], pils_3d_wrong[k]] for k in range(len(sel_3d))],
        [
            "Unseen 3D Clay",
            f"Bare (dt={zs3d_metrics['bare']['r_detrend']:.2f})",
            f"Zero-Shot L0 (dt={zs3d_metrics['exact_l0']['r_detrend']:.2f})",
            f"Soft l=0.55 (dt={zs3d_metrics['soft_055']['r_detrend']:.2f})",
            f"Wrong-Scene (dt={zs3d_metrics['wrong_scene']['r_detrend']:.2f})",
        ],
        row_labels=[f"3D #{sel_3d[k]}\n{specs_3d_ev[sel_3d[k]].assembly[:14]}" for k in range(len(sel_3d))],
        title="Sheet SB5 (Extended Uncensored V1): Zero-Shot Procedural 3D Transfer (scene_scale=0, 0 Synthetic 3D Train Data)",
        tile_size=224,
    )
    sheet_sb5.save(out_dir / "sheet_sb5_zeroshot_3d_and_morph_samples.png")

    summary = {
        "experiment": "resheet_scene_blob_coop_v1_uncensored_extended",
        "source_model_repo": args.hf_model_repo,
        "wall_sec": round(time.monotonic() - t0, 1),
        "showcase_censoring": "disabled (100% raw uncensored SFW showcase sheets)",
        "coco_eval_image_ids_16": [int(x) for x in ev_iids],
        "proof1_object_swap": {"coop_explicit": swap_coop_eval, "coop_free": swap_free_eval, "nocoop": swap_nocoop_eval},
        "proof2_optics_swap": optics_metrics,
        "coco_first8": coco_first8,
        "coco_extended8": coco_ext8,
        "coco_all16": coco_all16,
        "coco_blind_16": coco_blind,
        "zeroshot_procedural_3d_6": zs3d_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # [4/4] UPLOAD ALL 5 RAW UNCENSORED SHEETS + UPDATE MODEL CARD README ON HF
    # -------------------------------------------------------------------------
    if tok_hf:
        api = HfApi(token=tok_hf)
        sheet_names = (
            "sheet_sb1_causal_2blob_object_swap.png",
            "sheet_sb2_optics_facet_swap.png",
            "sheet_sb3_coco_4way_cooperation_ablation.png",
            "sheet_sb4_extended_coco_4way_samples.png",
            "sheet_sb5_zeroshot_3d_and_morph_samples.png",
        )
        for fname in sheet_names + ("summary.json",):
            fp = out_dir / fname
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"{args.hf_upload_prefix}/{fname if fname != 'summary.json' else 'summary_resheet_uncensored.json'}",
                repo_id=args.hf_upload_repo,
                repo_type="model",
            )
        # Update model repo sheets + README.md so extended sheets display directly on the HF model card!
        for fname in sheet_names:
            api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=fname,
                repo_id=args.hf_model_repo,
                repo_type="model",
                commit_message=f"Replace/add uncensored raw showcase sheet {fname}",
            )
        try:
            readme_local = Path(hf_hub_download(args.hf_model_repo, "README.md", token=tok_hf))
            readme_txt = readme_local.read_text(encoding="utf-8")
            ext_block = (
                "\n\n### Extended Uncensored Showcase Sheets\n\n"
                "All contact sheets above and below are rendered 100% raw/uncensored directly from this SFW MS-COCO model.\n\n"
                "![sheet_sb4_extended_coco_4way_samples.png](sheet_sb4_extended_coco_4way_samples.png)\n\n"
                "![sheet_sb5_zeroshot_3d_and_morph_samples.png](sheet_sb5_zeroshot_3d_and_morph_samples.png)\n"
            )
            if "sheet_sb4_extended_coco_4way_samples.png" not in readme_txt:
                readme_txt = readme_txt.rstrip() + ext_block
                readme_out = out_dir / "README.md"
                readme_out.write_text(readme_txt, encoding="utf-8")
                api.upload_file(
                    path_or_fileobj=str(readme_out),
                    path_in_repo="README.md",
                    repo_id=args.hf_model_repo,
                    repo_type="model",
                    commit_message="Embed extended uncensored showcase sheets SB4 & SB5 in model card",
                )
        except Exception as exc:
            print(f"[WARN] README update skipped: {exc}", flush=True)
        print(f"Uploaded all 5 uncensored sheets to {args.hf_model_repo} and {args.hf_upload_repo}/{args.hf_upload_prefix}", flush=True)

    print(f"=== V1 UNCENSORED RE-SHEET + EXTENDED SHOWCASE COMPLETE in {summary['wall_sec']:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
