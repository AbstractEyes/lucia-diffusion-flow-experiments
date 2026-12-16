#!/usr/bin/env python3
"""Single-Card A100 Crucible: Causal Scene-Control <-> 3D Blob Cooperation (`ZeroBornSceneBlobBridge`).

Proves permanent cooperation between `LuciaSceneDocumentEncoder` + `ZeroBornSceneConditioningBlock` +
`AnimaCondBridge._ZeroBornSceneSolidifier` AND `CoreImprint3D` inside `UnifiedFlowDiT` (`C007`, zero LoRA),
trained cleanly on pure real MS-COCO 2017 multi-object photographs + analytical Level-2 3D primitive blobs
(ZERO Qwen synthetic teacher renders -> clean MS-COCO / Apache-2.0 code provenance!).

Three Killer Causal Proofs:
  1. Sheet SB1 — 2-Blob Object-Swap Counterfactual (`6` pairs):
     Identical 2-blob 3D canvas + identical noise seed + NEUTRAL plain-text `cond` ("two objects side by side")
     with swapped per-blob `ENTITY` assignments (`Blob 1 = A, Blob 2 = B` vs `Blob 1 = B, Blob 2 = A`),
     measured via Left/Right Crop CLIP Swap Contrast Margin at `coop_scale=1.0` vs `coop_scale=0.0`!
  2. Sheet SB2 — Optics & Atmosphere Facet-Swap Counterfactual (`6` scenes):
     Identical 2-blob 3D canvas + identical `ENTITY` slots + identical noise seed, swapping ONLY `OPTICS`/`AFFECT`
     (warm golden sunlight vs cool twilight shadow vs crisp studio light), measuring 3D lock (`r_detrend`) +
     lighting/warmth flip!
  3. Sheet SB3 — Unseen Real MS-COCO `val2017` 4-Way Isolation Ablation:
     `Bare` vs `3D Blobs Only (scene=0)` vs `Scene+3D Uncoupled (coop=0)` vs `Causal Scene+3D Coop (coop=1)`
     + Blind RGB 3D Spine accuracy on unseen COCO!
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    CoreImprint3DConfig,
    LuciaSceneDocumentEncoderConfig,
    PostHocEMA,
    SceneBlobBridgeConfig,
    UnifiedFlowDiT,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    export_hf_automodel,
    upload_hf_automodel,
)
from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    FACET_TO_ID,
    PROVENANCE_TO_ID,
    ROLE_TO_ID,
)
from lucia_flow_exp.imprint_3d.blob_undertone import (  # noqa: E402
    extract_undertone_from_real_image,
)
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
    rasterize_coco_segmentation,
)
from lucia_flow_exp.imprint_3d.scene3d import ID_FIRST_BLOB  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import run_gate_and_apache_feeler as gf  # noqa: E402


MAX_CLUSTERS = 6
MAX_SECTIONS = 10  # up to 6 per-blob ENTITY sections + 1 LAYOUT + 1 OPTICS + 1 AFFECT + 1 VERIFY
NUM_FACETS = 5


@dataclass
class SceneDocSpec:
    """Compact symbolic scene document aligned 1-to-1 with 3D blob clusters."""

    texts: List[str]            # length <= MAX_SECTIONS
    role_ids: List[int]
    facet_ids: List[int]
    prov_ids: List[int]
    blob_slot_owner: List[int]  # 1..MAX_CLUSTERS if section belongs to a specific blob, 0 if global/background


def _describe_photo_optics_and_affect(pil: Image.Image) -> Tuple[str, str]:
    """Derive deterministic, photo-grounded OPTICS (light/colour) & AFFECT (mood) lines directly from RGB stats."""
    arr = np.asarray(pil.resize((64, 64)), dtype=np.float32) / 255.0
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    mean_l = float(luma.mean())
    std_l = float(luma.std())
    warmth = float((arr[..., 0] - arr[..., 2]).mean())
    sat = float((arr.max(axis=-1) - arr.min(axis=-1)).mean())

    if mean_l < 0.32:
        bright = "dim moody shadowed low-key lighting"
    elif mean_l > 0.64:
        bright = "bright high-key airy daylight illumination"
    else:
        bright = "balanced natural mid-tone lighting"

    if warmth > 0.08:
        temp = "warm golden amber color cast"
    elif warmth < -0.05:
        temp = "cool blue twilight color tone"
    else:
        temp = "neutral natural white balance"

    if sat > 0.28:
        chroma = "vivid saturated colors"
    elif sat < 0.14:
        chroma = "muted desaturated tones"
    else:
        chroma = "natural everyday color palette"

    contrast = "crisp deep shadows" if std_l > 0.26 else "soft gentle tonal contrast"
    optics = f"{bright}, {temp}, {chroma}, {contrast}"

    if mean_l < 0.34 and std_l > 0.22:
        affect = "dramatic intimate shadowed atmosphere, quiet focus"
    elif warmth > 0.08 and mean_l >= 0.45:
        affect = "warm inviting sunlit everyday atmosphere"
    elif warmth < -0.04:
        affect = "calm cool tranquil ambient mood"
    elif sat > 0.28:
        affect = "lively vibrant candid documentary mood"
    else:
        affect = "clean natural realistic photographic atmosphere"
    return optics, affect


def _spatial_phrase(cx: float, cy: float, depth_base: float, area_frac: float) -> Tuple[str, str, str, str]:
    horiz = "left" if cx < -0.18 else ("right" if cx > 0.18 else "center")
    vert = "upper" if cy < -0.22 else ("lower" if cy > 0.22 else "middle")
    depth_t = "foreground" if depth_base > 0.56 else ("midground" if depth_base > 0.34 else "background")
    size_t = "large" if area_frac > 0.14 else ("medium" if area_frac > 0.05 else "small")
    return horiz, vert, depth_t, size_t


def _build_scene_doc_for_blobs(
    blob_entries: Sequence[Tuple[int, str, float, float, float, float]],
    *,
    optics_text: str,
    affect_text: str,
    caption_text: str,
) -> SceneDocSpec:
    """Build a Lucia SceneDocSpec aligned 1-to-1 with surviving 3D blob cluster IDs.

    `blob_entries`: list of `(cluster_id [1..MAX_CLUSTERS], entity_label, cx, cy, depth_base, area_frac)`.
    """
    texts: List[str] = []
    role_ids: List[int] = []
    facet_ids: List[int] = []
    prov_ids: List[int] = []
    owners: List[int] = []

    layout_parts: List[str] = []
    for cid, label, cx, cy, d_base, a_frac in blob_entries[:MAX_CLUSTERS]:
        horiz, vert, depth_t, size_t = _spatial_phrase(cx, cy, d_base, a_frac)
        texts.append(f"object {cid}: {size_t} {label} on the {vert} {horiz} in the {depth_t}")
        role_ids.append(ROLE_TO_ID["name"])
        facet_ids.append(FACET_TO_ID["entity"])
        prov_ids.append(PROVENANCE_TO_ID["record"])
        owners.append(int(cid))
        layout_parts.append(f"{label} on the {horiz} ({depth_t})")

    layout_txt = "; ".join(layout_parts) if layout_parts else "open background environment"
    # Global LAYOUT, OPTICS, AFFECT, VERIFY sections (owner=0)
    for role_nm, fac_nm, prov_nm, txt in (
        ("place", "layout", "record", layout_txt),
        ("light", "optics", "thought", optics_text),
        ("mood", "affect", "thought", affect_text),
        ("caption", "verify", "record", caption_text),
    ):
        if len(texts) < MAX_SECTIONS:
            texts.append(txt)
            role_ids.append(ROLE_TO_ID[role_nm])
            facet_ids.append(FACET_TO_ID[fac_nm])
            prov_ids.append(PROVENANCE_TO_ID[prov_nm])
            owners.append(0)

    return SceneDocSpec(
        texts=texts,
        role_ids=role_ids,
        facet_ids=facet_ids,
        prov_ids=prov_ids,
        blob_slot_owner=owners,
    )


def _pack_scene_docs_tensors(
    docs: Sequence[SceneDocSpec],
    text_to_vec: Dict[str, torch.Tensor],
    emb_dim: int,
) -> Dict[str, torch.Tensor]:
    """Pack a list of SceneDocSpec into padded CPU tensors + exact `[N, MAX_CLUSTERS+1, 5+MAX_SECTIONS]` assign mask."""
    N = len(docs)
    S = MAX_SECTIONS
    K1 = MAX_CLUSTERS + 1
    M = NUM_FACETS + S

    sec_embs = torch.zeros((N, S, emb_dim), dtype=torch.bfloat16)
    role_ids = torch.zeros((N, S), dtype=torch.long)
    facet_ids = torch.zeros((N, S), dtype=torch.long)
    prov_ids = torch.zeros((N, S), dtype=torch.long)
    valid_mask = torch.zeros((N, S), dtype=torch.bool)
    assign_mask = torch.zeros((N, K1, M), dtype=torch.bool)

    for i, doc in enumerate(docs):
        # Background slot 0 always sees LAYOUT(1), OPTICS(2), AFFECT(3), VERIFY(4) facet tokens
        assign_mask[i, 0, 1:5] = True
        # Foreground slots 1..K see ENTITY(0), LAYOUT(1), OPTICS(2), AFFECT(3) facet tokens
        assign_mask[i, 1:, 0:4] = True

        for j in range(min(S, len(doc.texts))):
            sec_embs[i, j] = text_to_vec[doc.texts[j]]
            role_ids[i, j] = int(doc.role_ids[j])
            facet_ids[i, j] = int(doc.facet_ids[j])
            prov_ids[i, j] = int(doc.prov_ids[j])
            valid_mask[i, j] = True

            tok_pos = NUM_FACETS + j
            owner = int(doc.blob_slot_owner[j])
            if owner > 0 and owner <= MAX_CLUSTERS:
                # Surgical 1-to-1 causal binding: ONLY Blob `owner` reads this ENTITY section!
                assign_mask[i, owner, tok_pos] = True
            else:
                # Global section (LAYOUT, OPTICS, AFFECT, VERIFY): background reads all; foreground reads LAYOUT/OPTICS/AFFECT
                assign_mask[i, 0, tok_pos] = True
                if doc.facet_ids[j] in (FACET_TO_ID["layout"], FACET_TO_ID["optics"], FACET_TO_ID["affect"]):
                    assign_mask[i, 1:, tok_pos] = True

    return {
        "sec_embs": sec_embs,
        "role_ids": role_ids,
        "facet_ids": facet_ids,
        "prov_ids": prov_ids,
        "valid_mask": valid_mask,
        "assign_mask": assign_mask,
    }


def _stream_coco_with_labeled_instances(
    coco_root: Path,
    split: str,
    n_samples: int,
    *,
    resolution: int = 512,
    seed: int = 2026,
    prefer_multi_object: bool = True,
) -> Tuple[List[Image.Image], List[str], List[int], List[List[Tuple[np.ndarray, str]]]]:
    """Stream real MS-COCO photos + captions + `(mask_64x64, category_name)` tuples (prioritizing multi-object scenes!)."""
    caps_json = ab._read_coco_json(coco_root, f"captions_{split}.json")
    inst_json = ab._read_coco_json(coco_root, f"instances_{split}.json")

    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in inst_json.get("categories", [])}
    id_to_file: Dict[int, Tuple[str, int, int]] = {
        int(im["id"]): (str(im["file_name"]), int(im["height"]), int(im["width"]))
        for im in caps_json["images"]
    }
    id_to_cap: Dict[int, str] = {}
    for ann in caps_json["annotations"]:
        iid = int(ann["image_id"])
        cap = str(ann["caption"]).strip()
        if iid not in id_to_cap or len(cap) > len(id_to_cap[iid]):
            id_to_cap[iid] = cap

    id_to_inst: Dict[int, List[Tuple[Any, str]]] = {}
    for ann in inst_json["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        iid = int(ann["image_id"])
        seg = ann.get("segmentation")
        cid = int(ann.get("category_id", -1))
        cname = cat_id_to_name.get(cid, "object")
        if seg:
            id_to_inst.setdefault(iid, []).append((seg, cname))

    # Prioritize multi-object scenes (distinct categories >= 2 first!) so Scene <-> Blob binding trains on rich pairs
    multi_diff: List[int] = []
    multi_same: List[int] = []
    single_obj: List[int] = []
    for iid in id_to_file:
        if iid not in id_to_cap:
            continue
        insts = id_to_inst.get(iid, [])
        if not insts:
            continue
        uniq_cats = {c for _, c in insts}
        if len(uniq_cats) >= 2:
            multi_diff.append(iid)
        elif len(insts) >= 2:
            multi_same.append(iid)
        else:
            single_obj.append(iid)

    rng = random.Random(int(seed))
    rng.shuffle(multi_diff)
    rng.shuffle(multi_same)
    rng.shuffle(single_obj)
    ordered = (multi_diff + multi_same + single_obj) if prefer_multi_object else (single_obj + multi_same + multi_diff)

    zip_path = coco_root / f"{split}.zip"
    pils: List[Image.Image] = []
    caps: List[str] = []
    iids: List[int] = []
    labeled_masks: List[List[Tuple[np.ndarray, str]]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for iid in ordered:
            if len(pils) >= n_samples:
                break
            fn, oh, ow = id_to_file[iid]
            try:
                raw = zf.read(f"{split}/{fn}")
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im = ImageOps.fit(im, (resolution, resolution), method=Image.Resampling.BICUBIC)
            except Exception:
                continue
            lm_list: List[Tuple[np.ndarray, str]] = []
            for seg, cname in id_to_inst.get(iid, [])[:14]:
                m64 = rasterize_coco_segmentation(seg, oh, ow, out_h=64, out_w=64)
                if m64 is not None and float(m64.mean()) >= 0.012:
                    lm_list.append((m64, cname))
            if not lm_list:
                continue
            pils.append(im)
            caps.append(id_to_cap[iid])
            iids.append(iid)
            labeled_masks.append(lm_list)
    return pils, caps, iids, labeled_masks


@torch.no_grad()
def _encode_unique_section_texts_lucia2b(
    unique_texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int = 48,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Encode unique short Lucia scene section texts in ONE fast batched Lucia 2B v1.2 pass -> mean-pooled `[2048]`."""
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

    out_map: Dict[str, torch.Tensor] = {}
    texts = list(unique_texts)
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        cleaned = [c if (isinstance(c, str) and c.strip()) else " " for c in chunk]
        enc = tok(cleaned, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            out = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True)
            h = out.hidden_states[-2].float()  # [B, L, 2048]
            # Skip token 0 (causal attention sink) when length > 1!
            w = am.float()
            if w.shape[1] > 1:
                w[:, 0] = torch.where(w.sum(dim=1) > 1.5, torch.zeros_like(w[:, 0]), w[:, 0])
            pooled = (h * w.unsqueeze(-1)).sum(dim=1) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
            pooled_bf16 = pooled.to(torch.bfloat16).cpu()
        for j, txt in enumerate(chunk):
            out_map[txt] = pooled_bf16[j]

    del lm, base, inner, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out_map


def _sample_coop_batch(
    batch_size: int,
    probs_l0_l1_l2_l3: Tuple[float, float, float, float],
    *,
    cond_drop_prob: float,
    assign_drop_prob: float,
    lat_coco: torch.Tensor,
    cond_coco: torch.Tensor,
    cmask_coco: torch.Tensor,
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    u_l0: torch.Tensor,
    u_l2: torch.Tensor,
    cm_l2: torch.Tensor,
    sc_pack: Dict[str, torch.Tensor],
    rng_py: random.Random,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Sample a Scene+Blob cooperation training batch with plain-text `cond` dropout & slot-mask dropout!"""
    p0, p1, p2, p3 = probs_l0_l1_l2_l3
    ncoco = lat_coco.shape[0]
    idx_list = [rng_py.randrange(ncoco) for _ in range(batch_size)]

    xs, cs, cms, u_ins, u_gts, cl_maps, looses, actives = [], [], [], [], [], [], [], []
    sc_embs, sc_roles, sc_facs, sc_provs, sc_valids, sc_assigns = [], [], [], [], [], []

    for j in idx_list:
        xs.append(lat_coco[j])
        u_gt = u_l0[j]
        u_gts.append(u_gt)
        cm_j = cm_l2[j]

        r = rng_py.random()
        if r < p0:
            u_in = u_gt
            loose = 0.0
            active = 1.0
        elif r < p0 + p1:
            sig = rng_py.uniform(2.0, 4.5)
            u_in = coarsen_undertone_to_soft_blob(u_gt, sigma=sig)
            loose = 0.25 + 0.30 * ((sig - 2.0) / 2.5)
            active = 1.0
        elif r < p0 + p1 + p2:
            u_in = u_l2[j]
            loose = rng_py.uniform(0.60, 0.88)
            active = 1.0
        else:
            # Pure text/scene-only dropout row (no 3D blobs -> verifies zero leakage!)
            u_in = u_gt
            loose = 0.0
            active = 0.0

        # Plain-text `cond` dropout (35% when 3D+Scene are active!) forces DiT to read Scene <-> Blob bridge!
        drop_plain = (active > 0.5) and (rng_py.random() < cond_drop_prob)
        if drop_plain:
            cs.append(uncond_emb[0])
            cms.append(uncond_mask[0])
        else:
            cs.append(cond_coco[j])
            cms.append(cmask_coco[j])

        u_ins.append(u_in)
        cl_maps.append(cm_j)
        looses.append(loose)
        actives.append(active)

        sc_embs.append(sc_pack["sec_embs"][j])
        sc_roles.append(sc_pack["role_ids"][j])
        sc_facs.append(sc_pack["facet_ids"][j])
        sc_provs.append(sc_pack["prov_ids"][j])
        sc_valids.append(sc_pack["valid_mask"][j])
        # 50% explicit causal assignment mask vs 50% full learned free cross-attention!
        if rng_py.random() < assign_drop_prob:
            sc_assigns.append(torch.ones_like(sc_pack["assign_mask"][j]))
        else:
            sc_assigns.append(sc_pack["assign_mask"][j])

    return {
        "x0": torch.stack(xs, dim=0).to(device=device, dtype=torch.float32),
        "cond": torch.stack(cs, dim=0).to(device=device, dtype=torch.bfloat16),
        "cmask": torch.stack(cms, dim=0).to(device=device),
        "u_in": torch.stack(u_ins, dim=0).to(device=device, dtype=torch.float32),
        "u_gt": torch.stack(u_gts, dim=0).to(device=device, dtype=torch.float32),
        "cm": torch.stack(cl_maps, dim=0).to(device=device, dtype=torch.long),
        "looseness": torch.tensor(looses, device=device, dtype=torch.float32),
        "active_mask": torch.tensor(actives, device=device, dtype=torch.float32),
        "sc_embs": torch.stack(sc_embs, dim=0).to(device=device, dtype=torch.float32),
        "sc_roles": torch.stack(sc_roles, dim=0).to(device=device),
        "sc_facs": torch.stack(sc_facs, dim=0).to(device=device),
        "sc_provs": torch.stack(sc_provs, dim=0).to(device=device),
        "sc_valids": torch.stack(sc_valids, dim=0).to(device=device),
        "sc_assigns": torch.stack(sc_assigns, dim=0).to(device=device),
    }


def _train_coop_loop(
    dit: UnifiedFlowDiT,
    opt: ab.DifferentialMuonAdamOptimizer,
    *,
    steps: int,
    batch_size: int,
    phase_name: str,
    probs_fn,
    cond_drop_prob: float,
    assign_drop_prob: float,
    w_3d: float,
    lat_coco: torch.Tensor,
    cond_coco: torch.Tensor,
    cmask_coco: torch.Tensor,
    uncond_emb: torch.Tensor,
    uncond_mask: torch.Tensor,
    u_l0: torch.Tensor,
    u_l2: torch.Tensor,
    cm_l2: torch.Tensor,
    sc_pack: Dict[str, torch.Tensor],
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
    g_t = torch.Generator(device=device).manual_seed(int(seed) + 19)
    flow_hist, l3d_hist = [], []
    t0 = time.monotonic()

    for step in range(int(steps)):
        lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=min(75, max(25, steps // 10)), min_ratio=0.08)
        opt.set_lr_scale(lr_mult)
        batch = _sample_coop_batch(
            batch_size,
            probs_fn(step, steps),
            cond_drop_prob=cond_drop_prob,
            assign_drop_prob=assign_drop_prob,
            lat_coco=lat_coco,
            cond_coco=cond_coco,
            cmask_coco=cmask_coco,
            uncond_emb=uncond_emb,
            uncond_mask=uncond_mask,
            u_l0=u_l0,
            u_l2=u_l2,
            cm_l2=cm_l2,
            sc_pack=sc_pack,
            rng_py=rng_py,
            device=device,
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
            sc_enc = dit.encode_scene_bundle(
                batch["sc_embs"], batch["sc_roles"], batch["sc_facs"], batch["sc_provs"], batch["sc_valids"]
            )
            v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                x_tok,
                t,
                gh,
                gw,
                cond=batch["cond"],
                cond_valid_mask=batch["cmask"],
                scene_cond=sc_enc.scene_tokens,
                scene_valid_mask=sc_enc.scene_mask,
                scene_global=sc_enc.scene_global,
                scene_scale=1.0,
                imprint3d_undertone=batch["u_in"],
                imprint3d_looseness=batch["looseness"],
                imprint3d_active_mask=batch["active_mask"],
                imprint3d_token_cluster_map=batch["cm"],
                scene_blob_assign_mask=batch["sc_assigns"],
                scene_blob_coop_scale=1.0,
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
            s2b_w = float(dit.scene_blob_bridge.s2b_out_proj.weight.detach().float().norm().item())
            b2s_w = float(dit.scene_blob_bridge.b2s_out_proj.weight.detach().float().norm().item())
            i3d_w = float(dit.imprint3d_injectors["early"].out_proj.weight.detach().float().norm().item())
            print(
                f"  [{phase_name} step {step+1:4d}/{steps}] flow={np.mean(flow_hist[-32:]):.4f} | "
                f"l3d={np.mean(l3d_hist[-32:]):.4f} | ||s2b||={s2b_w:.3f} ||b2s||={b2s_w:.3f} ||i3d_e||={i3d_w:.3f} "
                f"({time.monotonic()-t0:.0f}s)",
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
        "s2b_out_norm": round(float(dit.scene_blob_bridge.s2b_out_proj.weight.detach().float().norm().item()), 4),
        "b2s_out_norm": round(float(dit.scene_blob_bridge.b2s_out_proj.weight.detach().float().norm().item()), 4),
    }, phema


@torch.no_grad()
def _sample_scene_blob_dit(
    dit: UnifiedFlowDiT,
    cond: torch.Tensor,
    cond_mask: torch.Tensor,
    uncond: torch.Tensor,
    uncond_mask: torch.Tensor,
    *,
    sc_pack: Optional[Dict[str, torch.Tensor]] = None,
    undertone: Optional[torch.Tensor] = None,
    cluster_map: Optional[torch.Tensor] = None,
    looseness: float = 0.72,
    scene_scale: float = 1.0,
    imprint3d_scale: float = 1.0,
    coop_scale: float = 1.0,
    use_assign_mask: bool = True,
    steps: int = 28,
    cfg: float = 5.0,
    shift: float = 2.5,
    seed: int = 7700,
    batch_size: int = 6,
) -> torch.Tensor:
    """28-step Midpoint ODE sampler for joint Scene + 3D Blob + Cooperation evaluation."""
    device = cond.device
    N = cond.shape[0]
    u_lin = torch.linspace(0.0, 1.0, int(steps) + 1, device=device, dtype=torch.float32)
    ts = 1.0 - u_lin
    ts = (float(shift) * ts) / (1.0 + (float(shift) - 1.0) * ts)

    # Pre-encode scene documents once per sample batch
    sc_tok_all = sc_mask_all = sc_glob_all = sc_assign_all = None
    if sc_pack is not None and float(scene_scale) != 0.0:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc = dit.encode_scene_bundle(
                sc_pack["sec_embs"].to(device=device, dtype=torch.float32),
                sc_pack["role_ids"].to(device=device),
                sc_pack["facet_ids"].to(device=device),
                sc_pack["prov_ids"].to(device=device),
                sc_pack["valid_mask"].to(device=device),
            )
        sc_tok_all = enc.scene_tokens
        sc_mask_all = enc.scene_mask
        sc_glob_all = enc.scene_global
        if use_assign_mask and "assign_mask" in sc_pack:
            sc_assign_all = sc_pack["assign_mask"].to(device=device)

    outs: List[torch.Tensor] = []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        B = end - start
        cb, cm = cond[start:end], cond_mask[start:end]
        ub = undertone[start:end] if (undertone is not None and float(imprint3d_scale) != 0.0) else None
        clb = cluster_map[start:end] if (cluster_map is not None and ub is not None) else None
        st_b = sc_tok_all[start:end] if sc_tok_all is not None else None
        sm_b = sc_mask_all[start:end] if sc_mask_all is not None else None
        sg_b = sc_glob_all[start:end] if sc_glob_all is not None else None
        sa_b = sc_assign_all[start:end] if sc_assign_all is not None else None
        uc, um = uncond.expand(B, -1, -1), uncond_mask.expand(B, -1)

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
                    cond=cb, cond_valid_mask=cm, find_enabled=False,
                    scene_cond=st_b, scene_valid_mask=sm_b, scene_global=sg_b,
                    scene_scale=float(scene_scale),
                    imprint3d_undertone=ub,
                    imprint3d_looseness=float(looseness),
                    imprint3d_scale=float(imprint3d_scale),
                    imprint3d_token_cluster_map=clb,
                    scene_blob_assign_mask=sa_b,
                    scene_blob_coop_scale=float(coop_scale),
                )
                vc = _unpatchify_4d(vc_tok.float(), gh, gw, channels=32, patch_size=2)
                vu_tok, _ = dit(
                    x_tok, tb, gh, gw,
                    cond=uc, cond_valid_mask=um, find_enabled=False,
                    scene_cond=None, scene_scale=0.0,
                    imprint3d_undertone=None, imprint3d_scale=0.0,
                    scene_blob_coop_scale=0.0,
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


def _crop_lr(pil: Image.Image) -> Tuple[Image.Image, Image.Image]:
    w, h = pil.size
    return pil.crop((0, 0, w // 2, h)), pil.crop((w // 2, 0, w, h))


def _eval_swap_counterfactual(
    clip_scorer: gf.ClipScorer,
    pils_ab: Sequence[Image.Image],
    pils_ba: Sequence[Image.Image],
    pairs: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """Measure Left/Right Crop CLIP Double-Swap Contrast Margin & Exact Swap Flip Accuracy."""
    margins: List[float] = []
    exact_flips = 0
    per_pair: List[Dict[str, Any]] = []
    for k, (obj_a, obj_b) in enumerate(pairs):
        l_ab, r_ab = _crop_lr(pils_ab[k])
        l_ba, r_ba = _crop_lr(pils_ba[k])
        # Evaluate all 8 (crop, prompt) pairings in one crisp batch
        scores = clip_scorer.score_pairs(
            [l_ab, l_ab, r_ab, r_ab, l_ba, l_ba, r_ba, r_ba],
            [obj_a, obj_b, obj_b, obj_a, obj_b, obj_a, obj_a, obj_b],
        )
        m_ab_l = scores[0] - scores[1]  # left should prefer A over B
        m_ab_r = scores[2] - scores[3]  # right should prefer B over A
        m_ba_l = scores[4] - scores[5]  # after swap, left should prefer B over A!
        m_ba_r = scores[6] - scores[7]  # after swap, right should prefer A over B!
        margin = 0.25 * (m_ab_l + m_ab_r + m_ba_l + m_ba_r)
        # Double-swap flip: left flipped from A->B AND right flipped from B->A!
        flipped = (m_ab_l > 0.0 and m_ab_r > 0.0 and m_ba_l > 0.0 and m_ba_r > 0.0)
        margins.append(margin)
        if flipped:
            exact_flips += 1
        per_pair.append(
            {
                "pair": f"{obj_a} <-> {obj_b}",
                "ab_left_margin": round(m_ab_l, 2),
                "ab_right_margin": round(m_ab_r, 2),
                "ba_left_margin": round(m_ba_l, 2),
                "ba_right_margin": round(m_ba_r, 2),
                "mean_swap_margin": round(margin, 2),
                "exact_4way_flip": bool(flipped),
            }
        )
    return {
        "mean_swap_margin": round(float(np.mean(margins)), 2),
        "exact_4way_flip_count": int(exact_flips),
        "total_pairs": len(pairs),
        "exact_4way_flip_rate": round(float(exact_flips) / max(1, len(pairs)), 4),
        "per_pair": per_pair,
    }


def _photo_luma_and_warmth(pil: Image.Image) -> Tuple[float, float]:
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    luma = float((0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).mean())
    warmth = float((arr[..., 0] - arr[..., 2]).mean())
    return luma, warmth


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/scene_blob_coop_out")
    ap.add_argument("--coco-root", default="/workspace/datasets/coco2017")
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/lucia-diffusion-flow-loras")
    ap.add_argument("--hf-upload-prefix", default="scene_blob_coop_crucible_v1")
    ap.add_argument("--hf-model-repo", default="AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v1")
    ap.add_argument("--n-coco-train", type=int, default=2000)
    ap.add_argument("--n-coco-eval", type=int, default=16)
    ap.add_argument("--stage-a-steps", type=int, default=750)
    ap.add_argument("--stage-b-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--taper-lo-base", type=float, default=0.05)
    ap.add_argument("--taper-lo-slope", type=float, default=0.72)
    ap.add_argument("--taper-hi-base", type=float, default=0.20)
    ap.add_argument("--taper-hi-slope", type=float, default=0.76)
    ap.add_argument("--eval-looseness", type=float, default=0.75)
    ap.add_argument("--soften-eval-blobs", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    t_all0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tok_hf = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    # -------------------------------------------------------------------------
    # [1/6] LOAD MULTI-OBJECT REAL MS-COCO PHOTOS + FIT LABELED 3D BLOBS + BUILD LUCIA SCENE DOCS
    # -------------------------------------------------------------------------
    print("=== [1/6] LOADING 2,000 MULTI-OBJECT REAL MS-COCO PHOTOS + FITTING LABELED 3D PRIMITIVES ===", flush=True)
    coco_root = Path(args.coco_root)
    tr_pils, tr_caps, tr_iids, tr_lmasks = _stream_coco_with_labeled_instances(
        coco_root, "train2017", args.n_coco_train, resolution=args.resolution, seed=2026, prefer_multi_object=True
    )
    ev_pils, ev_caps, ev_iids, ev_lmasks = _stream_coco_with_labeled_instances(
        coco_root, "val2017", args.n_coco_eval, resolution=args.resolution, seed=9090, prefer_multi_object=True
    )
    print(f"Loaded {len(tr_pils)} multi-object COCO train | {len(ev_pils)} COCO val", flush=True)

    da_est = ab.DepthAnythingEstimator(device=device)
    tr_depths = da_est.predict_batch(tr_pils, out_h=64, out_w=64, batch_size=32)
    ev_depths = da_est.predict_batch(ev_pils, out_h=64, out_w=64, batch_size=16)

    def _build_coco_blob_docs(
        pils: Sequence[Image.Image],
        caps: Sequence[str],
        depths: torch.Tensor,
        lmasks: Sequence[Sequence[Tuple[np.ndarray, str]]],
        policy: str,
        seed_base: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[SceneDocSpec], List[np.ndarray]]:
        u0_list, u2_list, cm2_list, doc_list, fg_list = [], [], [], [], []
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

            # Map each surviving cluster ID -> exact original COCO category name via `source_object_id -> source_idx`!
            oid_to_pr = {ID_FIRST_BLOB + (pr.rank_id - 1): pr for pr in fitted}
            blob_entries: List[Tuple[int, str, float, float, float, float]] = []
            for cl in bu2.surviving_clusters:
                pr = oid_to_pr.get(int(cl.source_object_id))
                if pr is None:
                    continue
                cname = cats_i[pr.source_idx] if (0 <= pr.source_idx < len(cats_i)) else "foreground object"
                blob_entries.append((int(cl.rank_id), cname, pr.center_xy[0], pr.center_xy[1], pr.depth_base, pr.area_frac))

            opt_txt, aff_txt = _describe_photo_optics_and_affect(pils[i])
            doc_list.append(_build_scene_doc_for_blobs(blob_entries, optics_text=opt_txt, affect_text=aff_txt, caption_text=caps[i]))
        return (
            torch.stack(u0_list, dim=0),
            torch.stack(u2_list, dim=0),
            torch.stack(cm2_list, dim=0),
            doc_list,
            fg_list,
        )

    u_tr_l0, u_tr_l2, cm_tr_l2, docs_tr, _ = _build_coco_blob_docs(tr_pils, tr_caps, tr_depths, tr_lmasks, "random", 10000)
    u_ev_l0, u_ev_l2, cm_ev_l2, docs_ev, fg_ev = _build_coco_blob_docs(ev_pils, ev_caps, ev_depths, ev_lmasks, "aspect_heuristic", 20000)
    n_multi = sum(1 for d in docs_tr if sum(1 for o in d.blob_slot_owner if o > 0) >= 2)
    print(f"Built {len(docs_tr)} SceneDocs ({n_multi}/{len(docs_tr)} with >= 2 causally bound 3D blobs!)", flush=True)

    # -------------------------------------------------------------------------
    # [2/6] DEFINE 2-BLOB OBJECT-SWAP & OPTICS-SWAP COUNTERFACTUAL SUITES + ENCODE ALL EMBEDDINGS
    # -------------------------------------------------------------------------
    swap_pairs: List[Tuple[str, str]] = [
        ("glossy red apple", "ornate vintage brass teapot"),
        ("fluffy orange tabby cat", "emerald ceramic flower vase"),
        ("brown plush teddy bear", "tall cobalt blue glass bottle"),
        ("rustic wooden dining chair", "lush green potted fern plant"),
        ("classic leather backpack", "white porcelain coffee mug"),
        ("golden retriever dog", "bright red metal fire hydrant"),
    ]
    neutral_swap_prompt = "A clean natural photograph of two distinct objects resting side by side on a surface"
    ab.assert_safe_prompt(neutral_swap_prompt, context="neutral_swap")

    # Build 6 clean side-by-side 2-blob 3D canvases (Cluster 1 = LEFT, Cluster 2 = RIGHT)
    swap_u_list, swap_cm_list, swap_clay_list = [], [], []
    docs_swap_ab, docs_swap_ba = [], []
    for idx, (obj_a, obj_b) in enumerate(swap_pairs):
        ab.assert_safe_prompt(f"{obj_a} and {obj_b}", context=f"swap_{idx}")
        shp_l = ("ellipsoid", "ellipsoid", "capsule", "box", "box", "capsule")[idx]
        shp_r = ("box", "capsule", "capsule", "ellipsoid", "ellipsoid", "capsule")[idx]
        # Give left blob slightly higher depth_base (0.68 vs 0.66) so Cluster 1 is DETERMINISTICALLY LEFT, Cluster 2 = RIGHT!
        pr_left = FittedPrimitive3D(shape=shp_l, rank_id=1, center_xy=(-0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.68, depth_thickness=0.14, area_frac=0.16)
        pr_right = FittedPrimitive3D(shape=shp_r, rank_id=2, center_xy=(0.44, 0.08), angle_rad=0.0, radii_xy=(0.28, 0.30), depth_base=0.66, depth_thickness=0.14, area_frac=0.16)
        bu = build_custom_primitives_undertone([pr_left, pr_right], out_h=64, out_w=64, patch_size=2)
        u_sw = coarsen_undertone_to_soft_blob(bu.undertone, sigma=2.2) if args.soften_eval_blobs else bu.undertone
        swap_u_list.append(u_sw.cpu())
        swap_clay_list.append(bu.undertone[15].cpu())
        swap_cm_list.append(bu.token_cluster_map.cpu().long())

        opt_std = "balanced natural mid-tone lighting, neutral natural white balance, natural everyday color palette, soft gentle tonal contrast"
        aff_std = "clean natural realistic photographic atmosphere"
        docs_swap_ab.append(
            _build_scene_doc_for_blobs(
                [(1, obj_a, -0.44, 0.08, 0.68, 0.16), (2, obj_b, 0.44, 0.08, 0.66, 0.16)],
                optics_text=opt_std, affect_text=aff_std, caption_text=neutral_swap_prompt,
            )
        )
        docs_swap_ba.append(
            _build_scene_doc_for_blobs(
                [(1, obj_b, -0.44, 0.08, 0.68, 0.16), (2, obj_a, 0.44, 0.08, 0.66, 0.16)],
                optics_text=opt_std, affect_text=aff_std, caption_text=neutral_swap_prompt,
            )
        )
    u_swap = torch.stack(swap_u_list, dim=0)
    cm_swap = torch.stack(swap_cm_list, dim=0)
    gt_depth_swap = [((u_swap[k, 0] + 1.0) * 0.5).clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]
    gt_fg_swap = [u_swap[k, 6].clamp(0.0, 1.0).numpy() for k in range(len(swap_pairs))]

    # Optics/Atmosphere Swap Counterfactuals (same 6 canvases + same AB entities, 3 lighting regimes!)
    optics_regimes = [
        ("warm_sunlit", "bright high-key airy daylight illumination, warm golden amber color cast, vivid saturated colors, soft gentle tonal contrast", "warm inviting sunlit everyday atmosphere"),
        ("cool_moody", "dim moody shadowed low-key lighting, cool blue twilight color tone, muted desaturated tones, crisp deep shadows", "dramatic intimate shadowed atmosphere, quiet focus"),
        ("studio_crisp", "balanced natural mid-tone lighting, neutral natural white balance, natural everyday color palette, soft gentle tonal contrast", "clean natural realistic photographic atmosphere"),
    ]
    docs_optics: Dict[str, List[SceneDocSpec]] = {}
    for rname, opt_t, aff_t in optics_regimes:
        docs_optics[rname] = [
            _build_scene_doc_for_blobs(
                [(1, obj_a, -0.44, 0.08, 0.68, 0.16), (2, obj_b, 0.44, 0.08, 0.66, 0.16)],
                optics_text=opt_t, affect_text=aff_t, caption_text=neutral_swap_prompt,
            )
            for (obj_a, obj_b) in swap_pairs
        ]

    # Collect & deduplicate ALL unique section texts across train + val + swap + optics -> encode in ONE pass!
    all_docs = docs_tr + docs_ev + docs_swap_ab + docs_swap_ba + sum(docs_optics.values(), [])
    uniq_sec_texts = sorted({t for d in all_docs for t in d.texts})
    print(f"Encoding {len(uniq_sec_texts)} unique Lucia scene section texts + {len(tr_caps)+len(ev_caps)+1} captions...", flush=True)
    text_to_vec = _encode_unique_section_texts_lucia2b(uniq_sec_texts, device=device, batch_size=128)
    emb_dim = next(iter(text_to_vec.values())).shape[0]

    sc_pack_tr = _pack_scene_docs_tensors(docs_tr, text_to_vec, emb_dim)
    sc_pack_ev = _pack_scene_docs_tensors(docs_ev, text_to_vec, emb_dim)
    sc_pack_ab = _pack_scene_docs_tensors(docs_swap_ab, text_to_vec, emb_dim)
    sc_pack_ba = _pack_scene_docs_tensors(docs_swap_ba, text_to_vec, emb_dim)
    sc_packs_opt = {k: _pack_scene_docs_tensors(v, text_to_vec, emb_dim) for k, v in docs_optics.items()}

    # Plain-text penultimate embeddings for C007 primary cond stream
    all_plain = tr_caps + ev_caps + [neutral_swap_prompt]
    all_cond, all_cmask, uncond_emb, uncond_mask = ab._encode_lucia2b_penultimate(all_plain, device=device, batch_size=32)
    cond_tr, cmask_tr = all_cond[: len(tr_caps)], all_cmask[: len(tr_caps)]
    cond_ev, cmask_ev = all_cond[len(tr_caps) : len(tr_caps) + len(ev_caps)], all_cmask[len(tr_caps) : len(tr_caps) + len(ev_caps)]
    cond_neutral = all_cond[-1:].expand(len(swap_pairs), -1, -1).contiguous()
    cmask_neutral = all_cmask[-1:].expand(len(swap_pairs), -1).contiguous()
    uncond_emb_dev, uncond_mask_dev = uncond_emb.to(device), uncond_mask.to(device)

    vae = ab._load_flux2_vae(device=device)
    dit, mean_128, std_128, c007_meta = ab._load_c007_dit_fp32(device=device)
    lat_tr = ab._norm_lat(ab._vae_encode_pils(vae, tr_pils, device=device, batch_size=16), mean_128, std_128)
    lat_ev = ab._norm_lat(ab._vae_encode_pils(vae, ev_pils, device=device, batch_size=16), mean_128, std_128)

    vae.to("cpu")
    da_est.model.to("cpu")
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [3/6] ATTACH PERMANENT SCENE CONTROL + CORE IMPRINT 3D + ZERO-BORN SCENE-BLOB BRIDGE
    # -------------------------------------------------------------------------
    print("\n=== [3/6] ATTACHING SCENE CONTROL + CORE IMPRINT 3D + ZERO-BORN SCENE-BLOB BRIDGE (0.0 BIRTH!) ===", flush=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if dit.cond_bridge is not None and getattr(dit.cond_bridge, "scene_fusers", None) is None:
        dit.enable_bridge_scene_fusion(scene_dim=dit.config.hidden_dim)
    if dit.scene_encoder is None:
        dit.attach_scene_encoder(
            LuciaSceneDocumentEncoderConfig(
                input_dim=emb_dim,
                scene_dim=dit.config.hidden_dim,
                num_layers=2,
                num_heads=dit.config.num_heads,
                mlp_ratio=2.0,
            ),
            layer_indices=(0, 4, 8, 12),
        )
    # Keep scene modules in fp32 master weights (prevents bf16 sub-ULP freeze on zero-born out_proj!)
    if dit.scene_encoder is not None:
        dit.scene_encoder.to(dtype=torch.float32)
    dit.scene_conditioners.to(dtype=torch.float32)
    if dit.cond_bridge is not None and dit.cond_bridge.scene_fusers is not None:
        dit.cond_bridge.scene_fusers.to(dtype=torch.float32)
    i3d_cfg = CoreImprint3DConfig(
        in_channels=16,
        inner_dim=384,
        patch_size=2,
        encoder_layers=2,
        mlp_ratio=2.0,
        inject_early=True,
        with_subpredictor=True,
        use_looseness_taper=True,
        taper_lo_base=float(args.taper_lo_base),
        taper_lo_slope=float(args.taper_lo_slope),
        taper_hi_base=float(args.taper_hi_base),
        taper_hi_slope=float(args.taper_hi_slope),
    )
    dit.attach_imprint3d(i3d_cfg, dtype=torch.float32)
    sbb_cfg = SceneBlobBridgeConfig(
        imprint3d_dim=384,
        scene_dim=int(dit.scene_dim or dit.config.hidden_dim),
        num_heads=dit.config.num_heads,
        max_clusters=MAX_CLUSTERS,
        mlp_ratio=2.0,
        use_film_gate=True,
        use_global_sync=True,
    )
    dit.attach_scene_blob_bridge(sbb_cfg, dtype=torch.float32)

    # Verify exact 0.0 zero-birth for newly attached CoreImprint3D + ZeroBornSceneBlobBridge before step 1!
    with torch.no_grad():
        x_zb, gh_zb, gw_zb = _patchify_4d(lat_ev[:2].to(device), 2)
        t_zb = torch.tensor([0.75, 0.75], device=device)
        cond_zb = cond_ev[:2].to(device=device, dtype=torch.float32)
        cmask_zb = cmask_ev[:2].to(device=device)
        sc_zb = dit.encode_scene_bundle(
            sc_pack_ev["sec_embs"][:2].to(device, dtype=torch.float32),
            sc_pack_ev["role_ids"][:2].to(device),
            sc_pack_ev["facet_ids"][:2].to(device),
            sc_pack_ev["prov_ids"][:2].to(device),
            sc_pack_ev["valid_mask"][:2].to(device),
        )
        v_pre_zb, _ = dit(
            x_zb, t_zb, gh_zb, gw_zb, cond=cond_zb, cond_valid_mask=cmask_zb, find_enabled=False,
            scene_cond=sc_zb.scene_tokens, scene_valid_mask=sc_zb.scene_mask, scene_global=sc_zb.scene_global, scene_scale=1.0,
            imprint3d_undertone=None, imprint3d_scale=0.0, scene_blob_coop_scale=0.0,
        )
        v_all_zb, _ = dit(
            x_zb, t_zb, gh_zb, gw_zb, cond=cond_zb, cond_valid_mask=cmask_zb, find_enabled=False,
            scene_cond=sc_zb.scene_tokens, scene_valid_mask=sc_zb.scene_mask, scene_global=sc_zb.scene_global, scene_scale=1.0,
            imprint3d_undertone=u_ev_l2[:2].to(device), imprint3d_scale=1.0, imprint3d_token_cluster_map=cm_ev_l2[:2].to(device),
            scene_blob_assign_mask=sc_pack_ev["assign_mask"][:2].to(device), scene_blob_coop_scale=1.0,
        )
        zb_err = float((v_all_zb - v_pre_zb).abs().max().item())
        print(f"Verified CoreImprint3D + ZeroBornSceneBlobBridge zero-birth max err = {zb_err:.2e}", flush=True)
        assert zb_err == 0.0, f"Expected exact 0.0 zero-birth, got {zb_err}"

    # -------------------------------------------------------------------------
    # [4/6] STAGE A (FROZEN TRUNK AWAKENING) -> STAGE B (DIFFERENTIAL MUON UNFREEZE + pHEMA g=8)
    # -------------------------------------------------------------------------
    print("\n=== [4/6] STAGE A: FROZEN-TRUNK CO-AWAKENING (SCENE + 3D BLOBS + CAUSAL BRIDGE) ===", flush=True)
    for p in dit.parameters():
        p.requires_grad_(False)
    dit.unfreeze_scene_conditioning()
    if dit.cond_bridge is not None and dit.cond_bridge.scene_fusers is not None:
        for p in dit.cond_bridge.scene_fusers.parameters():
            p.requires_grad_(True)
    dit.unfreeze_imprint3d()
    dit.unfreeze_scene_blob_bridge()

    groups_a, stats_a = build_core_imprint3d_param_groups(
        dit, trunk_lr=0.0, imprint3d_lr=2.0e-4, scene_lr=2.0e-4, coop_lr=2.5e-4, muon_lr_ratio=3.0, weight_decay=0.0
    )
    print(f"Stage A Muon fractions: i3d={stats_a['imprint3d_muon_fraction']:.3f} | coop={stats_a['coop_muon_fraction']:.3f} | counts={stats_a['param_counts']}", flush=True)
    opt_a = ab.DifferentialMuonAdamOptimizer(groups_a)
    stage_a_rec, _ = _train_coop_loop(
        dit, opt_a, steps=args.stage_a_steps, batch_size=args.batch_size, phase_name="COOP_STAGE_A",
        probs_fn=lambda s, tot: (0.20, 0.20, 0.45, 0.15),
        cond_drop_prob=0.40, assign_drop_prob=0.45, w_3d=0.20,
        lat_coco=lat_tr, cond_coco=cond_tr, cmask_coco=cmask_tr, uncond_emb=uncond_emb, uncond_mask=uncond_mask,
        u_l0=u_tr_l0, u_l2=u_tr_l2, cm_l2=cm_tr_l2, sc_pack=sc_pack_tr,
        device=device, seed=2026, use_phema=False, log_every=150,
    )
    del opt_a
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE B: UNFROZEN DIFFERENTIAL MUON (0.25x TRUNK / 1.0x SCENE+3D+COOP) + pHEMA g=8 ===", flush=True)
    for name, p in dit.named_parameters():
        p.requires_grad_(".find_gain" not in name.lower())
    groups_b, stats_b = build_core_imprint3d_param_groups(
        dit, trunk_lr=5.0e-5, imprint3d_lr=2.0e-4, scene_lr=2.0e-4, coop_lr=2.5e-4, muon_lr_ratio=3.0, weight_decay=0.0
    )
    print(f"Stage B counts={stats_b['param_counts']}", flush=True)
    probe_b = _sample_coop_batch(
        args.batch_size, (0.20, 0.15, 0.50, 0.15), cond_drop_prob=0.35, assign_drop_prob=0.50,
        lat_coco=lat_tr, cond_coco=cond_tr, cmask_coco=cmask_tr, uncond_emb=uncond_emb, uncond_mask=uncond_mask,
        u_l0=u_tr_l0, u_l2=u_tr_l2, cm_l2=cm_tr_l2, sc_pack=sc_pack_tr, rng_py=random.Random(77), device=device,
    )
    w_3d_b = ab._compute_step1_balanced_w3d(dit, probe_b, target_share=0.14, fallback=0.15)
    print(f"Stage B balanced w_3d = {w_3d_b:.4f}", flush=True)
    opt_b = ab.DifferentialMuonAdamOptimizer(groups_b)
    stage_b_rec, phema = _train_coop_loop(
        dit, opt_b, steps=args.stage_b_steps, batch_size=args.batch_size, phase_name="COOP_STAGE_B",
        probs_fn=lambda s, tot: (0.18, 0.17, 0.50, 0.15) if s < tot // 2 else (0.15, 0.15, 0.50, 0.20),
        cond_drop_prob=0.35, assign_drop_prob=0.50, w_3d=w_3d_b,
        lat_coco=lat_tr, cond_coco=cond_tr, cmask_coco=cmask_tr, uncond_emb=uncond_emb, uncond_mask=uncond_mask,
        u_l0=u_tr_l0, u_l2=u_tr_l2, cm_l2=cm_tr_l2, sc_pack=sc_pack_tr,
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
    # [5/6] RUN THE 3 KILLER CAUSAL FALSIFICATION PROOFS (OBJECT-SWAP, OPTICS-SWAP, COCO 4-WAY!)
    # -------------------------------------------------------------------------
    print("\n=== [5/6] EVALUATING 3 CAUSAL PROOFS: OBJECT-SWAP, OPTICS-SWAP & UNSEEN COCO 4-WAY ===", flush=True)
    vae.to(device)
    da_est.model.to(device)
    clip_scorer = gf.ClipScorer(device=device)

    u_swap_dev, cm_swap_dev = u_swap.to(device), cm_swap.to(device)
    cond_n_dev, cmask_n_dev = cond_neutral.to(device), cmask_neutral.to(device)

    # Proof 1: 2-Blob Object-Swap Counterfactual (coop=1 explicit, coop=1 free/no-mask, coop=0 ablation!)
    z_ab_coop = _sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ab, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=True, seed=7700)
    z_ba_coop = _sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ba, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=True, seed=7700)
    z_ab_free = _sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ab, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=False, seed=7700)
    z_ba_free = _sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ba, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=False, seed=7700)
    z_ab_nocoop = _sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ab, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=0.0, use_assign_mask=True, seed=7700)
    z_ba_nocoop = _sample_scene_blob_dit(dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_pack_ba, undertone=u_swap_dev, cluster_map=cm_swap_dev, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=0.0, use_assign_mask=True, seed=7700)

    pils_ab_coop = ab._vae_decode_latents(vae, z_ab_coop, mean_128, std_128, device=device)
    pils_ba_coop = ab._vae_decode_latents(vae, z_ba_coop, mean_128, std_128, device=device)
    pils_ab_free = ab._vae_decode_latents(vae, z_ab_free, mean_128, std_128, device=device)
    pils_ba_free = ab._vae_decode_latents(vae, z_ba_free, mean_128, std_128, device=device)
    pils_ab_nocoop = ab._vae_decode_latents(vae, z_ab_nocoop, mean_128, std_128, device=device)
    pils_ba_nocoop = ab._vae_decode_latents(vae, z_ba_nocoop, mean_128, std_128, device=device)

    swap_coop_eval = _eval_swap_counterfactual(clip_scorer, pils_ab_coop, pils_ba_coop, swap_pairs)
    swap_free_eval = _eval_swap_counterfactual(clip_scorer, pils_ab_free, pils_ba_free, swap_pairs)
    swap_nocoop_eval = _eval_swap_counterfactual(clip_scorer, pils_ab_nocoop, pils_ba_nocoop, swap_pairs)
    da_sw_ab = da_est.predict_batch(pils_ab_coop, out_h=64, out_w=64)
    swap_3d_dt = round(float(np.mean([compute_depth_gauges(da_sw_ab[k], gt_depth_swap[k], gt_fg_swap[k])["r_detrend"] for k in range(len(swap_pairs))])), 4)
    print(f"  [SWAP PROOF coop=1 EXPLICIT] margin={swap_coop_eval['mean_swap_margin']:+.2f} | 4-way flip={swap_coop_eval['exact_4way_flip_count']}/{len(swap_pairs)} | r_detrend={swap_3d_dt}", flush=True)
    print(f"  [SWAP PROOF coop=1 FREE    ] margin={swap_free_eval['mean_swap_margin']:+.2f} | 4-way flip={swap_free_eval['exact_4way_flip_count']}/{len(swap_pairs)}", flush=True)
    print(f"  [SWAP PROOF coop=0 ABLATION] margin={swap_nocoop_eval['mean_swap_margin']:+.2f} | 4-way flip={swap_nocoop_eval['exact_4way_flip_count']}/{len(swap_pairs)}", flush=True)

    # Proof 2: Optics/Atmosphere Facet-Swap Counterfactual
    optics_pils: Dict[str, List[Image.Image]] = {}
    optics_metrics: Dict[str, Dict[str, float]] = {}
    for rname, _, _ in optics_regimes:
        z_o = _sample_scene_blob_dit(
            dit, cond_n_dev, cmask_n_dev, uncond_emb_dev, uncond_mask_dev,
            sc_pack=sc_packs_opt[rname], undertone=u_swap_dev, cluster_map=cm_swap_dev,
            looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, use_assign_mask=True, seed=7700,
        )
        p_o = ab._vae_decode_latents(vae, z_o, mean_128, std_128, device=device)
        optics_pils[rname] = p_o
        da_o = da_est.predict_batch(p_o, out_h=64, out_w=64)
        dts = [compute_depth_gauges(da_o[k], gt_depth_swap[k], gt_fg_swap[k])["r_detrend"] for k in range(len(swap_pairs))]
        lws = [_photo_luma_and_warmth(p) for p in p_o]
        optics_metrics[rname] = {
            "r_detrend": round(float(np.mean(dts)), 4),
            "mean_luma": round(float(np.mean([x[0] for x in lws])), 4),
            "mean_warmth_rb": round(float(np.mean([x[1] for x in lws])), 4),
        }
    print(f"  [OPTICS SWAP PROOF] {optics_metrics}", flush=True)

    # Proof 3: Unseen Real COCO val2017 (4-Way Ablation + Blind RGB 3D Spine!)
    n_c8 = min(8, len(ev_pils))
    cond_ev8, cmask_ev8 = cond_ev[:n_c8].to(device), cmask_ev[:n_c8].to(device)
    u_ev2_8, cm_ev2_8 = u_ev_l2[:n_c8].to(device), cm_ev_l2[:n_c8].to(device)
    sc_ev8 = {k: v[:n_c8] for k, v in sc_pack_ev.items()}

    z_c_bare = _sample_scene_blob_dit(dit, cond_ev8, cmask_ev8, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=None, scene_scale=0.0, imprint3d_scale=0.0, coop_scale=0.0, seed=6600, batch_size=8)
    z_c_3donly = _sample_scene_blob_dit(dit, cond_ev8, cmask_ev8, uncond_emb_dev, uncond_mask_dev, sc_pack=None, undertone=u_ev2_8, cluster_map=cm_ev2_8, looseness=args.eval_looseness, scene_scale=0.0, imprint3d_scale=1.0, coop_scale=0.0, seed=6600, batch_size=8)
    z_c_nocoop = _sample_scene_blob_dit(dit, cond_ev8, cmask_ev8, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_ev8, undertone=u_ev2_8, cluster_map=cm_ev2_8, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=0.0, seed=6600, batch_size=8)
    z_c_coop = _sample_scene_blob_dit(dit, cond_ev8, cmask_ev8, uncond_emb_dev, uncond_mask_dev, sc_pack=sc_ev8, undertone=u_ev2_8, cluster_map=cm_ev2_8, looseness=args.eval_looseness, scene_scale=1.0, imprint3d_scale=1.0, coop_scale=1.0, seed=6600, batch_size=8)

    pils_c_bare = ab._vae_decode_latents(vae, z_c_bare, mean_128, std_128, device=device)
    pils_c_3donly = ab._vae_decode_latents(vae, z_c_3donly, mean_128, std_128, device=device)
    pils_c_nocoop = ab._vae_decode_latents(vae, z_c_nocoop, mean_128, std_128, device=device)
    pils_c_coop = ab._vae_decode_latents(vae, z_c_coop, mean_128, std_128, device=device)

    coco_4way: Dict[str, Dict[str, float]] = {}
    for ctag, cpils in (("bare", pils_c_bare), ("blobs_only_sc0", pils_c_3donly), ("uncoupled_coop0", pils_c_nocoop), ("causal_coop1", pils_c_coop)):
        cda = da_est.predict_batch(cpils, out_h=64, out_w=64)
        cgs = [compute_depth_gauges(cda[i], ev_depths[i], fg_ev[i]) for i in range(n_c8)]
        coco_4way[ctag] = {k: round(float(np.mean([g[k] for g in cgs])), 4) for k in cgs[0]}
        coco_4way[ctag]["clip_semantic"] = round(float(np.mean(clip_scorer.score_pairs(cpils, ev_caps[:n_c8]))), 2)
        coco_4way[ctag]["laplacian_sharpness"] = round(float(np.mean([compute_laplacian_sharpness(p) for p in cpils])), 6)
    print(f"  [COCO 4-WAY ABLATION] {coco_4way}", flush=True)

    # Blind RGB 3D Spine check on unseen COCO val2017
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
    print(f"  [COCO BLIND 3D SPINE] {coco_blind}", flush=True)

    # Move DiT to CPU before Qwen3.5-2B Tier-2 safety verifier & HF bundle export
    dit_cpu = dit.to("cpu")
    del clip_scorer, phema
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [6/6] 2-TIER SAFETY AUDIT + 3 VISUAL SHEETS + LICENSE-ACCURATE HF EXPORT & UPLOAD
    # -------------------------------------------------------------------------
    print("\n=== [6/6] 2-TIER SAFETY AUDIT, VISUAL SHEETS & HF EXPORT ===", flush=True)
    wd = ab.WDSafetyAuditor(device="cpu")
    t2 = ab.Qwen35Tier2Verifier(device=device)
    safety_audit: Dict[str, Any] = {
        "prompt_linter_passed": True,
        "student_screened": 0,
        "student_tier1_flagged": 0,
        "student_tier2_cleared_false_positives": [],
        "student_hard_redacted": [],
    }

    # Sheet SB1: 2-Blob Object-Swap Counterfactual
    sb1_rows_raw = [
        [ab._clay_to_pil(swap_clay_list[k]), pils_ab_coop[k], pils_ba_coop[k], pils_ab_free[k], pils_ba_free[k], pils_ab_nocoop[k], pils_ba_nocoop[k]]
        for k in range(len(swap_pairs))
    ]
    sb1_rows = ab._audit_sheet_rows("sheet_sb1", sb1_rows_raw, [1, 2, 3, 4, 5, 6], wd, t2, safety_audit)
    sheet_sb1 = ab._make_contact_sheet(
        sb1_rows,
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
        title="Sheet SB1: Causal 2-Blob Object-Swap Proof (IDENTICAL Blobs + Seed + Neutral Text -> Objects Trade Blobs!)",
        tile_size=204,
    )
    sheet_sb1.save(out_dir / "sheet_sb1_causal_2blob_object_swap.png")

    # Sheet SB2: Optics & Atmosphere Facet-Swap Counterfactual
    sb2_rows_raw = [
        [ab._clay_to_pil(swap_clay_list[k]), optics_pils["warm_sunlit"][k], optics_pils["cool_moody"][k], optics_pils["studio_crisp"][k]]
        for k in range(len(swap_pairs))
    ]
    sb2_rows = ab._audit_sheet_rows("sheet_sb2", sb2_rows_raw, [1, 2, 3], wd, t2, safety_audit)
    sheet_sb2 = ab._make_contact_sheet(
        sb2_rows,
        [
            "2-Blob Clay",
            f"Warm Sunlit (L={optics_metrics['warm_sunlit']['mean_luma']:.2f}, W={optics_metrics['warm_sunlit']['mean_warmth_rb']:+.2f})",
            f"Cool Moody (L={optics_metrics['cool_moody']['mean_luma']:.2f}, W={optics_metrics['cool_moody']['mean_warmth_rb']:+.2f})",
            f"Studio Crisp (L={optics_metrics['studio_crisp']['mean_luma']:.2f}, dt={optics_metrics['studio_crisp']['r_detrend']:.2f})",
        ],
        row_labels=[f"L: {a[:15]}\nR: {b[:15]}" for a, b in swap_pairs],
        title="Sheet SB2: Optics & Affect Facet-Swap (Same 3D Blobs + Entities + Seed -> Lighting Flips Cleanly)",
        tile_size=224,
    )
    sheet_sb2.save(out_dir / "sheet_sb2_optics_facet_swap.png")

    # Sheet SB3: Unseen Real COCO 4-Way Isolation Ablation + Blind Spine
    sb3_rows_raw = [
        [ev_pils[k], ab._clay_to_pil(u_ev_l2[k, 15]), pils_c_bare[k], pils_c_3donly[k], pils_c_nocoop[k], pils_c_coop[k], ab._depth_to_pil(p3d_blind["depth_inv"][k, 0])]
        for k in range(n_c8)
    ]
    sb3_rows = ab._audit_sheet_rows("sheet_sb3", sb3_rows_raw, [2, 3, 4, 5], wd, t2, safety_audit)
    sheet_sb3 = ab._make_contact_sheet(
        sb3_rows,
        [
            "Real COCO",
            "Fitted Blobs",
            f"Bare (dt={coco_4way['bare']['r_detrend']:.2f})",
            f"3D Only (dt={coco_4way['blobs_only_sc0']['r_detrend']:.2f})",
            f"NoCoop (dt={coco_4way['uncoupled_coop0']['r_detrend']:.2f})",
            f"Coop=1 (dt={coco_4way['causal_coop1']['r_detrend']:.2f})",
            f"Blind 3D (r={coco_blind['r_raw']:.2f})",
        ],
        row_labels=[f"val #{k}\nid={ev_iids[k]}" for k in range(n_c8)],
        title="Sheet SB3: Unseen Real MS-COCO Multi-Object 4-Way Isolation (Bare vs 3D Only vs Uncoupled vs Causal Coop)",
        tile_size=204,
    )
    sheet_sb3.save(out_dir / "sheet_sb3_coco_4way_cooperation_ablation.png")
    t2.unload()

    summary = {
        "experiment": "scene_blob_coop_crucible_v1",
        "wall_sec": round(time.monotonic() - t_all0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "base_repo": "AbstractPhil/unified-flow-dit-base-coco512-lucia-2b-c007",
        "data_manifest": f"{len(tr_pils)} real MS-COCO train2017 multi-object photos ONLY (0 Qwen renders, 0 synthetic 3D teacher images)",
        "coco_train_image_ids": [int(x) for x in tr_iids],
        "coco_eval_image_ids": [int(x) for x in ev_iids],
        "zero_birth_max_err": zb_err,
        "taper_config": {
            "taper_lo_base": args.taper_lo_base,
            "taper_lo_slope": args.taper_lo_slope,
            "taper_hi_base": args.taper_hi_base,
            "taper_hi_slope": args.taper_hi_slope,
            "eval_looseness": args.eval_looseness,
            "soften_eval_blobs": bool(args.soften_eval_blobs),
        },
        "stage_a": stage_a_rec,
        "stage_b": stage_b_rec,
        "stage_b_w3d_balanced": round(w_3d_b, 4),
        "proof1_object_swap": {
            "coop_explicit": swap_coop_eval,
            "coop_free_no_mask": swap_free_eval,
            "nocoop_ablation": swap_nocoop_eval,
            "r_detrend_ab_coop": swap_3d_dt,
        },
        "proof2_optics_swap": optics_metrics,
        "proof3_coco_4way": coco_4way,
        "coco_blind_3d_spine": coco_blind,
        "safety_audit": safety_audit,
        "n_total_params": int(sum(p.numel() for p in dit_cpu.parameters())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export clean HF AutoModel bundle with exact MS-COCO / CC BY-NC-SA 4.0 weights & Apache-2.0 code license!
    bundle_dir = out_dir / "hf_bundle"
    export_hf_automodel(
        dit_cpu,
        bundle_dir,
        grid_size=32,
        patch_side=2,
        receipt=summary,
        repo_id=args.hf_model_repo,
        image_files=[
            out_dir / "sheet_sb1_causal_2blob_object_swap.png",
            out_dir / "sheet_sb2_optics_facet_swap.png",
            out_dir / "sheet_sb3_coco_4way_cooperation_ablation.png",
        ],
        vae_id="black-forest-labs/FLUX.2-klein-4B",
        text_encoder_id="Qwen/Qwen3.5-2B",
        lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
        latent_channels=32,
        latent_patch_size=2,
        latent_mean=mean_128.tolist(),
        latent_std=std_128.tolist(),
        track_name="coco512_scene_blob_coop_v1",
        license_id="cc-by-nc-sa-4.0",
        license_note=(
            "Model weights are licensed under **CC BY-NC-SA 4.0** (trained strictly from `C007` + 2,000 real MS-COCO 2017 "
            "multi-object photos & instance annotations; **0 Qwen synthetic renders**); custom `AutoModel` code files remain "
            "licensed under **[Apache License 2.0](LICENSE)** (`Copyright 2026 AbstractEyes / AbstractPhil`)."
        ),
        dataset_notice=(
            "- **Training Data Notice (MS-COCO 2017 ONLY)**: Fine-tuned strictly on 2,000 real MS-COCO 2017 `train2017` "
            "photographs + ground-truth instance polygon masks/categories + Depth Anything V2 analytical 3D primitive blobs "
            "(annotations CC BY 4.0; images subject to Flickr Terms of Use; ZERO Qwen synthetic teacher renders)."
        ),
        datasets=["detection-datasets/coco"],
    )

    if tok_hf:
        api = HfApi(token=tok_hf)
        for fname in (
            "summary.json",
            "sheet_sb1_causal_2blob_object_swap.png",
            "sheet_sb2_optics_facet_swap.png",
            "sheet_sb3_coco_4way_cooperation_ablation.png",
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
            commit_message="Upload UnifiedFlowDiT C007 + Causal Scene-Blob Cooperation Bridge (Pure MS-COCO, Zero LoRA)",
        )
        print(f"Uploaded sheets to {args.hf_upload_repo}/{args.hf_upload_prefix} and model to {args.hf_model_repo}", flush=True)

    print(f"\n=== CAUSAL SCENE-BLOB COOPERATION CRUCIBLE COMPLETE in {summary['wall_sec']:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
