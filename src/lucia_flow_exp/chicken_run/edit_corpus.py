"""Deduplicated Paired Scene-Edit Corpus, 4-GPU Cache Builder, and Balanced Microbatch Store.

Consumes `AbstractPhil/qwen-image-edit-extractions-prep` (`compound/directed_pairs.parquet` +
`compound/scenes.parquet`, covering Waves 1–4+: `41k -> 120k+` 4-way aligned directed pairs!)
with O(N_unique_images) caching (~4-5 min on 4x Blackwell instead of duplicating pairs 10x!):

Key properties:
  - Strict family-disjoint `train` / `val` split (hashed on `scene_family_id`, zero leakage!).
  - Uses the EXACT same FLUX.2 VAE latent stats (`mean_32`, `std_32`), Depth-Anything-V2-Small
    16-channel structural undertone + primitive blobs, and Lucia 2B text/SceneDoc encoder as
    `chicken-run-apache` v1.1 (`corpus.py`), guaranteeing zero representation drift.
  - Balanced sampling across `direction` (`45% forward`, `25% reverse`, `30% cross_facet`) and
    `op_type` (`style_spectrum`, `camera_angle`, `optics_shift`, `spatial_add`, `spatial_swap`,
    `spatial_remove`, `mobility_3d`) so every edit knob gets strong, balanced gradient updates.
  - Full 3-way CFG + Modality Dropout (`v_uncond`, `v_img`, `v_t2i`, `Instruction-ONLY`,
    `Target-SceneDoc-ONLY`, `Full Dual + 5D Camera + Optional 3D Blobs`).
"""
from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageOps

from ..imprint_3d.blob_undertone import extract_undertone_from_real_image
from ..imprint_3d.metrics_3d import coarsen_undertone_to_soft_blob
from ..imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth
from geofractal.model.unified_flow_dit.lucia_scene import PROVENANCE_TO_ID, parse_lucia_document, render_with_section_spans
from .corpus import (
    ALL_CHICKEN_BUCKETS,
    MAX_CLUSTERS,
    MAX_DOC_TOKENS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    BucketSpec,
    _bbox_for_fit_crop,
    _normalize_flux2_latents,
    assign_stage_bucket,
)

DEFAULT_EDIT_PREP_REPO = "AbstractPhil/qwen-image-edit-extractions-prep"

# Exact hierarchical sampling mixture (prevents 47 distinct `A->B` cross_facet strings from swallowing >50% of batches!):
#   1. Direction budget: 62% forward/repair_to_base, 23% reverse (incl. reverse(spatial_add)->remove), 15% cross_facet.
#   2. Within atomic forward/reverse directions, exact semantic sub-bucket quotas guarantee strong coverage of:
#      - 5D camera orbits (`camera_angle`)
#      - Hero & clutter removal (`spatial_remove`)
#      - Wave-5 24-Archetype 9-Axis Style & Polymer Claymation (`style9_medium`, promoted out of generic optics_shift!)
#      - Portrait grooming/beard/eyewear (`style_grooming`) & outfit/material (`style_material`)
#      - Wave-6 precision primitives (`hand_repair`, `face_swap`, `object_align`, `occlusion_flip`, `grounding_physics`, `horizon_align`, `text_edit`)
DIRECTION_GROUP_WEIGHTS: Dict[str, float] = {
    "atomic_forward": 0.62,   # direction in ("forward", "repair_to_base")
    "atomic_reverse": 0.23,   # direction == "reverse"
    "cross_facet": 0.15,      # direction == "cross_facet" (pooled together, NEVER 47x multiplied!)
}

ATOMIC_SUBBUCKET_WEIGHTS: Dict[str, float] = {
    "camera_angle": 0.16,
    "spatial_remove": 0.14,
    "style9_medium": 0.12,        # Wave-5 9-Axis Style Pack (Polymer Claymation, Felted Wool, Papercut, Cel Anime, Tri-X B&W...)
    "optics_shift": 0.10,
    "style_grooming": 0.06,       # hair, beard, mustache, glasses/eyewear, makeup, jewelry
    "style_material": 0.06,       # garments, materials, textures, colors
    "mobility_3d": 0.08,
    "spatial_swap": 0.05,
    "spatial_add": 0.05,
    # Wave 6 precision pure-Apache edit primitives (18% combined)
    "hand_repair": 0.06,
    "face_swap": 0.05,
    "object_align": 0.03,
    "occlusion_flip": 0.015,
    "grounding_physics": 0.010,
    "horizon_align": 0.0075,
    "text_edit": 0.0075,
}

# Backwards-compatible export aliases for package __init__.py
DIRECTION_WEIGHTS = DIRECTION_GROUP_WEIGHTS
OP_TYPE_WEIGHTS = ATOMIC_SUBBUCKET_WEIGHTS

_GROOMING_KEYWORDS = (
    "beard", "mustache", "moustache", "facial hair", "stubble", "goatee",
    "glasses", "eyewear", "spectacles", "sunglasses",
    "hair", "hairstyle", "makeup", "lipstick", "eyeshadow", "jewelry", "earring", "necklace", "eye color",
)
_STYLE9_KEYWORDS = (
    "claymation", "polymer clay", "needle-felted", "felted wool", "papercut", "paper craft",
    "cel-shaded anime", "theatrical 2d anime", "storybook gouache", "ukiyo-e", "woodblock",
    "tri-x", "monochrome", "black-and-white", "linocut", "stained glass", "porcelain",
    "watercolor", "oil painting", "pixel art", "isometric diorama", "origami", "embroidery",
)


def classify_edit_sampling_subbucket(row: Dict[str, Any]) -> Tuple[str, str]:
    """Return `(dir_group, subbucket)` for exact hierarchical sampling without cross_facet explosion."""
    d = str(row.get("direction") or "forward")
    op = str(row.get("op_type") or "style_spectrum")
    if d == "cross_facet" or "->" in op:
        return "cross_facet", "cross_camera" if bool(row.get("is_camera_orbit", False)) else "cross_general"
    dir_grp = "atomic_reverse" if d == "reverse" else "atomic_forward"
    if op in (
        "camera_angle", "spatial_remove", "mobility_3d", "spatial_swap", "spatial_add",
        "hand_repair", "face_swap", "object_align", "occlusion_flip",
        "grounding_physics", "horizon_align", "text_edit",
    ):
        return dir_grp, op

    pid = str(row.get("pair_id") or "").lower()
    txt = f"{row.get('prompt_text', '')} {row.get('instruction', '')} {row.get('booru_tags_str', '')}".lower()
    if "wave5_style9" in pid or "s9_" in pid or "t2_feel_" in pid or any(kw in txt for kw in _STYLE9_KEYWORDS):
        return dir_grp, "style9_medium"
    if op == "style_spectrum":
        if any(kw in txt for kw in _GROOMING_KEYWORDS):
            return dir_grp, "style_grooming"
        return dir_grp, "style_material"
    if op == "optics_shift":
        return dir_grp, "optics_shift"
    return dir_grp, "style_material"


def _family_is_val(scene_family_id: str, val_frac: float = 0.04) -> bool:
    h = int(hashlib.sha256(str(scene_family_id).encode("utf-8")).hexdigest()[:8], 16)
    return (h / float(0xFFFFFFFF)) < float(val_frac)


def _safe_json_list(raw: Any, expected_len: int = 0) -> List[float]:
    if isinstance(raw, (list, tuple)):
        vals = [float(x) for x in raw]
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            vals = [float(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:
            vals = []
    else:
        vals = []
    if expected_len > 0 and len(vals) != expected_len:
        return [0.0] * expected_len
    return vals


def format_edit_prompt_text(row: Dict[str, Any], variant_idx: int = 0) -> str:
    """Build clean aligned edit conditioning string combining instruction, plain English, and booru tags."""
    instr = str(row.get("instruction") or "").strip()
    plain = str(row.get("plain_english_primary") or "").strip()
    tags = str(row.get("booru_tags_str") or "").strip()
    op_type = str(row.get("op_type") or "").strip()
    is_cam = bool(row.get("is_camera_orbit", False))

    if is_cam:
        # Always bind explicit booru camera tags + plain English + 3D prompt so T2I tags & 3D controller co-align!
        if variant_idx % 3 == 0 and tags and plain:
            return f"Camera edit: {plain}. Tags: {tags}"
        if variant_idx % 3 == 1 and instr and tags:
            return f"Camera edit: {instr} | Tags: {tags}"
        return f"Camera angle: {tags or plain or instr}"

    if variant_idx % 3 == 0 and instr:
        return f"Edit: {instr}" + (f" | Tags: {tags}" if tags else "")
    if variant_idx % 3 == 1 and plain:
        return f"Edit ({op_type}): {plain}" + (f" | Tags: {tags}" if tags else "")
    return f"Edit: {instr or plain}" + (f" | Tags: {tags}" if tags else "")


def build_relational_edit_manifest(
    *,
    prep_repo: str = DEFAULT_EDIT_PREP_REPO,
    stage: str = "512",
    local_repo_dir: Path,
    val_frac: float = 0.04,
    max_pairs: int = 0,
    allow_quarantined_nc: bool = False,
    hf_token: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Download `compound/directed_pairs.parquet` + `scenes.parquet` and assign buckets & train/val split."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from .corpus import row_has_quarantined_nc_lineage

    local_repo_dir = Path(local_repo_dir)
    local_repo_dir.mkdir(parents=True, exist_ok=True)

    # Download compounded parquets + WebP image tree cleanly in parallel (only ~0.6-1.5 GB total!)
    pairs_pq = hf_hub_download(
        prep_repo, "compound/directed_pairs.parquet", repo_type="dataset",
        local_dir=str(local_repo_dir), token=hf_token or None,
    )
    scenes_pq = hf_hub_download(
        prep_repo, "compound/scenes.parquet", repo_type="dataset",
        local_dir=str(local_repo_dir), token=hf_token or None,
    )
    sc_tbl = pq.read_table(scenes_pq)
    repos_to_sync = [prep_repo]
    if "source_repo" in sc_tbl.column_names:
        for sr in sorted({str(x) for x in sc_tbl.column("source_repo").to_pylist() if x}):
            if sr not in repos_to_sync:
                repos_to_sync.append(sr)
    for r_sync in repos_to_sync:
        snapshot_download(
            repo_id=r_sync,
            repo_type="dataset",
            local_dir=str(local_repo_dir),
            allow_patterns=["extractions/relational_edit_v1/*/images/*.webp"],
            max_workers=32,
            token=hf_token or None,
        )

    sc_aspect: Dict[str, Tuple[int, int]] = {}
    for fam_id, w, h in zip(
        sc_tbl.column("scene_family_id").to_pylist(),
        sc_tbl.column("width").to_pylist(),
        sc_tbl.column("height").to_pylist(),
    ):
        sc_aspect[str(fam_id)] = (int(w or 1024), int(h or 1024))

    ptbl = pq.read_table(pairs_pq)
    cols = {c: ptbl.column(c).to_pylist() for c in ptbl.column_names}
    n_raw = ptbl.num_rows
    has_lt = "license_tier" in cols
    has_stag = "source_tag" in cols

    train_pairs: List[Dict[str, Any]] = []
    val_pairs: List[Dict[str, Any]] = []
    missing_imgs = 0
    skipped_quarantined_nc = 0
    op_counts: Dict[str, int] = collections.Counter()
    dir_counts: Dict[str, int] = collections.Counter()
    bkt_counts: Dict[str, int] = collections.Counter()
    exists_cache: Dict[str, bool] = {}

    def _is_file_cached(p_rel: str) -> Tuple[Path, bool]:
        p_abs = local_repo_dir / p_rel
        ok = exists_cache.get(p_rel)
        if ok is None:
            ok = p_abs.is_file()
            exists_cache[p_rel] = ok
        return p_abs, ok

    for i in range(n_raw):
        fam_id = str(cols["scene_family_id"][i] or "")
        pid_str = str(cols["pair_id"][i] or "")
        src_rel = str(cols["src_image_repo_path"][i] or "")
        dst_rel = str(cols["dst_image_repo_path"][i] or "")
        if not src_rel or not dst_rel:
            continue
        if not allow_quarantined_nc and row_has_quarantined_nc_lineage({
            "license_tier": str(cols["license_tier"][i] or "") if has_lt else "",
            "pair_id": pid_str,
            "scene_family_id": fam_id,
            "source_id": src_rel,
            "source_tag": str(cols["source_tag"][i] or "") if has_stag else "",
        }):
            skipped_quarantined_nc += 1
            continue
        src_abs, src_ok = _is_file_cached(src_rel)
        dst_abs, dst_ok = _is_file_cached(dst_rel)
        if (not src_ok) or (not dst_ok):
            missing_imgs += 1
            continue

        ow, oh = sc_aspect.get(fam_id, (1024, 1024))
        spec = assign_stage_bucket(ow, oh, stage=stage)
        if spec is None:
            continue

        raw_bb = _safe_json_list(cols["diff_bbox_xyxy_norm_json"][i], expected_len=4)
        adj_bb = _bbox_for_fit_crop(ow, oh, spec.width, spec.height, raw_bb)
        is_cam = bool(cols["is_camera_orbit"][i])
        cam_vec = _safe_json_list(cols["camera_3d_vec_json"][i], expected_len=5) if is_cam else [0.0] * 5
        if is_cam and all(abs(v) < 1e-8 for v in cam_vec):
            # Reconstruct exact 5D vector from azimuth/elevation/distance columns if JSON omitted
            az_rad = math.radians(float(cols["camera_azimuth_deg"][i] or 0.0) % 360.0)
            el_rad = math.radians(float(cols["camera_elevation_deg"][i] or 0.0))
            df = max(0.2, float(cols["camera_distance_factor"][i] or 1.0))
            cam_vec = [math.sin(az_rad), math.cos(az_rad), math.sin(el_rad), math.cos(el_rad), math.log(df)]

        row_dict = {
            "pair_id": pid_str,
            "scene_family_id": fam_id,
            "direction": str(cols["direction"][i] or "forward"),
            "op_type": str(cols["op_type"][i] or "style_spectrum"),
            "tier": str(cols["tier"][i] or "tier1_atomic"),
            "facet": str(cols["facet"][i] or "SEE"),
            "bucket": spec.name,
            "src_path": str(src_abs),
            "dst_path": str(dst_abs),
            "src_rel": src_rel,
            "dst_rel": dst_rel,
            "instruction": str(cols["instruction"][i] or ""),
            "booru_tags_str": str(cols["booru_tags_str"][i] or ""),
            "plain_english_primary": str(cols["plain_english_primary"][i] or ""),
            "is_camera_orbit": is_cam,
            "camera_vec": [round(float(x), 5) for x in cam_vec],
            "dst_scenedoc": str(cols["dst_scenedoc"][i] or ""),
            "edit_bbox": [round(float(x), 4) for x in adj_bb],
            "bg_stability_l1": float(cols["bg_stability_l1"][i] or 0.0),
            "diff_area_frac": float(cols["diff_area_frac"][i] or 0.0),
            "domain_mirror": str(cols["domain_mirror"][i] or ""),
        }
        row_dict["prompt_text"] = format_edit_prompt_text(row_dict, variant_idx=i)

        if _family_is_val(fam_id, val_frac=val_frac):
            val_pairs.append(row_dict)
        else:
            train_pairs.append(row_dict)
            op_counts[row_dict["op_type"]] += 1
            dir_counts[row_dict["direction"]] += 1
            bkt_counts[spec.name] += 1

    if max_pairs > 0 and len(train_pairs) > max_pairs:
        rng = random.Random(42)
        rng.shuffle(train_pairs)
        train_pairs = train_pairs[:max_pairs]

    stats = {
        "prep_repo": prep_repo,
        "stage": stage,
        "raw_pairs": n_raw,
        "skipped_quarantined_nc": skipped_quarantined_nc,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "missing_images": missing_imgs,
        "op_counts": dict(op_counts),
        "direction_counts": dict(dir_counts),
        "bucket_counts": dict(bkt_counts),
    }
    return train_pairs, val_pairs, stats


# --------------------------------------------------------------------------- 4-GPU Deduplicated Edit Cache Builder

@torch.no_grad()
def cache_relational_edit_corpus_ddp(
    train_pairs: Sequence[Dict[str, Any]],
    val_pairs: Sequence[Dict[str, Any]],
    *,
    cache_root: Path,
    stage: str,
    latent_stats_path: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    seed: int = 42,
) -> Path:
    """Pre-cache unique images (FLUX.2 VAE + Depth 3D) & unique texts/SceneDocs (Lucia 2B) in parallel!

    Because `41k-120k` directed pairs share only `~8k-16k` unique WebP images and `~8k-16k` unique
    target SceneDocs, deduplicating BEFORE encoding cuts caching wall time by ~8-10x (< 5 min on 4 GPUs!).
    """
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import (
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForDepthEstimation,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    t0 = time.monotonic()
    cache_dir = Path(cache_root) / f"edit_cache_{stage}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ready_file = cache_dir / "READY.json"
    if ready_file.is_file():
        if dist.is_initialized():
            dist.barrier()
        return cache_dir

    st_j = json.loads(Path(latent_stats_path).read_text(encoding="utf-8"))
    mean_32 = torch.tensor(st_j["mean_32"], dtype=torch.float32)
    std_32 = torch.tensor(st_j["std_32"], dtype=torch.float32)

    all_pairs = list(train_pairs) + list(val_pairs)

    # 1. Deduplicate unique (bucket, image_path) entries deterministically across all ranks
    by_bucket_imgs: Dict[str, List[str]] = collections.defaultdict(list)
    seen_bkt_img: Dict[str, set] = collections.defaultdict(set)
    for p in all_pairs:
        b = p["bucket"]
        for key in ("src_path", "dst_path"):
            path_s = p[key]
            if path_s not in seen_bkt_img[b]:
                seen_bkt_img[b].add(path_s)
                by_bucket_imgs[b].append(path_s)
    for b in by_bucket_imgs:
        by_bucket_imgs[b].sort()

    # Deduplicate unique prompt strings & unique dst_scenedoc strings
    uniq_prompts = sorted({p["prompt_text"] for p in all_pairs})
    uniq_docs = sorted({p["dst_scenedoc"] for p in all_pairs if p.get("dst_scenedoc", "").strip()})

    if rank == 0:
        n_uniq_imgs = sum(len(v) for v in by_bucket_imgs.values())
        print(
            f"[EDIT-CACHE r0] stage={stage} | pairs={len(train_pairs):,} train + {len(val_pairs):,} val "
            f"| unique_imgs={n_uniq_imgs:,} | unique_prompts={len(uniq_prompts):,} | unique_docs={len(uniq_docs):,}",
            flush=True,
        )
        # Pre-fetch teachers once on rank 0
        _v = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32)
        del _v
        _dp = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        _dm = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        del _dp, _dm
        _t = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
        try:
            _b = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        except Exception:
            _b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        _b = PeftModel.from_pretrained(_b, "AbstractPhil/qwen3.5-2b-think-symbolic-image")
        del _b, _t
        gc.collect()
    if dist.is_initialized():
        dist.barrier()

    # -----------------------------------------------------------------
    # PASS 1+2: Unique Images -> FLUX.2 VAE (fp32->fp16) + Depth-Anything-V2-Small 3D Undertone
    # -----------------------------------------------------------------
    img_dir = cache_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    need_img_pass = any(not (img_dir / f"{b}.pt").is_file() for b in by_bucket_imgs)

    if need_img_pass:
        vae = AutoencoderKLFlux2.from_pretrained(
            "black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32
        ).to(device).eval().requires_grad_(False)
        da_id = "depth-anything/Depth-Anything-V2-Small-hf"
        da_proc = AutoImageProcessor.from_pretrained(da_id)
        da_mod = AutoModelForDepthEstimation.from_pretrained(da_id).to(device).eval().requires_grad_(False)

        bs_img = {"256": 64, "512": 32, "768": 16, "1024": 8}[stage]
        for bname in sorted(by_bucket_imgs.keys()):
            final_b = img_dir / f"{bname}.pt"
            if final_b.is_file():
                continue
            paths_all = by_bucket_imgs[bname]
            N_all = len(paths_all)
            c0 = (N_all * rank) // max(world_size, 1)
            c1 = (N_all * (rank + 1)) // max(world_size, 1)
            my_paths = paths_all[c0:c1]
            spec = ALL_CHICKEN_BUCKETS[bname]
            n_mine = len(my_paths)

            part_p = img_dir / f"{bname}_r{rank}.pt"
            if not part_p.is_file():
                lats = torch.empty((n_mine, 32, spec.lat_h, spec.lat_w), dtype=torch.float16)
                u_l0 = torch.empty((n_mine, 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
                u_l2 = torch.empty((n_mine, 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
                cm_l2 = torch.empty((n_mine, spec.gh, spec.gw), dtype=torch.uint8)
                for st_i in range(0, n_mine, bs_img):
                    sub = my_paths[st_i : st_i + bs_img]
                    pils = []
                    for fp in sub:
                        with Image.open(fp) as im:
                            pils.append(ImageOps.fit(im.convert("RGB"), (spec.width, spec.height), method=Image.Resampling.LANCZOS))
                    arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in pils], axis=0)
                    x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
                    z = _normalize_flux2_latents(vae.encode(x).latent_dist.mean.float(), mean_32, std_32)
                    lats[st_i : st_i + len(sub)] = z.to(torch.float16).cpu()

                    inp = da_proc(images=pils, return_tensors="pt").to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        dpred = da_mod(**inp).predicted_depth
                    d_lat = F.interpolate(
                        dpred.float().unsqueeze(1), size=(spec.lat_h, spec.lat_w), mode="bilinear", align_corners=False
                    ).squeeze(1)
                    flat_d = d_lat.reshape(d_lat.shape[0], -1)
                    lo = torch.quantile(flat_d, 0.02, dim=1, keepdim=True).unsqueeze(-1)
                    hi = torch.quantile(flat_d, 0.98, dim=1, keepdim=True).unsqueeze(-1)
                    d_norm = ((d_lat - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0).cpu()

                    for bi in range(len(sub)):
                        gi = st_i + bi
                        bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=spec.lat_h, out_w=spec.lat_w, patch_size=2)
                        bu2, _ = fit_primitive_blobs_from_masks_and_depth(
                            d_norm[bi], None, out_h=spec.lat_h, out_w=spec.lat_w, patch_size=2,
                            max_instances=MAX_CLUSTERS, shape_policy="random", seed=seed + c0 + gi,
                        )
                        u_l0[gi].copy_(bu0.undertone.to(dtype=torch.float16, device="cpu"))
                        u_l2[gi].copy_(bu2.undertone.to(dtype=torch.float16, device="cpu"))
                        cm_l2[gi].copy_(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"))
                torch.save({"paths": my_paths, "latents": lats, "u_l0": u_l0, "u_l2": u_l2, "cm_l2": cm_l2}, part_p)
                del lats, u_l0, u_l2, cm_l2

            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                parts = [torch.load(img_dir / f"{bname}_r{r}.pt", map_location="cpu", weights_only=False) for r in range(world_size)]
                merged = {
                    "paths": [p for pt in parts for p in pt["paths"]],
                    "latents": torch.cat([pt["latents"] for pt in parts], dim=0),
                    "u_l0": torch.cat([pt["u_l0"] for pt in parts], dim=0),
                    "u_l2": torch.cat([pt["u_l2"] for pt in parts], dim=0),
                    "cm_l2": torch.cat([pt["cm_l2"] for pt in parts], dim=0),
                }
                torch.save(merged, final_b)
                for r in range(world_size):
                    (img_dir / f"{bname}_r{r}.pt").unlink(missing_ok=True)
                print(f"[EDIT-CACHE r0 IMG] {bname}: {len(merged['paths']):,} unique images merged -> {final_b.name}", flush=True)
            if dist.is_initialized():
                dist.barrier()

        del vae, da_mod, da_proc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # PASS 3: Unique Edit Prompts & Unique Target SceneDocs -> Lucia 2B
    # -----------------------------------------------------------------
    txt_dir = cache_dir / "text"
    txt_dir.mkdir(parents=True, exist_ok=True)
    need_txt = not ((txt_dir / "prompts.pt").is_file() and (txt_dir / "scenedocs.pt").is_file() and (txt_dir / "uncond.pt").is_file())

    if need_txt:
        base_id = "Qwen/Qwen3.5-2B"
        lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
        tok = AutoTokenizer.from_pretrained(base_id)
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        try:
            base_m = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16)
        except Exception:
            base_m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
        base_m = PeftModel.from_pretrained(base_m, lora_id).merge_and_unload()
        inner = getattr(base_m, "model", base_m)
        lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

        if rank == 0 and not (txt_dir / "uncond.pt").is_file():
            enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids_u = enc_u["input_ids"].to(device)
            am_u = enc_u["attention_mask"].to(device)
            with torch.autocast("cuda", enabled=False):
                hu = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
            mu = am_u.bool()
            hu = (hu * mu.unsqueeze(-1).to(hu.dtype)).cpu()
            torch.save({"uncond_emb": hu, "uncond_mask": mu.cpu()}, txt_dir / "uncond.pt")

        # 3a. Unique Edit Prompts (sharded cleanly across ranks)
        if not (txt_dir / "prompts.pt").is_file():
            np_all = len(uniq_prompts)
            p0 = (np_all * rank) // max(world_size, 1)
            p1 = (np_all * (rank + 1)) // max(world_size, 1)
            my_pr = uniq_prompts[p0:p1]
            chunks: List[torch.Tensor] = []
            lens: List[int] = []
            for st_i in range(0, len(my_pr), 64):
                sub = [t if (t and t.strip()) else " " for t in my_pr[st_i : st_i + 64]]
                enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
                ids = enc["input_ids"].to(device)
                am = enc["attention_mask"].to(device)
                with torch.autocast("cuda", enabled=False):
                    h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
                am_c = am.bool().cpu()
                for bi in range(len(sub)):
                    vl = max(1, int(am_c[bi].sum().item()))
                    chunks.append(h[bi, :vl].contiguous())
                    lens.append(vl)
            flat = torch.cat(chunks, dim=0) if chunks else torch.empty((0, 2048), dtype=torch.bfloat16)
            torch.save({"texts": my_pr, "flat": flat, "lens": lens}, txt_dir / f"prompts_r{rank}.pt")
            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                parts = [torch.load(txt_dir / f"prompts_r{r}.pt", map_location="cpu", weights_only=False) for r in range(world_size)]
                all_t = [t for pt in parts for t in pt["texts"]]
                all_f = torch.cat([pt["flat"] for pt in parts], dim=0)
                offs = [0]
                for pt in parts:
                    for ln in pt["lens"]:
                        offs.append(offs[-1] + int(ln))
                torch.save({"texts": all_t, "cond_flat": all_f, "cond_offsets": torch.tensor(offs, dtype=torch.int64)}, txt_dir / "prompts.pt")
                for r in range(world_size):
                    (txt_dir / f"prompts_r{r}.pt").unlink(missing_ok=True)
                print(f"[EDIT-CACHE r0 TXT] {len(all_t):,} unique edit prompts cached", flush=True)
            if dist.is_initialized():
                dist.barrier()

        # 3b. Unique Target SceneDocs (sharded cleanly across ranks)
        if not (txt_dir / "scenedocs.pt").is_file():
            nd_all = len(uniq_docs)
            d0 = (nd_all * rank) // max(world_size, 1)
            d1 = (nd_all * (rank + 1)) // max(world_size, 1)
            my_docs = uniq_docs[d0:d1]

            rendered: List[str] = []
            span_lists: List[List[Tuple[Any, int, int]]] = []
            for raw_doc in my_docs:
                doc = parse_lucia_document(raw_doc, depth="deep")
                rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
                rendered.append(rtxt if rtxt.strip() else "see: scene")
                span_lists.append(spans[:MAX_SCENE_SECTIONS])

            sec_embs: List[torch.Tensor] = []
            sec_roles: List[int] = []
            sec_facets: List[int] = []
            sec_provs: List[int] = []
            doc_lens: List[int] = []

            for s0 in range(0, len(rendered), 24):
                s1 = min(len(rendered), s0 + 24)
                enc = tok(
                    rendered[s0:s1], padding=True, truncation=True, max_length=MAX_DOC_TOKENS,
                    return_offsets_mapping=True, return_tensors="pt",
                )
                offs_b = enc.pop("offset_mapping")
                ids = enc["input_ids"].to(device)
                am = enc["attention_mask"].to(device)
                with torch.autocast("cuda", enabled=False):
                    h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
                am_c = am.bool().cpu()
                for bi in range(s1 - s0):
                    gi = s0 + bi
                    offs = offs_b[bi].tolist()
                    vlen = int(am_c[bi].sum().item())
                    n_added = 0
                    for sec, c0_c, c1_c in span_lists[gi]:
                        if sec.provenance == "unknown":
                            continue
                        t_idxs = [ti for ti in range(vlen) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0_c) and (offs[ti][0] < c1_c)]
                        if not t_idxs:
                            continue
                        sp_h = h[bi, t_idxs]
                        vec = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
                        sec_embs.append(vec)
                        sec_roles.append(int(sec.role_id))
                        sec_facets.append(int(sec.facet_id))
                        sec_provs.append(int(sec.provenance_id))
                        n_added += 1
                    doc_lens.append(n_added)

            e_t = torch.stack(sec_embs, dim=0) if sec_embs else torch.empty((0, 2048), dtype=torch.bfloat16)
            torch.save({
                "docs": my_docs,
                "sec_embs": e_t,
                "sec_roles": torch.tensor(sec_roles, dtype=torch.uint8),
                "sec_facets": torch.tensor(sec_facets, dtype=torch.uint8),
                "sec_provs": torch.tensor(sec_provs, dtype=torch.uint8),
                "doc_lens": doc_lens,
            }, txt_dir / f"scenedocs_r{rank}.pt")
            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                parts = [torch.load(txt_dir / f"scenedocs_r{r}.pt", map_location="cpu", weights_only=False) for r in range(world_size)]
                all_d = [d for pt in parts for d in pt["docs"]]
                offs = [0]
                for pt in parts:
                    for ln in pt["doc_lens"]:
                        offs.append(offs[-1] + int(ln))
                torch.save({
                    "docs": all_d,
                    "sec_embs": torch.cat([pt["sec_embs"] for pt in parts], dim=0),
                    "sec_roles": torch.cat([pt["sec_roles"] for pt in parts], dim=0),
                    "sec_facets": torch.cat([pt["sec_facets"] for pt in parts], dim=0),
                    "sec_provs": torch.cat([pt["sec_provs"] for pt in parts], dim=0),
                    "sec_offsets": torch.tensor(offs, dtype=torch.int64),
                }, txt_dir / "scenedocs.pt")
                for r in range(world_size):
                    (txt_dir / f"scenedocs_r{r}.pt").unlink(missing_ok=True)
                print(f"[EDIT-CACHE r0 DOC] {len(all_d):,} unique target SceneDocs cached", flush=True)
            if dist.is_initialized():
                dist.barrier()

        del lm, base_m, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # PASS 4: Save Compact Integer-Indexed Pair Tables (O(1) Lookup!)
    # -----------------------------------------------------------------
    if rank == 0:
        img_index: Dict[str, Dict[str, int]] = {}
        for bname in sorted(by_bucket_imgs.keys()):
            d_b = torch.load(img_dir / f"{bname}.pt", map_location="cpu", weights_only=False)
            img_index[bname] = {p: idx for idx, p in enumerate(d_b["paths"])}
        pr_d = torch.load(txt_dir / "prompts.pt", map_location="cpu", weights_only=False)
        pr_index = {t: idx for idx, t in enumerate(pr_d["texts"])}
        dc_d = torch.load(txt_dir / "scenedocs.pt", map_location="cpu", weights_only=False)
        dc_index = {t: idx for idx, t in enumerate(dc_d["docs"])}

        def _index_split(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for r in rows:
                b = r["bucket"]
                si = img_index.get(b, {}).get(r["src_path"])
                di = img_index.get(b, {}).get(r["dst_path"])
                pi = pr_index.get(r["prompt_text"])
                if si is None or di is None or pi is None:
                    continue
                dci = dc_index.get(r.get("dst_scenedoc", ""), -1)
                out.append({
                    "pair_id": r["pair_id"],
                    "scene_family_id": r["scene_family_id"],
                    "bucket": b,
                    "direction": r["direction"],
                    "op_type": r["op_type"],
                    "tier": r["tier"],
                    "src_idx": int(si),
                    "dst_idx": int(di),
                    "prompt_idx": int(pi),
                    "doc_idx": int(dci),
                    "is_camera_orbit": bool(r["is_camera_orbit"]),
                    "camera_vec": r["camera_vec"],
                    "edit_bbox": r["edit_bbox"],
                    "prompt_text": r["prompt_text"],
                    "booru_tags_str": r["booru_tags_str"],
                    "src_path": r["src_path"],
                    "dst_path": r["dst_path"],
                })
            return out

        tr_idx = _index_split(train_pairs)
        va_idx = _index_split(val_pairs)
        (cache_dir / "train_pairs.json").write_text(json.dumps(tr_idx), encoding="utf-8")
        (cache_dir / "val_pairs.json").write_text(json.dumps(va_idx), encoding="utf-8")
        ready_file.write_text(json.dumps({
            "stage": stage,
            "train_pairs": len(tr_idx),
            "val_pairs": len(va_idx),
            "buckets": {b: len(v) for b, v in img_index.items()},
            "wall_sec": round(time.monotonic() - t0, 1),
        }, indent=2), encoding="utf-8")
        print(f"[EDIT-CACHE r0 DONE] {len(tr_idx):,} train + {len(va_idx):,} val pairs indexed in {time.monotonic()-t0:.1f}s!", flush=True)
    if dist.is_initialized():
        dist.barrier()
    return cache_dir


# --------------------------------------------------------------------------- In-RAM O(1) Paired Edit Store

class PairedSceneEditStore:
    """Fast O(1) store for deduplicated paired edit latents, 3D undertones, prompts, and SceneDocs."""

    def __init__(self, cache_dir: Path, *, split: str = "train") -> None:
        self.cache_dir = Path(cache_dir)
        self.split = str(split)
        self.pairs: List[Dict[str, Any]] = json.loads((self.cache_dir / f"{split}_pairs.json").read_text(encoding="utf-8"))

        # Load deduplicated image tensors per bucket (compact ~1-2 GB total in RAM!)
        self.images: Dict[str, Dict[str, torch.Tensor]] = {}
        img_dir = self.cache_dir / "images"
        for p in sorted(img_dir.glob("*.pt")):
            bname = p.stem
            if bname in ALL_CHICKEN_BUCKETS:
                self.images[bname] = torch.load(p, map_location="cpu", weights_only=False)

        txt_dir = self.cache_dir / "text"
        pr_d = torch.load(txt_dir / "prompts.pt", map_location="cpu", weights_only=False)
        self.cond_flat: torch.Tensor = pr_d["cond_flat"]
        self.cond_offsets: torch.Tensor = pr_d["cond_offsets"]

        dc_d = torch.load(txt_dir / "scenedocs.pt", map_location="cpu", weights_only=False)
        self.sec_embs: torch.Tensor = dc_d["sec_embs"]
        self.sec_roles: torch.Tensor = dc_d["sec_roles"]
        self.sec_facets: torch.Tensor = dc_d["sec_facets"]
        self.sec_provs: torch.Tensor = dc_d["sec_provs"]
        self.sec_offsets: torch.Tensor = dc_d["sec_offsets"]

        u_d = torch.load(txt_dir / "uncond.pt", map_location="cpu", weights_only=False)
        self.uncond_emb: torch.Tensor = u_d["uncond_emb"]
        self.uncond_mask: torch.Tensor = u_d["uncond_mask"]

        # Group pair indices by bucket & compute balanced direction × op_type sampling weights!
        self.by_bucket: Dict[str, List[int]] = collections.defaultdict(list)
        self.bucket_weights: Dict[str, List[float]] = {}
        for idx, r in enumerate(self.pairs):
            if r["bucket"] in self.images:
                self.by_bucket[r["bucket"]].append(idx)

        # Compute exact hierarchical (direction_group -> semantic subbucket) sampling weights inside each bucket!
        # Prevents 47 distinct `A->B` cross_facet strings from swallowing >50% of every microbatch.
        self.bucket_totals: Dict[str, int] = {}
        self.effective_dir_pct: Dict[str, float] = collections.defaultdict(float)
        self.effective_subbucket_pct: Dict[str, float] = collections.defaultdict(float)
        total_bkt_mass = 0.0
        for bname, idxs in self.by_bucket.items():
            self.bucket_totals[bname] = len(idxs)
            grp_sub_counts: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
            pair_labels: List[Tuple[str, str]] = []
            for i in idxs:
                dg, sb = classify_edit_sampling_subbucket(self.pairs[i])
                pair_labels.append((dg, sb))
                grp_sub_counts[dg][sb] += 1

            # Normalize present direction groups to sum to 1.0
            active_dgs = {dg: DIRECTION_GROUP_WEIGHTS.get(dg, 0.15) for dg in grp_sub_counts.keys()}
            dg_sum = sum(active_dgs.values()) or 1.0
            dg_probs = {dg: w / dg_sum for dg, w in active_dgs.items()}

            # Within each direction group, normalize present subbuckets cleanly
            sub_probs: Dict[str, Dict[str, float]] = {}
            for dg, sc in grp_sub_counts.items():
                if dg == "cross_facet":
                    # Pool cross_facet cleanly: 25% cross-camera, 75% cross-general (no 47x explosion!)
                    raw_sw = {sb: (0.25 if sb == "cross_camera" else 0.75) for sb in sc.keys()}
                else:
                    raw_sw = {sb: ATOMIC_SUBBUCKET_WEIGHTS.get(sb, 0.03) for sb in sc.keys()}
                sw_sum = sum(raw_sw.values()) or 1.0
                sub_probs[dg] = {sb: w / sw_sum for sb, w in raw_sw.items()}

            ws_raw: List[float] = []
            for dg, sb in pair_labels:
                p_pair = (dg_probs[dg] * sub_probs[dg][sb]) / max(1, grp_sub_counts[dg][sb])
                ws_raw.append(float(p_pair))
            # Anti-overfit guardrail: cap any individual pair's sampling probability at 6.0x uniform
            # so tiny sub-buckets (e.g. 80 rows) can NEVER be repeated hundreds of times per run!
            u_mean = (sum(ws_raw) / max(1, len(ws_raw))) if ws_raw else 1.0
            w_cap = 6.0 * u_mean
            ws = [min(w, w_cap) for w in ws_raw]
            w_sum = sum(ws) or 1.0
            ws = [w / w_sum for w in ws]
            self.bucket_weights[bname] = ws

            b_mass = float(len(idxs))
            total_bkt_mass += b_mass
            for (dg, sb), w_norm in zip(pair_labels, ws):
                self.effective_dir_pct[dg] += b_mass * w_norm
                self.effective_subbucket_pct[sb] += b_mass * w_norm

        if total_bkt_mass > 0:
            self.effective_dir_pct = {k: round(100.0 * v / total_bkt_mass, 2) for k, v in sorted(self.effective_dir_pct.items(), key=lambda x: -x[1])}
            self.effective_subbucket_pct = {k: round(100.0 * v / total_bkt_mass, 2) for k, v in sorted(self.effective_subbucket_pct.items(), key=lambda x: -x[1])}

        self.available_buckets: List[str] = sorted(self.by_bucket.keys())
        self.bucket_schedule_weights: List[float] = [float(self.bucket_totals[b]) for b in self.available_buckets]

    def sample_bucket_name(self, rng: random.Random) -> str:
        return rng.choices(self.available_buckets, weights=self.bucket_schedule_weights, k=1)[0]

    def sample_edit_microbatch(
        self,
        bucket_name: str,
        batch_size: int,
        rng: random.Random,
        *,
        pin_memory: bool = False,
        apply_dropout: bool = True,
    ) -> Dict[str, Any]:
        """Assemble a homogeneous-shape edit microbatch with 3-way CFG + modality + 3D dropout."""
        idxs = self.by_bucket[bucket_name]
        ws = self.bucket_weights[bucket_name]
        chosen = rng.choices(idxs, weights=ws, k=int(batch_size))
        return self.collate_pair_indices(chosen, bucket_name, rng, pin_memory=pin_memory, apply_dropout=apply_dropout)

    def collate_pair_indices(
        self,
        pair_indices: Sequence[int],
        bucket_name: str,
        rng: random.Random,
        *,
        pin_memory: bool = False,
        apply_dropout: bool = True,
    ) -> Dict[str, Any]:
        spec = ALL_CHICKEN_BUCKETS[bucket_name]
        img_b = self.images[bucket_name]
        B = len(pair_indices)

        src_ids = [self.pairs[i]["src_idx"] for i in pair_indices]
        dst_ids = [self.pairs[i]["dst_idx"] for i in pair_indices]

        z_src = img_b["latents"][src_ids].float()
        z_dst = img_b["latents"][dst_ids].float()
        u_l0_dst = img_b["u_l0"][dst_ids].float()
        u_l2_dst = img_b["u_l2"][dst_ids].float()
        cm_l2_dst = img_b["cm_l2"][dst_ids].long()

        # Collate ragged edit prompt embeddings
        cond_list: List[torch.Tensor] = []
        max_len = 1
        for pi in pair_indices:
            pr_i = self.pairs[pi]["prompt_idx"]
            o0, o1 = int(self.cond_offsets[pr_i].item()), int(self.cond_offsets[pr_i + 1].item())
            c = self.cond_flat[o0:o1]
            cond_list.append(c)
            if c.shape[0] > max_len:
                max_len = int(c.shape[0])
        cond = torch.zeros((B, max_len, 2048), dtype=torch.bfloat16)
        cmask = torch.zeros((B, max_len), dtype=torch.bool)
        for bi, c in enumerate(cond_list):
            ln = int(c.shape[0])
            cond[bi, :ln] = c
            cmask[bi, :ln] = True

        # Collate ragged target SceneDoc sections
        sec_embs = torch.zeros((B, MAX_SCENE_SECTIONS, 2048), dtype=torch.bfloat16)
        sec_roles = torch.zeros((B, MAX_SCENE_SECTIONS), dtype=torch.long)
        sec_facets = torch.zeros((B, MAX_SCENE_SECTIONS), dtype=torch.long)
        sec_provs = torch.full((B, MAX_SCENE_SECTIONS), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        sec_valid = torch.zeros((B, MAX_SCENE_SECTIONS), dtype=torch.bool)
        for bi, pi in enumerate(pair_indices):
            di = self.pairs[pi]["doc_idx"]
            if di >= 0:
                s0, s1 = int(self.sec_offsets[di].item()), int(self.sec_offsets[di + 1].item())
                n_s = min(MAX_SCENE_SECTIONS, max(0, s1 - s0))
                if n_s > 0:
                    sec_embs[bi, :n_s] = self.sec_embs[s0 : s0 + n_s]
                    sec_roles[bi, :n_s] = self.sec_roles[s0 : s0 + n_s].long()
                    sec_facets[bi, :n_s] = self.sec_facets[s0 : s0 + n_s].long()
                    sec_provs[bi, :n_s] = self.sec_provs[s0 : s0 + n_s].long()
                    sec_valid[bi, :n_s] = True

        cam_vec = torch.tensor([self.pairs[pi]["camera_vec"] for pi in pair_indices], dtype=torch.float32)
        cam_act = torch.tensor([1.0 if self.pairs[pi]["is_camera_orbit"] else 0.0 for pi in pair_indices], dtype=torch.float32)
        edit_bb = torch.tensor([self.pairs[pi]["edit_bbox"] for pi in pair_indices], dtype=torch.float32)
        is_rem = torch.tensor([self.pairs[pi]["op_type"] == "spatial_remove" for pi in pair_indices], dtype=torch.bool)

        u_emb_trim = self.uncond_emb[0, :max_len]
        u_msk_trim = self.uncond_mask[0, :max_len]
        if u_emb_trim.shape[0] < max_len:
            pad_e = torch.zeros((max_len, 2048), dtype=u_emb_trim.dtype)
            pad_m = torch.zeros((max_len,), dtype=torch.bool)
            pad_e[: u_emb_trim.shape[0]] = u_emb_trim
            pad_m[: u_msk_trim.shape[0]] = u_msk_trim
            u_emb_trim, u_msk_trim = pad_e, pad_m

        ref_act = torch.ones((B,), dtype=torch.float32)
        u_ins, looses, actives_3d, facet_only = [], [], [], []
        for bi in range(B):
            # Target 3D blobs active 35% of the time (so BOTH pure text+img edit AND 3D-blob edit work!)
            r3d = rng.random() if apply_dropout else 0.99
            if r3d < 0.15:
                sig = rng.uniform(2.0, 4.5)
                u_in = coarsen_undertone_to_soft_blob(u_l0_dst[bi], sigma=sig)
                loose, act3 = 0.25 + 0.30 * ((sig - 2.0) / 2.5), 1.0
            elif r3d < 0.35:
                u_in, loose, act3 = u_l2_dst[bi], rng.uniform(0.60, 0.85), 1.0
            else:
                u_in, loose, act3 = u_l0_dst[bi], 0.0, 0.0

            f_only = False
            if apply_dropout:
                # Dual-Scale CFG alignment (strictly matching `sample_edit_midpoint_ode` branches —
                # never trains an unused `ref_active=0 + edit_instruction` memorization path!):
                #   8% v_uncond | 12% v_img | 28% Instruction-ONLY | 17% SceneDoc-ONLY | 35% Full Dual
                r_cfg = rng.random()
                if r_cfg < 0.08:
                    # Pure unconditional (`v_uncond`): drop z_src, text, SceneDoc, camera, 3D, AND spatial edit boost!
                    ref_act[bi] = 0.0
                    z_src[bi].zero_()
                    cond[bi].copy_(u_emb_trim)
                    cmask[bi].copy_(u_msk_trim)
                    sec_valid[bi].zero_()
                    cam_act[bi] = 0.0
                    act3 = 0.0
                    edit_bb[bi].zero_()
                    is_rem[bi] = False
                elif r_cfg < 0.20:
                    # Image-only (`v_img` for Dual-Scale CFG): keep z_src, drop text, SceneDoc, camera, 3D, AND spatial edit boost!
                    cond[bi].copy_(u_emb_trim)
                    cmask[bi].copy_(u_msk_trim)
                    sec_valid[bi].zero_()
                    cam_act[bi] = 0.0
                    act3 = 0.0
                    edit_bb[bi].zero_()
                    is_rem[bi] = False
                elif r_cfg < 0.48:
                    # Instruction / Booru Tags ONLY (no target SceneDoc required at inference!)
                    sec_valid[bi].zero_()
                elif r_cfg < 0.65 and bool(sec_valid[bi].any()):
                    # Target SceneDoc ONLY (pure structured SceneDoc-driven scene shift; guarded against doc_idx < 0!)
                    cond[bi].copy_(u_emb_trim)
                    cmask[bi].copy_(u_msk_trim)
                    f_only = rng.random() < 0.30
                else:
                    # Full Dual Instruction + Target SceneDoc (+ 5D Camera if camera orbit!)
                    f_only = rng.random() < 0.30
                    # Randomly drop camera_vec 25% of camera orbits so text/booru tags ALSO drive camera alone!
                    if cam_act[bi] > 0.5 and rng.random() < 0.25:
                        cam_act[bi] = 0.0

            u_ins.append(u_in)
            looses.append(loose)
            actives_3d.append(act3)
            facet_only.append(f_only)

        out: Dict[str, Any] = {
            "spec": spec,
            "is_edit": True,
            "is_remove": is_rem,
            "z_src": z_src,
            "x0": z_dst,
            "ref_active": ref_act,
            "camera_vec": cam_vec,
            "camera_active": cam_act,
            "cond": cond,
            "cmask": cmask,
            "sec_embs": sec_embs,
            "sec_roles": sec_roles,
            "sec_facets": sec_facets,
            "sec_provs": sec_provs,
            "sec_valid": sec_valid,
            "facet_only": torch.tensor(facet_only, dtype=torch.bool),
            "u_in": torch.stack(u_ins, dim=0),
            "u_gt": u_l0_dst,
            "cm_l2": cm_l2_dst,
            "edit_bbox": edit_bb,
            "loose": torch.tensor(looses, dtype=torch.float32),
            "active": torch.tensor(actives_3d, dtype=torch.float32),
        }
        if pin_memory:
            for k, v in out.items():
                if isinstance(v, torch.Tensor):
                    out[k] = v.pin_memory()
        return out
