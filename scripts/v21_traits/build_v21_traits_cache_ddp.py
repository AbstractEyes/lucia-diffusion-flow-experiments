#!/usr/bin/env python3
"""Phase 1B Multi-GPU DDP Hierarchical Segmentation Tree + Tri-Format/Triple-Depth Captioning + 1024px Dual-Mask Cache Builder.

Builds the dedicated `chicken-run-v2.1` trait cache at `/workspace/caches/core_v2_1_traits`
(NEVER modifying `/workspace/caches/core_v2_unified`!) across all verified Phase 1A Parquet splits
in `/workspace/datasets/core_v2_1_traits/<split>/shard_*.parquet` (~120,000 pure Apache-2.0 / CC0-1.0 rows).

4 Decoupled, Shard-Atomic, 100%-Resumable Phases:
  1. `--phase index`:
     - Rank 0 scans all verified Parquet shards under `--src-root`, assigns deterministic `shard_id`s
       and exact `BUCKETS_1024` aspect buckets, writes `shard_specs.json` + `cache_index.json`.
  2. `--phase seg_cap`:
     - All GPUs process assigned shards in parallel:
       * Fits every image ONCE to its exact `BUCKETS_1024` `(target_w, target_h)` so segmentation ROIs
         and `64x64` (`gh x gw`) patch masks are 100% pixel-aligned with FLUX.2 latents (0px drift!).
       * Tier 0-4 Hierarchical Segmentation Tree (100% Apache-2.0):
           - Isolated `/content/mp_venv` MediaPipe Hands (21-pt) + FaceMesh (468-pt iris + cheeks/forehead
             CIELAB ITA° + MST 1..10) + Pose (33-pt full-body limb skeleton + wrist/knee/ankle halos)
           - `IDEA-Research/grounding-dino-base` (Apache-2.0, native `transformers>=5.0`, zero remote code!)
             for multi-person instances, pets, wheelchairs, prosthetics, tattoos, props, and signs
           - `RapidOCR` (Apache-2.0) exact 4-point text polygon boxes on signage/OCR rows
       * Runs `ResolutionPotentialArbitrator` (16x16px / 4,096-token Nyquist thresholds) to arbitrate
         every ROI (`RESOLVABLE` / `MARGINAL` / `SUB_RES`) and prune sub-resolution micro-claims!
       * Tri-Format Conditioning (`Qwen/Qwen3.5-9B`): generates structured grounded `short_tags`,
         `plain_caption`, and `large_composite` anchored on measured MST/demographic/OCR/entity-order!
       * Triple-Depth SceneDocs (`/workspace/models/lucia-9b-v12-merged` or LoRA fallback): generates
         aligned `scenedoc_quick`, `scenedoc_medium`, `scenedoc_deep` using `format_lucia_image_prompt`!
       * Saves compact zstd sidecar `meta/s{sid:04d}_seg_cap.parquet` (NO image bytes).
  3. `--phase text`:
     - All GPUs encode all 4 text conditioning formats (`tags`, `plain`, `tagcap`, `composite`) AND
       all 3 SceneDoc depths (`sec_quick`, `sec_medium`, `sec_deep`) with `Qwen/Qwen3.5-2B` +
       `AbstractPhil/qwen3.5-2b-think-symbolic-image` LoRA -> `text_v21/s{sid:04d}.pt`.
  4. `--phase vision`:
     - All GPUs encode `BUCKETS_1024` FLUX.2 VAE normalized latents (`bfloat16`), `geo512` 3D spine
       (`Depth-Anything-V2-Small-hf` + `fit_primitive_blobs_from_masks_and_depth`), AND exact `gh x gw`
       Dual-Aligned Mask Bundles (`spatial_weight`, `teacher_anchor_mask`, `entity_cluster_map`,
       `weakness_union_mask`) -> `vision_v21/s{sid:04d}_lat1024_masks.pt` + `s{sid:04d}_geo512.pt`.
     - Rank 0 also renders `_phase1b_mask_overlay_audit_24.png` showing `[Image | Weakness Weight Heatmap |
       Entity Cluster Map]` across 24 diverse rows for mandatory visual verification before Phase 2!
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import gc
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_CORE_V2_DIR = _SCRIPTS_DIR / "core_v2_factory"
_REPO_SRC = _SCRIPTS_DIR.parent / "src"
for _p in (str(_REPO_SRC), str(_SCRIPTS_DIR), str(_CORE_V2_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# Base Phase 0 weakness sampling priority by dataset split (can be overridden dynamically in Phase 2/3!)
V21_DEFAULT_SPLIT_WEIGHTS: Dict[str, float] = {
    "v21_synth_hands_apache": 2.20,
    "v21_synth_fullbody_poses_apache": 2.10,
    "v21_synth_multi_entity_apache": 1.65,
    "v21_synth_race_mst_light_apache": 1.45,
    "v21_synth_niche_ocr_apache": 1.35,
    "v21_owned_apache_wave9_synth": 0.50,
    "v21_megalith_cc0_traits": 0.0,  # Quarantined after Phase 1A visual audit (~50% watermarks/PIP-frames/empty landscapes)
    "v21_real_hand_crops_from_vol_cc0": 2.40,  # Visually verified real CC0 5-finger macro hand crops (bone_sanity>=0.92)
    "v21_pd12m_cc0_hand_crops": 2.40,
    "v21_megalith_cc0_hand_crops": 2.40,
    "v21_megalith_cc0_traits_v2": 1.40,  # Visually verified 23/24 crisp borderless real CC0 human poses/hands
    "v21_megalith_cc0_skeleton_poses": 2.00,  # 18-bucket MediaPipe Heavy-Pose verified CC0-1.0 arm x leg x camera angles
    "v21_anime_clean_divA_solidbg": 1.85,  # Human-squashed clean Apache-2.0 Qwen-2512 solid pastel studio backdrop anime
    "v21_anime_clean_divB_compbg": 2.15,  # Human-squashed clean Apache-2.0 + MIT BiRefNet_HR open-floor superimposed-BG anime
    "v21_3d_controlled_qwen_gaps": 2.20,  # 3D-rig-guided Qwen-Image-Edit-2511 rare pose/angle weakspot fills
    "v21_pd12m_cc0_traits": 0.0,  # Quarantined after visual audit (~50% museum statues/paintings/buildings/upside-down)
    "v21_wikimedia_niche_sniper_cc0": 0.0,  # Hold at 0.0 until road-sign / burst-frame cleanup pass
    "v21_pxhere_cc0_traits": 0.0,  # Terminated low-yield (post-2018 uploads)
    "v21_pxhere_cc0_hand_crops": 0.0,
}

# GroundingDINO open-vocab prompt covering all Phase 0 entities, limbs/hands, props, and niche traits
GDINO_TEXT_PROMPT = "person . hand . face . dog . cat . wheelchair . prosthetic arm . tattoo . sign . mug . umbrella . guitar . bicycle ."


# --------------------------------------------------------------------------- Isolated `/content/mp_venv` Full-Tree Worker

def _compute_cielab_ita(rgb_pixels: np.ndarray) -> Dict[str, Any]:
    if rgb_pixels.size == 0:
        return {"ita_deg": None, "L_star": None, "b_star": None, "mst_approx": None, "n_px": 0}
    rgb = rgb_pixels.astype(np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    X = lin[:, 0] * 0.4124564 + lin[:, 1] * 0.3575761 + lin[:, 2] * 0.1804375
    Y = lin[:, 0] * 0.2126729 + lin[:, 1] * 0.7151522 + lin[:, 2] * 0.0721750
    Z = lin[:, 0] * 0.0193339 + lin[:, 1] * 0.1191920 + lin[:, 2] * 0.9503041
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 1e-12)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(X / 0.95047), _f(Y), _f(Z / 1.08883)
    L = 116.0 * fy - 16.0
    b = 200.0 * (fy - fz)
    lo, hi = np.percentile(L, [15, 85])
    keep = (L >= lo) & (L <= hi)
    if keep.sum() < 16:
        keep = np.ones_like(L, dtype=bool)
    Lm, bm = float(np.median(L[keep])), float(np.median(b[keep]))
    ita = float(math.degrees(math.atan2(Lm - 50.0, max(abs(bm), 1e-3) * (1.0 if bm >= 0 else -1.0))))
    thresholds = ((55, 1), (45, 2), (35, 3), (25, 4), (15, 5), (5, 6), (-10, 7), (-28, 8), (-45, 9))
    mst = 10
    for thr, val in thresholds:
        if ita >= thr:
            mst = val
            break
    return {"ita_deg": round(ita, 2), "L_star": round(Lm, 2), "b_star": round(bm, 2), "mst_approx": int(mst), "n_px": int(keep.sum())}


def _run_mp_seg_worker(manifest_in: str, manifest_out: str) -> int:
    """Isolated `/content/mp_venv/bin/python` worker extracting Tier 2-4 human ROIs (hands, eyes, face skin, limbs)."""
    jobs = json.loads(Path(manifest_in).read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}
    try:
        import mediapipe as mp  # type: ignore

        hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4, min_detection_confidence=0.32)
        face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=3, refine_landmarks=True, min_detection_confidence=0.35)
        pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.35)
        mp_ok = True
    except Exception as exc:
        hands = face_mesh = pose = None
        mp_ok = False
        print(f"[MP-SEG WARN] {exc}", flush=True)

    cheek_groups = (
        [10, 67, 109, 108, 151, 337, 338, 297],
        [50, 101, 118, 117, 123, 187, 205, 36],
        [280, 330, 347, 346, 352, 411, 425, 266],
    )
    eye_left_idx = [33, 133, 159, 145, 160, 144]
    eye_right_idx = [362, 263, 386, 374, 385, 380]

    for j in jobs:
        sid = str(j["sample_id"])
        rec: Dict[str, Any] = {"mp_ok": mp_ok, "rois": [], "skin": None, "pose_kpts": 0}
        try:
            with Image.open(j["path"]) as im0:
                im = im0.convert("RGB")
            w, h = im.size
            arr = np.asarray(im)
            rois: List[Dict[str, Any]] = []

            # 1) Tier 3: MediaPipe Hands (expanded 12% around knuckles/wrist + contact halo!)
            if hands is not None:
                hres = hands.process(arr)
                if hres.multi_hand_landmarks:
                    for lms in hres.multi_hand_landmarks:
                        pts = np.array([[lm.x * w, lm.y * h] for lm in lms.landmark], dtype=np.float32)
                        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                        pad_x, pad_y = max(8.0, (x1 - x0) * 0.16), max(8.0, (y1 - y0) * 0.16)
                        hx0, hy0, hx1, hy1 = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y), min(float(w), x1 + pad_x), min(float(h), y1 + pad_y)
                        rois.append({"kind": "hand", "bbox_px": [round(hx0, 1), round(hy0, 1), round(hx1, 1), round(hy1, 1)], "src": "mp_hand"})
                        # Contact halo (slightly wider ring around gripping hand)
                        cx0, cy0, cx1, cy1 = max(0.0, hx0 - 16.0), max(0.0, hy0 - 16.0), min(float(w), hx1 + 16.0), min(float(h), hy1 + 16.0)
                        rois.append({"kind": "contact_halo", "bbox_px": [round(cx0, 1), round(cy0, 1), round(cx1, 1), round(cy1, 1)], "src": "mp_hand_halo"})

            # 2) Tier 2 & 3: FaceMesh -> face_skin bbox + exact left/right eye_iris boxes + CIELAB ITA°
            if face_mesh is not None:
                fres = face_mesh.process(arr)
                if fres.multi_face_landmarks:
                    for fi, flms in enumerate(fres.multi_face_landmarks):
                        lms = flms.landmark
                        fpts = np.array([[lm.x * w, lm.y * h] for lm in lms[:468]], dtype=np.float32)
                        fx0, fy0 = max(0.0, float(fpts[:, 0].min())), max(0.0, float(fpts[:, 1].min()))
                        fx1, fy1 = min(float(w), float(fpts[:, 0].max())), min(float(h), float(fpts[:, 1].max()))
                        rois.append({"kind": "face_skin", "bbox_px": [round(fx0, 1), round(fy0, 1), round(fx1, 1), round(fy1, 1)], "src": "mp_face"})
                        for e_idx in (eye_left_idx, eye_right_idx):
                            epts = np.array([[lms[k].x * w, lms[k].y * h] for k in e_idx], dtype=np.float32)
                            ex0, ey0 = max(0.0, float(epts[:, 0].min()) - 6.0), max(0.0, float(epts[:, 1].min()) - 6.0)
                            ex1, ey1 = min(float(w), float(epts[:, 0].max()) + 6.0), min(float(h), float(epts[:, 1].max()) + 6.0)
                            rois.append({"kind": "eye_iris", "bbox_px": [round(ex0, 1), round(ey0, 1), round(ex1, 1), round(ey1, 1)], "src": "mp_eye"})
                        if fi == 0:
                            mask = Image.new("L", (w, h), 0)
                            dr = ImageDraw.Draw(mask)
                            for grp in cheek_groups:
                                dr.polygon([(float(lms[k].x * w), float(lms[k].y * h)) for k in grp], fill=255)
                            px = arr[np.asarray(mask) > 128]
                            rec["skin"] = _compute_cielab_ita(px)

            # 3) Tier 2: Full-body Pose skeleton -> limbs_body ROI + wrist fallback if mp_hand missed
            if pose is not None:
                pres = pose.process(arr)
                if pres.pose_landmarks:
                    pl = pres.pose_landmarks.landmark
                    vis_pts = [[lm.x * w, lm.y * h] for lm in pl if lm.visibility >= 0.35 and 0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0]
                    rec["pose_kpts"] = len(vis_pts)
                    if len(vis_pts) >= 8:
                        vp = np.array(vis_pts, dtype=np.float32)
                        px0, py0 = max(0.0, float(vp[:, 0].min()) - 24.0), max(0.0, float(vp[:, 1].min()) - 24.0)
                        px1, py1 = min(float(w), float(vp[:, 0].max()) + 24.0), min(float(h), float(vp[:, 1].max()) + 24.0)
                        rois.append({"kind": "limbs_body", "bbox_px": [round(px0, 1), round(py0, 1), round(px1, 1), round(py1, 1)], "src": "mp_pose"})
                    # If no mp_hand found, add wrist-centered fallback hand ROI so anime/3D/partial hands still get localized!
                    if not any(r["kind"] == "hand" for r in rois):
                        for wi in (15, 16, 19, 20):
                            if pl[wi].visibility >= 0.40 and 0.03 <= pl[wi].x <= 0.97 and 0.03 <= pl[wi].y <= 0.97:
                                wx, wy = pl[wi].x * w, pl[wi].y * h
                                rad = max(36.0, min(w, h) * 0.065)
                                rois.append({
                                    "kind": "hand",
                                    "bbox_px": [round(max(0.0, wx - rad), 1), round(max(0.0, wy - rad), 1), round(min(float(w), wx + rad), 1), round(min(float(h), wy + rad), 1)],
                                    "src": "mp_wrist_fallback",
                                })

            rec["rois"] = rois
        except Exception as exc:
            rec["error"] = str(exc)[:160]
        out[sid] = rec

    for m in (hands, face_mesh, pose):
        if m is not None:
            try:
                m.close()
            except Exception:
                pass
    Path(manifest_out).write_text(json.dumps(out), encoding="utf-8")
    return 0


def _atomic_torch_save(obj: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    import torch
    torch.save(obj, tmp)
    os.replace(tmp, dst)


def _run_mp_seg_batch(mp_python: str, jobs: List[Dict[str, Any]], tmp_dir: Path, workers: int = 4) -> Dict[str, Any]:
    if not jobs:
        return {}
    n_sub = max(1, min(int(workers), len(jobs)))
    chunks = [jobs[i::n_sub] for i in range(n_sub)]
    procs: List[Tuple[subprocess.Popen, Path]] = []
    for k, ch in enumerate(chunks):
        fin = tmp_dir / f"mpseg_in_{k}.json"
        fout = tmp_dir / f"mpseg_out_{k}.json"
        fin.write_text(json.dumps(ch), encoding="utf-8")
        p = subprocess.Popen(
            [mp_python, str(Path(__file__).resolve()), "--mp-seg-manifest", str(fin), str(fout)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append((p, fout))
    merged: Dict[str, Any] = {}
    for p, fout in procs:
        _, err = p.communicate(timeout=600)
        if p.returncode != 0:
            print(f"[MP-SEG WARN] rc={p.returncode}: {err.decode('utf-8', 'ignore')[:200]}", flush=True)
        if fout.is_file():
            merged.update(json.loads(fout.read_text(encoding="utf-8")))
    return merged


# --------------------------------------------------------------------------- Phase 1: Index Verified Phase 1A Shards

def run_phase_index(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq
    from lucia_flow_exp.chicken_run.core_v2_store import BUCKET_LIST_BY_STAGE, bucket_index_for_stage

    src_root = Path(args.src_root)
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    allow_splits = {s.strip() for s in args.splits.split(",") if s.strip()} if args.splits else None

    specs_path = cache_root / "shard_specs.json"
    shard_specs: List[Dict[str, Any]] = []
    existing_paths: set = set()
    next_sid = 0
    if specs_path.is_file():
        existing_specs = json.loads(specs_path.read_text(encoding="utf-8"))
        for sp in existing_specs:
            shard_specs.append(sp)
            existing_paths.add(str(sp["parquet_path"]))
            next_sid = max(next_sid, int(sp["shard_id"]) + 1)
        print(f"[INDEX APPEND-SAFE] Preserved {len(shard_specs)} existing shard specs (next_sid={next_sid})", flush=True)

    split_counts = collections.Counter()
    bucket_counts = collections.Counter()
    total_rows = 0
    for sp in shard_specs:
        split_counts[str(sp["split_name"])] += int(sp["n_rows"])
        total_rows += int(sp["n_rows"])
        for bn, cnt in (sp.get("bucket_counts") or {}).items():
            bucket_counts[str(bn)] += int(cnt)

    added_shards = 0
    for ds_dir in sorted(p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        ds_name = ds_dir.name
        if allow_splits and ds_name not in allow_splits:
            continue
        if (not allow_splits) and float(V21_DEFAULT_SPLIT_WEIGHTS.get(ds_name, 1.0)) <= 0.0:
            print(f"[INDEX SKIP] Quarantined / zero-weight split skipped: {ds_name}", flush=True)
            continue
        pqs = sorted(ds_dir.glob("shard_*.parquet"))
        if not pqs:
            continue
        for pq_p in pqs:
            if str(pq_p) in existing_paths:
                continue
            pf = pq.ParquetFile(pq_p)
            n = int(pf.metadata.num_rows)
            if n <= 0:
                continue
            cols = [c for c in ("width", "height") if c in pf.schema.names]
            sh_b = collections.Counter()
            if len(cols) == 2:
                t = pf.read(columns=cols)
                for w, h in zip(t["width"].to_pylist(), t["height"].to_pylist()):
                    bi = bucket_index_for_stage(int(w or 1024), int(h or 1024), "1024")
                    if bi < 0:
                        bi = 0
                    bn = BUCKET_LIST_BY_STAGE["1024"][bi].name
                    sh_b[bn] += 1
                    bucket_counts[bn] += 1
            else:
                sh_b["1024x1024"] = n
                bucket_counts["1024x1024"] += n

            sid = next_sid
            next_sid += 1
            added_shards += 1
            shard_specs.append({
                "shard_id": sid,
                "split_name": ds_name,
                "parquet_path": str(pq_p),
                "n_rows": n,
                "base_weight": float(V21_DEFAULT_SPLIT_WEIGHTS.get(ds_name, 1.0)),
                "bucket_counts": dict(sh_b),
            })
            existing_paths.add(str(pq_p))
            split_counts[ds_name] += n
            total_rows += n

    if not shard_specs:
        raise RuntimeError(f"No shard_*.parquet files found under {src_root}")

    specs_path.write_text(json.dumps(shard_specs, indent=2), encoding="utf-8")
    idx_rec = {
        "schema": "core_v2_1_traits_cache_v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "src_root": str(src_root),
        "total_shards": len(shard_specs),
        "added_shards": added_shards,
        "total_rows": total_rows,
        "split_counts": dict(sorted(split_counts.items())),
        "bucket_counts_1024": dict(sorted(bucket_counts.items())),
    }
    (cache_root / "cache_index.json").write_text(json.dumps(idx_rec, indent=2), encoding="utf-8")
    print("[PHASE 1B INDEX]", json.dumps(idx_rec, indent=2), flush=True)
    return 0


# --------------------------------------------------------------------------- Phase 2: Segmentation Tree + Tri-Format & 3-Depth Captioning

def _extract_json_obj(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    if "```" in s:
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _detect_gdino_rois(
    gdino_proc: Any,
    gdino_model: Any,
    images: Sequence[Image.Image],
    device: Any,
    *,
    batch_size: int = 16,
    box_threshold: float = 0.28,
    text_threshold: float = 0.24,
) -> List[List[Dict[str, Any]]]:
    """Run native Apache-2.0 `IDEA-Research/grounding-dino-base` returning Tier 1-3 entity & niche ROIs."""
    import torch

    out_all: List[List[Dict[str, Any]]] = []
    for i0 in range(0, len(images), batch_size):
        sub = list(images[i0 : i0 + batch_size])
        sizes = [(im.height, im.width) for im in sub]
        inputs = gdino_proc(images=sub, text=[GDINO_TEXT_PROMPT] * len(sub), return_tensors="pt", padding=True).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outputs = gdino_model(**inputs)
        try:
            results = gdino_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=sizes,
            )
        except TypeError:
            results = gdino_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=sizes,
            )
        for res in results:
            rois: List[Dict[str, Any]] = []
            boxes = res["boxes"].detach().cpu().tolist()
            labels = res.get("text_labels") or res.get("labels") or []
            scores = res["scores"].detach().cpu().tolist()
            # Collect person/pet instances sorted left-to-right for deterministic SceneBlobBridge slot assignment (1..8)!
            entity_boxes: List[Tuple[float, List[float], str]] = []
            for bb, lbl_raw, sc in zip(boxes, labels, scores):
                lbl = str(lbl_raw).lower().strip()
                bb_r = [round(float(v), 1) for v in bb]
                if "hand" in lbl:
                    rois.append({"kind": "hand", "bbox_px": bb_r, "src": "gdino", "score": round(float(sc), 3)})
                elif "face" in lbl:
                    rois.append({"kind": "face_skin", "bbox_px": bb_r, "src": "gdino", "score": round(float(sc), 3)})
                elif any(k in lbl for k in ("wheelchair", "prosthetic", "tattoo")):
                    rois.append({"kind": "niche_roi", "bbox_px": bb_r, "src": f"gdino_{lbl[:14]}", "score": round(float(sc), 3)})
                elif "sign" in lbl:
                    rois.append({"kind": "ocr_text", "bbox_px": bb_r, "src": "gdino_sign", "score": round(float(sc), 3)})
                elif any(k in lbl for k in ("person", "dog", "cat", "bicycle", "guitar", "umbrella", "mug")):
                    cx = 0.5 * (bb_r[0] + bb_r[2])
                    entity_boxes.append((cx, bb_r, lbl))
            entity_boxes.sort(key=lambda x: x[0])
            for slot_idx, (_cx, bb_r, lbl) in enumerate(entity_boxes[:8], start=1):
                rois.append({
                    "kind": "entity_instance",
                    "bbox_px": bb_r,
                    "entity_slot": slot_idx,
                    "src": f"gdino_{lbl[:12]}",
                })
                if "person" in lbl:
                    rois.append({"kind": "limbs_body", "bbox_px": bb_r, "src": "gdino_person"})
            out_all.append(rois)
    return out_all


def run_phase_seg_cap(args: argparse.Namespace, *, only_substep: Optional[str] = None) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from backfill_triple_depth_scenedocs import (
        BASE_MODEL_ID,
        DEFAULT_MERGED_MODEL_DIR,
        HFLuciaEngine,
        LORA_ADAPTER_ID,
    )
    from geofractal.model.unified_flow_dit.lucia_scene import format_lucia_image_prompt
    from lucia_flow_exp.chicken_run.core_v2_store import BUCKET_LIST_BY_STAGE, bucket_index_for_stage
    from lucia_flow_exp.chicken_run.trait_trie import (
        ResolutionPotentialArbitrator,
        filter_subres_micro_claims,
    )
    from synth_wave_d_ztext import _RapidOCRRunner

    rank = int(args.rank)
    world = int(args.world)
    cache_root = Path(args.cache_root)
    meta_dir = cache_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    shard_specs = json.loads((cache_root / "shard_specs.json").read_text(encoding="utf-8"))
    if args.max_shards > 0:
        shard_specs = shard_specs[: int(args.max_shards)]

    my_specs = [sp for sp in shard_specs if (int(sp["shard_id"]) % world) == rank]
    do_seg = only_substep in (None, "seg")
    do_tri = only_substep in (None, "triformat")
    do_luc = only_substep in (None, "lucia3d")
    pending_seg = [sp for sp in my_specs if not (meta_dir / f"s{int(sp['shard_id']):04d}_seg.parquet").is_file()] if do_seg else []
    pending_cap = [sp for sp in my_specs if not (meta_dir / f"s{int(sp['shard_id']):04d}_seg_cap.parquet").is_file()] if (do_tri or do_luc) else []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp_python = str(args.mp_python) if Path(args.mp_python).is_file() else sys.executable
    arb = ResolutionPotentialArbitrator()

    # ---------------- Sub-step 2A: Tier 0-4 Segmentation Tree (MediaPipe + GroundingDINO + RapidOCR) ----------------
    if pending_seg:
        t_s0 = time.monotonic()
        print(f"[SEG r{rank}/{world}] Loading IDEA-Research/grounding-dino-base + RapidOCR for {len(pending_seg)} shards...", flush=True)
        gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        gd_mod = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base", dtype=torch.bfloat16).to(device).eval()
        ocr_runner = None
        try:
            ocr_runner = _RapidOCRRunner(num_workers=2, intra_threads=2)
        except Exception:
            ocr_runner = None

        try:
            for si, sp in enumerate(pending_seg):
                sid_num = int(sp["shard_id"])
                t_c0 = time.monotonic()
                tbl = pq.read_table(sp["parquet_path"])
                names = set(tbl.schema.names)
                n_rows = tbl.num_rows
                fitted_imgs: List[Image.Image] = []
                meta_rows: List[Dict[str, Any]] = []

                tmp_mp = Path(tempfile.mkdtemp(prefix=f"mpseg_r{rank}_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
                try:
                    mp_jobs: List[Dict[str, Any]] = []
                    for i in range(n_rows):
                        sample_id = str(tbl["sample_id"][i].as_py())
                        raw_b = tbl["image_webp"][i].as_py()
                        if isinstance(raw_b, dict) and "bytes" in raw_b:
                            raw_b = raw_b["bytes"]
                        with Image.open(io.BytesIO(raw_b)) as im0:
                            im0 = ImageOps.exif_transpose(im0).convert("RGB")
                        bi = bucket_index_for_stage(im0.width, im0.height, "1024")
                        if bi < 0:
                            bi = 0
                        bspec = BUCKET_LIST_BY_STAGE["1024"][bi]
                        im_fit = ImageOps.fit(im0, (bspec.width, bspec.height), method=Image.Resampling.LANCZOS)
                        fitted_imgs.append(im_fit)

                        jp = tmp_mp / f"{i:05d}.jpg"
                        im_fit.save(jp, format="JPEG", quality=90)
                        mp_jobs.append({"sample_id": sample_id, "path": str(jp)})

                        meta_rows.append({
                            "sample_id": sample_id,
                            "split_name": str(sp["split_name"]),
                            "row_index": i,
                            "b1024": int(bi),
                            "bucket_name": bspec.name,
                            "target_w": int(bspec.width),
                            "target_h": int(bspec.height),
                            "helper_caption": str(tbl["helper_caption"][i].as_py() or "") if "helper_caption" in names else "",
                            "gap_bucket": str(tbl["gap_bucket"][i].as_py() or "") if "gap_bucket" in names else "",
                            "trie_pillar": (
                                str(tbl["trie_pillar"][i].as_py() or "") if "trie_pillar" in names
                                else (str(tbl["pillar"][i].as_py() or "") if "pillar" in names
                                      else ("pose" if sp["split_name"] in ("v21_megalith_cc0_skeleton_poses", "v21_3d_controlled_qwen_gaps") else ""))
                            ),
                            "trie_leaf": (
                                str(tbl["trie_leaf"][i].as_py() or "") if "trie_leaf" in names
                                else (str(tbl["leaf"][i].as_py() or "") if "leaf" in names
                                      else (str(tbl["gap_bucket"][i].as_py() or "") if "gap_bucket" in names else ""))
                            ),
                            "domain": (
                                str(tbl["domain"][i].as_py() or "photo") if "domain" in names
                                else ("anime" if "anime" in str(sp["split_name"]).lower() else "photo")
                            ),
                            "division": str(tbl["division"][i].as_py() or "") if "division" in names else "",
                            "demographic_key": str(tbl["demographic_key"][i].as_py() or "") if "demographic_key" in names else "",
                            "expected_ocr": str(tbl["expected_ocr"][i].as_py() or "") if "expected_ocr" in names else "",
                            "ocr_read": str(tbl["ocr_read"][i].as_py() or "") if "ocr_read" in names else "",
                            "entity_a_spec": str(tbl["entity_a_spec"][i].as_py() or "") if "entity_a_spec" in names else "",
                            "entity_b_spec": str(tbl["entity_b_spec"][i].as_py() or "") if "entity_b_spec" in names else "",
                            "complexity_tier": int(tbl["complexity_tier"][i].as_py() or 2) if "complexity_tier" in names else 2,
                            "pair_group": str(tbl["pair_group"][i].as_py() or "") if "pair_group" in names else "",
                            "base_weight": float(sp["base_weight"]),
                        })

                    # Run MediaPipe in isolated venv + GroundingDINO on GPU concurrently!
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as mp_ex:
                        mp_fut = mp_ex.submit(_run_mp_seg_batch, mp_python, mp_jobs, tmp_mp, int(args.mp_workers))
                        gd_rois_all = _detect_gdino_rois(gd_proc, gd_mod, fitted_imgs, device, batch_size=int(args.gdino_batch_size))
                        mp_res = mp_fut.result()
                finally:
                    shutil.rmtree(tmp_mp, ignore_errors=True)

                # Run RapidOCR on rows with expected_ocr or sign-related gap_bucket
                for i, mr in enumerate(meta_rows):
                    sid = mr["sample_id"]
                    mpr = mp_res.get(sid, {})
                    rois = list(mpr.get("rois") or []) + list(gd_rois_all[i] or [])

                    # If image is an OCR / sign row and we don't have an ocr_text box yet, detect exact OCR box via RapidOCR
                    if ocr_runner is not None and (mr["expected_ocr"] or "sign" in mr["helper_caption"].lower() or "ocr" in mr["trie_leaf"]):
                        try:
                            eng = ocr_runner._pool.get()
                            try:
                                res_ocr = eng(np.asarray(fitted_imgs[i]))
                            finally:
                                ocr_runner._pool.put(eng)
                            items_o = res_ocr[0] if isinstance(res_ocr, tuple) else None
                            if items_o:
                                txts_o = []
                                for box_pts, txt_o, _sc in items_o:
                                    if txt_o:
                                        txts_o.append(str(txt_o))
                                    xs = [float(pt[0]) for pt in box_pts]
                                    ys = [float(pt[1]) for pt in box_pts]
                                    rois.append({"kind": "ocr_text", "bbox_px": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)], "src": "rapidocr"})
                                if txts_o and not mr["ocr_read"]:
                                    mr["ocr_read"] = " ".join(txts_o)[:120]
                        except Exception:
                            pass

                    # Arbitrate ROIs against 4,096-token resolution potential!
                    gh, gw = mr["target_h"] // 16, mr["target_w"] // 16
                    dual = arb.build_dual_aligned_patch_weights(
                        gh=gh, gw=gw, img_w=mr["target_w"], img_h=mr["target_h"], rois=rois,
                        is_standard_strength_replay=False, bg_teacher_weight=0.10,
                    )
                    skin = mpr.get("skin") or {}
                    mr["face_ita_deg"] = float(skin["ita_deg"]) if skin.get("ita_deg") is not None else float("nan")
                    mr["face_mst"] = int(skin["mst_approx"]) if skin.get("mst_approx") is not None else -1
                    mr["pose_kpts"] = int(mpr.get("pose_kpts") or 0)
                    mr["n_entities"] = int(sum(1 for r in rois if r["kind"] == "entity_instance"))
                    mr["maskable_fraction"] = float(dual["maskable_fraction"])
                    mr["n_resolvable"] = int(dual["n_resolvable"])
                    mr["n_sub_res_pruned"] = int(dual["n_sub_res_pruned"])
                    mr["rois_json"] = json.dumps(rois)
                    mr["arbitrations_json"] = json.dumps(dual["arbitrations"])

                out_seg = meta_dir / f"s{sid_num:04d}_seg.parquet"
                tmp_seg = out_seg.with_suffix(".parquet.tmp")
                pq.write_table(pa.Table.from_pylist(meta_rows), tmp_seg, compression="zstd", compression_level=3)
                tmp_seg.replace(out_seg)
                fitted_imgs.clear()
                gc.collect()
                print(
                    f"[SEG r{rank}] {si+1}/{len(pending_seg)} s{sid_num:04d} ({sp['split_name']}, {n_rows} rows) "
                    f"in {time.monotonic()-t_c0:.1f}s | mean_mask_cov={np.mean([m['maskable_fraction'] for m in meta_rows]):.3f}",
                    flush=True,
                )
        finally:
            if ocr_runner is not None:
                ocr_runner.close()
            del gd_mod, gd_proc
            gc.collect()
            torch.cuda.empty_cache()
        print(f"[SEG r{rank}] ALL {len(pending_seg)} shards segmented in {(time.monotonic()-t_s0)/60.0:.1f}m!", flush=True)

    def _build_vlm_engine(model_src: str, bs: int) -> Any:
        want_be = str(getattr(args, "vlm_backend", "auto")).lower().strip()
        want_q = str(getattr(args, "vlm_quant", "fp8")).lower().strip()
        if want_be in ("auto", "vllm"):
            vram_gb = (torch.cuda.get_device_properties(device).total_memory / 1e9) if device.type == "cuda" else 0.0
            max_seqs = 128 if vram_gb >= 70.0 else 64
            q_trials = [want_q] if want_q in ("none", "") else [want_q, None]
            for q_arg in q_trials:
                q_val = None if (not q_arg or q_arg == "none") else q_arg
                try:
                    from backfill_triple_depth_scenedocs import VLLMLuciaEngine
                    print(f"[VLM r{rank}] Initializing VLLMLuciaEngine({model_src}, quant={q_val}, max_num_seqs={max_seqs})...", flush=True)
                    return VLLMLuciaEngine(model_src, quantization=q_val, gpu_memory_utilization=0.88, max_model_len=4096, max_num_seqs=max_seqs)
                except Exception as exc:
                    print(f"[VLM r{rank}] vLLM (quant={q_val}) unavailable ({str(exc)[:120]})", flush=True)
            if want_be == "vllm":
                raise RuntimeError(f"vLLM explicitly requested but failed for {model_src}")
            print(f"[VLM r{rank}] Falling back cleanly to HFLuciaEngine(bs={bs})", flush=True)
        return HFLuciaEngine(model_src, batch_size=bs)

    # ---------------- Sub-step 2B: Tri-Format Conditioning (`Qwen/Qwen3.5-9B`) ----------------
    pending_tri = [sp for sp in pending_cap if not (meta_dir / f"s{int(sp['shard_id']):04d}_triformat.parquet").is_file()] if do_tri else []
    if pending_tri:
        t_t0 = time.monotonic()
        print(f"[TRIFORMAT r{rank}/{world}] Loading {BASE_MODEL_ID} for {len(pending_tri)} shards...", flush=True)
        eng_base = _build_vlm_engine(BASE_MODEL_ID, int(args.cap_batch_size))
        if rank == 0:
            Path("/tmp/vllm_r0_ready_triformat").write_text("ok\n", encoding="utf-8")
        try:
            for si, sp in enumerate(pending_tri):
                sid_num = int(sp["shard_id"])
                t_c0 = time.monotonic()
                seg_tbl = pq.read_table(meta_dir / f"s{sid_num:04d}_seg.parquet")
                seg_rows = seg_tbl.to_pylist()
                img_tbl = pq.read_table(sp["parquet_path"], columns=["image_webp"])

                reqs: List[Dict[str, Any]] = []
                for i, mr in enumerate(seg_rows):
                    raw_b = img_tbl["image_webp"][i].as_py()
                    if isinstance(raw_b, dict) and "bytes" in raw_b:
                        raw_b = raw_b["bytes"]
                    with Image.open(io.BytesIO(raw_b)) as im0:
                        im = ImageOps.exif_transpose(im0).convert("RGB")
                    if max(im.size) > 512:
                        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    facts = []
                    if mr["face_mst"] > 0:
                        facts.append(f"measured_MST={mr['face_mst']}/10")
                    if mr["demographic_key"]:
                        facts.append(f"demographic={mr['demographic_key']}")
                    if mr["ocr_read"]:
                        facts.append(f"exact_text='{mr['ocr_read'][:60]}'")
                    if mr["entity_a_spec"]:
                        facts.append(f"layout={mr['entity_a_spec']} | {mr['entity_b_spec']}")
                    if mr["helper_caption"]:
                        facts.append(f"hint='{mr['helper_caption'][:220]}'")
                    fact_s = "; ".join(facts)
                    dom = mr["domain"]
                    split_n = str(sp.get("split_name") or "")
                    row_div = str(mr.get("division") or "").strip().lower()
                    bg_rule = ""
                    if row_div == "diva_solidbg" or (not row_div and "divA_solidbg" in split_n):
                        bg_rule = " Explicitly state the simple solid colored studio background (e.g. 'simple background, solid pastel backdrop') and never invent scenery."
                    elif row_div == "divb_compbg" or (not row_div and "divB_compbg" in split_n):
                        bg_rule = " Explicitly describe the surrounding environment background visible in the image as well as the character, and ignore any studio backdrop phrasing."
                    tag_style = "booru-style comma tags (e.g. 1girl, solo, ...)" if dom == "anime" else "concise visual comma tags"
                    user_txt = (
                        f"Inspect this {dom} image carefully (ground-truth cues: {fact_s}). "
                        'Return ONLY valid JSON with keys {"short_tags": str, "plain_caption": str, "large_composite": str}: '
                        f"(1) short_tags: 8-18 {tag_style} covering subject, skin tone, pose, hands, and lighting; "
                        "(2) plain_caption: 1-2 crisp natural English sentences (25-50 words) faithfully describing subject, exact skin tone, pose, hands, and any visible text; "
                        "(3) large_composite: 3-5 rich detailed sentences (75-135 words) explicitly describing spatial left/right entity layout, exact hand/limb positions, clothing/color bindings, intrinsic skin reflectance vs lighting, and fine visible traits. "
                        f"Never invent unseen details.{bg_rule}"
                    )
                    reqs.append({"image": im, "user_text": user_txt})

                raw_outs, _ = eng_base.generate_requests(reqs, max_new_tokens=280)
                tri_rows: List[Dict[str, Any]] = []
                for mr, raw in zip(seg_rows, raw_outs):
                    obj = _extract_json_obj(raw)
                    arbs = json.loads(mr["arbitrations_json"])
                    raw_tags = [t.strip() for t in str(obj.get("short_tags") or "").split(",") if t.strip()]
                    # Prune sub-resolution micro-claims automatically via ResolutionPotentialArbitrator!
                    pruned_tags = filter_subres_micro_claims(raw_tags, arbs)
                    short_tags = ", ".join(pruned_tags[:22]) if pruned_tags else (mr["helper_caption"][:120] or "detailed photograph")
                    plain_cap = str(obj.get("plain_caption") or "").strip() or mr["helper_caption"][:300] or short_tags
                    large_comp = str(obj.get("large_composite") or "").strip() or (f"{short_tags}. {plain_cap}")
                    tri_rows.append({
                        "sample_id": mr["sample_id"],
                        "short_tags": short_tags,
                        "plain_caption": plain_cap,
                        "large_composite": large_comp,
                    })
                out_tri = meta_dir / f"s{sid_num:04d}_triformat.parquet"
                tmp_tri = out_tri.with_suffix(".parquet.tmp")
                pq.write_table(pa.Table.from_pylist(tri_rows), tmp_tri, compression="zstd", compression_level=3)
                tmp_tri.replace(out_tri)
                reqs.clear()
                gc.collect()
                print(
                    f"[TRIFORMAT r{rank}] {si+1}/{len(pending_tri)} s{sid_num:04d} ({len(tri_rows)} rows) in {time.monotonic()-t_c0:.1f}s",
                    flush=True,
                )
        finally:
            del eng_base
            gc.collect()
            torch.cuda.empty_cache()
        print(f"[TRIFORMAT r{rank}] DONE in {(time.monotonic()-t_t0)/60.0:.1f}m!", flush=True)
    elif do_tri and rank == 0:
        Path("/tmp/vllm_r0_ready_triformat").write_text("ok\n", encoding="utf-8")

    # ---------------- Sub-step 2C: Triple-Depth Lucia 9B v1.2 SceneDocs (`quick` / `medium` / `deep`) ----------------
    if do_luc and pending_cap:
        t_l0 = time.monotonic()
        use_merged = Path(args.lucia_merged_dir).is_dir()
        model_src = args.lucia_merged_dir if use_merged else BASE_MODEL_ID
        print(f"[LUCIA-3DEPTH r{rank}/{world}] Loading Lucia 9B v1.2 from {model_src} for {len(pending_cap)} shards...", flush=True)
        if use_merged:
            eng_lucia = _build_vlm_engine(model_src, int(args.lucia_batch_size))
        else:
            eng_lucia = HFLuciaEngine(model_src, batch_size=int(args.lucia_batch_size))
            from peft import PeftModel
            print(f"[LUCIA-3DEPTH r{rank}] Merging LoRA adapter {LORA_ADAPTER_ID}...", flush=True)
            eng_lucia.model = PeftModel.from_pretrained(eng_lucia.model, LORA_ADAPTER_ID).merge_and_unload().eval()
        if rank == 0:
            Path("/tmp/vllm_r0_ready_lucia3d").write_text("ok\n", encoding="utf-8")
        try:
            for si, sp in enumerate(pending_cap):
                sid_num = int(sp["shard_id"])
                t_c0 = time.monotonic()
                seg_rows = pq.read_table(meta_dir / f"s{sid_num:04d}_seg.parquet").to_pylist()
                tri_rows = pq.read_table(meta_dir / f"s{sid_num:04d}_triformat.parquet").to_pylist()
                img_tbl = pq.read_table(sp["parquet_path"], columns=["image_webp"])

                imgs_512: List[Image.Image] = []
                for i in range(len(seg_rows)):
                    raw_b = img_tbl["image_webp"][i].as_py()
                    if isinstance(raw_b, dict) and "bytes" in raw_b:
                        raw_b = raw_b["bytes"]
                    with Image.open(io.BytesIO(raw_b)) as im0:
                        im = ImageOps.exif_transpose(im0).convert("RGB")
                    if max(im.size) > 512:
                        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    imgs_512.append(im)

                sd_by_depth: Dict[str, List[str]] = {}
                for depth_key, max_tok in (("simple", 256), ("medium", 448), ("deep", 768)):
                    reqs_d = []
                    for im, mr, tr in zip(imgs_512, seg_rows, tri_rows):
                        inc_let = bool(mr["ocr_read"] or mr["expected_ocr"])
                        utxt = format_lucia_image_prompt(
                            depth=depth_key,
                            helper_caption=tr["plain_caption"][:450],
                            helper_tags=tr["short_tags"][:260],
                            include_lettering=inc_let,
                            full=(depth_key == "deep"),
                        )
                        reqs_d.append({"image": im, "user_text": utxt})
                    outs_d, _ = eng_lucia.generate_requests(reqs_d, max_new_tokens=max_tok)
                    sd_by_depth[depth_key] = outs_d

                merged_rows: List[Dict[str, Any]] = []
                for idx, (mr, tr) in enumerate(zip(seg_rows, tri_rows)):
                    row = dict(mr)
                    row["short_tags"] = tr["short_tags"]
                    row["plain_caption"] = tr["plain_caption"]
                    row["large_composite"] = tr["large_composite"]
                    row["scenedoc_quick"] = sd_by_depth["simple"][idx]
                    row["scenedoc_medium"] = sd_by_depth["medium"][idx]
                    row["scenedoc_deep"] = sd_by_depth["deep"][idx]
                    merged_rows.append(row)

                out_sc = meta_dir / f"s{sid_num:04d}_seg_cap.parquet"
                tmp_sc = out_sc.with_suffix(".parquet.tmp")
                pq.write_table(pa.Table.from_pylist(merged_rows), tmp_sc, compression="zstd", compression_level=3)
                tmp_sc.replace(out_sc)
                imgs_512.clear()
                gc.collect()
                print(
                    f"[LUCIA-3DEPTH r{rank}] {si+1}/{len(pending_cap)} s{sid_num:04d} ({len(merged_rows)} rows) "
                    f"in {time.monotonic()-t_c0:.1f}s",
                    flush=True,
                )
        finally:
            del eng_lucia
            gc.collect()
            torch.cuda.empty_cache()
        print(f"[LUCIA-3DEPTH r{rank}] DONE in {(time.monotonic()-t_l0)/60.0:.1f}m!", flush=True)
    elif do_luc and rank == 0:
        Path("/tmp/vllm_r0_ready_lucia3d").write_text("ok\n", encoding="utf-8")

    return 0


# --------------------------------------------------------------------------- Phase 3: Lucia 2B Ragged Text + 3-Depth SceneDoc Cache

def run_phase_text(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    from geofractal.model.unified_flow_dit.lucia_scene import parse_lucia_document, render_with_section_spans
    from lucia_flow_exp.chicken_run.corpus import MAX_DOC_TOKENS, MAX_SCENE_SECTIONS, MAX_SEQ_LEN

    rank = int(args.rank)
    world = int(args.world)
    cache_root = Path(args.cache_root)
    meta_dir = cache_root / "meta"
    txt_dir = cache_root / "text_v21"
    txt_dir.mkdir(parents=True, exist_ok=True)
    shard_specs = json.loads((cache_root / "shard_specs.json").read_text(encoding="utf-8"))
    if args.max_shards > 0:
        shard_specs = shard_specs[: int(args.max_shards)]

    pending = [
        sp for sp in shard_specs
        if (int(sp["shard_id"]) % world) == rank
        and (meta_dir / f"s{int(sp['shard_id']):04d}_seg_cap.parquet").is_file()
        and not (txt_dir / f"s{int(sp['shard_id']):04d}.pt").is_file()
    ]
    if not pending:
        print(f"[TEXT-V21 r{rank}] All assigned shards already encoded -> skip!", flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, lora_id).merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    prompt_bs = int(args.text_prompt_bs)
    doc_bs = int(args.text_doc_bs)

    @torch.no_grad()
    def _enc_ragged(texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        n_t = len(texts)
        order = sorted(range(n_t), key=lambda i: len(texts[i] or ""))
        out_rows: List[Optional[torch.Tensor]] = [None] * n_t
        for s0 in range(0, n_t, prompt_bs):
            idxs = order[s0 : s0 + prompt_bs]
            sub = [texts[i] if (texts[i] and texts[i].strip()) else " " for i in idxs]
            enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            empty = am.sum(dim=1) == 0
            if bool(empty.any()):
                am[empty, 0] = 1
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
            am_c = am.bool().cpu()
            for bi, oi in enumerate(idxs):
                vl = max(1, int(am_c[bi].sum().item()))
                out_rows[oi] = h[bi, :vl].contiguous()
        offs, tot = [0], 0
        chunks = [t for t in out_rows if t is not None]
        for t in chunks:
            tot += int(t.shape[0])
            offs.append(tot)
        return torch.cat(chunks, dim=0), torch.tensor(offs, dtype=torch.int64)

    @torch.no_grad()
    def _enc_scenedocs(raw_docs: Sequence[str], depth_hint: str) -> Dict[str, torch.Tensor]:
        rendered: List[str] = []
        spans_all: List[List[Tuple[Any, int, int]]] = []
        for raw in raw_docs:
            if raw and raw.strip():
                doc = parse_lucia_document(raw, depth=depth_hint)
                rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
                rendered.append(rtxt if rtxt.strip() else "see: scene")
                spans_all.append(spans[:MAX_SCENE_SECTIONS])
            else:
                rendered.append("see: scene")
                spans_all.append([])
        n_d = len(rendered)
        order = sorted(range(n_d), key=lambda i: len(rendered[i]))
        per_row: List[List[Tuple[torch.Tensor, int, int, int]]] = [[] for _ in range(n_d)]
        for s0 in range(0, n_d, doc_bs):
            idxs = order[s0 : s0 + doc_bs]
            enc = tok([rendered[i] for i in idxs], padding=True, truncation=True, max_length=MAX_DOC_TOKENS, return_offsets_mapping=True, return_tensors="pt")
            offs_b = enc.pop("offset_mapping")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
            am_c = am.bool().cpu()
            for bi, oi in enumerate(idxs):
                offs = offs_b[bi].tolist()
                vl = int(am_c[bi].sum().item())
                items_r = []
                for sec, c0, c1 in spans_all[oi]:
                    if sec.provenance == "unknown":
                        continue
                    tidx = [ti for ti in range(vl) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0) and (offs[ti][0] < c1)]
                    if not tidx:
                        continue
                    sp_h = h[bi, tidx]
                    vec = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
                    items_r.append((vec, int(sec.role_id), int(sec.facet_id), int(sec.provenance_id)))
                per_row[oi] = items_r
        se_l, sr_l, sf_l, sp_l, offs_out, tot = [], [], [], [], [0], 0
        for row_items in per_row:
            for vec, rid, fid, pid in row_items:
                se_l.append(vec); sr_l.append(rid); sf_l.append(fid); sp_l.append(pid); tot += 1
            offs_out.append(tot)
        e_t = torch.stack(se_l, dim=0) if se_l else torch.empty((0, 2048), dtype=torch.bfloat16)
        return {
            "sec_embs": e_t,
            "sec_roles": torch.tensor(sr_l, dtype=torch.uint8),
            "sec_facets": torch.tensor(sf_l, dtype=torch.uint8),
            "sec_provs": torch.tensor(sp_l, dtype=torch.uint8),
            "sec_offsets": torch.tensor(offs_out, dtype=torch.int64),
        }

    t0 = time.monotonic()
    quar_cache: Dict[str, set[str]] = {}
    for si, sp in enumerate(pending):
        sid = int(sp["shard_id"])
        split_name = str(sp["split_name"])
        if split_name not in quar_cache:
            qset: set[str] = set()
            pq_parent = Path(sp["parquet_path"]).parent if sp.get("parquet_path") else None
            if pq_parent is not None:
                qp = pq_parent / "_quarantine_sample_ids.json"
                if qp.is_file():
                    qobj = json.loads(qp.read_text(encoding="utf-8"))
                    qset = {str(x).strip() for x in (qobj.get("sample_ids") or ()) if str(x).strip()}
            quar_cache[split_name] = qset
        q_sids = quar_cache[split_name]

        rows = pq.read_table(meta_dir / f"s{sid:04d}_seg_cap.parquet").to_pylist()
        tags_c, tags_o = _enc_ragged([str(r["short_tags"]) for r in rows])
        plain_c, plain_o = _enc_ragged([str(r["plain_caption"]) for r in rows])
        tagcap_c, tagcap_o = _enc_ragged([f"{r['short_tags']}. {r['plain_caption']}" for r in rows])
        comp_c, comp_o = _enc_ragged([str(r["large_composite"]) for r in rows])
        sq = _enc_scenedocs([str(r["scenedoc_quick"]) for r in rows], "simple")
        sm = _enc_scenedocs([str(r["scenedoc_medium"]) for r in rows], "medium")
        sd = _enc_scenedocs([str(r["scenedoc_deep"]) for r in rows], "deep")
        row_sids = [str(r.get("sample_id") or "") for r in rows]
        base_ws = [0.0 if (rsid and rsid in q_sids) else float(r["base_weight"]) for r, rsid in zip(rows, row_sids)]

        _atomic_torch_save({
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "split_name": split_name,
            "sample_ids": row_sids,
            "base_weight": torch.tensor(base_ws, dtype=torch.float32),
            "trie_leaves": [str(r["trie_leaf"] or r["gap_bucket"] or split_name) for r in rows],
            "trie_pillars": [str(r["trie_pillar"] or split_name) for r in rows],
            "complexity_tier": torch.tensor([int(r["complexity_tier"]) for r in rows], dtype=torch.uint8),
            "maskable_fraction": torch.tensor([float(r["maskable_fraction"]) for r in rows], dtype=torch.float32),
            "tags_cond": tags_c, "tags_offsets": tags_o,
            "plain_cond": plain_c, "plain_offsets": plain_o,
            "tagcap_cond": tagcap_c, "tagcap_offsets": tagcap_o,
            "comp_cond": comp_c, "comp_offsets": comp_o,
            "sec_quick_embs": sq["sec_embs"], "sec_quick_roles": sq["sec_roles"], "sec_quick_facets": sq["sec_facets"], "sec_quick_provs": sq["sec_provs"], "sec_quick_offsets": sq["sec_offsets"],
            "sec_medium_embs": sm["sec_embs"], "sec_medium_roles": sm["sec_roles"], "sec_medium_facets": sm["sec_facets"], "sec_medium_provs": sm["sec_provs"], "sec_medium_offsets": sm["sec_offsets"],
            "sec_deep_embs": sd["sec_embs"], "sec_deep_roles": sd["sec_roles"], "sec_deep_facets": sd["sec_facets"], "sec_deep_provs": sd["sec_provs"], "sec_deep_offsets": sd["sec_offsets"],
        }, txt_dir / f"s{sid:04d}.pt")
        if (si + 1) % 5 == 0 or (si + 1) == len(pending) or si == 0:
            print(f"[TEXT-V21 r{rank}] {si+1}/{len(pending)} s{sid:04d} ({len(rows)} rows) | el={(time.monotonic()-t0)/60.0:.1f}m", flush=True)

    del lm, bm, inner, tok
    gc.collect()
    torch.cuda.empty_cache()
    return 0


# --------------------------------------------------------------------------- Phase 4: 1024px Latents + Dual-Aligned 64x64 Masks + Geo512

def _render_mask_overlay_audit_sheet(samples: Sequence[Tuple[Image.Image, np.ndarray, np.ndarray, str]], out_path: Path) -> None:
    """Render up to 24 diverse [Original | 64x64 Weakness Spatial Weight Heatmap | Entity Cluster Map] triplets!"""
    picked = list(samples[:24])
    if not picked:
        return
    cols = 4
    rows = (len(picked) + cols - 1) // cols
    tw, th = 160, 160
    cell_w = tw * 3 + 8
    pad, hdr, cap = 10, 42, 22
    W = pad + cols * (cell_w + pad)
    H = hdr + rows * (th + cap + pad) + pad
    cv = Image.new("RGB", (W, H), (14, 16, 20))
    dr = ImageDraw.Draw(cv)
    dr.text((12, 12), "PHASE 1B 4096-TOKEN DUAL-MASK AUDIT — [Image | Weakness Spatial Weight Heatmap | SceneBlobBridge Entities]", fill=(238, 244, 255))

    palette = np.array([
        [20, 24, 32], [235, 70, 70], [65, 195, 110], [70, 140, 245], [240, 195, 55],
        [205, 85, 225], [60, 215, 215], [245, 130, 50], [180, 235, 90],
    ], dtype=np.uint8)

    for i, (im, sw, cm, lbl) in enumerate(picked):
        r, c = divmod(i, cols)
        x = pad + c * (cell_w + pad)
        y = hdr + r * (th + cap + pad)
        im_t = ImageOps.contain(im.convert("RGB"), (tw, th), method=Image.Resampling.LANCZOS)
        # Render heatmap of spatial_weight (blue=1.0 -> red=4.0+) blended over image
        sw_norm = np.clip((sw.astype(np.float32) - 0.8) / 3.2, 0.0, 1.0)
        heat_rgb = np.stack([
            (sw_norm * 255.0).astype(np.uint8),
            (np.sin(sw_norm * math.pi) * 200.0).astype(np.uint8),
            ((1.0 - sw_norm) * 180.0).astype(np.uint8),
        ], axis=-1)
        heat_im = Image.fromarray(heat_rgb, mode="RGB").resize(im_t.size, Image.Resampling.NEAREST)
        blend = Image.blend(im_t, heat_im, alpha=0.55)
        cm_rgb = palette[np.clip(cm.astype(np.int64), 0, 8)]
        cm_im = Image.fromarray(cm_rgb, mode="RGB").resize(im_t.size, Image.Resampling.NEAREST)

        ox = (tw - im_t.width) // 2
        oy = (th - im_t.height) // 2
        cv.paste(im_t, (x + ox, y + oy))
        cv.paste(blend, (x + tw + 4 + ox, y + oy))
        cv.paste(cm_im, (x + 2 * (tw + 4) + ox, y + oy))
        dr.text((x + 2, y + th + 3), lbl[:64], fill=(205, 218, 235))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv.save(out_path, format="PNG")
    print(f"[PHASE 1B AUDIT] Saved mask overlay proof sheet -> {out_path} ({W}x{H})", flush=True)


def run_phase_vision(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq
    import torch
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from build_core_v2_unified_cache_ddp import _fit_l2_worker, _load_latent_stats
    from lucia_flow_exp.chicken_run.core_v2_store import BUCKET_LIST_BY_STAGE, bucket_index_for_stage
    from lucia_flow_exp.chicken_run.corpus import MAX_CLUSTERS, _normalize_flux2_latents
    from lucia_flow_exp.chicken_run.trait_trie import ResolutionPotentialArbitrator
    from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image

    rank = int(args.rank)
    world = int(args.world)
    cache_root = Path(args.cache_root)
    meta_dir = cache_root / "meta"
    vis_dir = cache_root / "vision_v21"
    vis_dir.mkdir(parents=True, exist_ok=True)
    shard_specs = json.loads((cache_root / "shard_specs.json").read_text(encoding="utf-8"))
    if args.max_shards > 0:
        shard_specs = shard_specs[: int(args.max_shards)]

    pending = [
        sp for sp in shard_specs
        if (int(sp["shard_id"]) % world) == rank
        and (meta_dir / f"s{int(sp['shard_id']):04d}_seg_cap.parquet").is_file()
        and not ((vis_dir / f"s{int(sp['shard_id']):04d}_lat1024_masks.pt").is_file() and (vis_dir / f"s{int(sp['shard_id']):04d}_geo512.pt").is_file())
    ]
    if not pending:
        print(f"[VISION-V21 r{rank}] All assigned shards already cached -> skip!", flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    mean_32, std_32 = _load_latent_stats(Path(args.latent_stats_json), hf_tok)

    v_dt = torch.bfloat16 if (args.vae_dtype == "bf16" and device.type == "cuda") else torch.float32
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=v_dt).to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        vae = vae.to(memory_format=torch.channels_last)
    da_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    da_mod = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
    arb = ResolutionPotentialArbitrator()
    l2_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    audit_samples: List[Tuple[Image.Image, np.ndarray, np.ndarray, str]] = []
    per_split_audit: collections.Counter = collections.Counter()
    t0 = time.monotonic()
    bs_1024 = int(args.vae_batch_size)
    bs_512 = max(16, bs_1024 * 2)

    try:
        for si, sp in enumerate(pending):
            sid = int(sp["shard_id"])
            t_c0 = time.monotonic()
            seg_rows = pq.read_table(meta_dir / f"s{sid:04d}_seg_cap.parquet").to_pylist()
            img_tbl = pq.read_table(sp["parquet_path"], columns=["image_webp"])
            n_rows = len(seg_rows)

            by_bkt1024: Dict[str, List[Tuple[int, Image.Image, Dict[str, Any]]]] = collections.defaultdict(list)
            by_bkt512: Dict[str, List[Tuple[int, Image.Image]]] = collections.defaultdict(list)
            b_ids_1024 = np.zeros((n_rows,), dtype=np.int32)
            row_b512_idx = np.zeros((n_rows,), dtype=np.int32)
            row_b512_pos = np.zeros((n_rows,), dtype=np.int32)
            b512_names = [b.name for b in BUCKET_LIST_BY_STAGE["512"]]
            b512_idx_map = {b.name: idx for idx, b in enumerate(BUCKET_LIST_BY_STAGE["512"])}

            for i, mr in enumerate(seg_rows):
                raw_b = img_tbl["image_webp"][i].as_py()
                if isinstance(raw_b, dict) and "bytes" in raw_b:
                    raw_b = raw_b["bytes"]
                with Image.open(io.BytesIO(raw_b)) as im0:
                    im0 = ImageOps.exif_transpose(im0).convert("RGB")
                bi1024 = int(mr["b1024"])
                bspec1024 = BUCKET_LIST_BY_STAGE["1024"][bi1024]
                im1024 = ImageOps.fit(im0, (bspec1024.width, bspec1024.height), method=Image.Resampling.LANCZOS)
                b_ids_1024[i] = bi1024
                by_bkt1024[bspec1024.name].append((i, im1024, mr))

                bi512 = bucket_index_for_stage(im0.width, im0.height, "512")
                if bi512 < 0:
                    bi512 = 0
                bspec512 = BUCKET_LIST_BY_STAGE["512"][bi512]
                im512 = ImageOps.fit(im0, (bspec512.width, bspec512.height), method=Image.Resampling.LANCZOS)
                row_b512_idx[i] = b512_idx_map[bspec512.name]
                row_b512_pos[i] = len(by_bkt512[bspec512.name])
                by_bkt512[bspec512.name].append((i, im512))

            # 1) Encode 1024px FLUX.2 VAE latents + exact gh x gw Dual-Aligned Masks
            lat_by_bkt: Dict[str, torch.Tensor] = {}
            sw_by_bkt: Dict[str, torch.Tensor] = {}
            ta_by_bkt: Dict[str, torch.Tensor] = {}
            ec_by_bkt: Dict[str, torch.Tensor] = {}
            wu_by_bkt: Dict[str, torch.Tensor] = {}
            ridx_by_bkt: Dict[str, torch.Tensor] = {}

            for bname, items_b in sorted(by_bkt1024.items()):
                ridx_by_bkt[bname] = torch.tensor([x[0] for x in items_b], dtype=torch.int32)
                lat_chunks = []
                with torch.no_grad():
                    for i0 in range(0, len(items_b), bs_1024):
                        sub_ims = [x[1] for x in items_b[i0 : i0 + bs_1024]]
                        arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in sub_ims], axis=0)
                        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=v_dt)
                        if device.type == "cuda":
                            x = x.to(memory_format=torch.channels_last)
                        z_raw = vae.encode(x).latent_dist.mean.float()
                        z = _normalize_flux2_latents(z_raw, mean_32, std_32).to(dtype=torch.bfloat16, device="cpu")
                        lat_chunks.append(z)
                lat_by_bkt[bname] = torch.cat(lat_chunks, dim=0)

                sw_l, ta_l, ec_l, wu_l = [], [], [], []
                for row_i, im_b, mr in items_b:
                    gh, gw = im_b.height // 16, im_b.width // 16
                    rois = json.loads(mr["rois_json"])
                    dual = arb.build_dual_aligned_patch_weights(
                        gh=gh, gw=gw, img_w=im_b.width, img_h=im_b.height, rois=rois,
                        is_standard_strength_replay=False, bg_teacher_weight=float(args.bg_teacher_weight),
                    )
                    sw_l.append(torch.from_numpy(dual["spatial_weight"]).to(torch.float16))
                    ta_l.append(torch.from_numpy(dual["teacher_anchor_mask"]).to(torch.float16))
                    ec_l.append(torch.from_numpy(dual["token_cluster_map"]).clamp(0, MAX_CLUSTERS).to(torch.uint8))
                    wu_l.append(torch.from_numpy(dual["weakness_union_mask"].astype(np.uint8)))
                    sp_nm = str(sp["split_name"])
                    if rank == 0 and len(audit_samples) < 24 and per_split_audit[sp_nm] < 4 and (row_i % max(1, n_rows // 4) == 0):
                        lbl = f"{sp_nm[:18]}|{mr['trie_leaf'][:16]}|cov={dual['maskable_fraction']:.2f}"
                        audit_samples.append((im_b.copy(), dual["raw_spatial_weight"], dual["token_cluster_map"], lbl))
                        per_split_audit[sp_nm] += 1

                sw_by_bkt[bname] = torch.stack(sw_l, dim=0)
                ta_by_bkt[bname] = torch.stack(ta_l, dim=0)
                ec_by_bkt[bname] = torch.stack(ec_l, dim=0)
                wu_by_bkt[bname] = torch.stack(wu_l, dim=0)

            _atomic_torch_save({
                "shard_id": torch.tensor(sid, dtype=torch.int32),
                "bucket_ids": torch.from_numpy(b_ids_1024),
                "row_indices_by_bucket": ridx_by_bkt,
                "latents_by_bucket": lat_by_bkt,
                "spatial_weight_by_bucket": sw_by_bkt,
                "teacher_anchor_by_bucket": ta_by_bkt,
                "entity_cluster_by_bucket": ec_by_bkt,
                "weakness_union_by_bucket": wu_by_bkt,
            }, vis_dir / f"s{sid:04d}_lat1024_masks.pt")

            # 2) Encode geo512 (Depth-Anything-V2-Small + L0 + L2 3D spine)
            u_l0_b, u_l2_b, cm_l0_b, cm_l2_b = {}, {}, {}, {}
            depth_std = np.zeros((n_rows,), dtype=np.float32)
            for bname, items_b in sorted(by_bkt512.items()):
                bspec = next(b for b in BUCKET_LIST_BY_STAGE["512"] if b.name == bname)
                lat_h, lat_w = bspec.lat_h, bspec.lat_w
                u0_list, cm0_list, l2_jobs = [], [], []
                with torch.no_grad():
                    for i0 in range(0, len(items_b), bs_512):
                        sub = items_b[i0 : i0 + bs_512]
                        ims = [x[1] for x in sub]
                        inp = da_proc(images=ims, return_tensors="pt").to(device)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            pred_d = da_mod(**inp).predicted_depth
                        pred_d = torch.nn.functional.interpolate(
                            pred_d.float().unsqueeze(1), size=(lat_h, lat_w), mode="bilinear", align_corners=False
                        )[:, 0]
                        for bi_d, (orig_i, _) in enumerate(sub):
                            d_map = pred_d[bi_d]
                            d_min, d_max = float(d_map.min().item()), float(d_map.max().item())
                            d_norm = (d_map - d_min) / max(d_max - d_min, 1e-5)
                            depth_std[orig_i] = float(d_norm.std().item())
                            bu0 = extract_undertone_from_real_image(d_norm, out_h=lat_h, out_w=lat_w, patch_size=2)
                            u0_list.append(bu0.undertone.to(torch.float16).cpu())
                            cm0_list.append(bu0.token_cluster_map.clamp(0, MAX_CLUSTERS).to(torch.uint8).cpu())
                            l2_jobs.append((d_norm.cpu().numpy(), lat_h, lat_w, sid * 10000 + orig_i))
                l2_res = list(l2_pool.map(_fit_l2_worker, l2_jobs))
                u_l0_b[bname] = torch.stack(u0_list, dim=0)
                cm_l0_b[bname] = torch.stack(cm0_list, dim=0)
                u_l2_b[bname] = torch.stack([x[0] for x in l2_res], dim=0)
                cm_l2_b[bname] = torch.stack([x[1] for x in l2_res], dim=0)

            _atomic_torch_save({
                "shard_id": torch.tensor(sid, dtype=torch.int32),
                "bucket_names": b512_names,
                "row_bucket_idx": torch.from_numpy(row_b512_idx),
                "row_bucket_pos": torch.from_numpy(row_b512_pos),
                "depth_std": torch.from_numpy(depth_std),
                "u_l0_by_bucket": u_l0_b,
                "u_l2_by_bucket": u_l2_b,
                "cm_l0_by_bucket": cm_l0_b,
                "cm_l2_by_bucket": cm_l2_b,
            }, vis_dir / f"s{sid:04d}_geo512.pt")

            by_bkt1024.clear()
            by_bkt512.clear()
            gc.collect()
            print(f"[VISION-V21 r{rank}] {si+1}/{len(pending)} s{sid:04d} ({n_rows} rows) in {time.monotonic()-t_c0:.1f}s | el={(time.monotonic()-t0)/60.0:.1f}m", flush=True)

        if rank == 0 and audit_samples:
            _render_mask_overlay_audit_sheet(audit_samples, cache_root / "_phase1b_mask_overlay_audit_24.png")
    finally:
        l2_pool.shutdown(wait=True)
        del vae, da_mod, da_proc
        gc.collect()
        torch.cuda.empty_cache()

    return 0


def run_phase_all(args: argparse.Namespace) -> int:
    """Orchestrate index (r0) -> process-isolated seg -> triformat -> lucia3d -> text -> vision (world GPUs)."""
    world = int(args.world)
    script_p = str(Path(__file__).resolve())
    run_phase_index(args)

    for ph in ("seg", "triformat", "lucia3d", "text", "vision"):
        print(f"\n================ [PHASE 1B: {ph.upper()} | world={world}] ================", flush=True)
        ready_sentinel = Path(f"/tmp/vllm_r0_ready_{ph}")
        if ph in ("triformat", "lucia3d") and ready_sentinel.exists():
            ready_sentinel.unlink()

        procs: List[Tuple[int, subprocess.Popen]] = []
        for r in range(world):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(r)
            env["OMP_NUM_THREADS"] = "4"
            cmd = [
                sys.executable, "-u", script_p,
                "--phase", ph,
                "--rank", str(r),
                "--world", str(world),
                "--src-root", str(args.src_root),
                "--cache-root", str(args.cache_root),
                "--latent-stats-json", str(args.latent_stats_json),
                "--lucia-merged-dir", str(args.lucia_merged_dir),
                "--mp-python", str(args.mp_python),
                "--mp-workers", str(args.mp_workers),
                "--gdino-batch-size", str(args.gdino_batch_size),
                "--cap-batch-size", str(args.cap_batch_size),
                "--lucia-batch-size", str(args.lucia_batch_size),
                "--vlm-backend", str(args.vlm_backend),
                "--vlm-quant", str(args.vlm_quant),
                "--text-prompt-bs", str(args.text_prompt_bs),
                "--text-doc-bs", str(args.text_doc_bs),
                "--vae-batch-size", str(args.vae_batch_size),
                "--vae-dtype", str(args.vae_dtype),
                "--bg-teacher-weight", str(args.bg_teacher_weight),
                "--max-shards", str(args.max_shards),
            ]
            if args.splits:
                cmd += ["--splits", str(args.splits)]
            p = subprocess.Popen(cmd, env=env)
            procs.append((r, p))
            if ph in ("triformat", "lucia3d"):
                if r == 0 and world > 1:
                    print(f"[PHASE 1B: {ph.upper()}] Waiting for rank 0 FlashInfer/vLLM init before spawning ranks 1..{world-1}...", flush=True)
                    t_wait = time.monotonic()
                    while time.monotonic() - t_wait < 240.0:
                        if ready_sentinel.is_file() or (p.poll() is not None):
                            break
                        time.sleep(2)
                    print(f"[PHASE 1B: {ph.upper()}] Rank 0 ready={ready_sentinel.is_file()} (waited {time.monotonic()-t_wait:.1f}s)", flush=True)
                elif r > 0:
                    time.sleep(3)

        failed = [(r, p.wait()) for r, p in procs]
        failed = [(r, rc) for r, rc in failed if rc != 0]
        if failed:
            raise RuntimeError(f"Phase 1B {ph} failed on ranks: {failed}")
    print("\n[PHASE 1B ALL COMPLETE!]", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mp-seg-manifest", nargs=2, metavar=("IN_JSON", "OUT_JSON"), default=None)
    ap.add_argument("--phase", choices=("index", "seg", "triformat", "lucia3d", "seg_cap", "text", "vision", "all"), default="all")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--src-root", default="/workspace/datasets/core_v2_1_traits")
    ap.add_argument("--cache-root", default="/workspace/caches/core_v2_1_traits")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--lucia-merged-dir", default="/workspace/models/lucia-9b-v12-merged")
    ap.add_argument("--splits", default="")
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--mp-python", default="/content/mp_venv/bin/python")
    ap.add_argument("--mp-workers", type=int, default=4)
    ap.add_argument("--gdino-batch-size", type=int, default=16)
    ap.add_argument("--cap-batch-size", type=int, default=24)
    ap.add_argument("--lucia-batch-size", type=int, default=24)
    ap.add_argument("--vlm-backend", choices=("auto", "vllm", "hf"), default="auto")
    ap.add_argument("--vlm-quant", choices=("fp8", "none"), default="fp8")
    ap.add_argument("--text-prompt-bs", type=int, default=128)
    ap.add_argument("--text-doc-bs", type=int, default=96)
    ap.add_argument("--vae-batch-size", type=int, default=8)
    ap.add_argument("--vae-dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--bg-teacher-weight", type=float, default=0.10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.mp_seg_manifest:
        return _run_mp_seg_worker(args.mp_seg_manifest[0], args.mp_seg_manifest[1])

    if args.dry_run:
        print(json.dumps({
            "gdino_prompt": GDINO_TEXT_PROMPT,
            "default_split_weights": V21_DEFAULT_SPLIT_WEIGHTS,
            "phases": ["index", "seg", "triformat", "lucia3d", "text", "vision"],
            "vlm_quant": args.vlm_quant,
        }, indent=2))
        return 0

    if args.phase == "index":
        return run_phase_index(args)
    if args.phase in ("seg", "triformat", "lucia3d"):
        return run_phase_seg_cap(args, only_substep=args.phase)
    if args.phase == "seg_cap":
        return run_phase_seg_cap(args, only_substep=None)
    if args.phase == "text":
        return run_phase_text(args)
    if args.phase == "vision":
        return run_phase_vision(args)
    return run_phase_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
