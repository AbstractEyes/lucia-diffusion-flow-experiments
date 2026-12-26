#!/usr/bin/env python3
"""Phase 1A Pure Apache-2.0 Multi-GPU Trait Synthesis + Adversarial QC Pipeline (`32,000` Clean Rows).

Architecture (engineered for 4x RTX PRO 6000 Blackwell / 4x 5090 / 4x A100):
  Stage 1 (`--stage generate`):
    - Shards the 39,700 deterministic candidates from `v21_prompt_factory.py` evenly across `--world` GPUs.
    - Loads `Tongyi-MAI/Z-Image-Turbo` Qwen3-4B text encoder + FLUX.1 VAE ONCE per GPU, bulk-encodes ALL
      pending prompts for that rank across all 3 Z-Image Apache-2.0 pools (`z_turbo_photo`, `z_anime_clear`,
      `z_anime_distill8`), then evicts Qwen3-4B (+20 GB VRAM headroom!).
    - Runs `ZImageFastRunner` (`FP8-Row` + `torch.compile` + native `BUCKETS_1024` aspect batching) one pool
      at a time, with live `RapidOCR` exact-word retry on OCR rows right at generation time.
    - Writes resumable raw candidate chunks (`500` rows/chunk) into `--raw-dir`.

  Stage 2 (`--stage qc`):
    - Processes raw candidate chunks across all `--world` GPUs in parallel!
    - Step 2A: Isolated `/content/mp_venv` (`--mp-python`) MediaPipe Hands + FaceMesh + Pose + pure-math
      `CIELAB ITA°` skin reflectance + `ResolutionPotentialArbitrator` token-area checks (`16x16 px` patches).
    - Step 2B: `RapidOCR` exact-text gate on `expected_ocr != ""` rows.
    - Step 2C: `CIELAB ITA°` intrinsic skin-tone gate on `v21_synth_race_mst_light_apache` (rejecting
      warm-light orange-tan drift on pale `MST 1-2` Caucasian and lightening drift on `MST 8-10` Black!).
    - Step 2D: `Qwen/Qwen3.5-9B` Adversarial Strict-JSON QC Gate (`bs=16`, `enable_thinking=False`):
        * `v21_synth_hands_apache`: inspects NATIVE 1:1 `384x384` hand crops (zero downscale blurring!)
          rejecting melted/fused fingers, 6+ fingers, deformed wrists, or extra limbs.
        * `v21_synth_race_mst_light_apache`: verifies natural human portrait, zero deformity.
        * `v21_synth_niche_ocr_apache`: verifies exact requested blind-spot trait is unambiguously present
          on the subject AND integer counts (`heads == 1`, `arms <= 2`, `legs <= 2`).
        * `v21_synth_multi_entity_apache`: verifies exact `expected_people`, `extra_limbs == 0`,
          `head_swap == 0`, `entity_a_ok == 1`, `entity_b_ok == 1`, `no_bleed == 1`.
    - Writes verified surviving chunks into `--qc-dir`.

  Stage 3 (`--stage merge`):
    - Merges surviving QC-verified rows per split up to target quotas (`12,000` hands, `6,000` race/MST,
      `6,000` niche/OCR, `8,000` multi-entity), preserves matched `pair_group` pairs together, deduplicates
      by `dhash64`, writes zstd WebP Parquets (`1,000` rows/shard) with SHA-256 readback verification to
      `/workspace/datasets/core_v2_1_traits/<split>/shard_XXXXX.parquet`, and renders:
        * `_audit_sheet_24.png` (24 clean survivors per split)
        * `_audit_hands_1to1_24.png` (24 native 1:1 `384x384` hand crops for visual zero-melt verification!)
        * `_DONE.json` receipt with survival rates, rejection stats, ITA histograms & token-area metrics.

  Bonus: `--stage all --world 4` orchestrates Stages 1 -> 2 -> 3 end-to-end across all 4 GPUs cleanly!
  Isolated subprocess mode: `--mp-qc-manifest <in.json> <out.json>` runs inside `/content/mp_venv/bin/python`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import hashlib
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_CORE_V2_DIR = _SCRIPTS_DIR / "core_v2_factory"
_REPO_SRC = _SCRIPTS_DIR.parent / "src"
for _p in (str(_REPO_SRC), str(_SCRIPTS_DIR), str(_CORE_V2_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# Target clean surviving quotas per split after adversarial QC (sum = 42,000)
V21_SYNTH_TARGET_QUOTAS: Dict[str, int] = {
    "v21_synth_hands_apache": 12000,
    "v21_synth_fullbody_poses_apache": 10000,
    "v21_synth_race_mst_light_apache": 6000,
    "v21_synth_niche_ocr_apache": 6000,
    "v21_synth_multi_entity_apache": 8000,
}

# Pure Apache-2.0 Z-Image pool specs
V21_ZIMAGE_POOLS: Dict[str, Dict[str, Any]] = {
    "z_turbo_photo": {
        "base_only": True,
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "license": "Apache-2.0",
        "fp8_mode": "native_rowwise",
        "attn_backend": "sdpa",  # Bit-clean & blazing fast on Blackwell SM120 cuDNN Flash SDPA
        "steps": 9,
        "shift": 3.0,
        "use_beta_sigmas": False,
    },
    "z_anime_clear": {
        "base_only": False,
        "repo_id": "easygoing0114/Z-Image_clear_anime",
        "filename": "Z-Image_clear_anime_BF16.safetensors",
        "license": "Apache-2.0",
        "fp8_mode": "native_rowwise",
        "attn_backend": "sdpa",
        "steps": 10,
        "shift": 6.0,
        "use_beta_sigmas": True,
    },
    "z_anime_distill8": {
        "base_only": False,
        "repo_id": "SeeSee21/Z-Anime",
        "filename": "diffusion_models/z-anime-distill-8step-bf16.safetensors",
        "license": "Apache-2.0",
        "fp8_mode": "native_rowwise",
        "attn_backend": "sdpa",
        "steps": 9,
        "shift": 3.0,
        "use_beta_sigmas": True,
    },
}


# --------------------------------------------------------------------------- Pure-Math Helpers (No Torch / PyArrow Needed for MP Worker!)

def _compute_cielab_ita(rgb_pixels: np.ndarray) -> Dict[str, Any]:
    """Pure-math sRGB -> D65 CIE L*a*b* -> Chardon ITA° + approximate MST (1..10)."""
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

    fx = _f(X / 0.95047)
    fy = _f(Y / 1.00000)
    fz = _f(Z / 1.08883)
    L = 116.0 * fy - 16.0
    b = 200.0 * (fy - fz)
    # Trim specular highlights & deep shadows (15th..85th percentile on L*)
    lo, hi = np.percentile(L, [15, 85])
    keep = (L >= lo) & (L <= hi)
    if keep.sum() < 16:
        keep = np.ones_like(L, dtype=bool)
    Lm = float(np.median(L[keep]))
    bm = float(np.median(b[keep]))
    ita = float(math.degrees(math.atan2(Lm - 50.0, max(abs(bm), 1e-3) * (1.0 if bm >= 0 else -1.0))))
    if ita >= 55.0:
        mst = 1
    elif ita >= 45.0:
        mst = 2
    elif ita >= 35.0:
        mst = 3
    elif ita >= 25.0:
        mst = 4
    elif ita >= 15.0:
        mst = 5
    elif ita >= 5.0:
        mst = 6
    elif ita >= -10.0:
        mst = 7
    elif ita >= -28.0:
        mst = 8
    elif ita >= -45.0:
        mst = 9
    else:
        mst = 10
    return {
        "ita_deg": round(ita, 2),
        "L_star": round(Lm, 2),
        "b_star": round(bm, 2),
        "mst_approx": int(mst),
        "n_px": int(keep.sum()),
    }


def _crop_native_hand(im: Image.Image, center_xy: Optional[Sequence[float]], bbox: Optional[Sequence[float]], crop_size: int = 384) -> Tuple[Image.Image, List[int]]:
    """Extract a native 1:1 (zero-downscale) square hand crop centered on detected hand or wrist."""
    w, h = im.size
    if bbox is not None and len(bbox) == 4:
        x0, y0, x1, y1 = [float(v) for v in bbox]
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        span = max(x1 - x0, y1 - y0) * 1.45
        cs = int(max(crop_size, min(min(w, h), round(span))))
    elif center_xy is not None and len(center_xy) == 2:
        cx, cy = float(center_xy[0]), float(center_xy[1])
        cs = min(crop_size, min(w, h))
    else:
        cx, cy = w * 0.5, h * 0.58
        cs = min(crop_size, min(w, h))
    x0 = max(0, min(w - cs, int(round(cx - cs * 0.5))))
    y0 = max(0, min(h - cs, int(round(cy - cs * 0.5))))
    crop = im.crop((x0, y0, x0 + cs, y0 + cs))
    if cs != crop_size:
        crop = crop.resize((crop_size, crop_size), Image.Resampling.LANCZOS)
    return crop, [x0, y0, x0 + cs, y0 + cs]


def _run_mp_qc_worker_entry(manifest_in: str, manifest_out: str) -> int:
    """Isolated `/content/mp_venv/bin/python` worker analyzing hands, cheeks/forehead ITA°, and pose."""
    jobs = json.loads(Path(manifest_in).read_text(encoding="utf-8"))
    results: Dict[str, Any] = {}
    try:
        import mediapipe as mp  # type: ignore

        hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.35)
        face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.35)
        pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.35)
        mp_ok = True
    except Exception as exc:
        hands = face_mesh = pose = None
        mp_ok = False
        print(f"[MP-QC WARN] mediapipe unavailable: {exc}", flush=True)

    patch_groups = (
        [10, 67, 109, 108, 151, 337, 338, 297],
        [50, 101, 118, 117, 123, 187, 205, 36],
        [280, 330, 347, 346, 352, 411, 425, 266],
    )

    for j in jobs:
        sid = str(j["sample_id"])
        mode = str(j.get("mode") or "hands")
        p = str(j["path"])
        rec: Dict[str, Any] = {"mp_ok": mp_ok}
        try:
            with Image.open(p) as im0:
                im = im0.convert("RGB")
            w, h = im.size
            arr = np.asarray(im)
            if mode in ("hands", "all") and hands is not None:
                hres = hands.process(arr)
                bboxes: List[List[float]] = []
                centers: List[List[float]] = []
                scores: List[float] = []
                if hres.multi_hand_landmarks:
                    for lms in hres.multi_hand_landmarks:
                        pts = np.array([[lm.x * w, lm.y * h] for lm in lms.landmark], dtype=np.float32)
                        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                        bboxes.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
                        centers.append([round((x0 + x1) * 0.5, 1), round((y0 + y1) * 0.5, 1)])
                        palm = float(np.linalg.norm(pts[9] - pts[0])) + 1e-4
                        ratios = []
                        for a, b, c in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
                            ratios.append((float(np.linalg.norm(pts[b] - pts[a])) + float(np.linalg.norm(pts[c] - pts[b]))) / palm)
                        in_b = sum(1 for r in ratios if 0.25 <= r <= 1.65) / 4.0
                        tips = pts[[4, 8, 12, 16, 20]]
                        dmat = np.linalg.norm(tips[:, None, :] - tips[None, :, :], axis=-1)
                        sep = float(np.min(dmat + np.eye(5) * 1e6)) / palm
                        sep_ok = 1.0 if sep >= 0.08 else max(0.0, sep / 0.08)
                        scores.append(0.6 * in_b + 0.4 * sep_ok)
                rec["hands_detected"] = len(bboxes)
                rec["hand_bboxes_px"] = bboxes
                rec["hand_centers_px"] = centers
                rec["bone_sanity"] = round(float(np.mean(scores)), 4) if scores else 0.0
                if not bboxes and pose is not None:
                    pres = pose.process(arr)
                    if pres.pose_landmarks:
                        pl = pres.pose_landmarks.landmark
                        cands = []
                        for idx in (19, 20, 15, 16):
                            if pl[idx].visibility > 0.25 and 0.02 <= pl[idx].x <= 0.98 and 0.02 <= pl[idx].y <= 0.98:
                                cands.append((pl[idx].visibility, pl[idx].x * w, pl[idx].y * h))
                        if cands:
                            cands.sort(reverse=True)
                            rec["wrist_fallback_px"] = [round(cands[0][1], 1), round(cands[0][2], 1)]
            if mode in ("race", "all"):
                skin_stat = None
                if face_mesh is not None:
                    fres = face_mesh.process(arr)
                    if fres.multi_face_landmarks:
                        lms = fres.multi_face_landmarks[0].landmark
                        mask = Image.new("L", (w, h), 0)
                        dr = ImageDraw.Draw(mask)
                        for grp in patch_groups:
                            dr.polygon([(float(lms[i].x * w), float(lms[i].y * h)) for i in grp], fill=255)
                        px = arr[np.asarray(mask) > 128]
                        skin_stat = _compute_cielab_ita(px)
                        skin_stat["skin_source"] = "mediapipe_facemesh"
                if skin_stat is None:
                    x0, x1 = int(w * 0.39), int(w * 0.61)
                    y0, y1 = int(h * 0.24), int(h * 0.46)
                    skin_stat = _compute_cielab_ita(arr[y0:y1, x0:x1].reshape(-1, 3))
                    skin_stat["skin_source"] = "center_fallback"
                rec["skin"] = skin_stat
        except Exception as exc:
            rec["error"] = str(exc)[:160]
        results[sid] = rec

    for m in (hands, face_mesh, pose):
        if m is not None:
            try:
                m.close()
            except Exception:
                pass
    Path(manifest_out).write_text(json.dumps(results), encoding="utf-8")
    return 0


def _norm_ocr_text(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", str(s or "").upper()).strip()


def _ocr_exact_match(expected: str, read_text: str) -> bool:
    exp = _norm_ocr_text(expected)
    got = _norm_ocr_text(read_text)
    if not exp:
        return True
    if not got:
        return False
    if exp in got:
        return True
    exp_toks = exp.split()
    got_toks = set(got.split())
    return all(t in got_toks for t in exp_toks)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _mirror_verified(local_p: Path, remote_p: Path) -> Tuple[int, str]:
    remote_p.parent.mkdir(parents=True, exist_ok=True)
    lsz = local_p.stat().st_size
    lsha = _sha256_file(local_p)
    shutil.copyfile(local_p, remote_p)
    assert remote_p.stat().st_size == lsz, f"Size mismatch mirroring {remote_p}"
    assert _sha256_file(remote_p) == lsha, f"SHA-256 mismatch mirroring {remote_p}"
    return lsz, lsha


def _encode_webp(im: Image.Image, quality: int = 94) -> Tuple[bytes, int, int]:
    rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue(), rgb.size[0], rgb.size[1]


def _passes_pixel_health(im: Image.Image) -> bool:
    arr = np.asarray(im.resize((128, 128), Image.Resampling.BILINEAR).convert("RGB"), dtype=np.float32)
    if not np.isfinite(arr).all():
        return False
    if float(arr.std()) < 10.0:
        return False
    if float(arr.mean()) < 4.0 or float(arr.mean()) > 251.0:
        return False
    return True


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    if "```" in s:
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        return {"_parse_error": True}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {"_parse_error": True}
    except Exception:
        return {"_parse_error": True}


def _render_contact_sheet(
    tiles: Sequence[Tuple[Image.Image, str]],
    out_path: Path,
    title: str,
    *,
    tile_w: int = 320,
    tile_h: int = 320,
    cols: int = 6,
) -> None:
    picked = list(tiles[:24])
    if not picked:
        return
    rows = (len(picked) + cols - 1) // cols
    pad, hdr_h, cap_h = 8, 40, 22
    W = pad + cols * (tile_w + pad)
    H = hdr_h + rows * (tile_h + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill=(238, 244, 255))
    for i, (im, lbl) in enumerate(picked):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = hdr_h + r * (tile_h + cap_h + pad)
        thumb = ImageOps.contain(im.convert("RGB"), (tile_w, tile_h), method=Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x + (tile_w - thumb.width) // 2, y + (tile_h - thumb.height) // 2))
        draw.text((x + 2, y + tile_h + 3), lbl[:44], fill=(200, 214, 232))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    print(f"[AUDIT SHEET] Saved {out_path} ({W}x{H}, {len(picked)} tiles)", flush=True)


# --------------------------------------------------------------------------- Stage 1: Multi-GPU Fast Z-Image Synthesis

def _collect_all_items(scale: float, splits_filter: Optional[Set[str]]) -> List[Any]:
    from v21_prompt_factory import build_all_v21_synth_plans

    plans = build_all_v21_synth_plans(scale=scale)
    flat: List[Any] = []
    for sp_name, items in plans.items():
        if splits_filter and sp_name not in splits_filter:
            continue
        flat.extend(items)
    return flat


def run_stage_generate(args: argparse.Namespace) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from synth_wave_d_ztext import _RapidOCRRunner
    from wave_b_specs import compute_dhash64
    from z_image_fast_engine import (
        ZImageFastRunner,
        ZImageFastTransformer,
        apply_selective_fp8,
        bulk_encode_prompts_qwen3,
    )

    rank = int(args.rank)
    world = int(args.world)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_filter = {s.strip() for s in args.splits.split(",") if s.strip()} if args.splits else None
    all_items = _collect_all_items(scale=float(args.scale), splits_filter=splits_filter)

    # Shard deterministically by global index across ranks
    my_items = [it for idx, it in enumerate(all_items) if (idx % world) == rank]
    # Group by pool_model so we compile each model ONCE per GPU!
    by_pool: Dict[str, List[Any]] = collections.defaultdict(list)
    for it in my_items:
        by_pool[it.pool_model].append(it)

    # Check which chunks are already complete on disk (resumable!)
    chunk_size = int(args.chunk_size)
    pending_by_pool: Dict[str, List[Tuple[int, List[Any]]]] = {}
    pending_items_flat: List[Any] = []
    for pool_name in ("z_turbo_photo", "z_anime_clear", "z_anime_distill8"):
        items = by_pool.get(pool_name, [])
        if not items:
            continue
        chunks: List[Tuple[int, List[Any]]] = []
        for ci, off in enumerate(range(0, len(items), chunk_size)):
            out_pq = raw_dir / f"raw_{pool_name}_r{rank}_c{ci:04d}.parquet"
            if out_pq.is_file() and out_pq.stat().st_size > 2048:
                continue
            sub = items[off : off + chunk_size]
            chunks.append((ci, sub))
            pending_items_flat.extend(sub)
        if chunks:
            pending_by_pool[pool_name] = chunks

    if not pending_items_flat:
        print(f"[GEN r{rank}] All raw candidate chunks already complete in {raw_dir} -> skip!", flush=True)
        return 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 256
    device = torch.device("cuda")

    t0 = time.monotonic()
    print(
        f"[GEN r{rank}/{world}] Loading Tongyi-MAI/Z-Image-Turbo ONCE to encode {len(pending_items_flat):,} pending prompts...",
        flush=True,
    )
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    embs_list = bulk_encode_prompts_qwen3(
        pipe.tokenizer,
        pipe.text_encoder,
        [it.prompt for it in pending_items_flat],
        device=device,
        batch_size=int(args.text_batch_size),
        store_on_cpu=True,
    )
    embed_map = {it.sample_id: emb for it, emb in zip(pending_items_flat, embs_list)}
    print(
        f"[GEN r{rank}] Bulk Qwen3-4B encoded {len(embed_map):,} prompts in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    vae = pipe.vae
    tr_cfg = pipe.transformer.config
    z_turbo_sd = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()} if "z_turbo_photo" in pending_by_pool else None
    del pipe.text_encoder, pipe.transformer, pipe
    gc.collect()
    torch.cuda.empty_cache()

    ocr_runner = None
    has_ocr = any(it.expected_ocr for it in pending_items_flat)
    if has_ocr:
        try:
            ocr_runner = _RapidOCRRunner(num_workers=2, intra_threads=2)
            print(f"[GEN r{rank}] RapidOCR live retry gate active ({ocr_runner.backend})", flush=True)
        except Exception as exc:
            print(f"[GEN r{rank} WARN] RapidOCR unavailable during generate ({exc}); will verify in QC", flush=True)

    encode_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    total_done = 0
    t_gen0 = time.monotonic()
    try:
        for pool_name in ("z_turbo_photo", "z_anime_clear", "z_anime_distill8"):
            chunks = pending_by_pool.get(pool_name)
            if not chunks:
                continue
            spec = V21_ZIMAGE_POOLS[pool_name]
            print(f"[GEN r{rank}] Building ZImageFastRunner for pool={pool_name} ({len(chunks)} chunks)...", flush=True)

            fast = ZImageFastTransformer(
                in_channels=int(tr_cfg.in_channels),
                patch_size=int(tr_cfg.all_patch_size[0]),
                dim=int(tr_cfg.dim),
                n_layers=int(tr_cfg.n_layers),
                n_refiner_layers=int(tr_cfg.n_refiner_layers),
                n_heads=int(tr_cfg.n_heads),
                norm_eps=float(tr_cfg.norm_eps),
                qk_norm=bool(tr_cfg.qk_norm),
                cap_feat_dim=int(tr_cfg.cap_feat_dim),
                rope_theta=float(tr_cfg.rope_theta),
                t_scale=float(tr_cfg.t_scale),
                axes_dims=tuple(tr_cfg.axes_dims),
                axes_lens=tuple(tr_cfg.axes_lens),
                attn_backend=str(spec["attn_backend"]),
            )
            if spec.get("base_only"):
                assert z_turbo_sd is not None
                fast.load_from_diffusers_state_dict(z_turbo_sd)
                z_turbo_sd = None
                gc.collect()
            else:
                ckpt_p = hf_hub_download(spec["repo_id"], spec["filename"], repo_type="model")
                sd = load_file(ckpt_p, device="cpu")
                fast.load_from_comfy_state_dict(sd)
                del sd
                gc.collect()

            fast = fast.to(device=device, dtype=torch.bfloat16).eval()
            fp8_desc = apply_selective_fp8(fast, mode=str(spec["fp8_mode"]))
            sched = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                shift=float(spec["shift"]),
                use_dynamic_shifting=False,
                use_beta_sigmas=bool(spec["use_beta_sigmas"]),
            )
            bs = int(args.batch_size)
            runner = ZImageFastRunner(
                fast,
                vae,
                sched,
                device=device,
                dtype=torch.bfloat16,
                compile_mode="default" if not args.no_compile else None,
                compile_dynamic=False,
                compile_vae=not args.no_compile,
                vae_batch_size=min(bs, 8),
            )
            steps = int(spec["steps"])
            print(f"[GEN r{rank}] Pool {pool_name} ready ({fp8_desc}, steps={steps}, bs={bs})", flush=True)

            for ci, sub_items in chunks:
                t_c0 = time.monotonic()
                by_wh: Dict[Tuple[int, int], List[Any]] = collections.defaultdict(list)
                for it in sub_items:
                    by_wh[(int(it.width), int(it.height))].append(it)

                gen_pairs: List[Tuple[Any, Image.Image, str]] = []
                for (w, h), b_items in sorted(by_wh.items()):
                    b_embs = [embed_map[it.sample_id] for it in b_items]
                    b_seeds = [int(it.seed) for it in b_items]
                    imgs, _ = runner.generate_from_embeds(
                        b_embs,
                        b_seeds,
                        height=h,
                        width=w,
                        num_inference_steps=steps,
                        batch_size=bs,
                        pad_bucket_cap=160,
                    )
                    # Check pixel health + live OCR retry for OCR prompts!
                    retry_indices: List[int] = []
                    ocr_reads: Dict[int, str] = {}
                    ocr_check_idx = [j for j, it in enumerate(b_items) if it.expected_ocr]
                    if ocr_runner is not None and ocr_check_idx:
                        reads = ocr_runner.read_batch([imgs[j] for j in ocr_check_idx])
                        for j, rd in zip(ocr_check_idx, reads):
                            ocr_reads[j] = rd
                            if not _ocr_exact_match(b_items[j].expected_ocr, rd):
                                retry_indices.append(j)
                    for j, im in enumerate(imgs):
                        if not _passes_pixel_health(im) and j not in retry_indices:
                            retry_indices.append(j)

                    if retry_indices:
                        r_embs = [embed_map[b_items[j].sample_id] for j in retry_indices]
                        r_seeds = [int(b_items[j].seed) + 10_000_000 for j in retry_indices]
                        r_imgs, _ = runner.generate_from_embeds(
                            r_embs,
                            r_seeds,
                            height=h,
                            width=w,
                            num_inference_steps=steps,
                            batch_size=min(bs, len(retry_indices)),
                            pad_bucket_cap=160,
                        )
                        r_ocr = (
                            ocr_runner.read_batch(r_imgs)
                            if (ocr_runner is not None and any(b_items[j].expected_ocr for j in retry_indices))
                            else [""] * len(retry_indices)
                        )
                        for j, rim, rrd in zip(retry_indices, r_imgs, r_ocr):
                            if _passes_pixel_health(rim):
                                if not b_items[j].expected_ocr or _ocr_exact_match(b_items[j].expected_ocr, rrd):
                                    imgs[j] = rim
                                    ocr_reads[j] = rrd

                    for j, (it, im) in enumerate(zip(b_items, imgs)):
                        if _passes_pixel_health(im):
                            gen_pairs.append((it, im, ocr_reads.get(j, "")))
                        # Free prompt embedding immediately once used
                        embed_map.pop(it.sample_id, None)

                # Async WebP encode + dhash
                def _pack_row(triple: Tuple[Any, Image.Image, str]) -> Dict[str, Any]:
                    it, im, ocr_rd = triple
                    wb, ww, hh = _encode_webp(im, quality=94)
                    dh = compute_dhash64(im)
                    return {
                        "sample_id": it.sample_id,
                        "split": it.split,
                        "pool_model": it.pool_model,
                        "trie_pillar": it.trie_pillar,
                        "trie_leaf": it.trie_leaf,
                        "domain": it.domain,
                        "width": int(ww),
                        "height": int(hh),
                        "seed": int(it.seed),
                        "prompt": it.prompt,
                        "expected_people": int(it.expected_people),
                        "expected_ocr": it.expected_ocr,
                        "ocr_read_gen": ocr_rd,
                        "demographic_key": it.demographic_key,
                        "target_mst_lo": int(it.target_mst_range[0]),
                        "target_mst_hi": int(it.target_mst_range[1]),
                        "target_ita_lo": float(it.target_ita_range[0]),
                        "target_ita_hi": float(it.target_ita_range[1]),
                        "lighting_key": it.lighting_key,
                        "entity_a_spec": it.entity_a_spec,
                        "entity_b_spec": it.entity_b_spec,
                        "complexity_tier": int(it.complexity_tier),
                        "pair_group": it.pair_group,
                        "dhash64": f"{dh:016x}",
                        "image_webp": wb,
                    }

                rows = list(encode_pool.map(_pack_row, gen_pairs))
                out_pq = raw_dir / f"raw_{pool_name}_r{rank}_c{ci:04d}.parquet"
                tmp_pq = out_pq.with_suffix(".parquet.tmp")
                pq.write_table(pa.Table.from_pylist(rows), tmp_pq, compression="zstd", compression_level=3)
                tmp_pq.replace(out_pq)
                total_done += len(rows)
                dt_c = time.monotonic() - t_c0
                dt_all = time.monotonic() - t_gen0
                print(
                    f"[GEN r{rank}] {out_pq.name}: {len(rows)} rows in {dt_c:.1f}s ({dt_c/max(1,len(rows)):.2f}s/img) "
                    f"| rank_total={total_done:,}/{len(pending_items_flat):,} ({total_done/max(1e-3,dt_all):.2f} img/s)",
                    flush=True,
                )

            # Evict current transformer cleanly before loading next Z-Image pool
            del runner, fast, sched
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        encode_pool.shutdown(wait=True)
        if ocr_runner is not None:
            ocr_runner.close()

    print(f"[GEN r{rank}] COMPLETE: {total_done:,} raw candidates in {(time.monotonic()-t_gen0)/60.0:.1f}m!", flush=True)
    return 0


# --------------------------------------------------------------------------- Stage 2: Multi-GPU Adversarial QC Gate

def _run_mp_subprocess_batch(
    mp_python: str,
    jobs: List[Dict[str, Any]],
    tmp_dir: Path,
    num_workers: int = 4,
) -> Dict[str, Any]:
    """Run MediaPipe + CIELAB ITA° inside `/content/mp_venv` split across `num_workers` parallel subprocesses."""
    if not jobs:
        return {}
    n_sub = max(1, min(int(num_workers), len(jobs)))
    chunks = [jobs[i::n_sub] for i in range(n_sub)]
    procs: List[Tuple[subprocess.Popen, Path]] = []
    for k, ch in enumerate(chunks):
        fin = tmp_dir / f"mp_in_{k}.json"
        fout = tmp_dir / f"mp_out_{k}.json"
        fin.write_text(json.dumps(ch), encoding="utf-8")
        p = subprocess.Popen(
            [mp_python, str(Path(__file__).resolve()), "--mp-qc-manifest", str(fin), str(fout)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append((p, fout))
    merged: Dict[str, Any] = {}
    for p, fout in procs:
        _, err = p.communicate(timeout=600)
        if p.returncode != 0:
            print(f"[MP-QC WARN] worker rc={p.returncode}: {err.decode('utf-8', 'ignore')[:200]}", flush=True)
        if fout.is_file():
            merged.update(json.loads(fout.read_text(encoding="utf-8")))
    return merged


def run_stage_qc(args: argparse.Namespace) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from eval_v2_trait_weakness_battery import Qwen9BStrictJudge
    from lucia_flow_exp.chicken_run.trait_trie import ResolutionPotentialArbitrator
    from synth_wave_d_ztext import _RapidOCRRunner

    rank = int(args.rank)
    world = int(args.world)
    raw_dir = Path(args.raw_dir)
    qc_dir = Path(args.qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    mp_python = str(args.mp_python)
    if not Path(mp_python).is_file():
        mp_python = sys.executable

    all_raw_pqs = sorted(raw_dir.glob("raw_*.parquet"))
    my_pqs = [p for i, p in enumerate(all_raw_pqs) if (i % world) == rank]
    pending_pqs = [p for p in my_pqs if not (qc_dir / f"qc_{p.name}").is_file()]
    if not pending_pqs:
        print(f"[QC r{rank}] All {len(my_pqs)} assigned chunks already QC'd in {qc_dir} -> skip!", flush=True)
        return 0

    device = torch.device("cuda")
    t0 = time.monotonic()
    print(f"[QC r{rank}/{world}] Loading {args.judge_model} for {len(pending_pqs)} raw chunks...", flush=True)
    judge = Qwen9BStrictJudge(model_id=args.judge_model, device=device)
    arb = ResolutionPotentialArbitrator()
    ocr_runner = None
    try:
        ocr_runner = _RapidOCRRunner(num_workers=2, intra_threads=2)
    except Exception:
        ocr_runner = None

    total_in = 0
    total_pass = 0
    rej_counts = collections.Counter()

    try:
        for pq_p in pending_pqs:
            t_c0 = time.monotonic()
            tbl = pq.read_table(pq_p)
            rows = tbl.to_pylist()
            total_in += len(rows)

            # Decode images & write to ephemeral RAM/tmp dir for MediaPipe worker
            tmp_mp = Path(tempfile.mkdtemp(prefix=f"mp_qc_r{rank}_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))
            try:
                imgs: Dict[str, Image.Image] = {}
                mp_jobs: List[Dict[str, Any]] = []
                for r in rows:
                    sid = str(r["sample_id"])
                    with Image.open(io.BytesIO(r["image_webp"])) as im0:
                        im = im0.convert("RGB")
                    imgs[sid] = im
                    sp = str(r["split"])
                    if sp in ("v21_synth_hands_apache", "v21_synth_race_mst_light_apache"):
                        jp = tmp_mp / f"{sid}.jpg"
                        im.save(jp, format="JPEG", quality=92)
                        mp_jobs.append({
                            "sample_id": sid,
                            "path": str(jp),
                            "mode": "hands" if sp == "v21_synth_hands_apache" else "race",
                        })
                mp_res = _run_mp_subprocess_batch(mp_python, mp_jobs, tmp_mp, num_workers=int(args.mp_workers))
            finally:
                shutil.rmtree(tmp_mp, ignore_errors=True)

            # Pre-filter fast deterministic gates (OCR + ITA° + ResolutionPotentialArbitrator) before Qwen9B!
            qwen_hands: List[Tuple[Dict[str, Any], Image.Image, List[int], Dict[str, Any]]] = []
            qwen_race: List[Tuple[Dict[str, Any], Image.Image, Dict[str, Any]]] = []
            qwen_niche: List[Tuple[Dict[str, Any], Image.Image, str]] = []
            qwen_multi: List[Tuple[Dict[str, Any], Image.Image]] = []
            qwen_poses: List[Tuple[Dict[str, Any], Image.Image]] = []

            for r in rows:
                sid = str(r["sample_id"])
                sp = str(r["split"])
                im = imgs[sid]
                mpr = mp_res.get(sid, {})

                if sp == "v21_synth_hands_apache":
                    bboxes = mpr.get("hand_bboxes_px") or []
                    centers = mpr.get("hand_centers_px") or []
                    wrist = mpr.get("wrist_fallback_px")
                    dom = str(r["domain"])
                    # On photo hands, require at least MediaPipe hand OR pose wrist localization + Nyquist area check
                    if dom == "photo" and not bboxes and wrist is None:
                        rej_counts["hand_no_mp_loc"] += 1
                        continue
                    best_bb = None
                    hand_arb_info: Dict[str, Any] = {}
                    if bboxes:
                        # Pick largest visible hand bbox & verify ResolutionPotentialArbitrator (>= 9 patch tokens)
                        best_bb = max(bboxes, key=lambda b: max(0.0, (b[2] - b[0]) * (b[3] - b[1])))
                        dec = arb.arbitrate_roi("hand", best_bb, img_w=im.width, img_h=im.height)
                        hand_arb_info = {
                            "area_tokens": dec.area_tokens,
                            "min_side_px": dec.min_side_px,
                            "status": dec.status,
                            "assigned_weight": dec.assigned_weight,
                        }
                        if dec.status == "SUB_RES":
                            rej_counts["hand_subres_nyquist"] += 1
                            continue
                    mpr["hand_arb"] = hand_arb_info
                    crop, crop_box = _crop_native_hand(im, centers[0] if centers else wrist, best_bb, crop_size=384)
                    qwen_hands.append((r, crop, crop_box, mpr))

                elif sp == "v21_synth_fullbody_poses_apache":
                    qwen_poses.append((r, im))

                elif sp == "v21_synth_race_mst_light_apache":
                    skin = mpr.get("skin") or {}
                    ita = skin.get("ita_deg")
                    L_star = skin.get("L_star")
                    dk = str(r["demographic_key"])
                    if ita is None:
                        rej_counts["race_no_ita"] += 1
                        continue
                    # Enforce intrinsic skin-tone floor/ceiling so warm light NEVER turns pale Caucasian orange-tan!
                    if dk == "caucasian_fair" and (float(ita) < 22.0 or (L_star is not None and float(L_star) < 62.0)):
                        rej_counts["race_caucasian_drift"] += 1
                        continue
                    if dk == "black_deep" and (float(ita) > 18.0 or (L_star is not None and float(L_star) > 52.0)):
                        rej_counts["race_black_drift"] += 1
                        continue
                    lo_i, hi_i = float(r["target_ita_lo"]) - 12.0, float(r["target_ita_hi"]) + 12.0
                    if not (lo_i <= float(ita) <= hi_i):
                        rej_counts["race_ita_oob"] += 1
                        continue
                    qwen_race.append((r, im, skin))

                elif sp == "v21_synth_niche_ocr_apache":
                    exp_ocr = str(r.get("expected_ocr") or "").strip()
                    ocr_rd = str(r.get("ocr_read_gen") or "").strip()
                    if exp_ocr:
                        if not ocr_rd and ocr_runner is not None:
                            ocr_rd = ocr_runner.read_text(im)
                        if not _ocr_exact_match(exp_ocr, ocr_rd):
                            rej_counts["niche_ocr_mismatch"] += 1
                            continue
                    qwen_niche.append((r, im, ocr_rd))

                elif sp == "v21_synth_multi_entity_apache":
                    qwen_multi.append((r, im))

            kept_rows: List[Dict[str, Any]] = []
            jb = int(args.judge_batch_size)

            # ---- Qwen3.5-9B Gate 1: Native 1:1 384x384 Hand Crops ----
            if qwen_hands:
                h_imgs = [x[1] for x in qwen_hands]
                h_prompts = [
                    (
                        f"Strict anatomical hand audit on this 1:1 close-up ({x[0]['domain']} style, target state: {x[0]['trie_leaf']}). "
                        "Inspect EVERY visible finger, thumb, knuckle, and wrist closely. "
                        'Return ONLY JSON: {"fingers":<int 0..8>,"melted":<0 or 1>,"extra_limb":<0 or 1>,"ok":<0 or 1>}. '
                        "Set ok=1 ONLY if all visible fingers are cleanly separated with natural anatomy (<=5 fingers per hand, "
                        "zero fused/melted fingers, zero 6+ fingers, zero twisted wrist)."
                    )
                    for x in qwen_hands
                ]
                outs = judge.ask_batch_json(h_imgs, h_prompts, batch_size=jb, max_new_tokens=52, max_side=384)
                for (r, _crop, crop_box, mpr), jout in zip(qwen_hands, outs):
                    ok = int(jout.get("ok") or 0) == 1
                    melted = int(jout.get("melted") or 0) == 1
                    extra = int(jout.get("extra_limb") or 0) == 1
                    fing = int(jout.get("fingers") or 0)
                    if ok and not melted and not extra and (1 <= fing <= 5):
                        r["qc_pass"] = True
                        r["mp_hand_bboxes_json"] = json.dumps(mpr.get("hand_bboxes_px") or [crop_box])
                        r["mp_bone_sanity"] = float(mpr.get("bone_sanity") or 0.0)
                        r["face_ita_deg"] = float("nan")
                        r["face_mst"] = -1
                        r["ocr_read"] = ""
                        r["qc_json"] = json.dumps({"hand_crop_box": crop_box, "hand_arb": mpr.get("hand_arb") or {}, "vlm": jout})
                        kept_rows.append(r)
                    else:
                        rej_counts["hand_vlm_reject"] += 1

            # ---- Qwen3.5-9B Gate 2: Race / MST Lighting-Invariant Portraits ----
            if qwen_race:
                r_imgs = [x[1] for x in qwen_race]
                r_prompts = [
                    (
                        f"Strict portrait QC for target demographic '{x[0]['demographic_key']}' ({x[0]['lighting_key']}). "
                        'Return ONLY JSON: {"heads":<int>,"deformed":<0 or 1>,"demo_ok":<0 or 1>,"ok":<0 or 1>}. '
                        "Set ok=1 ONLY if there is 1 natural adult human face matching the demographic with crisp eyes/skin and zero deformity."
                    )
                    for x in qwen_race
                ]
                outs = judge.ask_batch_json(r_imgs, r_prompts, batch_size=jb, max_new_tokens=52, max_side=512)
                for (r, _im, skin), jout in zip(qwen_race, outs):
                    if int(jout.get("ok") or 0) == 1 and int(jout.get("deformed") or 0) == 0 and int(jout.get("heads") or 1) == 1:
                        r["qc_pass"] = True
                        r["mp_hand_bboxes_json"] = "[]"
                        r["mp_bone_sanity"] = 0.0
                        r["face_ita_deg"] = float(skin.get("ita_deg") if skin.get("ita_deg") is not None else float("nan"))
                        r["face_mst"] = int(skin.get("mst_approx") if skin.get("mst_approx") is not None else -1)
                        r["ocr_read"] = ""
                        r["qc_json"] = json.dumps({"skin": skin, "vlm": jout})
                        kept_rows.append(r)
                    else:
                        rej_counts["race_vlm_reject"] += 1

            # ---- Qwen3.5-9B Gate 3: Niche Blind Spots & OCR + Integer Limb Count ----
            if qwen_niche:
                n_imgs = [x[1] for x in qwen_niche]
                n_prompts = [
                    (
                        f"Strict visual QC for target niche trait '{x[0]['trie_leaf']}'. "
                        f"Prompt requirement: {x[0]['prompt'][:220]}. "
                        'Return ONLY JSON: {"trait_ok":<0 or 1>,"heads":<int>,"arms":<int>,"legs":<int>,"deformed":<0 or 1>}. '
                        "Set trait_ok=1 ONLY if the requested trait (e.g. vitiligo patches on skin, two different eye colors, visible scar, "
                        "arm tattoo ON the arm, prosthetic limb, wheelchair with 2 intact legs, or exact legible text) is unmistakably visible."
                    )
                    for x in qwen_niche
                ]
                outs = judge.ask_batch_json(n_imgs, n_prompts, batch_size=jb, max_new_tokens=56, max_side=512)
                for (r, _im, ocr_rd), jout in zip(qwen_niche, outs):
                    tok_ok = int(jout.get("trait_ok") or 0) == 1
                    deformed = int(jout.get("deformed") or 0) == 1
                    heads = int(jout.get("heads") or 0)
                    arms = int(jout.get("arms") or 0)
                    legs = int(jout.get("legs") or 0)
                    exp_p = int(r.get("expected_people") or 0)
                    anat_ok = True if exp_p == 0 else (heads <= 1 and arms <= 2 and legs <= 2 and not deformed)
                    if r["trie_leaf"] in ("manual_wheelchair", "bionic_prosthetic") and legs == 1:
                        anat_ok = False  # Explicitly reject 1-legged wheelchair/prosthetic failures from Phase 0!
                    if tok_ok and anat_ok and not deformed:
                        r["qc_pass"] = True
                        r["mp_hand_bboxes_json"] = "[]"
                        r["mp_bone_sanity"] = 0.0
                        r["face_ita_deg"] = float("nan")
                        r["face_mst"] = -1
                        r["ocr_read"] = ocr_rd
                        r["qc_json"] = json.dumps({"ocr_read": ocr_rd, "vlm": jout})
                        kept_rows.append(r)
                    else:
                        rej_counts["niche_vlm_reject"] += 1

            # ---- Qwen3.5-9B Gate 4: Multi-Entity Arbitration + Limb/Head Anti-Fusion ----
            if qwen_multi:
                m_imgs = [x[1] for x in qwen_multi]
                m_prompts = [
                    (
                        f"Strict multi-entity QC (expected_people={x[0]['expected_people']}). "
                        f"Check Entity A: {x[0]['entity_a_spec']} | Entity B: {x[0]['entity_b_spec']}. "
                        'Return ONLY JSON: {"people":<int>,"a_ok":<0 or 1>,"b_ok":<0 or 1>,"no_bleed":<0 or 1>,"extra_limb":<0 or 1>,"head_swap":<0 or 1>}. '
                        "Set extra_limb=1 if ANY person has >2 arms, >2 legs, or detached floating hands. "
                        "Set head_swap=1 if any human has an animal head or merged heads."
                    )
                    for x in qwen_multi
                ]
                outs = judge.ask_batch_json(m_imgs, m_prompts, batch_size=jb, max_new_tokens=64, max_side=640)
                for (r, _im), jout in zip(qwen_multi, outs):
                    exp_p = int(r.get("expected_people") or 2)
                    got_p = int(jout.get("people") or -1)
                    if (
                        got_p == exp_p
                        and int(jout.get("a_ok") or 0) == 1
                        and int(jout.get("b_ok") or 0) == 1
                        and int(jout.get("no_bleed") or 0) == 1
                        and int(jout.get("extra_limb") or 0) == 0
                        and int(jout.get("head_swap") or 0) == 0
                    ):
                        r["qc_pass"] = True
                        r["mp_hand_bboxes_json"] = "[]"
                        r["mp_bone_sanity"] = 0.0
                        r["face_ita_deg"] = float("nan")
                        r["face_mst"] = -1
                        r["ocr_read"] = ""
                        r["qc_json"] = json.dumps({"vlm": jout})
                        kept_rows.append(r)
                    else:
                        rej_counts["multi_vlm_reject"] += 1

            # ---- Qwen3.5-9B Gate 5: Adversarial Full-Body Integer Limb-Count & Pose Gate ----
            if qwen_poses:
                p_imgs = [x[1] for x in qwen_poses]
                p_prompts = [
                    (
                        f"Adversarial anatomical limb-topology audit for pose '{x[0]['trie_leaf']}' ({x[0]['domain']} style). "
                        "Count EVERY visible head, arm, and leg carefully — inspect knees, thighs, elbows, ankles, and feet for extra limbs, "
                        "merged limbs, twisted joints, or duplicate heads. "
                        'Return ONLY JSON: {"heads":<int>,"arms":<int>,"legs":<int>,"extra_limb":<0 or 1>,"deformed":<0 or 1>,"pose_ok":<0 or 1>}. '
                        "Set pose_ok=1 ONLY if the pose clearly matches the requested stance AND anatomy is 100% intact (1 head, <=2 arms, <=2 legs, zero extra/merged limbs)."
                    )
                    for x in qwen_poses
                ]
                outs = judge.ask_batch_json(p_imgs, p_prompts, batch_size=jb, max_new_tokens=60, max_side=640)
                full_leg_leaves = {
                    "crouching", "low_angle_fullbody", "kneeling_tying", "midair_jump",
                    "running_stride", "contrapposto", "seated_crosslegged", "overhead_reach",
                    "back_view_ots", "reclining", "anime_dynamic_action",
                }
                for (r, _im), jout in zip(qwen_poses, outs):
                    heads = int(jout.get("heads") or 0)
                    arms = int(jout.get("arms") or 0)
                    legs = int(jout.get("legs") or 0)
                    extra = int(jout.get("extra_limb") or 0) == 1
                    deformed = int(jout.get("deformed") or 0) == 1
                    pose_ok = int(jout.get("pose_ok") or 0) == 1
                    leg_req = (legs == 2) if (str(r["trie_leaf"]) in full_leg_leaves) else (legs <= 2)
                    if heads == 1 and (1 <= arms <= 2) and leg_req and (not extra) and (not deformed) and pose_ok:
                        r["qc_pass"] = True
                        r["mp_hand_bboxes_json"] = "[]"
                        r["mp_bone_sanity"] = 0.0
                        r["face_ita_deg"] = float("nan")
                        r["face_mst"] = -1
                        r["ocr_read"] = ""
                        r["qc_json"] = json.dumps({"vlm": jout})
                        kept_rows.append(r)
                    else:
                        rej_counts["pose_limb_reject"] += 1

            total_pass += len(kept_rows)
            out_pq = qc_dir / f"qc_{pq_p.name}"
            tmp_pq = out_pq.with_suffix(".parquet.tmp")
            if kept_rows:
                pq.write_table(pa.Table.from_pylist(kept_rows), tmp_pq, compression="zstd", compression_level=3)
            else:
                # Write empty marker parquet cleanly so resume knows this chunk finished
                pq.write_table(pa.table({"sample_id": pa.array([], type=pa.string())}), tmp_pq)
            tmp_pq.replace(out_pq)
            dt_c = time.monotonic() - t_c0
            print(
                f"[QC r{rank}] {pq_p.name}: kept {len(kept_rows)}/{len(rows)} ({100.0*len(kept_rows)/max(1,len(rows)):.1f}%) "
                f"in {dt_c:.1f}s | cum={total_pass:,}/{total_in:,} | rej={dict(rej_counts)}",
                flush=True,
            )
            imgs.clear()
            gc.collect()
    finally:
        if ocr_runner is not None:
            ocr_runner.close()
        del judge
        gc.collect()
        torch.cuda.empty_cache()

    rec_p = qc_dir / f"_qc_stats_r{rank}.json"
    rec_p.write_text(
        json.dumps(
            {
                "rank": rank,
                "total_in": total_in,
                "total_pass": total_pass,
                "pass_rate": round(total_pass / max(1, total_in), 4),
                "rejected": dict(rej_counts),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[QC r{rank}] COMPLETE: {total_pass:,}/{total_in:,} passed ({100.0*total_pass/max(1,total_in):.1f}%)", flush=True)
    return 0


# --------------------------------------------------------------------------- Stage 3: Merge Verified Shards + Audit Sheets

def run_stage_merge(args: argparse.Namespace) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from wave_b_specs import assign_v2_split

    qc_dir = Path(args.qc_dir)
    dst_root = Path(args.dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(args.tmp_merge_dir)
    tmp_out.mkdir(parents=True, exist_ok=True)

    qc_pqs = sorted(qc_dir.glob("qc_*.parquet"))
    assert qc_pqs, f"No QC parquet files found in {qc_dir}"

    by_split: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for qp in qc_pqs:
        tbl = pq.read_table(qp)
        if tbl.num_rows == 0 or "split" not in tbl.schema.names:
            continue
        for r in tbl.to_pylist():
            by_split[str(r["split"])].append(r)

    # Aggregate QC stats across ranks
    rank_stats = []
    for sp_f in sorted(qc_dir.glob("_qc_stats_r*.json")):
        rank_stats.append(json.loads(sp_f.read_text(encoding="utf-8")))

    summary: Dict[str, Any] = {"splits": {}, "rank_qc_stats": rank_stats}
    rows_per_shard = int(args.rows_per_shard)
    scale = float(args.scale)

    for split_name, raw_rows in sorted(by_split.items()):
        base_cap = V21_SYNTH_TARGET_QUOTAS.get(split_name, 10000)
        cap = max(24, int(round(base_cap * scale))) if scale < 1.0 else base_cap

        # Dedup by sample_id & dhash64; prioritize keeping complete matched `pair_group` pairs intact!
        seen_ids: Set[str] = set()
        seen_dh: Set[str] = set()
        deduped: List[Dict[str, Any]] = []
        for r in sorted(raw_rows, key=lambda x: str(x["sample_id"])):
            sid = str(r["sample_id"])
            dh = str(r.get("dhash64") or "")
            if sid in seen_ids or (dh and dh in seen_dh):
                continue
            seen_ids.add(sid)
            if dh:
                seen_dh.add(dh)
            deduped.append(r)

        # Group paired rows first (warm/cool MST pairs & counterfactual A/B swaps) so complete pairs are kept together!
        pg_map: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        unpaired: List[Dict[str, Any]] = []
        for r in deduped:
            pg = str(r.get("pair_group") or "").strip()
            if pg:
                pg_map[pg].append(r)
            else:
                unpaired.append(r)
        ordered: List[Dict[str, Any]] = []
        complete_pairs = 0
        for pg in sorted(pg_map.keys()):
            if len(pg_map[pg]) >= 2:
                ordered.extend(pg_map[pg])
                complete_pairs += 1
        for pg in sorted(pg_map.keys()):
            if len(pg_map[pg]) < 2:
                ordered.extend(pg_map[pg])
        ordered.extend(unpaired)
        selected = ordered[:cap]

        ds_dir = dst_root / split_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        # Clear any prior stale shard_*.parquet when doing a fresh merge
        for old_p in ds_dir.glob("shard_*.parquet"):
            old_p.unlink()

        shard_receipts: List[Dict[str, Any]] = []
        audit_tiles: List[Tuple[Image.Image, str]] = []
        hand_crop_tiles: List[Tuple[Image.Image, str]] = []
        leaf_hist = collections.Counter()
        dom_hist = collections.Counter()
        mst_hist = collections.Counter()

        # Uniformly sample 24 indices across the entire split for representative visual inspection!
        sample_stride = max(1, len(selected) // 24)
        sample_idx_set = set(range(0, len(selected), sample_stride)[:24])

        out_rows_all: List[Dict[str, Any]] = []
        for idx, r in enumerate(selected):
            leaf_hist[str(r["trie_leaf"])] += 1
            dom_hist[str(r["domain"])] += 1
            if int(r.get("face_mst", -1)) > 0:
                mst_hist[int(r["face_mst"])] += 1

            pm = str(r["pool_model"])
            src_repo = V21_ZIMAGE_POOLS.get(pm, {}).get("repo_id", "Tongyi-MAI/Z-Image-Turbo")
            sid = str(r["sample_id"])
            out_rows_all.append({
                "sample_id": sid,
                "dataset": split_name,
                "source": f"v21_synth_{pm}",
                "source_id": sid,
                "source_url": f"hf://{src_repo}",
                "split": assign_v2_split(sid, val_fraction=0.01),
                "license_tier": "apache_2_0",
                "license": "Apache-2.0",
                "width": int(r["width"]),
                "height": int(r["height"]),
                "dhash64": str(r["dhash64"]),
                "helper_caption": str(r["prompt"])[:2000],
                "gap_bucket": str(r["trie_leaf"]),
                "image_webp": r["image_webp"],
                # Rich v2.1 trait metadata columns for Phase 1B segmentation & conditioning tree!
                "trie_pillar": str(r["trie_pillar"]),
                "trie_leaf": str(r["trie_leaf"]),
                "domain": str(r["domain"]),
                "demographic_key": str(r["demographic_key"]),
                "lighting_key": str(r["lighting_key"]),
                "expected_people": int(r["expected_people"]),
                "expected_ocr": str(r["expected_ocr"]),
                "ocr_read": str(r.get("ocr_read") or ""),
                "face_ita_deg": float(r.get("face_ita_deg", float("nan"))),
                "face_mst": int(r.get("face_mst", -1)),
                "mp_hand_bboxes_json": str(r.get("mp_hand_bboxes_json") or "[]"),
                "mp_bone_sanity": float(r.get("mp_bone_sanity") or 0.0),
                "entity_a_spec": str(r.get("entity_a_spec") or ""),
                "entity_b_spec": str(r.get("entity_b_spec") or ""),
                "complexity_tier": int(r.get("complexity_tier") or 2),
                "pair_group": str(r.get("pair_group") or ""),
                "qc_json": str(r.get("qc_json") or "{}"),
            })

            if idx in sample_idx_set:
                with Image.open(io.BytesIO(r["image_webp"])) as im0:
                    im = im0.convert("RGB")
                lbl = f"{r['domain']}|{r['trie_leaf']}"
                if int(r.get("face_mst", -1)) > 0:
                    lbl += f"|MST{r['face_mst']}"
                if r.get("ocr_read"):
                    lbl += f"|{r['ocr_read'][:12]}"
                audit_tiles.append((im.copy(), lbl))
                if split_name == "v21_synth_hands_apache":
                    try:
                        qobj = json.loads(str(r.get("qc_json") or "{}"))
                        cbox = qobj.get("hand_crop_box")
                        if cbox and len(cbox) == 4:
                            hc = im.crop(tuple(int(v) for v in cbox)).resize((320, 320), Image.Resampling.LANCZOS)
                        else:
                            hc, _ = _crop_native_hand(im, None, None, crop_size=320)
                        fg = (qobj.get("vlm") or {}).get("fingers", "?")
                        hand_crop_tiles.append((hc, f"{r['domain']}|{r['trie_leaf']}|f={fg}"))
                    except Exception:
                        pass

        # Write verified zstd WebP Parquets
        total_bytes = 0
        for sh_i, off in enumerate(range(0, len(out_rows_all), rows_per_shard)):
            chunk = out_rows_all[off : off + rows_per_shard]
            fname = f"shard_{sh_i:05d}.parquet"
            lp = tmp_out / f"{split_name}_{fname}"
            rp = ds_dir / fname
            pq.write_table(pa.Table.from_pylist(chunk), lp, compression="zstd", compression_level=3)
            sz, sha = _mirror_verified(lp, rp)
            lp.unlink(missing_ok=True)
            total_bytes += sz
            shard_receipts.append({"file": fname, "rows": len(chunk), "bytes": sz, "sha256": sha})

        # Save mandatory visual audit contact sheets (+ 1:1 native hand crop proof sheet!)
        sheet_lp = tmp_out / f"{split_name}_audit_sheet_24.png"
        _render_contact_sheet(
            audit_tiles,
            sheet_lp,
            f"V2.1 CLEAN-ROOM APACHE AUDIT — {split_name} ({len(selected):,} verified rows | {len(raw_rows):,} QC survivors)",
        )
        _mirror_verified(sheet_lp, ds_dir / "_audit_sheet_24.png")
        sheet_lp.unlink(missing_ok=True)

        if hand_crop_tiles:
            hc_lp = tmp_out / f"{split_name}_audit_hands_1to1_24.png"
            _render_contact_sheet(
                hand_crop_tiles,
                hc_lp,
                f"V2.1 NATIVE 1:1 HAND CROP AUDIT — {split_name} (ZERO-MELT GATE PROOF)",
            )
            _mirror_verified(hc_lp, ds_dir / "_audit_hands_1to1_24.png")
            hc_lp.unlink(missing_ok=True)

        done_rec = {
            "dataset": split_name,
            "license": "Apache-2.0",
            "total_rows": len(selected),
            "qc_survivors_before_cap": len(deduped),
            "target_cap": cap,
            "complete_pairs_preserved": complete_pairs,
            "num_shards": len(shard_receipts),
            "total_gib": round(total_bytes / (1024**3), 4),
            "domain_hist": dict(dom_hist),
            "leaf_hist": dict(leaf_hist),
            "mst_hist": dict(sorted(mst_hist.items())),
            "shards": shard_receipts,
        }
        (ds_dir / "_DONE.json").write_text(json.dumps(done_rec, indent=2), encoding="utf-8")
        summary["splits"][split_name] = {
            "total_rows": len(selected),
            "qc_survivors_before_cap": len(deduped),
            "target_cap": cap,
            "total_gib": done_rec["total_gib"],
            "domain_hist": dict(dom_hist),
        }
        print(
            f"[MERGE] {split_name}: wrote {len(selected):,} rows ({len(shard_receipts)} shards, {done_rec['total_gib']:.2f} GiB) -> {ds_dir}",
            flush=True,
        )

    (dst_root / "_synth_apache_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[MERGE ALL DONE]", json.dumps(summary["splits"], indent=2), flush=True)
    return 0


def run_stage_all(args: argparse.Namespace) -> int:
    """Spawn `--world` GPU workers cleanly for Stage 1 (generate), then Stage 2 (qc), then Stage 3 (merge)."""
    world = int(args.world)
    script_p = str(Path(__file__).resolve())

    for stage in ("generate", "qc"):
        print(f"\n================ [V2.1 SYNTH STAGE: {stage.upper()} | world={world}] ================", flush=True)
        procs: List[Tuple[int, subprocess.Popen]] = []
        for r in range(world):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(r)
            env["OMP_NUM_THREADS"] = "4"
            cmd = [
                sys.executable,
                "-u",
                script_p,
                "--stage", stage,
                "--rank", str(r),
                "--world", str(world),
                "--scale", str(args.scale),
                "--raw-dir", str(args.raw_dir),
                "--qc-dir", str(args.qc_dir),
                "--dst-root", str(args.dst_root),
                "--tmp-merge-dir", str(args.tmp_merge_dir),
                "--batch-size", str(args.batch_size),
                "--text-batch-size", str(args.text_batch_size),
                "--chunk-size", str(args.chunk_size),
                "--judge-model", str(args.judge_model),
                "--judge-batch-size", str(args.judge_batch_size),
                "--mp-python", str(args.mp_python),
                "--mp-workers", str(args.mp_workers),
            ]
            if args.splits:
                cmd += ["--splits", str(args.splits)]
            if args.no_compile:
                cmd += ["--no-compile"]
            procs.append((r, subprocess.Popen(cmd, env=env)))
        failed = []
        for r, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((r, rc))
        if failed:
            raise RuntimeError(f"Stage {stage} failed on ranks: {failed}")

    print("\n================ [V2.1 SYNTH STAGE: MERGE] ================", flush=True)
    return run_stage_merge(args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mp-qc-manifest", nargs=2, metavar=("IN_JSON", "OUT_JSON"), default=None)
    ap.add_argument("--stage", choices=("generate", "qc", "merge", "all"), default="all")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--splits", default="")
    ap.add_argument("--raw-dir", default="/content/v21_raw_staging")
    ap.add_argument("--qc-dir", default="/content/v21_qc_staging")
    ap.add_argument("--dst-root", default="/workspace/datasets/core_v2_1_traits")
    ap.add_argument("--tmp-merge-dir", default="/content/v21_merge_tmp")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--text-batch-size", type=int, default=64)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--rows-per-shard", type=int, default=1000)
    ap.add_argument("--judge-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--judge-batch-size", type=int, default=16)
    ap.add_argument("--mp-python", default="/content/mp_venv/bin/python")
    ap.add_argument("--mp-workers", type=int, default=4)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.mp_qc_manifest:
        return _run_mp_qc_worker_entry(args.mp_qc_manifest[0], args.mp_qc_manifest[1])

    if args.dry_run:
        splits_filter = {s.strip() for s in args.splits.split(",") if s.strip()} if args.splits else None
        items = _collect_all_items(scale=float(args.scale), splits_filter=splits_filter)
        by_sp = collections.Counter(it.split for it in items)
        by_pool = collections.Counter(it.pool_model for it in items)
        print(json.dumps({
            "total_candidates": len(items),
            "by_split": dict(by_sp),
            "by_pool": dict(by_pool),
            "target_quotas": V21_SYNTH_TARGET_QUOTAS,
            "per_gpu_at_world": {w: round(len(items) / w, 1) for w in (1, 4)},
            "ocr_exact_test": {
                "OPEN_pass": _ocr_exact_match("OPEN", "The sign says OPEN now"),
                "FRESH_BREAD_pass": _ocr_exact_match("FRESH BREAD", "FRESH BREAD"),
                "FRESH_BREAD_fail": _ocr_exact_match("FRESH BREAD", "FRSH BRED"),
            },
        }, indent=2))
        return 0

    if args.stage == "generate":
        return run_stage_generate(args)
    if args.stage == "qc":
        return run_stage_qc(args)
    if args.stage == "merge":
        return run_stage_merge(args)
    return run_stage_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
