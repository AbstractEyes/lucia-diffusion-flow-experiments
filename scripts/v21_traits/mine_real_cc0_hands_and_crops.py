#!/usr/bin/env python3
"""Pure CC0-1.0 Real Hands, Macro Hand Crops, Full-Body Poses & Niche Trait Miner (CPU-Only).

Zero synthetic pixels. Zero CC-BY / NC / SMPL-X / MANO / HaGRID / COCO pixels.
Strictly enforces `CC0-1.0` (`creativecommons.org/publicdomain/zero/1.0/`) + Age-23+ adult text
floor + border/letterbox rejection + inline `MediaPipe Hands` (`bone_sanity >= 0.90/0.92`) &
`MediaPipe Pose` (`>= 14` visible keypoints) verification before writing appendable WebP Parquets
compatible with `build_v21_traits_cache_ddp.py` and `AbstractPhil/lucia-diffusion-train-set`.

Five modular modes (safe to run concurrently on independent CPU RunPods):
  1. `vol_hand_crops`  -> `v21_real_hand_crops_from_vol_cc0` (10k macro hand crops, ZERO external DL;
                          mines directly from verified pure-CC0 photos already on `/workspace`)
  2. `pd12m_traits`    -> `v21_pd12m_cc0_traits` (15k whole) + `v21_pd12m_cc0_hand_crops` (5k crops)
  3. `pxhere_traits`   -> `v21_pxhere_cc0_traits` (10k whole) + `v21_pxhere_cc0_hand_crops` (5k crops)
  4. `megalith_v2`     -> `v21_megalith_cc0_traits_v2` (10k whole, aes>=7.0) + `v21_megalith_cc0_hand_crops` (6k crops)
  5. `wikimedia_niche` -> `v21_wikimedia_niche_sniper_cc0` (4k Wikimedia Commons Category API, strict CC0 ONLY)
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
import multiprocessing as mp_proc
import os
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_CORE_V2_DIR = _SCRIPTS_DIR / "core_v2_factory"
for _p in (str(_SCRIPTS_DIR.parent / "src"), str(_SCRIPTS_DIR), str(_CORE_V2_DIR), str(_SCRIPTS_DIR / "v21_traits")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mine_cc0_v21_traits import (  # noqa: E402
    HUMAN_ANCHOR_RE,
    MINOR_REJECT_RE,
    V21_REAL_BUCKET_SHARES,
    _load_existing_source_ids,
    _should_stop,
    classify_v21_real_trait_bucket,
)
from pack_real_rebalance import (  # noqa: E402
    _AppendableShardWriter,
    _fetch_and_prepare_s3_photo,
    _load_existing_pd12m_ids_and_dhashes,
    caption_passes_modern_photo_text_gate,
    is_strict_cc0_license_url,
    passes_real_photo_visual_gate,
    pxhere_passes_anti_ai_meta,
)
from pack_wave_b import (  # noqa: E402
    _dl_ephemeral,
    _encode_webp,
    _hf_token,
    _release_mem,
    _safe_rm,
)
from wave_b_specs import compute_dhash64  # noqa: E402


# --------------------------------------------------------------------------- Pure-Math Visual, Border & Crop Geometry Helpers

def has_solid_border_or_letterbox(im: Image.Image, *, strip_frac: float = 0.035, std_thr: float = 5.0) -> bool:
    """Reject framed/letterboxed/white-bordered scans & PIP collages (fixes Megalith v1 border failures)."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if h < 128 or w < 128:
        return True
    sh = max(4, int(round(h * strip_frac)))
    sw = max(4, int(round(w * strip_frac)))
    strips = [arr[:sh, :, :], arr[h - sh :, :, :], arr[:, :sw, :], arr[:, w - sw :, :]]
    flat_edges = 0
    for st in strips:
        # Both very low variance AND extreme dark/bright indicates a frame/letterbox
        s_std = float(st.std())
        s_mean = float(st.mean())
        if s_std < std_thr and (s_mean < 18.0 or s_mean > 238.0):
            flat_edges += 1
    if flat_edges >= 2:
        return True
    # Also reject pure-white/black inner-frame bands (classic collage / PIP frame)
    if flat_edges == 1 and float(arr.std()) < 18.0:
        return True
    return False


def laplacian_sharpness(im: Image.Image) -> float:
    """Fast pure-numpy 2D Laplacian std-dev sharpness proxy (zero OpenCV dependency)."""
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0
    # Downscale very large crops to <= 512 on long side so threshold is resolution-invariant
    h, w = gray.shape
    long_s = max(h, w)
    if long_s > 512:
        step = max(1, long_s // 512)
        gray = gray[::step, ::step]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.std())


def compute_macro_hand_crop_box(
    hand_bboxes_px: Sequence[Sequence[float]],
    wrist_pts_px: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    *,
    span_mult: float = 3.2,
    min_crop_px: int = 448,
    max_crop_px: int = 1280,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute a context-preserving square macro crop centered on the primary hand(s) + wrist/object.

    - Preserves `3.2x` hand span so wrist, forearm, and grasped object remain attached.
    - Automatically merges 2 hands into one macro frame if their separation <= `2.2x` primary span.
    - Guarantees native resolution >= `min_crop_px` (never returns upscaled blurry postage stamps).
    """
    if not hand_bboxes_px or img_w < min_crop_px or img_h < min_crop_px:
        return None

    # Sort hands by largest span
    scored: List[Tuple[float, int]] = []
    for i, bb in enumerate(hand_bboxes_px):
        bw = max(1.0, float(bb[2]) - float(bb[0]))
        bh = max(1.0, float(bb[3]) - float(bb[1]))
        scored.append((max(bw, bh), i))
    scored.sort(reverse=True)
    primary_span, p_idx = scored[0]
    x0, y0, x1, y1 = [float(v) for v in hand_bboxes_px[p_idx]]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # Bias center 18% toward wrist so forearm/wrist junction stays cleanly inside crop
    if p_idx < len(wrist_pts_px) and len(wrist_pts_px[p_idx]) >= 2:
        wx, wy = float(wrist_pts_px[p_idx][0]), float(wrist_pts_px[p_idx][1])
        cx = 0.82 * cx + 0.18 * wx
        cy = 0.82 * cy + 0.18 * wy

    # Merge second nearby hand if within 2.2x span
    if len(scored) >= 2:
        s2, idx2 = scored[1]
        bx0, by0, bx1, by1 = [float(v) for v in hand_bboxes_px[idx2]]
        cx2, cy2 = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        dist = math.hypot(cx2 - cx, cy2 - cy)
        if dist <= 2.2 * primary_span and s2 >= 0.55 * primary_span:
            x0, y0 = min(x0, bx0), min(y0, by0)
            x1, y1 = max(x1, bx1), max(y1, by1)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            primary_span = max(x1 - x0, y1 - y0)

    side = int(round(primary_span * float(span_mult)))
    side = max(int(min_crop_px), min(int(max_crop_px), side, int(min(img_w, img_h))))
    if side < min_crop_px:
        return None

    left = int(round(cx - 0.5 * side))
    top = int(round(cy - 0.5 * side))
    left = max(0, min(img_w - side, left))
    top = max(0, min(img_h - side, top))
    return (left, top, left + side, top + side)


def is_wikimedia_strict_cc0(extmeta: Mapping[str, Any]) -> Tuple[bool, str]:
    """Strict CC0-1.0-only gate for Wikimedia Commons `imageinfo.extmetadata`.

    Accepts ONLY explicit CC0 (`LicenseShortName == "CC0"` AND `LicenseUrl` matching
    `creativecommons.org/publicdomain/zero/1.0`). Hard-rejects CC-BY, CC-BY-SA, PD-old/Mark, GFDL, None.
    """
    short_raw = str((extmeta.get("LicenseShortName") or {}).get("value") or "").strip()
    url_raw = str((extmeta.get("LicenseUrl") or {}).get("value") or "").strip()
    lic_raw = str((extmeta.get("License") or {}).get("value") or "").strip().lower()
    if short_raw.upper() != "CC0":
        return False, f"short={short_raw}"
    if url_raw and not re.search(r"creativecommons\.org/publicdomain/zero/1\.0(?:/deed\.[a-z_-]+)?/?$", url_raw, re.IGNORECASE):
        return False, f"url={url_raw}"
    if not url_raw and lic_raw not in ("cc0", "cc-zero"):
        return False, f"lic={lic_raw}"
    # Reject restricted / trademark / personality-rights flags if present
    restr = str((extmeta.get("Restrictions") or {}).get("value") or "").strip().lower()
    if any(k in restr for k in ("trademark", "personality", "nsfw", "copyright")):
        return False, f"restricted={restr}"
    return True, url_raw or "https://creativecommons.org/publicdomain/zero/1.0/"


# --------------------------------------------------------------------------- Per-Process Inline MediaPipe Worker

_MP_HANDS = None
_MP_POSE = None
_MP_INIT_DONE = False


def _init_mp_worker(enable_pose: bool = False) -> None:
    global _MP_HANDS, _MP_POSE, _MP_INIT_DONE
    if _MP_INIT_DONE:
        return
    import mediapipe as mp
    _MP_HANDS = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=4,
        min_detection_confidence=0.60,
    )
    if enable_pose:
        _MP_POSE = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.50,
        )
    _MP_INIT_DONE = True


def _analyze_hands_mp(arr_rgb: np.ndarray) -> Dict[str, Any]:
    """Run MediaPipe Hands on RGB array and compute exact 21-landmark bone sanity + spans."""
    if _MP_HANDS is None:
        _init_mp_worker(enable_pose=False)
    h, w, _ = arr_rgb.shape
    res = _MP_HANDS.process(arr_rgb)
    out: Dict[str, Any] = {
        "hands_detected": 0,
        "bone_sanity": 0.0,
        "max_span_px": 0.0,
        "hand_bboxes_px": [],
        "wrist_pts_px": [],
        "per_hand_sanity": [],
    }
    if not res.multi_hand_landmarks:
        return out
    scores: List[float] = []
    spans: List[float] = []
    for lms in res.multi_hand_landmarks:
        pts = np.array([[lm.x * w, lm.y * h] for lm in lms.landmark], dtype=np.float32)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        span = max(x1 - x0, y1 - y0)
        palm_len = float(np.linalg.norm(pts[9] - pts[0])) + 1e-4
        finger_ratios = []
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            seg1 = float(np.linalg.norm(pts[pip] - pts[mcp]))
            seg2 = float(np.linalg.norm(pts[tip] - pts[pip]))
            finger_ratios.append((seg1 + seg2) / palm_len)
        in_bounds = sum(1 for r in finger_ratios if 0.25 <= r <= 1.65) / 4.0
        tips = pts[[4, 8, 12, 16, 20]]
        dmat = np.linalg.norm(tips[:, None, :] - tips[None, :, :], axis=-1)
        min_tip_sep = float(np.min(dmat + np.eye(5) * 1e6)) / palm_len
        sep_ok = 1.0 if min_tip_sep >= 0.08 else max(0.0, min_tip_sep / 0.08)
        sc = 0.6 * in_bounds + 0.4 * sep_ok
        scores.append(sc)
        spans.append(span)
        out["hand_bboxes_px"].append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
        out["wrist_pts_px"].append([round(float(pts[0, 0]), 1), round(float(pts[0, 1]), 1)])
        out["per_hand_sanity"].append(round(sc, 4))
    out["hands_detected"] = len(scores)
    out["bone_sanity"] = round(float(max(scores)), 4)
    out["max_span_px"] = round(float(max(spans)), 1)
    return out


def _analyze_pose_mp(arr_rgb: np.ndarray) -> int:
    """Count visible body keypoints (>= 0.50 visibility) via MediaPipe Pose."""
    if _MP_POSE is None:
        _init_mp_worker(enable_pose=True)
    res = _MP_POSE.process(arr_rgb)
    if not res.pose_landmarks:
        return 0
    return int(sum(1 for lm in res.pose_landmarks.landmark if lm.visibility >= 0.50))


def _process_vol_row_for_hand_crop(task: Tuple[bytes, str, str, str, str, float, float]) -> Optional[Dict[str, Any]]:
    """Worker function: decode existing volume CC0 photo, run MediaPipe Hands, extract crisp 3.2x macro hand crop."""
    raw_webp, sid, src, src_url, cap, min_sanity, min_span = task
    try:
        if MINOR_REJECT_RE.search(cap or ""):
            return None
        with Image.open(io.BytesIO(raw_webp)) as im0:
            im0.load()
            im = im0.convert("RGB")
        w, h = im.size
        if min(w, h) < 512:
            return None
        if has_solid_border_or_letterbox(im):
            return None
        arr = np.asarray(im)
        mh = _analyze_hands_mp(arr)
        if mh["hands_detected"] < 1 or mh["bone_sanity"] < min_sanity or mh["max_span_px"] < min_span:
            return None
        # Filter hands to those meeting sanity & span thresholds
        good_bbs, good_wr = [], []
        for bb, wr, sc in zip(mh["hand_bboxes_px"], mh["wrist_pts_px"], mh["per_hand_sanity"]):
            sp = max(bb[2] - bb[0], bb[3] - bb[1])
            if sc >= min_sanity and sp >= min_span:
                good_bbs.append(bb)
                good_wr.append(wr)
        if not good_bbs:
            return None
        box = compute_macro_hand_crop_box(good_bbs, good_wr, w, h, span_mult=3.2, min_crop_px=448, max_crop_px=1280)
        if box is None:
            return None
        crop = im.crop(box)
        if has_solid_border_or_letterbox(crop):
            return None
        sharp = laplacian_sharpness(crop)
        if sharp < 6.0:
            return None
        dh = compute_dhash64(crop)
        webp_b, cw, ch = _encode_webp(crop, max_side=1024, quality=94)
        n_h = len(good_bbs)
        h_note = (
            f"Macro photograph close-up focusing on {n_h} natural human hand{'s' if n_h > 1 else ''} "
            f"(five clear fingers, wrist attached, natural skin texture). "
        )
        full_cap = (h_note + str(cap or "").strip())[:1900]
        return {
            "sample_id": f"v21_volhc_{hashlib.sha1(f'{sid}:{box}'.encode()).hexdigest()[:16]}",
            "source": f"vol_cc0_hand_crop__{src[:24]}",
            "source_id": f"{sid}__hc_{box[0]}_{box[1]}_{box[2]}_{box[3]}",
            "source_url": src_url,
            "webp_b": webp_b,
            "w": cw,
            "h": ch,
            "dh": dh,
            "helper_caption": full_cap,
            "gap_bucket": f"real_hand_macro_crop_{n_h}h",
            "bone_sanity": mh["bone_sanity"],
            "span_px": mh["max_span_px"],
            "sharpness": round(sharp, 2),
        }
    except Exception:
        return None


# --------------------------------------------------------------------------- Mode 1: Zero-Download Volume CC0 Macro Hand Crops

def mine_vol_hand_crops(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota: int = 10000,
    workers: int = 6,
    min_sanity: float = 0.92,
    min_span_px: float = 96.0,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mine 10,000 crisp real CC0 macro hand crops directly from existing verified `/workspace` CC0 whole photos."""
    ds = "v21_real_hand_crops_from_vol_cc0"
    done_p = dst_root / ds / "_DONE.json"
    if done_p.is_file():
        rec = json.loads(done_p.read_text(encoding="utf-8"))
        if int(rec.get("total_rows", 0)) >= int(quota * 0.95):
            print(f"[SKIP] {ds} already complete ({rec.get('total_rows'):,} rows).", flush=True)
            return rec

    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_volhc", rows_per_shard=1000, max_side=1024, webp_q=94)
    rem_quota = max(0, int(quota) - wr.total_rows)
    if rem_quota == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    # Discover all verified real CC0 splits already staged on `/workspace/datasets/commercial_highres_v2/`
    # Strictly skip iNaturalist (bugs/plants), museum paintings, and synthetic/anime sets!
    prefer_order = (
        "megalith_cc0_v3",
        "pxhere_cc0_v3",
        "pxhere_cc0_v2",
        "pd12m_cc0_wikimedia",
        "pd12m_cc0_v2",
        "megalith_cc0_v2",
    )
    shard_paths: List[Tuple[str, Path]] = []
    seen_dirs: Set[str] = set()
    for dname in prefer_order:
        dd = core_v2_dir / dname
        if dd.is_dir():
            seen_dirs.add(dname)
            for pq_p in sorted(dd.glob("shard_*.parquet")):
                shard_paths.append((dname, pq_p))
    # Also pick up any other `*cc0*` directory that isn't inaturalist/art/museum/quarantined
    if core_v2_dir.is_dir():
        for sub in sorted(core_v2_dir.iterdir()):
            if not sub.is_dir() or sub.name in seen_dirs:
                continue
            nl = sub.name.lower()
            if "cc0" in nl and not any(bad in nl for bad in ("inaturalist", "art", "museum", "paint", "sketch", "quarantine")):
                for pq_p in sorted(sub.glob("shard_*.parquet")):
                    shard_paths.append((sub.name, pq_p))

    print(f"[{ds}] Found {len(shard_paths)} verified CC0 shards across {len({d for d, _ in shard_paths})} volume splits | target_rem={rem_quota:,}", flush=True)
    scanned = 0
    cand_sent = 0
    by_split = collections.Counter()
    sanity_sum = 0.0
    t0 = time.monotonic()

    ctx = mp_proc.get_context("spawn")
    with ctx.Pool(processes=max(1, int(workers)), initializer=_init_mp_worker, initargs=(False,)) as pool:
        for dname, pq_p in shard_paths:
            if wr.new_rows >= rem_quota or _should_stop(stop_file):
                break
            try:
                pf = pq.ParquetFile(pq_p)
                avail = set(pf.schema.names)
                img_col = "image_webp" if "image_webp" in avail else ("image" if "image" in avail else None)
                if img_col is None:
                    continue
                cols = [img_col] + [c for c in ("sample_id", "source", "source_url", "license", "license_tier", "helper_caption", "caption") if c in avail]
                tbl = pf.read(columns=cols)
            except Exception as exc:
                print(f"  [{ds} warn] {pq_p}: {exc}", flush=True)
                continue

            tasks: List[Tuple[bytes, str, str, str, str, float, float]] = []
            for i in range(tbl.num_rows):
                scanned += 1
                lic = str(tbl["license"][i].as_py() if "license" in avail else "").strip()
                ltier = str(tbl["license_tier"][i].as_py() if "license_tier" in avail else "").strip().lower()
                # Strict CC0-1.0 enforcement per row!
                if lic and ("cc0" not in lic.lower() and "zero/1.0" not in lic.lower()):
                    continue
                if not lic and ltier != "cc0_cdla":
                    continue
                cap = str(
                    (tbl["helper_caption"][i].as_py() if "helper_caption" in avail else "")
                    or (tbl["caption"][i].as_py() if "caption" in avail else "")
                    or ""
                ).strip()
                if cap and MINOR_REJECT_RE.search(cap):
                    continue
                # Fast pre-filter: if caption exists, require human/hand/portrait anchor to skip pure landscapes/buildings 5x faster!
                if cap and not HUMAN_ANCHOR_RE.search(cap):
                    continue
                raw = tbl[img_col][i].as_py()
                if isinstance(raw, dict) and "bytes" in raw:
                    raw = raw["bytes"]
                if not isinstance(raw, (bytes, bytearray)) or len(raw) < 2048:
                    continue
                sid = str(tbl["sample_id"][i].as_py() if "sample_id" in avail else f"{dname}_{pq_p.stem}_{i}")
                src = str(tbl["source"][i].as_py() if "source" in avail else dname)
                surl = str(tbl["source_url"][i].as_py() if "source_url" in avail else "")
                tasks.append((bytes(raw), sid, src, surl, cap, float(min_sanity), float(min_span_px)))

            del tbl
            if not tasks:
                continue
            cand_sent += len(tasks)
            for res in pool.imap_unordered(_process_vol_row_for_hand_crop, tasks, chunksize=8):
                if res is None:
                    continue
                if wr.new_rows >= rem_quota or _should_stop(stop_file):
                    break
                need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                thumb = None
                if need_thumb:
                    with Image.open(io.BytesIO(res["webp_b"])) as tim:
                        thumb = tim.convert("RGB")
                        thumb.thumbnail((320, 320), Image.LANCZOS)
                if wr.add_encoded(
                    sample_id=res["sample_id"],
                    source=res["source"],
                    source_id=res["source_id"],
                    source_url=res["source_url"],
                    license_tier="cc0_cdla",
                    license_str="CC0-1.0",
                    webp_b=res["webp_b"],
                    w=res["w"],
                    h=res["h"],
                    dh=res["dh"],
                    thumb=thumb,
                    val_fraction=0.01,
                    helper_caption=res["helper_caption"],
                    gap_bucket=res["gap_bucket"],
                ):
                    by_split[dname] += 1
                    sanity_sum += float(res["bone_sanity"])
            if scanned % 5000 < 1000 or wr.new_rows >= rem_quota:
                el = max(1.0, time.monotonic() - t0)
                print(
                    f"[{ds}] scanned={scanned:,} human_cands={cand_sent:,} accepted={wr.new_rows:,}/{rem_quota:,} "
                    f"({wr.new_rows / (el / 60.0):.1f}/min) by_split={dict(by_split)}",
                    flush=True,
                )

    stats = {
        "scanned_rows": scanned,
        "human_candidates": cand_sent,
        "by_source_split": dict(by_split),
        "mean_bone_sanity": round(sanity_sum / max(1, wr.new_rows), 4),
        "min_sanity": min_sanity,
        "min_span_px": min_span_px,
    }
    if _should_stop(stop_file) and wr.total_rows < int(quota * 0.95):
        wr.flush()
        wr._write_audit_sheet_if_ready()
        return {"dataset": ds, "total_rows": wr.total_rows, "new_rows": wr.new_rows, "stopped_early": True, **stats}
    return wr.finalize("v21", stats)


# --------------------------------------------------------------------------- Inline MediaPipe Verification Helper for Streaming Miners

def _verify_photo_and_optional_hand_crop(
    webp_b: bytes,
    bkt: str,
    *,
    need_hand_crop: bool,
    min_whole_hand_sanity: float = 0.90,
    min_crop_hand_sanity: float = 0.92,
    min_pose_kpts: int = 14,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify real photo with border rejector + inline MediaPipe Hands/Pose, optionally returning macro hand crop."""
    with Image.open(io.BytesIO(webp_b)) as im0:
        im0.load()
        im = im0.convert("RGB")
    if has_solid_border_or_letterbox(im):
        return False, "border_letterbox", None
    arr = np.asarray(im)
    w, h = im.size
    crop_out: Optional[Dict[str, Any]] = None

    mh = _analyze_hands_mp(arr)
    if bkt == "hands_crafts":
        if mh["hands_detected"] < 1 or mh["bone_sanity"] < min_whole_hand_sanity:
            return False, "mp_hands_fail", None
    elif bkt == "fullbody_poses":
        kpts = _analyze_pose_mp(arr)
        if kpts < min_pose_kpts:
            return False, "mp_pose_fail", None

    if need_hand_crop and mh["hands_detected"] >= 1 and mh["bone_sanity"] >= min_crop_hand_sanity and mh["max_span_px"] >= 96.0:
        good_bbs = [
            bb for bb, sc in zip(mh["hand_bboxes_px"], mh["per_hand_sanity"])
            if sc >= min_crop_hand_sanity and max(bb[2] - bb[0], bb[3] - bb[1]) >= 96.0
        ]
        good_wr = [
            wr for bb, wr, sc in zip(mh["hand_bboxes_px"], mh["wrist_pts_px"], mh["per_hand_sanity"])
            if sc >= min_crop_hand_sanity and max(bb[2] - bb[0], bb[3] - bb[1]) >= 96.0
        ]
        box = compute_macro_hand_crop_box(good_bbs, good_wr, w, h, span_mult=3.2, min_crop_px=448, max_crop_px=1280)
        if box is not None:
            crop = im.crop(box)
            if (not has_solid_border_or_letterbox(crop)) and laplacian_sharpness(crop) >= 6.0:
                c_webp, cw, ch = _encode_webp(crop, max_side=1024, quality=94)
                crop_out = {
                    "webp_b": c_webp,
                    "w": cw,
                    "h": ch,
                    "dh": compute_dhash64(crop),
                    "n_hands": len(good_bbs),
                    "box": box,
                    "bone_sanity": mh["bone_sanity"],
                }
    return True, "ok", crop_out


# --------------------------------------------------------------------------- Mode 2: PD12M CC0 Whole + Macro Hand Crops

def mine_pd12m_verified(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota_whole: int = 15000,
    quota_crops: int = 5000,
    workers: int = 20,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    _init_mp_worker(enable_pose=True)
    ds_w = "v21_pd12m_cc0_traits"
    ds_c = "v21_pd12m_cc0_hand_crops"
    wr_w = _AppendableShardWriter(ds_w, dst_root / ds_w, tmp_root / "out_pd12m_w", rows_per_shard=1000)
    wr_c = _AppendableShardWriter(ds_c, dst_root / ds_c, tmp_root / "out_pd12m_c", rows_per_shard=1000, max_side=1024)
    excl_sids, excl_dhs = _load_existing_pd12m_ids_and_dhashes(core_v2_dir)
    wr_w.dhashes.update(excl_dhs)

    rem_w = max(0, int(quota_whole) - wr_w.total_rows)
    rem_c = max(0, int(quota_crops) - wr_c.total_rows)
    if rem_w == 0 and rem_c == 0:
        return {"whole": wr_w.finalize("v21", {"resumed_complete": True}), "crops": wr_c.finalize("v21", {"resumed_complete": True})}

    bucket_caps = {k: int(round(max(1, rem_w) * frac)) for k, frac in V21_REAL_BUCKET_SHARES.items()}
    bucket_caps["fullbody_poses"] += max(0, rem_w - sum(bucket_caps.values()))
    bucket_counts = collections.Counter()
    rejected = collections.Counter()
    seen_hashes: Set[str] = set()
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "source"]
    bad_sources = {"inaturalist", "smithsonian", "metropolitan museum of art", "national gallery of art", "europeana"}
    chunk_sz = max(16, min(36, int(workers) * 2))

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for si in range(0, 125):
            if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                break
            rpath = f"metadata/pd12m.{si:03d}.parquet"
            try:
                lp = _dl_ephemeral("Spawning/PD12M", rpath, tmp_root / "dl_pd12m")
                pf = pq.ParquetFile(lp)
            except Exception:
                rejected["dl_err"] += 1
                continue

            for rb in pf.iter_batches(batch_size=4096, columns=want_cols):
                if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                    break
                cands: List[Tuple[Dict[str, Any], str]] = []
                for r in rb.to_pylist():
                    src_l = str(r.get("source") or "").strip().lower()
                    if src_l in bad_sources:
                        continue
                    if not is_strict_cc0_license_url(r.get("license")):
                        rejected["license_non_cc0"] += 1
                        continue
                    rid = str(r.get("id") or "")
                    h_val = str(r.get("hash") or "")
                    if (rid and (rid in excl_sids or rid in wr_w.seen_source_ids)) or (h_val and (h_val in excl_sids or h_val in seen_hashes)):
                        rejected["dedup"] += 1
                        continue
                    try:
                        w0, h0 = int(str(r.get("width") or "0")), int(str(r.get("height") or "0"))
                    except ValueError:
                        continue
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 896 or (float(long_s) / max(1.0, float(short_s))) > 2.0:
                        continue
                    cap_s = str(r.get("caption") or "").strip()
                    bkt = classify_v21_real_trait_bucket(cap_s)
                    if bkt is None:
                        continue
                    want_w = wr_w.new_rows < rem_w and bucket_counts[bkt] < bucket_caps[bkt]
                    want_c = wr_c.new_rows < rem_c and bkt in ("hands_crafts", "fullbody_poses", "multi_person")
                    if not (want_w or want_c):
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    cands.append((r, bkt))

                for ci in range(0, len(cands), chunk_sz):
                    if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                        break
                    chunk = cands[ci : ci + chunk_sz]
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=896,
                            max_aspect=2.0,
                            reject_white_document=True,
                            min_sharpness=5.0,
                            max_side=wr_w.max_side,
                            webp_q=wr_w.webp_q,
                            make_thumb=False,
                        )
                        for r, _ in chunk
                    ]
                    for (r, bkt), fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, _ = fut.result()
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            continue
                        need_c = wr_c.new_rows < rem_c
                        v_ok, v_why, crop_d = _verify_photo_and_optional_hand_crop(webp_b, bkt, need_hand_crop=need_c)
                        rid = str(r.get("id") or r.get("hash") or "")
                        cap_s = str(r.get("caption") or "")
                        if v_ok and wr_w.new_rows < rem_w and bucket_counts[bkt] < bucket_caps[bkt]:
                            need_t = len(wr_w.audit_tiles) < 24 and not (wr_w.dst_dir / "_audit_sheet_24.png").is_file()
                            thumb = None
                            if need_t:
                                with Image.open(io.BytesIO(webp_b)) as tim:
                                    thumb = tim.convert("RGB"); thumb.thumbnail((320, 320), Image.LANCZOS)
                            if wr_w.add_encoded(
                                sample_id=f"v21_pd12m_{rid[:20]}",
                                source=f"pd12m_cc0_{str(r.get('source') or 'web').lower().replace(' ', '_')[:16]}",
                                source_id=rid,
                                source_url=str(r.get("url") or ""),
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                webp_b=webp_b, w=w, h=h, dh=dh, thumb=thumb,
                                val_fraction=0.01, helper_caption=cap_s, gap_bucket=bkt,
                            ):
                                bucket_counts[bkt] += 1
                        elif not v_ok:
                            rejected[v_why] += 1
                        if crop_d is not None and wr_c.new_rows < rem_c:
                            need_tc = len(wr_c.audit_tiles) < 24 and not (wr_c.dst_dir / "_audit_sheet_24.png").is_file()
                            t_c = None
                            if need_tc:
                                with Image.open(io.BytesIO(crop_d["webp_b"])) as tim:
                                    t_c = tim.convert("RGB"); t_c.thumbnail((320, 320), Image.LANCZOS)
                            nh = crop_d["n_hands"]
                            wr_c.add_encoded(
                                sample_id=f"v21_pd12mhc_{rid[:18]}",
                                source="pd12m_cc0_hand_crop",
                                source_id=f"{rid}__hc",
                                source_url=str(r.get("url") or ""),
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                webp_b=crop_d["webp_b"], w=crop_d["w"], h=crop_d["h"], dh=crop_d["dh"], thumb=t_c,
                                val_fraction=0.01,
                                helper_caption=(f"Macro photograph close-up focusing on {nh} natural human hand{'s' if nh > 1 else ''} (five clear fingers, wrist attached). {cap_s}")[:1900],
                                gap_bucket=f"real_hand_macro_crop_{nh}h",
                            )
            del pf
            _safe_rm(lp)
            _release_mem()
            if (si + 1) % 5 == 0:
                print(f"[{ds_w}] {si+1}/125 | whole={wr_w.new_rows:,}/{rem_w:,} crops={wr_c.new_rows:,}/{rem_c:,} buckets={dict(bucket_counts)}", flush=True)

    res_w = wr_w.finalize("v21", {"buckets": dict(bucket_counts), "rejected": dict(rejected)}) if wr_w.total_rows >= int(quota_whole * 0.90) else (wr_w.flush() or wr_w._write_audit_sheet_if_ready() or {"total_rows": wr_w.total_rows})
    res_c = wr_c.finalize("v21", {"rejected": dict(rejected)}) if wr_c.total_rows >= int(quota_crops * 0.90) else (wr_c.flush() or wr_c._write_audit_sheet_if_ready() or {"total_rows": wr_c.total_rows})
    return {"whole": res_w, "crops": res_c}


# --------------------------------------------------------------------------- Mode 3: PxHere CC0 (<=2018 EXIF) Whole + Macro Hand Crops

def mine_pxhere_verified(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota_whole: int = 10000,
    quota_crops: int = 5000,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    _init_mp_worker(enable_pose=True)
    ds_w = "v21_pxhere_cc0_traits"
    ds_c = "v21_pxhere_cc0_hand_crops"
    wr_w = _AppendableShardWriter(ds_w, dst_root / ds_w, tmp_root / "out_pxh_w", rows_per_shard=1000)
    wr_c = _AppendableShardWriter(ds_c, dst_root / ds_c, tmp_root / "out_pxh_c", rows_per_shard=1000, max_side=1024)
    excl_sids, excl_dhs = _load_existing_source_ids([core_v2_dir / "pxhere_cc0_v2", core_v2_dir / "pxhere_cc0_v3"])
    wr_w.dhashes.update(excl_dhs)

    rem_w = max(0, int(quota_whole) - wr_w.total_rows)
    rem_c = max(0, int(quota_crops) - wr_c.total_rows)
    if rem_w == 0 and rem_c == 0:
        return {"whole": wr_w.finalize("v21", {"resumed_complete": True}), "crops": wr_c.finalize("v21", {"resumed_complete": True})}

    api = HfApi(token=_hf_token() or None)
    all_tars = sorted(f for f in api.list_repo_files("nyuuzyou/pxhere", repo_type="dataset") if f.endswith(".tar"))
    ordered_tars = [t for i, t in enumerate(all_tars) if (i % 10) in (4, 8, 9)] + [t for i, t in enumerate(all_tars) if (i % 10) not in (4, 8, 9)]
    bucket_counts = collections.Counter()
    rejected = collections.Counter()

    for tar_rel in ordered_tars:
        if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
            break
        try:
            lp = _dl_ephemeral("nyuuzyou/pxhere", tar_rel, tmp_root / "dl_pxh")
        except Exception:
            rejected["dl_err"] += 1
            continue
        try:
            with tarfile.open(lp, "r") as tf:
                metas: Dict[str, Dict[str, Any]] = {}
                imgs: Dict[str, tarfile.TarInfo] = {}
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    stem = Path(m.name).stem
                    if m.name.endswith(".json"):
                        try:
                            metas[stem] = json.loads(tf.extractfile(m).read().decode("utf-8", errors="ignore"))
                        except Exception:
                            pass
                    elif m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                        imgs[stem] = m

                for stem, m_img in imgs.items():
                    if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                        break
                    meta = metas.get(stem, {})
                    if not pxhere_passes_anti_ai_meta(meta, max_upload_year=2018):
                        rejected["anti_ai_meta"] += 1
                        continue
                    sid = str(meta.get("id") or stem)
                    if sid in excl_sids or sid in wr_w.seen_source_ids:
                        rejected["dedup"] += 1
                        continue
                    tags_s = " ".join(meta.get("tags") or []) if isinstance(meta.get("tags"), list) else str(meta.get("tags") or "")
                    cap_s = f"{meta.get('title') or ''} {tags_s}".strip()
                    bkt = classify_v21_real_trait_bucket(cap_s)
                    if bkt is None:
                        continue
                    try:
                        raw = tf.extractfile(m_img).read()
                        with Image.open(io.BytesIO(raw)) as im0:
                            im0.load()
                            im = im0.convert("RGB")
                        ok, why = passes_real_photo_visual_gate(im, min_short_side=896, max_aspect=2.0, min_sharpness=5.0)
                        if not ok:
                            rejected[f"vis_{why}"] += 1
                            continue
                        dh = compute_dhash64(im)
                        webp_b, w, h = _encode_webp(im, max_side=wr_w.max_side, quality=wr_w.webp_q)
                        v_ok, v_why, crop_d = _verify_photo_and_optional_hand_crop(webp_b, bkt, need_hand_crop=(wr_c.new_rows < rem_c))
                        if v_ok and wr_w.new_rows < rem_w:
                            need_t = len(wr_w.audit_tiles) < 24 and not (wr_w.dst_dir / "_audit_sheet_24.png").is_file()
                            thumb = im.copy() if need_t else None
                            if thumb is not None:
                                thumb.thumbnail((320, 320), Image.LANCZOS)
                            if wr_w.add_encoded(
                                sample_id=f"v21_pxh_{sid[:20]}",
                                source="pxhere_cc0_real",
                                source_id=sid,
                                source_url=str(meta.get("url") or ""),
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                webp_b=webp_b, w=w, h=h, dh=dh, thumb=thumb,
                                val_fraction=0.01, helper_caption=cap_s, gap_bucket=bkt,
                            ):
                                bucket_counts[bkt] += 1
                        elif not v_ok:
                            rejected[v_why] += 1
                        if crop_d is not None and wr_c.new_rows < rem_c:
                            need_tc = len(wr_c.audit_tiles) < 24 and not (wr_c.dst_dir / "_audit_sheet_24.png").is_file()
                            t_c = None
                            if need_tc:
                                with Image.open(io.BytesIO(crop_d["webp_b"])) as tim:
                                    t_c = tim.convert("RGB"); t_c.thumbnail((320, 320), Image.LANCZOS)
                            nh = crop_d["n_hands"]
                            wr_c.add_encoded(
                                sample_id=f"v21_pxhhc_{sid[:18]}",
                                source="pxhere_cc0_hand_crop",
                                source_id=f"{sid}__hc",
                                source_url=str(meta.get("url") or ""),
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                webp_b=crop_d["webp_b"], w=crop_d["w"], h=crop_d["h"], dh=crop_d["dh"], thumb=t_c,
                                val_fraction=0.01,
                                helper_caption=(f"Macro photograph close-up focusing on {nh} natural human hand{'s' if nh > 1 else ''} (five clear fingers, wrist attached). {cap_s}")[:1900],
                                gap_bucket=f"real_hand_macro_crop_{nh}h",
                            )
                    except Exception:
                        rejected["decode_err"] += 1
        finally:
            _safe_rm(lp)
            _release_mem()
        print(f"[{ds_w}] {tar_rel} | whole={wr_w.new_rows:,}/{rem_w:,} crops={wr_c.new_rows:,}/{rem_c:,}", flush=True)

    res_w = wr_w.finalize("v21", {"buckets": dict(bucket_counts), "rejected": dict(rejected)}) if wr_w.total_rows >= int(quota_whole * 0.90) else (wr_w.flush() or wr_w._write_audit_sheet_if_ready() or {"total_rows": wr_w.total_rows})
    res_c = wr_c.finalize("v21", {"rejected": dict(rejected)}) if wr_c.total_rows >= int(quota_crops * 0.90) else (wr_c.flush() or wr_c._write_audit_sheet_if_ready() or {"total_rows": wr_c.total_rows})
    return {"whole": res_w, "crops": res_c}


# --------------------------------------------------------------------------- Mode 4: Megalith-CC0 v2 (aes>=7.0, border/PIP fixed, inline MP)

def mine_megalith_v2_verified(
    dst_root: Path,
    core_v2_dir: Path,
    tmp_root: Path,
    *,
    quota_whole: int = 10000,
    quota_crops: int = 6000,
    workers: int = 20,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    _init_mp_worker(enable_pose=True)
    ds_w = "v21_megalith_cc0_traits_v2"
    ds_c = "v21_megalith_cc0_hand_crops"
    wr_w = _AppendableShardWriter(ds_w, dst_root / ds_w, tmp_root / "out_mega2_w", rows_per_shard=1000)
    wr_c = _AppendableShardWriter(ds_c, dst_root / ds_c, tmp_root / "out_mega2_c", rows_per_shard=1000, max_side=1024)
    excl_ids, excl_dhs = _load_existing_source_ids([core_v2_dir / "megalith_cc0_v2", core_v2_dir / "megalith_cc0_v3", dst_root / "v21_megalith_cc0_traits"])
    wr_w.dhashes.update(excl_dhs)

    rem_w = max(0, int(quota_whole) - wr_w.total_rows)
    rem_c = max(0, int(quota_crops) - wr_c.total_rows)
    if rem_w == 0 and rem_c == 0:
        return {"whole": wr_w.finalize("v21", {"resumed_complete": True}), "crops": wr_c.finalize("v21", {"resumed_complete": True})}

    bucket_caps = {k: int(round(max(1, rem_w) * frac)) for k, frac in V21_REAL_BUCKET_SHARES.items()}
    bucket_caps["hands_crafts"] += max(0, rem_w - sum(bucket_caps.values()))
    bucket_counts = collections.Counter()
    rejected = collections.Counter()
    seen_hashes: Set[str] = set()
    parts = [f"megalith-cc0.part{i:02d}.parquet" for i in range(0, 9)]
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "aesthetic_score", "aesthetic_crop_id"]
    chunk_sz = max(16, min(36, int(workers) * 2))

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for p_name in parts:
            if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                break
            lp = _dl_ephemeral("Spawning/megalith-cc0", p_name, tmp_root / "dl_mega2")
            pf = pq.ParquetFile(lp)
            for rb in pf.iter_batches(batch_size=4096, columns=want_cols):
                if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                    break
                cands: List[Tuple[Dict[str, Any], str]] = []
                for r in rb.to_pylist():
                    if not is_strict_cc0_license_url(r.get("license")):
                        continue
                    if float(r.get("aesthetic_score") or 0.0) < 7.0:
                        rejected["aesthetic_lt7"] += 1
                        continue
                    cid = str(r.get("aesthetic_crop_id") or "")
                    rid = str(r.get("id") or r.get("hash") or "")
                    sid_pre = cid or rid
                    if (cid and cid in excl_ids) or (sid_pre and (sid_pre in excl_ids or sid_pre in wr_w.seen_source_ids)):
                        continue
                    h_val = str(r.get("hash") or "")
                    if h_val and h_val in seen_hashes:
                        continue
                    w0, h0 = int(r.get("width") or 0), int(r.get("height") or 0)
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 896 or (float(long_s) / max(1.0, float(short_s))) > 2.0:
                        continue
                    bkt = classify_v21_real_trait_bucket(str(r.get("caption") or ""))
                    if bkt is None:
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    cands.append((r, bkt))

                for ci in range(0, len(cands), chunk_sz):
                    if (wr_w.new_rows >= rem_w and wr_c.new_rows >= rem_c) or _should_stop(stop_file):
                        break
                    chunk = cands[ci : ci + chunk_sz]
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=896, max_aspect=2.0, reject_white_document=True,
                            min_sharpness=5.5, max_side=wr_w.max_side, webp_q=wr_w.webp_q, make_thumb=False,
                        )
                        for r, _ in chunk
                    ]
                    for (r, bkt), fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, _ = fut.result()
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            continue
                        v_ok, v_why, crop_d = _verify_photo_and_optional_hand_crop(webp_b, bkt, need_hand_crop=(wr_c.new_rows < rem_c))
                        rid = str(r.get("id") or r.get("hash") or "")
                        cap_s = str(r.get("caption") or "")
                        if v_ok and wr_w.new_rows < rem_w and bucket_counts[bkt] < bucket_caps[bkt]:
                            need_t = len(wr_w.audit_tiles) < 24 and not (wr_w.dst_dir / "_audit_sheet_24.png").is_file()
                            thumb = None
                            if need_t:
                                with Image.open(io.BytesIO(webp_b)) as tim:
                                    thumb = tim.convert("RGB"); thumb.thumbnail((320, 320), Image.LANCZOS)
                            if wr_w.add_encoded(
                                sample_id=f"v21_mega2_{rid[:19]}",
                                source="megalith_cc0_v2_verified",
                                source_id=str(r.get("aesthetic_crop_id") or rid),
                                source_url=str(r.get("url") or ""),
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                webp_b=webp_b, w=w, h=h, dh=dh, thumb=thumb,
                                val_fraction=0.01, helper_caption=cap_s, gap_bucket=bkt,
                            ):
                                bucket_counts[bkt] += 1
                        elif not v_ok:
                            rejected[v_why] += 1
                        if crop_d is not None and wr_c.new_rows < rem_c:
                            need_tc = len(wr_c.audit_tiles) < 24 and not (wr_c.dst_dir / "_audit_sheet_24.png").is_file()
                            t_c = None
                            if need_tc:
                                with Image.open(io.BytesIO(crop_d["webp_b"])) as tim:
                                    t_c = tim.convert("RGB"); t_c.thumbnail((320, 320), Image.LANCZOS)
                            nh = crop_d["n_hands"]
                            wr_c.add_encoded(
                                sample_id=f"v21_mega2hc_{rid[:17]}",
                                source="megalith_cc0_hand_crop",
                                source_id=f"{rid}__hc",
                                source_url=str(r.get("url") or ""),
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                webp_b=crop_d["webp_b"], w=crop_d["w"], h=crop_d["h"], dh=crop_d["dh"], thumb=t_c,
                                val_fraction=0.01,
                                helper_caption=(f"Macro photograph close-up focusing on {nh} natural human hand{'s' if nh > 1 else ''} (five clear fingers, wrist attached). {cap_s}")[:1900],
                                gap_bucket=f"real_hand_macro_crop_{nh}h",
                            )
            del pf
            _safe_rm(lp)
            _release_mem()
            print(f"[{ds_w}] Done {p_name} | whole={wr_w.new_rows:,}/{rem_w:,} crops={wr_c.new_rows:,}/{rem_c:,}", flush=True)

    res_w = wr_w.finalize("v21", {"buckets": dict(bucket_counts), "rejected": dict(rejected)}) if wr_w.total_rows >= int(quota_whole * 0.90) else (wr_w.flush() or wr_w._write_audit_sheet_if_ready() or {"total_rows": wr_w.total_rows})
    res_c = wr_c.finalize("v21", {"rejected": dict(rejected)}) if wr_c.total_rows >= int(quota_crops * 0.90) else (wr_c.flush() or wr_c._write_audit_sheet_if_ready() or {"total_rows": wr_c.total_rows})
    return {"whole": res_w, "crops": res_c}


# --------------------------------------------------------------------------- Mode 5: Wikimedia Commons Niche Sniper (STRICT CC0 ONLY)

WIKIMEDIA_NICHE_SEARCHES: Sequence[Tuple[str, str]] = (
    ("wheelchair", "incategory:CC-Zero wheelchair"),
    ("prosthetic", "incategory:CC-Zero prosthetic"),
    ("sign_language", "incategory:CC-Zero sign language"),
    ("guitar", "incategory:CC-Zero guitar"),
    ("piano", "incategory:CC-Zero piano"),
    ("violin", "incategory:CC-Zero violin"),
    ("pottery", "incategory:CC-Zero pottery"),
    ("hands", "incategory:CC-Zero hands"),
    ("fingers", "incategory:CC-Zero fingers"),
    ("yoga", "incategory:CC-Zero yoga"),
    ("gymnastics", "incategory:CC-Zero gymnastics"),
    ("climbing", "incategory:CC-Zero climbing"),
    ("running", "incategory:CC-Zero runner"),
    ("dance", "incategory:CC-Zero dancer"),
    ("tattoo", "incategory:CC-Zero tattoo"),
    ("handshake", "incategory:CC-Zero handshake"),
)


def mine_wikimedia_niche_cc0(
    dst_root: Path,
    tmp_root: Path,
    *,
    quota: int = 4000,
    stop_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stream strictly verified Wikimedia Commons `LicenseShortName == CC0` niche photographs."""
    _init_mp_worker(enable_pose=True)
    ds = "v21_wikimedia_niche_sniper_cc0"
    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out_wiki", rows_per_shard=1000)
    rem_quota = max(0, int(quota) - wr.total_rows)
    if rem_quota == 0:
        return wr.finalize("v21", {"resumed_complete": True})

    headers = {"User-Agent": "LuciaDiffusionCC0ResearchBot/1.0 (https://huggingface.co/AbstractPhil; Apache-2.0)"}
    per_topic_cap = max(150, (rem_quota // len(WIKIMEDIA_NICHE_SEARCHES)) + 150)
    by_topic = collections.Counter()
    rejected = collections.Counter()

    for topic, query in WIKIMEDIA_NICHE_SEARCHES:
        if wr.new_rows >= rem_quota or _should_stop(stop_file):
            break
        gsroffset = 0
        while by_topic[topic] < per_topic_cap and wr.new_rows < rem_quota and not _should_stop(stop_file):
            params = urllib.parse.urlencode({
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": "6",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrlimit": "50",
                "gsroffset": str(gsroffset),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": "1344",
            })
            url = f"https://commons.wikimedia.org/w/api.php?{params}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception:
                rejected["api_err"] += 1
                break
            pages = (data.get("query") or {}).get("pages") or {}
            if not pages:
                break
            for pid, pinfo in pages.items():
                if by_topic[topic] >= per_topic_cap or wr.new_rows >= rem_quota:
                    break
                infos = pinfo.get("imageinfo") or []
                if not infos:
                    continue
                ii = infos[0]
                if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                w0, h0 = int(ii.get("width") or 0), int(ii.get("height") or 0)
                if min(w0, h0) < 896 or (max(w0, h0) / max(1, min(w0, h0))) > 2.0:
                    continue
                ext = ii.get("extmetadata") or {}
                ok_lic, _ = is_wikimedia_strict_cc0(ext)
                if not ok_lic:
                    rejected["non_cc0"] += 1
                    continue
                title = str(pinfo.get("title") or "")
                desc = re.sub(r"<[^>]+>", " ", str((ext.get("ImageDescription") or {}).get("value") or "")).strip()
                cap = f"{title.replace('File:', '').rsplit('.', 1)[0]} {desc}".strip()
                if MINOR_REJECT_RE.search(cap) or not caption_passes_modern_photo_text_gate(cap, reject_bw=True):
                    rejected["text_gate"] += 1
                    continue
                sid = f"wiki_{pid}"
                if sid in wr.seen_source_ids:
                    continue
                dl_url = str(ii.get("thumburl") or ii.get("url") or "")
                if not dl_url:
                    continue
                try:
                    req_i = urllib.request.Request(dl_url, headers=headers)
                    with urllib.request.urlopen(req_i, timeout=20) as ri:
                        raw = ri.read()
                    with Image.open(io.BytesIO(raw)) as im0:
                        im0.load()
                        im = im0.convert("RGB")
                    v_ok, why = passes_real_photo_visual_gate(im, min_short_side=800, max_aspect=2.0, min_sharpness=5.0)
                    if not v_ok or has_solid_border_or_letterbox(im):
                        rejected[f"vis_{why}"] += 1
                        continue
                    if wr.add_single(
                        sample_id=f"v21_{sid}",
                        source=f"wikimedia_cc0_{topic}",
                        source_id=sid,
                        source_url=str(ii.get("descriptionurl") or dl_url),
                        license_tier="cc0_cdla",
                        license_str="CC0-1.0",
                        im=im,
                        val_fraction=0.01,
                        helper_caption=cap[:1900],
                        gap_bucket=f"niche_{topic}",
                    ):
                        by_topic[topic] += 1
                    time.sleep(0.12)
                except Exception:
                    rejected["img_dl_err"] += 1
            cont = data.get("continue") or {}
            if "gsroffset" not in cont:
                break
            gsroffset = int(cont["gsroffset"])
            time.sleep(0.25)
        print(f"[{ds}] topic={topic} count={by_topic[topic]} total={wr.new_rows:,}/{rem_quota:,}", flush=True)

    if _should_stop(stop_file) and wr.total_rows < int(quota * 0.85):
        wr.flush()
        wr._write_audit_sheet_if_ready()
        return {"dataset": ds, "total_rows": wr.total_rows, "by_topic": dict(by_topic), "stopped_early": True}
    return wr.finalize("v21", {"by_topic": dict(by_topic), "rejected": dict(rejected)})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("vol_hand_crops", "pd12m_traits", "pxhere_traits", "megalith_v2", "wikimedia_niche"), required=True)
    ap.add_argument("--dst-root", default="/workspace/datasets/core_v2_1_traits")
    ap.add_argument("--core-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-root", default="/content/tmp_cc0_miner")
    ap.add_argument("--quota-whole", type=int, default=15000)
    ap.add_argument("--quota-crops", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stop-file", default="")
    args = ap.parse_args()

    dst_root = Path(args.dst_root)
    core_v2_dir = Path(args.core_v2_dir)
    tmp_root = Path(args.tmp_root)
    stop_file = Path(args.stop_file) if args.stop_file else None
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "vol_hand_crops":
        res = mine_vol_hand_crops(dst_root, core_v2_dir, tmp_root, quota=args.quota_crops, workers=args.workers, stop_file=stop_file)
    elif args.mode == "pd12m_traits":
        res = mine_pd12m_verified(dst_root, core_v2_dir, tmp_root, quota_whole=args.quota_whole, quota_crops=args.quota_crops, workers=args.workers, stop_file=stop_file)
    elif args.mode == "pxhere_traits":
        res = mine_pxhere_verified(dst_root, core_v2_dir, tmp_root, quota_whole=args.quota_whole, quota_crops=args.quota_crops, stop_file=stop_file)
    elif args.mode == "megalith_v2":
        res = mine_megalith_v2_verified(dst_root, core_v2_dir, tmp_root, quota_whole=args.quota_whole, quota_crops=args.quota_crops, workers=args.workers, stop_file=stop_file)
    elif args.mode == "wikimedia_niche":
        res = mine_wikimedia_niche_cc0(dst_root, tmp_root, quota=args.quota_whole, stop_file=stop_file)
    else:
        raise ValueError(args.mode)

    print(f"[CC0 MINER DONE mode={args.mode}] {json.dumps(res, indent=2)[:1500]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
