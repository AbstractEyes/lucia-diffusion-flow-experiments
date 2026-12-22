#!/usr/bin/env python3
"""Wave E Audited Pure-CC0 Whole-Photo Real Rebalance & Clean 3D Volume Packer.

Implements every provenance, deduplication, and quality rule audited in
`ai-mailbox:20261222T135256Z-claude-mind-a7c338`:
  1. `megalith_cc0_v3`: WHOLE PHOTOS directly from `Spawning/megalith-cc0` AWS S3 `url`
     (replacing `megalith_cc0_v2` detected-object crops), strict `CC0-1.0` only, exact dedup key
     `pd-extended.source_id == megalith-cc0.aesthetic_crop_id`, `short_side >= 1024`, `AR <= 2.0`,
     caption-stratified oversampling of indoors / night / food / sport-action / hands, excluding B&W.
  2. `pd12m_wikimedia_modern_cc0`: selected strictly in `Spawning/PD12M/metadata/*.parquet`
     (`source == "Wikimedia Commons"` AND `license` ending in `/publicdomain/zero/1.0/`, NEVER
     `pd12m-full` sidecars which omit source/license), fetched from AWS S3 `url`, modern color +
     flat-scan/map/document rejector.
  3. `pd12m_inaturalist_cc0`: selected strictly in `Spawning/PD12M/metadata/*.parquet`
     (`source == "iNaturalist"` AND `/publicdomain/zero/1.0/`), fetched from AWS S3 `url`,
     herbarium-sheet / white-border / blur rejector.
  4. `pxhere_cc0_v3`: untouched `nyuuzyou/pxhere` tar strides (`1,2,3,5` Batch 1; `6,7` Batch 2),
     enforcing Claude's verified anti-AI filter (`uploaded` year <= 2018 AND non-empty
     `exif_info.camera_model`), `short_side >= 1024`, deduped vs `_pxhere_dhashes.json`.
  5. `infinigen_3d_v2_clean`: moving-camera `juliadollis/infinigen-curvatura-v2` ONLY (`BSD-3-Clause`).

Appends cleanly across Batch 1 and Batch 2 without overwriting prior shards, saves a 24-tile
visual audit contact sheet (`_audit_sheet_24.png`) on Shard 0, and emits `_DONE.json` so
`caption_wave_b_9b.py` + `publish_train_set.py` can process & ship each batch immediately.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from pack_wave_b import (
    _dl_ephemeral,
    _du_gib,
    _encode_webp,
    _hf_token,
    _mirror_verified,
    _release_mem,
    _safe_rm,
    pack_infinigen_3d,
)
from wave_b_specs import (
    PURE_COMMERCIAL_TIERS,
    WAVE_B_SPECS,
    assign_v2_split,
    compute_dhash64,
    passes_modern_color_pixel_gate,
    passes_pxhere_gate,
    text_has_safety_block,
)

# --------------------------------------------------------------------------- Audited Provenance & Content Gates

CC0_LICENSE_URL_RE = re.compile(r"creativecommons\.org/publicdomain/zero/1\.0/?$", re.IGNORECASE)

BW_MONOCHROME_RE = re.compile(
    r"\b(black\s+and\s+white|black-and-white|monochrome|grayscale|greyscale|sepia|b&w|daguerreotype|tintype|cyanotype)\b",
    re.IGNORECASE,
)

ARCHIVAL_DOCUMENT_RE = re.compile(
    r"\b(manuscript|newspaper|page\s+of|sheet\s+music|map\s+of|blueprint|diagram|chart|graph|table\s+of|"
    r"engraving|lithograph|woodcut|etching|caricature|editorial\s+cartoon|hand-colored\s+print|"
    r"postcard|stamp|seal|coat\s+of\s+arms|flag\s+of|logo\s+of|"
    r"herbarium|specimen\s+sheet|museum\s+label|microscope\s+slide|micrograph|histology|cell\s+wall|"
    r"cross\s+section\s+of|petri\s+dish|x-ray|radiograph|µm|micrometer\s+scale|"
    r"archival\s+scan|book\s+cover|title\s+page|scanned\s+page|vintage\s+photo|19th\s+century|18\d\d|19[0-4]\d)\b",
    re.IGNORECASE,
)

GAP_INDOORS_RE = re.compile(
    r"\b(indoor|interior|kitchen|living\s+room|bedroom|bathroom|office|classroom|library|cafe|coffee\s+shop|"
    r"restaurant|bakery|workshop|studio|hallway|corridor|lobby|bookstore|grocery|supermarket|barbershop|"
    r"garage|basement|attic|greenhouse|subway\s+station|train\s+station|airport\s+terminal|museum\s+gallery)\b",
    re.IGNORECASE,
)
GAP_NIGHT_RE = re.compile(
    r"\b(night|nighttime|midnight|neon|streetlamp|streetlight|lantern|candlelight|dusk|twilight|"
    r"moonlight|evening\s+lights|illuminated\s+at\s+night|night\s+sky|starry|bonfire|campfire|fireworks|low\s+light)\b",
    re.IGNORECASE,
)
GAP_FOOD_RE = re.compile(
    r"\b(food|meal|dinner|breakfast|lunch|plate\s+of|bowl\s+of|dish|cuisine|pasta|pizza|soup|salad|bread|"
    r"pastry|cake|coffee(?!\s+shop)|espresso|tea\s+cup|fruit|vegetable|market\s+stall|farmers\s+market|street\s+food|"
    r"cheese|sushi|ramen|steak|burger|dessert|cooking|baking|ingredients)\b",
    re.IGNORECASE,
)
GAP_ACTION_HANDS_RE = re.compile(
    r"\b(sport|running|jumping|climbing|cycling|surfing|skateboarding|swimming|playing|tennis|basketball|"
    r"soccer|football|baseball|dancing|hiking|rowing|kayaking|skiing|snowboarding|martial\s+arts|"
    r"hands?\s+holding|holding\s+a|pouring|chopping|painting|sculpting|typing|playing\s+guitar|violin|"
    r"piano|pottery|carpentry|welding|gardening|sewing|knitting|craft)\b",
    re.IGNORECASE,
)

MEGALITH_GAP_SHARES: Dict[str, float] = {
    "indoors": 0.24,
    "night_lowlight": 0.12,
    "food_markets": 0.12,
    "sport_action_hands": 0.16,
    "general": 0.36,
}


def is_strict_cc0_license_url(val: Any) -> bool:
    """Strictly allow CC0-1.0 ONLY; hard-reject Public Domain Mark (mark/1.0), CC-BY, NC, and None."""
    if not val:
        return False
    s = str(val).strip()
    if s.lower() in ("cc0", "cc0-1.0", "cc0 1.0"):
        return True
    return bool(CC0_LICENSE_URL_RE.search(s))


def classify_megalith_gap_bucket(caption: str) -> str:
    txt = str(caption or "")
    if GAP_NIGHT_RE.search(txt):
        return "night_lowlight"
    if GAP_FOOD_RE.search(txt):
        return "food_markets"
    if GAP_ACTION_HANDS_RE.search(txt):
        return "sport_action_hands"
    if GAP_INDOORS_RE.search(txt):
        return "indoors"
    return "general"


def caption_passes_modern_photo_text_gate(caption: str, *, reject_bw: bool = True) -> bool:
    txt = str(caption or "")
    if text_has_safety_block(txt):
        return False
    if reject_bw and BW_MONOCHROME_RE.search(txt):
        return False
    if ARCHIVAL_DOCUMENT_RE.search(txt):
        return False
    return True


def pxhere_passes_anti_ai_meta(meta: Dict[str, Any], *, max_upload_year: int = 2018) -> bool:
    """Enforce Claude's verified anti-AI filter on `nyuuzyou/pxhere`: upload year <= 2018 AND camera EXIF."""
    if not isinstance(meta, dict):
        return False
    uploaded = str(meta.get("uploaded") or "").strip()
    m = re.search(r"(\d{4})$", uploaded)
    if not m:
        return False
    year = int(m.group(1))
    if year < 2005 or year > int(max_upload_year):
        return False
    exif = meta.get("exif_info")
    if not isinstance(exif, dict):
        return False
    cam = str(exif.get("camera_model") or exif.get("camera") or "").strip()
    if len(cam) < 2 or "unknown" in cam.lower() or cam.lower() in ("none", "n/a", "null"):
        return False
    return True


def passes_real_photo_visual_gate(
    im: Image.Image,
    *,
    min_short_side: int = 1024,
    max_aspect: float = 2.0,
    reject_white_document: bool = True,
    min_sharpness: float = 4.5,
) -> Tuple[bool, str]:
    """Pixel-level real photography gate: resolution, AR, modern color, anti-flat-scan/herbarium, sharpness."""
    w, h = im.size
    short_s, long_s = min(w, h), max(w, h)
    if short_s < int(min_short_side):
        return False, "res"
    if float(long_s) / max(1.0, float(short_s)) > float(max_aspect):
        return False, "aspect"
    if not passes_modern_color_pixel_gate(im, allow_low_sat=False):
        return False, "modern_color"

    arr = np.asarray(im.resize((256, 256), Image.BILINEAR).convert("RGB"), dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    if reject_white_document:
        # Reject flat paper/document scans, herbarium specimen sheets, and white-studio border cards
        near_white = float(((arr[:, :, 0] > 236) & (arr[:, :, 1] > 236) & (arr[:, :, 2] > 236)).mean())
        if near_white > 0.52:
            return False, "white_scan"
        # Check border strips for solid-white or solid-black specimen/museum frames
        b = 10
        border_px = np.concatenate([
            arr[:b, :, :].reshape(-1, 3),
            arr[-b:, :, :].reshape(-1, 3),
            arr[:, :b, :].reshape(-1, 3),
            arr[:, -b:, :].reshape(-1, 3),
        ], axis=0)
        if float(border_px.std(axis=0).mean()) < 4.5 and (float(border_px.mean()) > 238.0 or float(border_px.mean()) < 10.0):
            return False, "solid_border"

    # Fast 2nd-difference Laplacian sharpness score on 256px luminance (rejects severely blurry/out-of-focus shots)
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    sharp = float(lap.std())
    if sharp < float(min_sharpness):
        return False, "blur"

    return True, "ok"


# --------------------------------------------------------------------------- Incremental Appendable Shard Writer

class _AppendableShardWriter:
    """Append-safe WebP Parquet shard writer with automatic contact-sheet generation on Shard 0."""

    def __init__(
        self,
        ds: str,
        dst_dir: Path,
        tmp_out: Path,
        *,
        rows_per_shard: int = 1000,
        max_side: int = 1344,
        webp_q: int = 94,
    ):
        self.ds = ds
        self.dst_dir = dst_dir
        self.tmp_out = tmp_out
        self.rows_per_shard = int(rows_per_shard)
        self.max_side = int(max_side)
        self.webp_q = int(webp_q)
        self.dst_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_out.mkdir(parents=True, exist_ok=True)

        self.buf: List[Dict[str, Any]] = []
        self.audit_tiles: List[Tuple[Image.Image, str]] = []
        self.shards: List[Dict[str, Any]] = []
        self.dhashes: Set[int] = set()
        self.seen_source_ids: Set[str] = set()
        self.existing_rows = 0
        self.new_rows = 0
        self.t0 = time.time()

        # Resume cleanly from any prior shards in `dst_dir` (so Batch 2 appends cleanly after Batch 1!)
        prior_pqs = sorted(self.dst_dir.glob("shard_*.parquet"))
        max_idx = -1
        for pq_p in prior_pqs:
            m = re.search(r"shard_(\d+)\.parquet$", pq_p.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
            try:
                pf = pq.ParquetFile(pq_p)
                cols = [c for c in ("source_id", "dhash64") if c in pf.schema.names]
                if cols:
                    t = pf.read(columns=cols)
                    if "source_id" in cols:
                        for v in t["source_id"].to_pylist():
                            if v:
                                self.seen_source_ids.add(str(v))
                    if "dhash64" in cols:
                        for v in t["dhash64"].to_pylist():
                            if v:
                                try:
                                    self.dhashes.add(int(str(v), 16))
                                except ValueError:
                                    pass
                self.existing_rows += int(pf.metadata.num_rows)
            except Exception as e:
                print(f"  [resume warn] {pq_p.name}: {e}", flush=True)
        self.shard_idx = max_idx + 1
        if prior_pqs:
            print(
                f"[{self.ds}] Resuming after {len(prior_pqs)} existing shards "
                f"({self.existing_rows:,} rows, {len(self.dhashes):,} dhashes, next=shard_{self.shard_idx:05d})",
                flush=True,
            )

    @property
    def total_rows(self) -> int:
        return self.existing_rows + self.new_rows

    def add_single(
        self,
        *,
        sample_id: str,
        source: str,
        source_id: str,
        source_url: str,
        license_tier: str,
        license_str: str,
        im: Image.Image,
        val_fraction: float = 0.02,
        helper_caption: str = "",
        gap_bucket: str = "",
        external_dhashes: Optional[Set[int]] = None,
    ) -> bool:
        assert license_tier in PURE_COMMERCIAL_TIERS, f"Illegal tier {license_tier!r}"
        if source_id and source_id in self.seen_source_ids:
            return False
        dh = compute_dhash64(im)
        if dh in self.dhashes:
            return False
        if external_dhashes is not None and dh in external_dhashes:
            return False
        self.dhashes.add(dh)
        if source_id:
            self.seen_source_ids.add(source_id)

        webp_b, w, h = _encode_webp(im, max_side=self.max_side, quality=self.webp_q)
        sp = assign_v2_split(sample_id, val_fraction=val_fraction)
        self.buf.append({
            "sample_id": sample_id,
            "dataset": self.ds,
            "source": source,
            "source_id": source_id,
            "source_url": source_url,
            "split": sp,
            "license_tier": license_tier,
            "license": license_str,
            "width": int(w),
            "height": int(h),
            "dhash64": f"{dh:016x}",
            "helper_caption": str(helper_caption or "")[:2000],
            "gap_bucket": str(gap_bucket or ""),
            "image_webp": webp_b,
        })
        if len(self.audit_tiles) < 24 and not (self.dst_dir / "_audit_sheet_24.png").is_file():
            thumb = im.copy()
            thumb.thumbnail((320, 320), Image.LANCZOS)
            lbl = f"{w}x{h} {gap_bucket}" if gap_bucket else f"{w}x{h}"
            self.audit_tiles.append((thumb, lbl))
        self.new_rows += 1
        if len(self.buf) >= self.rows_per_shard:
            self.flush()
        return True

    def add_encoded(
        self,
        *,
        sample_id: str,
        source: str,
        source_id: str,
        source_url: str,
        license_tier: str,
        license_str: str,
        webp_b: bytes,
        w: int,
        h: int,
        dh: int,
        thumb: Optional[Image.Image] = None,
        val_fraction: float = 0.02,
        helper_caption: str = "",
        gap_bucket: str = "",
        external_dhashes: Optional[Set[int]] = None,
    ) -> bool:
        assert license_tier in PURE_COMMERCIAL_TIERS, f"Illegal tier {license_tier!r}"
        if source_id and source_id in self.seen_source_ids:
            if thumb is not None:
                thumb.close()
            return False
        if dh in self.dhashes:
            if thumb is not None:
                thumb.close()
            return False
        if external_dhashes is not None and dh in external_dhashes:
            if thumb is not None:
                thumb.close()
            return False
        self.dhashes.add(dh)
        if source_id:
            self.seen_source_ids.add(source_id)

        sp = assign_v2_split(sample_id, val_fraction=val_fraction)
        self.buf.append({
            "sample_id": sample_id,
            "dataset": self.ds,
            "source": source,
            "source_id": source_id,
            "source_url": source_url,
            "split": sp,
            "license_tier": license_tier,
            "license": license_str,
            "width": int(w),
            "height": int(h),
            "dhash64": f"{dh:016x}",
            "helper_caption": str(helper_caption or "")[:2000],
            "gap_bucket": str(gap_bucket or ""),
            "image_webp": webp_b,
        })
        if thumb is not None and len(self.audit_tiles) < 24 and not (self.dst_dir / "_audit_sheet_24.png").is_file():
            lbl = f"{w}x{h} {gap_bucket}" if gap_bucket else f"{w}x{h}"
            self.audit_tiles.append((thumb, lbl))
        elif thumb is not None:
            thumb.close()
        self.new_rows += 1
        if len(self.buf) >= self.rows_per_shard:
            self.flush()
        return True

    def _write_audit_sheet_if_ready(self) -> None:
        sheet_p = self.dst_dir / "_audit_sheet_24.png"
        if sheet_p.is_file() or not self.audit_tiles:
            return
        cols, rows_n = 6, 4
        tw, th = 320, 344
        canvas = Image.new("RGB", (cols * tw, rows_n * th), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        for idx, (tile, lbl) in enumerate(self.audit_tiles[:24]):
            r, c = divmod(idx, cols)
            ox, oy = c * tw, r * th
            px = ox + (tw - tile.size[0]) // 2
            py = oy + (320 - tile.size[1]) // 2
            canvas.paste(tile, (px, py))
            draw.text((ox + 8, oy + 324), f"#{idx:02d} {lbl[:30]}", fill=(225, 225, 235))
        lp = self.tmp_out / f"{self.ds}_audit_sheet_24.png"
        canvas.save(lp, format="PNG")
        _mirror_verified(lp, sheet_p)
        _safe_rm(lp)
        self.audit_tiles.clear()
        print(f"  [AUDIT SHEET] {sheet_p}", flush=True)

    def flush(self) -> None:
        if not self.buf:
            return
        fname = f"shard_{self.shard_idx:05d}.parquet"
        lp = self.tmp_out / fname
        rp = self.dst_dir / fname
        tbl = pa.Table.from_pylist(self.buf)
        pq.write_table(tbl, lp, compression="zstd", compression_level=3)
        sz, sha = _mirror_verified(lp, rp)
        n = len(self.buf)
        self.shards.append({"file": fname, "rows": n, "bytes": sz, "sha256": sha})
        self.shard_idx += 1
        self.buf.clear()
        _safe_rm(lp)
        del tbl
        _release_mem()
        self._write_audit_sheet_if_ready()
        rate = self.new_rows / max(1e-3, time.time() - self.t0)
        print(
            f"  [{self.ds}] flushed {fname} ({n:,} rows, {sz/1e6:.1f} MB) | "
            f"new={self.new_rows:,} total={self.total_rows:,} ({rate:.1f} img/s)",
            flush=True,
        )

    def finalize(self, batch_tag: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.flush()
        self._write_audit_sheet_if_ready()
        rec: Dict[str, Any] = {
            "dataset": self.ds,
            "batch": batch_tag,
            "new_rows": self.new_rows,
            "total_rows": self.total_rows,
            "new_shards": len(self.shards),
            "elapsed_sec": round(time.time() - self.t0, 1),
            "shards_written": self.shards,
            "extra": extra or {},
        }
        lp = self.tmp_out / f"_{batch_tag}_DONE.json"
        lp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        _mirror_verified(lp, self.dst_dir / f"_{batch_tag}_DONE.json")
        _mirror_verified(lp, self.dst_dir / "_DONE.json")
        _safe_rm(lp)
        return rec


# --------------------------------------------------------------------------- Existing Dedup Index Loaders

def _load_existing_megalith_v2_crop_ids(dst_root: Path) -> Set[str]:
    """Load `source_id`s from `megalith_cc0_v2` (= `megalith-cc0.aesthetic_crop_id`, verified 176/176!)."""
    out: Set[str] = set()
    v2_dir = dst_root / "megalith_cc0_v2"
    if not v2_dir.is_dir():
        return out
    for pq_p in sorted(v2_dir.glob("shard_*.parquet")):
        try:
            pf = pq.ParquetFile(pq_p)
            if "source_id" in pf.schema.names:
                for v in pf.read(columns=["source_id"])["source_id"].to_pylist():
                    if v:
                        out.add(str(v))
        except Exception:
            pass
    print(f"[DEDUP] Loaded {len(out):,} existing megalith_cc0_v2 crop IDs for exact exclusion", flush=True)
    return out


def _load_existing_pd12m_ids_and_dhashes(dst_root: Path) -> Tuple[Set[str], Set[int]]:
    """Load existing PD12M source_ids & dhashes from both v1 and v2 volume directories."""
    sids: Set[str] = set()
    dhs: Set[int] = set()
    v1_root = dst_root.parent / "commercial_highres_v1"
    for folder in (
        v1_root / "pd12m_highres",
        v1_root / "pd12m_modern_w2",
        dst_root / "wave7_apache_unseen_bases_v2",
        dst_root / "pd12m_wikimedia_modern_cc0",
        dst_root / "pd12m_inaturalist_cc0",
    ):
        if not folder.is_dir():
            continue
        for pq_p in sorted(folder.glob("*.parquet")):
            try:
                pf = pq.ParquetFile(pq_p)
                cols = [c for c in ("source_id", "sample_id", "dhash64") if c in pf.schema.names]
                if not cols:
                    continue
                t = pf.read(columns=cols)
                for c in ("source_id", "sample_id"):
                    if c in cols:
                        for v in t[c].to_pylist():
                            if v:
                                sids.add(str(v))
                if "dhash64" in cols:
                    for v in t["dhash64"].to_pylist():
                        if v:
                            try:
                                dhs.add(int(str(v), 16))
                            except ValueError:
                                pass
            except Exception:
                pass
    print(f"[DEDUP] Loaded {len(sids):,} existing PD12M IDs and {len(dhs):,} dhashes", flush=True)
    return sids, dhs


def _fetch_s3_image(url: str, *, timeout: int = 18) -> Optional[Image.Image]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AbstractPowered-DatasetBuilder/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(48 * 1024 * 1024 + 1)
        if len(raw) > 48 * 1024 * 1024:
            return None
        with Image.open(io.BytesIO(raw)) as im0:
            ow, oh = im0.size
            if ow * oh > 80_000_000:
                return None
            if min(ow, oh) >= 2048 and im0.format == "JPEG":
                im0.draft("RGB", (2688, 2688))
            im0.load()
            return im0.convert("RGB")
    except Exception:
        return None


def _fetch_and_prepare_s3_photo(
    url: str,
    *,
    min_short_side: int = 1024,
    max_aspect: float = 2.0,
    reject_white_document: bool = True,
    min_sharpness: float = 4.5,
    max_side: int = 1344,
    webp_q: int = 94,
    make_thumb: bool = False,
    timeout: int = 18,
) -> Tuple[bool, str, Optional[bytes], int, int, int, Optional[Image.Image]]:
    """Worker-thread fetch + visual gate + dHash + WebP encode (frees full-res PIL immediately to prevent OOM)."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AbstractPowered-DatasetBuilder/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(48 * 1024 * 1024 + 1)
        if not raw or len(raw) > 48 * 1024 * 1024:
            return False, "http_or_decode", None, 0, 0, 0, None
        with Image.open(io.BytesIO(raw)) as im0:
            ow, oh = im0.size
            short_s, long_s = min(ow, oh), max(ow, oh)
            if short_s < int(min_short_side):
                return False, "vis_res", None, 0, 0, 0, None
            if float(long_s) / max(1.0, float(short_s)) > float(max_aspect):
                return False, "vis_aspect", None, 0, 0, 0, None
            if ow * oh > 80_000_000:
                return False, "http_or_decode", None, 0, 0, 0, None
            if short_s >= 2048 and im0.format == "JPEG":
                im0.draft("RGB", (2688, 2688))
            im0.load()
            im = im0.convert("RGB")
        del raw
    except Exception:
        return False, "http_or_decode", None, 0, 0, 0, None

    try:
        ok, why = passes_real_photo_visual_gate(
            im,
            min_short_side=min_short_side,
            max_aspect=max_aspect,
            reject_white_document=reject_white_document,
            min_sharpness=min_sharpness,
        )
        if not ok:
            return False, f"vis_{why}", None, 0, 0, 0, None
        dh = compute_dhash64(im)
        webp_b, w, h = _encode_webp(im, max_side=max_side, quality=webp_q)
        thumb: Optional[Image.Image] = None
        if make_thumb:
            thumb = im.copy()
            thumb.thumbnail((320, 320), Image.LANCZOS)
        return True, "ok", webp_b, w, h, dh, thumb
    except Exception:
        return False, "http_or_decode", None, 0, 0, 0, None
    finally:
        try:
            im.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- 1. Megalith-CC0 v3 Whole Photos

def pack_megalith_cc0_v3(
    dst_root: Path,
    tmp_root: Path,
    *,
    batch: int,
    new_quota: int,
    workers: int = 16,
) -> Dict[str, Any]:
    ds = "megalith_cc0_v3"
    batch_tag = f"batch{batch}"
    marker = dst_root / ds / f"_{batch_tag}_DONE.json"
    if marker.is_file():
        print(f"[SKIP] {ds} {batch_tag} already complete.", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))

    sp = WAVE_B_SPECS[ds]
    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out")
    excluded_crop_ids = _load_existing_megalith_v2_crop_ids(dst_root)
    rejected = collections.Counter()
    bucket_counts = collections.Counter()
    bucket_caps = {k: int(round(new_quota * frac)) for k, frac in MEGALITH_GAP_SHARES.items()}
    # Ensure exact sum >= new_quota
    bucket_caps["general"] += max(0, new_quota - sum(bucket_caps.values()))

    # Disjoint shard partitions: Batch 1 scans parts 0..4, Batch 2 scans parts 5..8
    parts = [f"megalith-cc0.part{i:02d}.parquet" for i in (range(0, 5) if batch == 1 else range(5, 9))]
    seen_hashes: Set[str] = set()
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "aesthetic_score", "aesthetic_crop_id"]
    chunk_sz = max(16, min(32, int(workers) * 2))

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for p_name in parts:
            if wr.new_rows >= new_quota:
                break
            lp = _dl_ephemeral(sp["repo"], p_name, tmp_root / "dl")
            pf = pq.ParquetFile(lp)
            print(f"[{ds} {batch_tag}] Scanning {p_name} ({pf.metadata.num_rows:,} rows) | caps={bucket_caps}", flush=True)
            for rb in pf.iter_batches(batch_size=2048, columns=want_cols):
                if wr.new_rows >= new_quota:
                    break
                rows = rb.to_pylist()
                candidates: List[Tuple[Dict[str, Any], str]] = []
                for r in rows:
                    if not is_strict_cc0_license_url(r.get("license")):
                        rejected["license"] += 1
                        continue
                    cid = str(r.get("aesthetic_crop_id") or "")
                    if cid and cid in excluded_crop_ids:
                        rejected["v2_crop_dedup"] += 1
                        continue
                    rid_pre = str(r.get("id") or r.get("hash") or "")
                    sid_pre = cid or rid_pre
                    if sid_pre and sid_pre in wr.seen_source_ids:
                        rejected["resume_skip"] += 1
                        continue
                    h_val = str(r.get("hash") or "")
                    if h_val and h_val in seen_hashes:
                        rejected["hash_dup"] += 1
                        continue
                    w0, h0 = int(r.get("width") or 0), int(r.get("height") or 0)
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 1024 or (float(long_s) / max(1.0, float(short_s))) > 2.0:
                        rejected["meta_res_ar"] += 1
                        continue
                    asc = float(r.get("aesthetic_score") or 0.0)
                    if asc < 7.0:
                        rejected["aesthetic"] += 1
                        continue
                    cap_s = str(r.get("caption") or "").strip()
                    if not caption_passes_modern_photo_text_gate(cap_s, reject_bw=True):
                        rejected["text_gate"] += 1
                        continue
                    bkt = classify_megalith_gap_bucket(cap_s)
                    if bucket_counts[bkt] >= bucket_caps[bkt]:
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        rejected["no_url"] += 1
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    candidates.append((r, bkt))

                if not candidates:
                    continue
                for ci in range(0, len(candidates), chunk_sz):
                    if wr.new_rows >= new_quota:
                        break
                    chunk = candidates[ci : ci + chunk_sz]
                    need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=1024,
                            max_aspect=2.0,
                            reject_white_document=True,
                            min_sharpness=4.5,
                            max_side=wr.max_side,
                            webp_q=wr.webp_q,
                            make_thumb=need_thumb,
                        )
                        for r, _ in chunk
                    ]
                    for (r, bkt), fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, thumb = fut.result()
                        if wr.new_rows >= new_quota or bucket_counts[bkt] >= bucket_caps[bkt]:
                            if thumb is not None:
                                thumb.close()
                            continue
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            if thumb is not None:
                                thumb.close()
                            continue
                        rid = str(r.get("id") or r.get("hash") or "")
                        if wr.add_encoded(
                            sample_id=f"megacc0_v3_{rid[:20]}",
                            source="megalith_cc0_whole",
                            source_id=str(r.get("aesthetic_crop_id") or rid),
                            source_url=str(r.get("url") or ""),
                            license_tier="cc0_cdla",
                            license_str="CC0-1.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=sp["val_fraction"],
                            helper_caption=str(r.get("caption") or ""),
                            gap_bucket=bkt,
                        ):
                            bucket_counts[bkt] += 1
                        else:
                            rejected["dhash_dup"] += 1
                del rows, candidates
            del pf
            _safe_rm(lp)
            _release_mem()
            print(
                f"[{ds} {batch_tag}] Done {p_name} | new={wr.new_rows:,}/{new_quota:,} | "
                f"buckets={dict(bucket_counts)} | rej={dict(rejected)}",
                flush=True,
            )

    return wr.finalize(batch_tag, {"buckets": dict(bucket_counts), "rejected": dict(rejected)})


# --------------------------------------------------------------------------- 2 & 3. PD12M Wikimedia / iNaturalist CC0-Only

def pack_pd12m_source_cc0(
    dst_root: Path,
    tmp_root: Path,
    *,
    ds: str,
    target_source: str,
    batch: int,
    new_quota: int,
    workers: int = 16,
) -> Dict[str, Any]:
    """Select strictly in `Spawning/PD12M/metadata/*.parquet` (`source == target_source` & CC0-1.0 URL)."""
    batch_tag = f"batch{batch}"
    marker = dst_root / ds / f"_{batch_tag}_DONE.json"
    if marker.is_file():
        print(f"[SKIP] {ds} {batch_tag} already complete.", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))

    sp = WAVE_B_SPECS[ds]
    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out")
    existing_sids, existing_dhs = _load_existing_pd12m_ids_and_dhashes(dst_root)
    rejected = collections.Counter()
    seen_hashes: Set[str] = set()

    # Disjoint PD12M metadata shards (125 total: 000..062 for Batch 1, 063..124 for Batch 2)
    shard_range = range(0, 63) if batch == 1 else range(63, 125)
    # Stride evenly across shards so we sample the full diversity of Wikimedia / iNaturalist
    per_meta_cap = max(350, (new_quota // max(1, len(shard_range))) + 150)
    want_cols = ["id", "url", "caption", "width", "height", "hash", "license", "source"]
    is_inat = target_source.lower() == "inaturalist"
    chunk_sz = max(16, min(32, int(workers) * 2))

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        for si in shard_range:
            if wr.new_rows >= new_quota:
                break
            rpath = f"metadata/pd12m.{si:03d}.parquet"
            try:
                lp = _dl_ephemeral(sp["repo"], rpath, tmp_root / "dl")
                pf = pq.ParquetFile(lp)
            except Exception as e:
                print(f"  [{ds} warn] {rpath}: {e}", flush=True)
                rejected["dl_err"] += 1
                continue

            meta_taken = 0
            for rb in pf.iter_batches(batch_size=2048, columns=want_cols):
                if wr.new_rows >= new_quota or meta_taken >= per_meta_cap:
                    break
                candidates: List[Dict[str, Any]] = []
                for r in rb.to_pylist():
                    if str(r.get("source") or "").strip() != target_source:
                        continue
                    if not is_strict_cc0_license_url(r.get("license")):
                        rejected["license_non_cc0"] += 1
                        continue
                    rid = str(r.get("id") or "")
                    h_val = str(r.get("hash") or "")
                    if (rid and rid in existing_sids) or (h_val and (h_val in existing_sids or h_val in seen_hashes)):
                        rejected["dup_id_hash"] += 1
                        continue
                    try:
                        w0, h0 = int(str(r.get("width") or "0")), int(str(r.get("height") or "0"))
                    except ValueError:
                        rejected["bad_dims"] += 1
                        continue
                    short_s, long_s = min(w0, h0), max(w0, h0)
                    if short_s < 1024 or (float(long_s) / max(1.0, float(short_s))) > 2.1:
                        rejected["meta_res_ar"] += 1
                        continue
                    cap_s = str(r.get("caption") or "").strip()
                    if not caption_passes_modern_photo_text_gate(cap_s, reject_bw=True):
                        rejected["text_gate"] += 1
                        continue
                    url = str(r.get("url") or "").strip()
                    if not url.startswith("http"):
                        rejected["no_url"] += 1
                        continue
                    if h_val:
                        seen_hashes.add(h_val)
                    candidates.append(r)

                for ci in range(0, len(candidates), chunk_sz):
                    if wr.new_rows >= new_quota or meta_taken >= per_meta_cap:
                        break
                    chunk = candidates[ci : ci + chunk_sz]
                    need_thumb = len(wr.audit_tiles) < 24 and not (wr.dst_dir / "_audit_sheet_24.png").is_file()
                    futs = [
                        ex.submit(
                            _fetch_and_prepare_s3_photo,
                            r["url"],
                            min_short_side=1024,
                            max_aspect=2.1,
                            reject_white_document=True,
                            min_sharpness=(5.5 if is_inat else 4.5),
                            max_side=wr.max_side,
                            webp_q=wr.webp_q,
                            make_thumb=need_thumb,
                        )
                        for r in chunk
                    ]
                    for r, fut in zip(chunk, futs):
                        ok, why, webp_b, w, h, dh, thumb = fut.result()
                        if wr.new_rows >= new_quota or meta_taken >= per_meta_cap:
                            if thumb is not None:
                                thumb.close()
                            continue
                        if not ok or webp_b is None:
                            rejected[why] += 1
                            if thumb is not None:
                                thumb.close()
                            continue
                        rid = str(r.get("id") or r.get("hash") or "")
                        prefix = "pd12m_inat" if is_inat else "pd12m_wiki"
                        if wr.add_encoded(
                            sample_id=f"{prefix}_cc0_{rid[:20]}",
                            source=f"pd12m:{target_source}",
                            source_id=rid,
                            source_url=str(r.get("url") or ""),
                            license_tier="cc0_cdla",
                            license_str="CC0-1.0",
                            webp_b=webp_b,
                            w=w,
                            h=h,
                            dh=dh,
                            thumb=thumb,
                            val_fraction=sp["val_fraction"],
                            helper_caption=str(r.get("caption") or ""),
                            gap_bucket=("wildlife_flora" if is_inat else "wikimedia_real"),
                            external_dhashes=existing_dhs,
                        ):
                            meta_taken += 1
                        else:
                            rejected["dhash_dup"] += 1
                del candidates
            del pf
            _safe_rm(lp)
            _release_mem()
            if (si + 1) % 5 == 0 or wr.new_rows >= new_quota:
                print(
                    f"[{ds} {batch_tag}] {rpath} | new={wr.new_rows:,}/{new_quota:,} | rej={dict(rejected)}",
                    flush=True,
                )

    return wr.finalize(batch_tag, {"target_source": target_source, "rejected": dict(rejected)})


# --------------------------------------------------------------------------- 4. PxHere v3 (Pre-AI <=2018 + Camera EXIF Gated)

def pack_pxhere_cc0_v3(
    dst_root: Path,
    tmp_root: Path,
    *,
    batch: int,
    new_quota: int,
) -> Dict[str, Any]:
    """Pack untouched `nyuuzyou/pxhere` tar strides strictly enforcing `uploaded <= 2018` + `exif_info.camera_model`."""
    ds = "pxhere_cc0_v3"
    batch_tag = f"batch{batch}"
    marker = dst_root / ds / f"_{batch_tag}_DONE.json"
    if marker.is_file():
        print(f"[SKIP] {ds} {batch_tag} already complete.", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))

    sp = WAVE_B_SPECS[ds]
    wr = _AppendableShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()

    dhash_file = dst_root / "_pxhere_dhashes.json"
    ext_dhashes: Set[int] = set(json.loads(dhash_file.read_text())) if dhash_file.is_file() else set()
    print(f"[{ds}] Loaded {len(ext_dhashes):,} existing pxhere_cc0_v2 dhashes for zero-overlap dedup", flush=True)

    # Disjoint untouched strides: v2 used strides 0 and 4 mod 8.
    # Batch 1 uses strides 1, 2, 3, 5 (interleaved); Batch 2 uses strides 6, 7.
    # PxHere tars are ordered reverse-chronologically (000002..000074 are 2024..2019; 000075..001100 are <=2018).
    if batch == 1:
        tars = [ti for ti in range(75, 1101) if (ti % 8) in (1, 2, 3, 5)]
    else:
        tars = [ti for ti in range(75, 1101) if (ti % 8) in (6, 7)]
    per_tar_cap = max(140, (new_quota // max(1, min(len(tars), 100))) + 40)
    tars_done = 0

    for ti in tars:
        if wr.new_rows >= new_quota:
            break
        tname = f"pxhere-{ti:06d}.tar"
        try:
            lp = _dl_ephemeral(sp["repo"], tname, tmp_root / "dl")
        except Exception:
            rejected["dl_err"] += 1
            continue

        taken = 0
        try:
            with tarfile.open(lp, "r") as tf:
                by_stem_json: Dict[str, Any] = {}
                img_members: List[tarfile.TarInfo] = []
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    low = m.name.lower()
                    if low.endswith(".json"):
                        by_stem_json[Path(m.name).stem] = m
                    elif low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                        img_members.append(m)

                # Deterministic per-tar shuffle breaks sequential single-photographer upload bursts
                # inside pxhere tars (observed on Batch 1 tar 105: 14 consecutive fabric swatches).
                random.Random(ti * 2654435761 + int(batch)).shuffle(img_members)
                tag_burst_counts: collections.Counter[Tuple[str, ...]] = collections.Counter()

                for m in img_members:
                    if wr.new_rows >= new_quota or taken >= per_tar_cap:
                        break
                    stem = Path(m.name).stem
                    jm = by_stem_json.get(stem)
                    if jm is None:
                        rejected["no_json"] += 1
                        continue
                    try:
                        jfh = tf.extractfile(jm)
                        meta = json.loads(jfh.read().decode("utf-8", errors="ignore")) if jfh else {}
                    except Exception:
                        rejected["bad_json"] += 1
                        continue
                    if not pxhere_passes_anti_ai_meta(meta, max_upload_year=2018):
                        rejected["anti_ai_exif_year"] += 1
                        continue
                    tags_list = meta.get("tags") or []
                    tag_str = ", ".join(str(x) for x in tags_list[:20]) if isinstance(tags_list, list) else str(tags_list)
                    if not caption_passes_modern_photo_text_gate(tag_str, reject_bw=True):
                        rejected["text_gate"] += 1
                        continue
                    if isinstance(tags_list, list) and len(tags_list) >= 3:
                        tag_sig = tuple(sorted(str(x).strip().lower() for x in tags_list[:6] if str(x).strip())[:4])
                        if len(tag_sig) >= 3 and tag_burst_counts[tag_sig] >= 2:
                            rejected["tag_burst"] += 1
                            continue
                    else:
                        tag_sig = ()
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    try:
                        raw = fh.read()
                        with Image.open(io.BytesIO(raw)) as im0:
                            ow, oh = im0.size
                            if min(ow, oh) < 1024 or (max(ow, oh) / max(1.0, float(min(ow, oh)))) > 2.2:
                                rejected["res_ar"] += 1
                                continue
                            if ow * oh > 100_000_000:
                                rejected["huge_px"] += 1
                                continue
                            if min(ow, oh) >= 1600 and im0.format == "JPEG":
                                im0.draft("RGB", (2688, 2688))
                            im0.load()
                            im = im0.convert("RGB")
                        del raw
                    except Exception:
                        rejected["decode"] += 1
                        continue
                    if not passes_pxhere_gate(im):
                        rejected["pxhere_gate"] += 1
                        continue
                    ok, why = passes_real_photo_visual_gate(
                        im, min_short_side=1024, max_aspect=2.2, reject_white_document=True, min_sharpness=4.5
                    )
                    if not ok:
                        rejected[f"vis_{why}"] += 1
                        continue
                    dl_url = str(meta.get("download_url") or f"https://pxhere.com/en/photo/{stem}")
                    if wr.add_single(
                        sample_id=f"pxhere_v3_{ti:04d}_{stem}",
                        source="pxhere_cc0_pre2019",
                        source_id=f"{tname}/{m.name}",
                        source_url=dl_url,
                        license_tier="cc0_cdla",
                        license_str="CC0-1.0",
                        im=im,
                        val_fraction=sp["val_fraction"],
                        helper_caption=tag_str,
                        gap_bucket="pxhere_exif_verified",
                        external_dhashes=ext_dhashes,
                    ):
                        taken += 1
                        if len(tag_sig) >= 3:
                            tag_burst_counts[tag_sig] += 1
                    else:
                        rejected["dhash_dup"] += 1
        except Exception as e:
            print(f"  [{ds} warn] {tname}: {e}", flush=True)
            rejected["tar_err"] += 1
        _safe_rm(lp)
        _release_mem()
        tars_done += 1
        if tars_done % 5 == 0 or wr.new_rows >= new_quota:
            print(f"[{ds} {batch_tag}] tar #{tars_done} ({tname}) | new={wr.new_rows:,}/{new_quota:,} | rej={dict(rejected)}", flush=True)

    return wr.finalize(batch_tag, {"tars_scanned": tars_done, "rejected": dict(rejected)})


# --------------------------------------------------------------------------- 5. Clean Moving-Camera Infinigen v2

def pack_infinigen_3d_v2_clean(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    """Pack pure moving-camera `juliadollis/infinigen-curvatura-v2` into `infinigen_3d_v2_clean`."""
    ds = "infinigen_3d_v2_clean"
    marker = dst_root / ds / "_DONE.json"
    if marker.is_file():
        print(f"[SKIP] {ds} already complete.", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))
    # Temporarily route `pack_infinigen_3d` into an isolated staging dir and rename cleanly
    stg = tmp_root / "infinigen_stg"
    _safe_rm(stg)
    stg.mkdir(parents=True, exist_ok=True)
    rec = pack_infinigen_3d(stg, tmp_root / "infinigen_tmp", quota=quota)
    src_dir = stg / "infinigen_3d_v2"
    dst_dir = dst_root / ds
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Rewrite dataset name inside parquets cleanly to `infinigen_3d_v2_clean`
    audit_tiles: List[Tuple[Image.Image, str]] = []
    sheet_p = dst_dir / "_audit_sheet_24.png"
    for pq_p in sorted(src_dir.glob("shard_*.parquet")):
        tbl = pq.read_table(pq_p)
        rows = tbl.to_pylist()
        for r in rows:
            r["dataset"] = ds
            sid = str(r["sample_id"])
            if "infinigen3d_v2_" in sid:
                sid = sid.replace("infinigen3d_v2_", "infinigen_v2clean_")
            elif "infinigen_v2_" in sid:
                sid = sid.replace("infinigen_v2_", "infinigen_v2clean_")
            r["sample_id"] = sid
            r["source_url"] = "https://huggingface.co/datasets/juliadollis/infinigen-curvatura-v2"
            if len(audit_tiles) < 24 and not sheet_p.is_file() and r.get("image_webp"):
                try:
                    with Image.open(io.BytesIO(bytes(r["image_webp"]))) as im0:
                        th = im0.convert("RGB")
                        th.thumbnail((320, 320), Image.LANCZOS)
                        audit_tiles.append((th, f"{r.get('width', 0)}x{r.get('height', 0)} 3d"))
                except Exception:
                    pass
        out_lp = tmp_root / pq_p.name
        pq.write_table(pa.Table.from_pylist(rows), out_lp, compression="zstd", compression_level=3)
        _mirror_verified(out_lp, dst_dir / pq_p.name)
        _safe_rm(out_lp)
        del tbl, rows
        _release_mem()
    if audit_tiles and not sheet_p.is_file():
        cols, rows_n = 6, 4
        tw, th_px = 320, 344
        canvas = Image.new("RGB", (cols * tw, rows_n * th_px), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        for idx, (tile, lbl) in enumerate(audit_tiles[:24]):
            rr, cc = divmod(idx, cols)
            ox, oy = cc * tw, rr * th_px
            px = ox + (tw - tile.size[0]) // 2
            py = oy + (320 - tile.size[1]) // 2
            canvas.paste(tile, (px, py))
            draw.text((ox + 8, oy + 324), f"#{idx:02d} {lbl[:30]}", fill=(225, 225, 235))
        lp_sheet = tmp_root / f"{ds}_audit_sheet_24.png"
        canvas.save(lp_sheet, format="PNG")
        _mirror_verified(lp_sheet, sheet_p)
        _safe_rm(lp_sheet)
        print(f"  [AUDIT SHEET] {sheet_p}", flush=True)
    done_lp = tmp_root / "_DONE.json"
    done_lp.write_text(json.dumps({**rec, "dataset": ds}, indent=2) + "\n", encoding="utf-8")
    _mirror_verified(done_lp, marker)
    _safe_rm(done_lp)
    _safe_rm(stg)
    return {**rec, "dataset": ds}


# --------------------------------------------------------------------------- CLI

BATCH_DEFAULT_QUOTAS: Dict[int, Dict[str, int]] = {
    # Batch 1 (~98,500 packed -> ~88k-90k post-WD14/Age-23+ kept)
    1: {
        "megalith_cc0_v3": 50000,
        "pd12m_wikimedia_modern_cc0": 22500,
        "pd12m_inaturalist_cc0": 14000,
        "pxhere_cc0_v3": 11500,
        "infinigen_3d_v2_clean": 3800,
    },
    # Batch 2 (+98,000 packed -> ~175k-180k total new real CC0 whole photos!)
    2: {
        "megalith_cc0_v3": 50000,
        "pd12m_wikimedia_modern_cc0": 22500,
        "pd12m_inaturalist_cc0": 14000,
        "pxhere_cc0_v3": 11500,
    },
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--volume-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-dir", default="/tmp/real_rebalance_pack")
    ap.add_argument("--batch", type=int, choices=(1, 2), default=1)
    ap.add_argument(
        "--datasets",
        default="megalith_cc0_v3,pd12m_wikimedia_modern_cc0,pd12m_inaturalist_cc0,pxhere_cc0_v3,infinigen_3d_v2_clean",
        help="Comma-separated Wave E datasets to pack",
    )
    ap.add_argument("--quota-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    dst_root = Path(args.volume_v2_dir)
    tmp_root = Path(args.tmp_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    quotas = BATCH_DEFAULT_QUOTAS[int(args.batch)]
    want = [x.strip() for x in args.datasets.split(",") if x.strip()]
    results: Dict[str, Any] = {"batch": args.batch, "datasets": {}}

    for item in want:
        if item not in quotas:
            print(f"[SKIP] {item} not scheduled in batch {args.batch}", flush=True)
            continue
        q = max(24, int(round(quotas[item] * float(args.quota_scale))))
        print(f"\n=== PACKING {item} (batch={args.batch}, quota={q:,}) ===", flush=True)
        if item == "megalith_cc0_v3":
            results["datasets"][item] = pack_megalith_cc0_v3(
                dst_root, tmp_root, batch=args.batch, new_quota=q, workers=args.workers
            )
        elif item == "pd12m_wikimedia_modern_cc0":
            results["datasets"][item] = pack_pd12m_source_cc0(
                dst_root, tmp_root, ds=item, target_source="Wikimedia Commons",
                batch=args.batch, new_quota=q, workers=args.workers,
            )
        elif item == "pd12m_inaturalist_cc0":
            results["datasets"][item] = pack_pd12m_source_cc0(
                dst_root, tmp_root, ds=item, target_source="iNaturalist",
                batch=args.batch, new_quota=q, workers=args.workers,
            )
        elif item == "pxhere_cc0_v3":
            results["datasets"][item] = pack_pxhere_cc0_v3(
                dst_root, tmp_root, batch=args.batch, new_quota=q,
            )
        elif item == "infinigen_3d_v2_clean":
            results["datasets"][item] = pack_infinigen_3d_v2_clean(dst_root, tmp_root, quota=q)
        else:
            raise ValueError(f"Unknown dataset: {item}")

    print("\n=== REAL REBALANCE PACK SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
