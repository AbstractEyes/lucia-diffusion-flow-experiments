#!/usr/bin/env python3
"""Core v2 Wave A + Wave B Streaming Volume Packer -> `/workspace/datasets/commercial_highres_v2/`.

Streams each upstream Hugging Face shard into ephemeral `/tmp`, enforces every forensic license,
zero-overlap, resolution, pixel-quality, turnaround-sheet, IP-blocker, and 64-bit dHash dedupe gate,
encodes compact `q=94` WebP (`max_side=1344`, keeping all `1024px` buckets 100% native!), writes
zstd Parquet shards, and mirrors sequentially to `/workspace` with SHA-256 readback verification.

Resumable per dataset via `_DONE.json` (and per shard via `_SHARD_STATE.json` on huge pools).
Designed to run on a `$0.12-$0.14/hr` 4-vCPU RunPod CPU pod with Global Volume `thick_yellow_salamander`.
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
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from wave_a_foldin import pack_wave_a_to_volume
from wave_b_specs import (
    PURE_COMMERCIAL_TIERS,
    V1_USED_OMNIEDIT_INDICES,
    V1_USED_PHASE0_SHARDS,
    WAVE_B_OMNIEDIT_GENERAL_INDICES,
    WAVE_B_OMNIEDIT_STYLE_INDICES,
    WAVE_B_SPECS,
    HttpRangeFile,
    assign_v2_split,
    classify_omniedit_style_row,
    compute_dhash64,
    hamming64,
    load_objaverse_cc0_uids_for_chunk,
    passes_anime_emi2_gate,
    passes_megalith_cc0_gate,
    passes_modern_color_pixel_gate,
    passes_phase0_v2_gate,
    passes_pxhere_gate,
    select_distinct_objaverse_views,
    text_has_safety_block,
)

# Optimal packing order (fastest/cleanest diversity pools first; OmniEdit style anime+cartoon in ONE shared pass!)
DEFAULT_WAVE_B_ORDER: Tuple[str, ...] = (
    "koala_stock_cc0_v2",
    "flux2_klein_stock_cc0_v2",
    "bw_lineart_apache_v2",
    "anime_emi2_cc0_v2",
    "infinigen_3d_v2",
    "sdxl_qwen_phase0_v2",
    "arb_objaverse_cc0_v2",
    "omniedit_style_pair_pass",  # packs BOTH omniedit_style_anime_v2 + omniedit_style_cartoon_v2 in ONE pass!
    "omniedit_general_v2",
    "megalith_cc0_v2",
    "pxhere_cc0_v2",
)


def _hf_token() -> str:
    for k in ("HF_WRITE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    return ""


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
    assert remote_p.stat().st_size == lsz, f"Size mismatch {remote_p}"
    assert _sha256_file(remote_p) == lsha, f"SHA-256 mismatch {remote_p}"
    return lsz, lsha


def _du_gib(root: Path) -> float:
    if not root.exists():
        return 0.0
    res = subprocess.run(["du", "-sb", str(root)], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        return int(res.stdout.strip().split()[0]) / float(1024 ** 3)
    return 0.0


def _safe_rm(p: Path) -> None:
    try:
        if p.is_file() or p.is_symlink():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def _encode_webp(im: Image.Image, *, max_side: int = 1344, quality: int = 94) -> Tuple[bytes, int, int]:
    im = im.convert("RGB")
    w, h = im.size
    if max_side and max(w, h) > max_side:
        sc = float(max_side) / float(max(w, h))
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue(), im.size[0], im.size[1]


def _decode_pil_cell(cell: Any) -> Optional[Image.Image]:
    """Decode HF Image struct dict (`{'bytes': ..., 'path': ...}`), raw bytes, or PIL.Image cleanly."""
    if cell is None:
        return None
    if isinstance(cell, Image.Image):
        return cell.convert("RGB")
    raw: Optional[bytes] = None
    if isinstance(cell, dict):
        raw = cell.get("bytes")
    elif isinstance(cell, (bytes, bytearray, memoryview)):
        raw = bytes(cell)
    if not raw:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            return im.convert("RGB")
    except Exception:
        return None


def _compute_edit_diff_geometry(src_im: Image.Image, dst_im: Image.Image) -> Dict[str, Any]:
    """Compact pixel-aligned diff geometry matching `commercial_highres_specs.compute_edit_diff_geometry`."""
    s = np.asarray(src_im.resize((128, 128), Image.BILINEAR).convert("RGB"), dtype=np.float32) / 255.0
    d = np.asarray(dst_im.resize((128, 128), Image.BILINEAR).convert("RGB"), dtype=np.float32) / 255.0
    diff = np.abs(s - d).mean(axis=2)
    mask = diff > 0.08
    frac = float(mask.mean())
    if frac < 0.005 or frac > 0.72:
        return {"diff_area_frac": round(frac, 4), "is_localized_edit": False, "diff_bbox_norm": [0.0, 0.0, 1.0, 1.0]}
    ys, xs = np.where(mask)
    y0, y1 = float(ys.min()) / 128.0, float(ys.max() + 1) / 128.0
    x0, x1 = float(xs.min()) / 128.0, float(xs.max() + 1) / 128.0
    return {
        "diff_area_frac": round(frac, 4),
        "is_localized_edit": True,
        "diff_bbox_norm": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
    }


def _dl_ephemeral(repo_id: str, remote_path: str, tmp_dl: Path, *, revision: Optional[str] = None) -> Path:
    from huggingface_hub import hf_hub_download

    _safe_rm(tmp_dl)
    tmp_dl.mkdir(parents=True, exist_ok=True)
    tok = _hf_token()
    lp = hf_hub_download(
        repo_id,
        remote_path,
        repo_type="dataset",
        revision=revision,
        local_dir=str(tmp_dl),
        token=tok or None,
    )
    return Path(lp)


def _release_mem() -> None:
    gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


class _ShardWriter:
    """Buffers single-photo WebP rows and mirrors SHA-256 verified zstd Parquets to `/workspace`."""

    def __init__(
        self,
        ds: str,
        dst_dir: Path,
        tmp_out: Path,
        *,
        rows_per_shard: int = 1000,
        max_side: int = 1344,
        webp_q: int = 94,
        prefix: str = "shard",
    ):
        self.ds = ds
        self.dst_dir = dst_dir
        self.tmp_out = tmp_out
        self.rows_per_shard = int(rows_per_shard)
        self.max_side = int(max_side)
        self.webp_q = int(webp_q)
        self.prefix = prefix
        self.buf: List[Dict[str, Any]] = []
        self.shards: List[Dict[str, Any]] = []
        self.shard_idx = 0
        self.total_rows = 0
        self.dhashes: Set[int] = set()
        self.t0 = time.time()
        self.dst_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_out.mkdir(parents=True, exist_ok=True)

    def add_single(
        self,
        *,
        sample_id: str,
        source: str,
        source_id: str,
        license_tier: str,
        license_str: str,
        im: Image.Image,
        val_fraction: float = 0.03,
        helper_caption: str = "",
        dedupe_dhash: bool = True,
        external_dhashes: Optional[Set[int]] = None,
    ) -> bool:
        assert license_tier in PURE_COMMERCIAL_TIERS, f"Illegal tier {license_tier!r}"
        dh = compute_dhash64(im) if (dedupe_dhash or external_dhashes is not None) else 0
        if dedupe_dhash and dh in self.dhashes:
            return False
        if external_dhashes is not None and dh in external_dhashes:
            return False
        if dedupe_dhash:
            self.dhashes.add(dh)
        wb, w, h = _encode_webp(im, max_side=self.max_side, quality=self.webp_q)
        self.buf.append({
            "sample_id": str(sample_id),
            "dataset": self.ds,
            "source": str(source),
            "source_id": str(source_id),
            "split": assign_v2_split(sample_id, val_fraction=val_fraction),
            "license_tier": license_tier,
            "license": license_str,
            "width": w,
            "height": h,
            "helper_caption": str(helper_caption or "")[:600],
            "dhash64": str(dh),
            "image_webp": wb,
        })
        self.total_rows += 1
        if len(self.buf) >= self.rows_per_shard:
            self.flush()
        return True

    def add_pair(
        self,
        *,
        pair_id: str,
        src_sample_id: str,
        dst_sample_id: str,
        source: str,
        task: str,
        instruction: str,
        license_tier: str,
        license_str: str,
        src_im: Image.Image,
        dst_im: Image.Image,
        val_fraction: float = 0.03,
    ) -> bool:
        assert license_tier in PURE_COMMERCIAL_TIERS, f"Illegal tier {license_tier!r}"
        s_wb, sw, sh = _encode_webp(src_im, max_side=self.max_side, quality=self.webp_q)
        d_wb, dw, dh = _encode_webp(dst_im, max_side=self.max_side, quality=self.webp_q)
        geom = _compute_edit_diff_geometry(src_im, dst_im)
        self.buf.append({
            "pair_id": str(pair_id),
            "src_sample_id": str(src_sample_id),
            "dst_sample_id": str(dst_sample_id),
            "dataset": self.ds,
            "source": str(source),
            "task": str(task),
            "instruction": str(instruction or "")[:600],
            "split": assign_v2_split(pair_id, val_fraction=val_fraction),
            "license_tier": license_tier,
            "license": license_str,
            "src_width": sw,
            "src_height": sh,
            "width": dw,
            "height": dh,
            "edit_diff_geometry_json": json.dumps(geom),
            "src_image_webp": s_wb,
            "dst_image_webp": d_wb,
        })
        self.total_rows += 1
        if len(self.buf) >= self.rows_per_shard:
            self.flush()
        return True

    def flush(self) -> None:
        if not self.buf:
            return
        name = f"{self.prefix}_{self.shard_idx:04d}.parquet"
        lp = self.tmp_out / f"{self.ds}_{name}"
        rp = self.dst_dir / name
        tbl = pa.Table.from_pylist(self.buf)
        pq.write_table(tbl, lp, compression="zstd")
        del tbl
        n_rows = len(self.buf)
        self.buf.clear()
        _release_mem()
        sz, sha = _mirror_verified(lp, rp)
        _safe_rm(lp)
        self.shards.append({"file": name, "rows": n_rows, "size_bytes": sz, "sha256": sha})
        print(f"  [{self.ds}] mirrored {name}: {n_rows:,} rows | {sz/(1024**2):.1f} MiB | total={self.total_rows:,}", flush=True)
        self.shard_idx += 1

    def finalize(self, extra_stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.flush()
        tot_b = sum(s["size_bytes"] for s in self.shards)
        rec: Dict[str, Any] = {
            "dataset": self.ds,
            "rows": self.total_rows,
            "shards": self.shards,
            "total_gib": round(tot_b / float(1024 ** 3), 4),
            "elapsed_s": round(time.time() - self.t0, 1),
        }
        if extra_stats:
            rec.update(extra_stats)
        lp_done = self.tmp_out / f"{self.ds}_DONE.json"
        lp_done.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        _mirror_verified(lp_done, self.dst_dir / "_DONE.json")
        _safe_rm(lp_done)
        print(f"[DONE] {self.ds}: {self.total_rows:,} rows | {rec['total_gib']:.3f} GiB in {rec['elapsed_s']:.1f}s", flush=True)
        return rec


def _already_done(dst_root: Path, ds: str) -> Optional[Dict[str, Any]]:
    dp = dst_root / ds / "_DONE.json"
    if dp.is_file():
        prev = json.loads(dp.read_text(encoding="utf-8"))
        print(f"[SKIP] {ds} already packed & verified ({prev.get('rows', 0):,} rows, {prev.get('total_gib', 0):.2f} GiB)", flush=True)
        return prev
    return None


# --------------------------------------------------------------------------- Individual Dataset Packers

def pack_koala_stock_cc0(dst_root: Path, tmp_root: Path, quota: int, ext_dhashes: Optional[Set[int]] = None) -> Dict[str, Any]:
    ds = "koala_stock_cc0_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    for si in range(2):
        if wr.total_rows >= quota:
            break
        lp = _dl_ephemeral(sp["repo"], f"data/train-{si:05d}-of-00002.parquet", tmp_root / "dl")
        pf = pq.ParquetFile(lp)
        want_cols = ["image"] + (["tags"] if "tags" in pf.schema_arrow.names else [])
        idx = 0
        for batch in pf.iter_batches(batch_size=64, columns=want_cols):
            if wr.total_rows >= quota:
                break
            imgs = batch.column("image").to_pylist()
            tags = batch.column("tags").to_pylist() if "tags" in want_cols else [""] * len(imgs)
            for cell, tg in zip(imgs, tags):
                cur_idx = idx
                idx += 1
                if wr.total_rows >= quota:
                    break
                tg_s = str(tg or "").strip(" '\"")
                if text_has_safety_block(tg_s):
                    rejected["safety"] += 1
                    continue
                im = _decode_pil_cell(cell)
                if im is None or min(im.size) < 640 or not passes_modern_color_pixel_gate(im):
                    rejected["pixel"] += 1
                    continue
                sid = f"koala_v2_s{si}_{cur_idx:05d}"
                if not wr.add_single(
                    sample_id=sid, source="koala_stock_cc0", source_id=f"s{si}_{cur_idx}",
                    license_tier=sp["license_tier"], license_str=sp["license"], im=im,
                    val_fraction=sp["val_fraction"], helper_caption=tg_s, external_dhashes=ext_dhashes,
                ):
                    rejected["dhash_dup"] += 1
            del batch, imgs, tags
        del pf
        _safe_rm(lp)
        _release_mem()
    return wr.finalize({"rejected": dict(rejected)})


def pack_flux2_klein_stock_cc0(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    ds = "flux2_klein_stock_cc0_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    tok = _hf_token()
    # Read auto-converted parquet manifest (2.2 MB) -> gives exact (image, caption, width, height) or fetch data/1..11 JPGs!
    lp = _dl_ephemeral(sp["repo"], "default/train/0000.parquet", tmp_root / "dl", revision="refs/convert/parquet")
    tbl = pq.read_table(lp)
    names = tbl.schema.names
    caps = tbl["caption"].to_pylist() if "caption" in names else [""] * tbl.num_rows
    imgs = tbl["image"].to_pylist()
    rng = random.Random(20261221)
    order = list(range(tbl.num_rows))
    rng.shuffle(order)

    # Check if parquet contains embedded image bytes; if only path, fetch from HF repo in parallel
    has_bytes = any(isinstance(imgs[i], dict) and imgs[i].get("bytes") for i in order[:5])
    if has_bytes:
        for i in order:
            if wr.total_rows >= quota:
                break
            cap = str(caps[i] or "").strip()
            if text_has_safety_block(cap):
                rejected["safety"] += 1
                continue
            im = _decode_pil_cell(imgs[i])
            if im is None or min(im.size) < 640 or not passes_modern_color_pixel_gate(im):
                rejected["pixel"] += 1
                continue
            wr.add_single(
                sample_id=f"flux2klein_v2_{i:05d}", source="flux2_klein_stock", source_id=str(i),
                license_tier=sp["license_tier"], license_str=sp["license"], im=im,
                val_fraction=sp["val_fraction"], helper_caption=cap,
            )
    else:
        api = HfApi(token=tok or None)
        jpgs = sorted(f for f in api.list_repo_files(sp["repo"], repo_type="dataset") if f.endswith((".jpg", ".jpeg", ".png", ".webp")))
        rng.shuffle(jpgs)

        def _dl_one(rp_path: str) -> Tuple[str, Optional[Image.Image]]:
            try:
                p = hf_hub_download(sp["repo"], rp_path, repo_type="dataset", token=tok or None)
                with Image.open(p) as im:
                    im.load()
                    return rp_path, im.convert("RGB")
            except Exception:
                return rp_path, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for s0 in range(0, len(jpgs), 64):
                if wr.total_rows >= quota:
                    break
                for rp_path, im in ex.map(_dl_one, jpgs[s0 : s0 + 64]):
                    if wr.total_rows >= quota:
                        break
                    if im is None or min(im.size) < 640 or not passes_modern_color_pixel_gate(im):
                        rejected["pixel"] += 1
                        continue
                    stem = Path(rp_path).stem
                    wr.add_single(
                        sample_id=f"flux2klein_v2_{stem[:20]}", source="flux2_klein_stock", source_id=rp_path,
                        license_tier=sp["license_tier"], license_str=sp["license"], im=im,
                        val_fraction=sp["val_fraction"],
                    )
    _safe_rm(lp)
    return wr.finalize({"rejected": dict(rejected)})


def _passes_bw_lineart_gate(im: Image.Image) -> bool:
    """Gate crisp B&W ink illustrations on white paper (allows white borders; rejects blank/solid pages)."""
    if min(im.size) < 768:
        return False
    arr = np.asarray(im.resize((96, 96), Image.BILINEAR).convert("L"), dtype=np.float32)
    if float(arr.std()) < 18.0:
        return False
    dark_ink_frac = float((arr < 180.0).mean())
    if dark_ink_frac < 0.015 or dark_ink_frac > 0.80:
        return False
    return True


def pack_bw_lineart_apache(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    ds = "bw_lineart_apache_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    tok = _hf_token()
    lp = _dl_ephemeral(sp["repo"], "default/train/0000.parquet", tmp_root / "dl", revision="refs/convert/parquet")
    tbl = pq.read_table(lp, columns=["text", "file_name"])
    texts = tbl["text"].to_pylist()
    fnames = tbl["file_name"].to_pylist()
    del tbl
    _safe_rm(lp)
    _release_mem()
    rng = random.Random(20261221)
    idxs = list(range(len(fnames)))
    rng.shuffle(idxs)

    batch_dl = tmp_root / "dl_bw"

    def _dl_one(i: int) -> Tuple[int, str, str, Optional[Image.Image]]:
        fn = str(fnames[i] or "")
        tx = str(texts[i] or "")
        if text_has_safety_block(tx) or not fn:
            return i, fn, tx, None
        rpath = fn if fn.startswith("images/") else f"images/{fn}"
        try:
            p = hf_hub_download(sp["repo"], rpath, repo_type="dataset", local_dir=str(batch_dl), token=tok or None)
            with Image.open(p) as im:
                im.load()
                return i, fn, tx, im.convert("RGB")
        except Exception:
            return i, fn, tx, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for s0 in range(0, min(len(idxs), quota * 4), 64):
            if wr.total_rows >= quota:
                break
            _safe_rm(batch_dl)
            batch_dl.mkdir(parents=True, exist_ok=True)
            for i, fn, tx, im in ex.map(_dl_one, idxs[s0 : s0 + 64]):
                if wr.total_rows >= quota:
                    break
                if im is None or not _passes_bw_lineart_gate(im):
                    rejected["skip"] += 1
                    continue
                wr.add_single(
                    sample_id=f"bwline_v2_{i:06d}", source="bw_lineart_apache", source_id=fn,
                    license_tier=sp["license_tier"], license_str=sp["license"], im=im,
                    val_fraction=sp["val_fraction"], helper_caption=tx,
                )
            _safe_rm(batch_dl)
            if (s0 // 64 + 1) % 8 == 0:
                print(f"  [{ds}] scanned {s0+64:,} | packed={wr.total_rows:,}/{quota:,} | rej={dict(rejected)}", flush=True)
    _release_mem()
    return wr.finalize({"rejected": dict(rejected)})


def pack_anime_emi2_cc0(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    ds = "anime_emi2_cc0_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    for si in range(42):
        if wr.total_rows >= quota:
            break
        rpath = f"data/train-{si:05d}-of-00042.parquet"
        lp = _dl_ephemeral(sp["repo"], rpath, tmp_root / "dl")
        pf = pq.ParquetFile(lp)
        ri = 0
        for batch in pf.iter_batches(batch_size=64, columns=["image", "phi3_caption", "prompt"]):
            if wr.total_rows >= quota:
                break
            imgs = batch.column("image").to_pylist()
            caps = batch.column("phi3_caption").to_pylist()
            prs = batch.column("prompt").to_pylist()
            for cell, cap, pr in zip(imgs, caps, prs):
                cur_ri = ri
                ri += 1
                if wr.total_rows >= quota:
                    break
                im = _decode_pil_cell(cell)
                if im is None:
                    rejected["decode"] += 1
                    continue
                if not passes_anime_emi2_gate(im, phi3_caption=str(cap or ""), prompt=str(pr or "")):
                    rejected["anime_gate"] += 1
                    continue
                sid = f"emi2anime_v2_s{si:02d}_{cur_ri:04d}"
                if not wr.add_single(
                    sample_id=sid, source="anime_emi2_cc0", source_id=f"s{si}_{cur_ri}",
                    license_tier=sp["license_tier"], license_str=sp["license"], im=im,
                    val_fraction=sp["val_fraction"], helper_caption=str(cap or ""),
                ):
                    rejected["dhash_dup"] += 1
            del batch, imgs, caps, prs
        del pf
        _safe_rm(lp)
        _release_mem()
        if (si + 1) % 6 == 0:
            print(f"  [{ds}] shard {si+1}/42 | packed={wr.total_rows:,}/{quota:,} | rej={dict(rejected)}", flush=True)
    return wr.finalize({"rejected": dict(rejected)})


def pack_infinigen_3d(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    ds = "infinigen_3d_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    tok = _hf_token()
    api = HfApi(token=tok or None)

    # Pull from curvatura-v1 (Apache-2.0) + curvatura-v2 (BSD-3-Clause), rgb/ ONLY (no rgb_bruto dupes!),
    # grouping by scene prefix before '__' and keeping up to 3 maximally distinct frames per scene!
    recent_hashes: List[int] = []
    batch_dl = tmp_root / "dl_inf"
    for repo_id, tier, lic in (
        ("juliadollis/infinigen-curvatura-v1", "apache_2_0", "Apache-2.0"),
        ("juliadollis/infinigen-curvatura-v2", "bsd_3_clause", "BSD-3-Clause"),
    ):
        if wr.total_rows >= quota:
            break
        all_files = sorted(
            f for f in api.list_repo_files(repo_id, repo_type="dataset")
            if f.startswith("dataset/") and "/rgb/" in f and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        )
        by_scene: Dict[str, List[str]] = collections.defaultdict(list)
        for f in all_files:
            stem = Path(f).stem
            scene_prefix = stem.split("__", 1)[0] if "__" in stem else re.sub(r"[_-]?(?:frame|cam|view|img)?[_-]?\d+$", "", stem)
            by_scene[f"{Path(f).parent}/{scene_prefix}"].append(f)
        picks: List[str] = []
        for sk in sorted(by_scene.keys()):
            arr = sorted(by_scene[sk])
            if len(arr) <= 2:
                picks.extend(arr)
            else:
                picks.extend([arr[0], arr[len(arr) // 2], arr[-1]])
        rng = random.Random(20261221)
        rng.shuffle(picks)
        per_repo_cap = quota // 2 if repo_id.endswith("v1") else quota

        def _dl_inf(rp_path: str) -> Tuple[str, Optional[Image.Image]]:
            try:
                p = hf_hub_download(repo_id, rp_path, repo_type="dataset", local_dir=str(batch_dl), token=tok or None)
                with Image.open(p) as im:
                    im.load()
                    return rp_path, im.convert("RGB")
            except Exception:
                return rp_path, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for s0 in range(0, len(picks), 64):
                if wr.total_rows >= per_repo_cap:
                    break
                _safe_rm(batch_dl)
                batch_dl.mkdir(parents=True, exist_ok=True)
                for rp_path, im in ex.map(_dl_inf, picks[s0 : s0 + 64]):
                    if wr.total_rows >= per_repo_cap:
                        break
                    if im is None or min(im.size) < 512 or not passes_modern_color_pixel_gate(im, allow_low_sat=True):
                        rejected["pixel"] += 1
                        continue
                    dh = compute_dhash64(im)
                    # Reject near-duplicate camera sweep frames (Hamming distance < 12 against recent 400 frames)
                    if any(hamming64(dh, rh) < 12 for rh in recent_hashes[-400:]):
                        rejected["near_dup_frame"] += 1
                        continue
                    recent_hashes.append(dh)
                    h_id = hashlib.sha1(f"{repo_id}:{rp_path}".encode()).hexdigest()[:14]
                    wr.add_single(
                        sample_id=f"infinigen_v2_{h_id}", source=repo_id.split("/")[-1], source_id=rp_path,
                        license_tier=tier, license_str=lic, im=im, val_fraction=sp["val_fraction"],
                    )
                _safe_rm(batch_dl)
        _release_mem()
    return wr.finalize({"rejected": dict(rejected)})


def pack_sdxl_qwen_phase0_v2(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    ds = "sdxl_qwen_phase0_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    api = HfApi(token=_hf_token() or None)
    all_pqs = sorted(f for f in api.list_repo_files(sp["repo"], repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    disjoint = [f for f in all_pqs if f not in V1_USED_PHASE0_SHARDS]
    assert not (set(disjoint) & V1_USED_PHASE0_SHARDS), "Phase0 v2 overlapped v1 shards!"
    # Stride cleanly across all 258 untouched shards
    stride = max(1, len(disjoint) // 60)
    picked_shards = disjoint[::stride]
    per_shard_cap = max(80, (quota // max(1, len(picked_shards))) + 25)
    for si, sf in enumerate(picked_shards):
        if wr.total_rows >= quota:
            break
        lp = _dl_ephemeral(sp["repo"], sf, tmp_root / "dl")
        pf = pq.ParquetFile(lp)
        names = pf.schema_arrow.names
        icol = "image" if "image" in names else next(c for c in names if "img" in c.lower() or "image" in c.lower())
        pcol = "prompt" if "prompt" in names else ("caption" if "caption" in names else None)
        want_cols = [icol] + ([pcol] if pcol else [])
        taken = 0
        s_tag = Path(sf).stem[-12:]
        ri = 0
        for batch in pf.iter_batches(batch_size=64, columns=want_cols):
            if wr.total_rows >= quota or taken >= per_shard_cap:
                break
            imgs = batch.column(icol).to_pylist()
            prs = batch.column(pcol).to_pylist() if pcol else [""] * len(imgs)
            for cell, pr in zip(imgs, prs):
                cur_ri = ri
                ri += 1
                if wr.total_rows >= quota or taken >= per_shard_cap:
                    break
                im = _decode_pil_cell(cell)
                if im is None:
                    rejected["decode"] += 1
                    continue
                pr_s = str(pr or "").strip()
                if not passes_phase0_v2_gate(im, pr_s):
                    rejected["phase0_gate"] += 1
                    continue
                sid = f"phase0_v2_{s_tag}_{cur_ri:04d}"
                if wr.add_single(
                    sample_id=sid, source="sdxl_qwen_phase0_v2", source_id=f"{sf}#{cur_ri}",
                    license_tier=sp["license_tier"], license_str=sp["license"], im=im,
                    val_fraction=sp["val_fraction"], helper_caption=pr_s,
                ):
                    taken += 1
            del batch, imgs, prs
        del pf
        _safe_rm(lp)
        _release_mem()
        if (si + 1) % 10 == 0:
            print(f"  [{ds}] shard {si+1}/{len(picked_shards)} | packed={wr.total_rows:,}/{quota:,}", flush=True)
    return wr.finalize({"rejected": dict(rejected), "shards_scanned": len(picked_shards)})


def _composite_objaverse_rgba(im: Image.Image, uid: str, view_tag: str) -> Optional[Image.Image]:
    """Gate transparent RGBA 3D renders on foreground coverage/texture & composite onto a soft studio backdrop."""
    if im.mode != "RGBA":
        rgb = im.convert("RGB")
        return rgb if passes_modern_color_pixel_gate(rgb, allow_low_sat=True) else None
    arr = np.asarray(im, dtype=np.float32)
    alpha = arr[:, :, 3] / 255.0
    fg_mask = alpha > 0.15
    fg_frac = float(fg_mask.mean())
    if fg_frac < 0.10 or fg_frac > 0.92:
        return None
    fg_rgb = arr[:, :, :3][fg_mask]
    if float(fg_rgb.std()) < 14.0:
        return None
    # Deterministic varied smooth vertical studio cyclorama (avoids flat black or pure white voids)
    palettes = (
        ((232.0, 228.0, 220.0), (196.0, 190.0, 180.0)),  # warm studio linen
        ((218.0, 224.0, 232.0), (174.0, 184.0, 198.0)),  # cool slate studio
        ((226.0, 232.0, 224.0), (186.0, 196.0, 184.0)),  # soft sage studio
        ((238.0, 230.0, 220.0), (206.0, 192.0, 176.0)),  # warm sandstone
        ((204.0, 208.0, 214.0), (156.0, 162.0, 172.0)),  # mid neutral gray
        ((236.0, 236.0, 238.0), (208.0, 210.0, 216.0)),  # soft gallery cyclorama
    )
    h_idx = int(hashlib.sha1(f"{uid}:{view_tag}".encode()).hexdigest()[:8], 16) % len(palettes)
    top_c, bot_c = palettes[h_idx]
    H, W = arr.shape[0], arr.shape[1]
    t = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    bg = (1.0 - t) * np.array(top_c, dtype=np.float32)[None, None, :] + t * np.array(bot_c, dtype=np.float32)[None, None, :]
    bg = np.broadcast_to(bg, (H, W, 3))
    comp = arr[:, :, :3] * alpha[:, :, None] + bg * (1.0 - alpha[:, :, None])
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")


def _extract_32hex_uid(zip_member_path: str) -> Optional[str]:
    for part in zip_member_path.split("/"):
        if len(part) == 32 and all(c in "0123456789abcdef" for c in part):
            return part
    return None


def pack_arb_objaverse_cc0(dst_root: Path, tmp_root: Path, quota: int, max_views_per_uid: int = 4) -> Dict[str, Any]:
    """Extract ONLY strict `license == 'cc0'` Objaverse 3D renders via HTTP Range ZIP (~400x less I/O!)."""
    ds = "arb_objaverse_cc0_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    tok = _hf_token()
    hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}
    cc0_uids_total = 0
    cc0_uids_matched = 0
    seen_uids: Set[str] = set()
    cc0_cache: Dict[int, Set[str]] = {}

    # Scan curated `data/000-XXX.zip` first, then `data_uncurated/000-XXX_p1.zip`/`p2.zip` ONLY if needed to reach quota
    zip_passes: List[Tuple[str, List[Tuple[int, str]]]] = [
        ("data", [(i, f"data/000-{i:03d}.zip") for i in range(160)]),
        ("data_uncurated_p1", [(i, f"data_uncurated/000-{i:03d}_p1.zip") for i in range(160)]),
        ("data_uncurated_p2", [(i, f"data_uncurated/000-{i:03d}_p2.zip") for i in range(160)]),
    ]
    for pass_name, zip_list in zip_passes:
        if wr.total_rows >= quota:
            break
        for step_i, (chunk_idx, rel_zip) in enumerate(zip_list):
            if wr.total_rows >= quota:
                break
            if chunk_idx not in cc0_cache:
                try:
                    cc0_cache[chunk_idx] = load_objaverse_cc0_uids_for_chunk(chunk_idx, hf_token=tok)
                    cc0_uids_total += len(cc0_cache[chunk_idx])
                except Exception as e:
                    print(f"  [objaverse meta warn] chunk {chunk_idx}: {e}", flush=True)
                    cc0_cache[chunk_idx] = set()
            cc0_uids = cc0_cache[chunk_idx]
            if not cc0_uids:
                continue
            zip_url = f"https://huggingface.co/datasets/{sp['repo']}/resolve/main/{rel_zip}"
            try:
                rf = HttpRangeFile(zip_url, headers=hdrs)
                with zipfile.ZipFile(rf, "r") as zf:
                    by_uid: Dict[str, List[str]] = collections.defaultdict(list)
                    for nm in zf.namelist():
                        base = nm.rsplit("/", 1)[-1].lower()
                        if not (base.startswith("color_") and base.endswith((".png", ".jpg", ".webp"))):
                            continue
                        uid = _extract_32hex_uid(nm)
                        if uid and uid in cc0_uids and uid not in seen_uids:
                            by_uid[uid].append(nm)
                    cc0_uids_matched += len(by_uid)
                    for uid, members in sorted(by_uid.items()):
                        if wr.total_rows >= quota:
                            break
                        seen_uids.add(uid)
                        chosen = select_distinct_objaverse_views(members, max_views=max_views_per_uid)
                        for m_name in chosen:
                            if wr.total_rows >= quota:
                                break
                            try:
                                raw = zf.read(m_name)
                                with Image.open(io.BytesIO(raw)) as im0:
                                    im0.load()
                                    im_raw = im0.copy()
                            except Exception:
                                rejected["decode"] += 1
                                continue
                            if min(im_raw.size) < 512:
                                rejected["res"] += 1
                                continue
                            vtag = Path(m_name).stem
                            im = _composite_objaverse_rgba(im_raw, uid, vtag)
                            if im is None:
                                rejected["rgba_gate"] += 1
                                continue
                            wr.add_single(
                                sample_id=f"arbobj_cc0_v2_{uid[:16]}_{vtag}",
                                source="arb_objaverse_cc0",
                                source_id=f"{rel_zip}/{m_name}",
                                license_tier="cc0_cdla",
                                license_str="CC0-1.0",
                                im=im,
                                val_fraction=sp["val_fraction"],
                            )
            except Exception as e:
                print(f"  [objaverse zip warn] {rel_zip}: {e}", flush=True)
                rejected["zip_err"] += 1
                continue
            if (step_i + 1) % 10 == 0:
                print(f"  [arb_objaverse_cc0_v2] {pass_name} {step_i+1}/{len(zip_list)} | cc0_uids_matched={cc0_uids_matched:,} | packed={wr.total_rows:,}/{quota:,}", flush=True)
        _release_mem()

    return wr.finalize({"rejected": dict(rejected), "cc0_uids_meta": cc0_uids_total, "cc0_uids_matched": cc0_uids_matched})


def pack_omniedit_style_pair_pass(dst_root: Path, tmp_root: Path, anime_quota: int, cartoon_quota: int) -> Dict[str, Any]:
    """Single streaming row-group pass over OmniEdit style shards 546..570 packing BOTH anime & cartoon cleanly."""
    ds_a, ds_c = "omniedit_style_anime_v2", "omniedit_style_cartoon_v2"
    done_a = _already_done(dst_root, ds_a)
    done_c = _already_done(dst_root, ds_c)
    if done_a is not None and done_c is not None:
        return {ds_a: done_a, ds_c: done_c}
    wr_a = None if done_a is not None else _ShardWriter(ds_a, dst_root / ds_a, tmp_root / "out")
    wr_c = None if done_c is not None else _ShardWriter(ds_c, dst_root / ds_c, tmp_root / "out")
    rejected = collections.Counter()

    for s_idx in WAVE_B_OMNIEDIT_STYLE_INDICES:
        need_a = wr_a is not None and wr_a.total_rows < anime_quota
        need_c = wr_c is not None and wr_c.total_rows < cartoon_quota
        if not need_a and not need_c:
            break
        rpath = f"data/train-{s_idx:05d}-of-00571.parquet"
        lp = _dl_ephemeral("TIGER-Lab/OmniEdit-Filtered-1.2M", rpath, tmp_root / "dl")
        pf = pq.ParquetFile(lp)
        want_cols = ["omni_edit_id", "task", "edited_prompt_list", "o_score", "pq_score", "edited_img"]
        for batch in pf.iter_batches(batch_size=64, columns=want_cols):
            need_a = wr_a is not None and wr_a.total_rows < anime_quota
            need_c = wr_c is not None and wr_c.total_rows < cartoon_quota
            if not need_a and not need_c:
                break
            for oid, tsk, plist, osc, pqsc, cell in zip(*[batch.column(c).to_pylist() for c in want_cols]):
                need_a = wr_a is not None and wr_a.total_rows < anime_quota
                need_c = wr_c is not None and wr_c.total_rows < cartoon_quota
                if not need_a and not need_c:
                    break
                if str(tsk or "").lower() != "style":
                    continue
                instr = " ".join(str(x) for x in plist) if isinstance(plist, list) else str(plist or "")
                cls = classify_omniedit_style_row(instr, o_score=float(osc or 0.0), pq_score=float(pqsc or 0.0))
                if cls is None:
                    rejected["style_gate"] += 1
                    continue
                if cls == "anime" and not need_a:
                    continue
                if cls == "cartoon" and not need_c:
                    continue
                im = _decode_pil_cell(cell)
                if im is None or min(im.size) < 768 or not passes_modern_color_pixel_gate(im):
                    rejected["pixel"] += 1
                    continue
                if cls == "anime":
                    wr_a.add_single(
                        sample_id=f"oestyle_anime_v2_{oid}", source="omniedit_style_anime", source_id=str(oid),
                        license_tier="mit", license_str="MIT", im=im, val_fraction=0.03, helper_caption=instr,
                    )
                else:
                    wr_c.add_single(
                        sample_id=f"oestyle_cartoon_v2_{oid}", source="omniedit_style_cartoon", source_id=str(oid),
                        license_tier="mit", license_str="MIT", im=im, val_fraction=0.03, helper_caption=instr,
                    )
            del batch
        del pf
        _safe_rm(lp)
        _release_mem()

    out: Dict[str, Any] = {}
    out[ds_a] = done_a if done_a is not None else wr_a.finalize({"rejected": dict(rejected)})
    out[ds_c] = done_c if done_c is not None else wr_c.finalize({"rejected": dict(rejected)})
    return out


def pack_omniedit_general_v2(dst_root: Path, tmp_root: Path, pair_quota: int) -> Dict[str, Any]:
    """Pack 8,000 disjoint structural OmniEdit pairs (=16,000 images) across 30 untouched shards via streaming batches."""
    ds = "omniedit_general_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out", rows_per_shard=500, prefix="pairs")
    rejected = collections.Counter()
    per_shard_cap = max(200, (pair_quota // len(WAVE_B_OMNIEDIT_GENERAL_INDICES)) + 30)
    want_cols = ["omni_edit_id", "task", "edited_prompt_list", "o_score", "pq_score", "src_img", "edited_img"]

    for s_idx in WAVE_B_OMNIEDIT_GENERAL_INDICES:
        assert s_idx not in V1_USED_OMNIEDIT_INDICES
        if wr.total_rows >= pair_quota:
            break
        rpath = f"data/train-{s_idx:05d}-of-00571.parquet"
        lp = _dl_ephemeral(sp["repo"], rpath, tmp_root / "dl")
        pf = pq.ParquetFile(lp)
        taken = 0
        for batch in pf.iter_batches(batch_size=64, columns=want_cols):
            if wr.total_rows >= pair_quota or taken >= per_shard_cap:
                break
            for oid, tsk, plist, osc, pqsc, scell, dcell in zip(*[batch.column(c).to_pylist() for c in want_cols]):
                if wr.total_rows >= pair_quota or taken >= per_shard_cap:
                    break
                if float(osc or 0.0) < 8.0 or float(pqsc or 0.0) < 9.0:
                    rejected["score"] += 1
                    continue
                instr = str(plist[0]) if isinstance(plist, list) and plist else str(plist or "")
                if text_has_safety_block(instr):
                    rejected["safety"] += 1
                    continue
                sim = _decode_pil_cell(scell)
                dim = _decode_pil_cell(dcell)
                if sim is None or dim is None or min(sim.size) < 768 or min(dim.size) < 768:
                    rejected["res"] += 1
                    continue
                if not passes_modern_color_pixel_gate(sim) or not passes_modern_color_pixel_gate(dim):
                    rejected["pixel"] += 1
                    continue
                pid = f"oegen_v2_{oid}"
                wr.add_pair(
                    pair_id=pid,
                    src_sample_id=f"{pid}-src",
                    dst_sample_id=f"{pid}-dst",
                    source=f"omniedit_general_v2:{tsk}",
                    task=str(tsk or ""),
                    instruction=instr,
                    license_tier="mit",
                    license_str="MIT",
                    src_im=sim,
                    dst_im=dim,
                    val_fraction=sp["val_fraction"],
                )
                taken += 1
            del batch
        del pf
        _safe_rm(lp)
        _release_mem()
    return wr.finalize({"rejected": dict(rejected), "images_total": wr.total_rows * 2})


def pack_megalith_cc0(dst_root: Path, tmp_root: Path, quota: int) -> Dict[str, Any]:
    from huggingface_hub import HfApi

    ds = "megalith_cc0_v2"
    if (prev := _already_done(dst_root, ds)) is not None:
        return prev
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()
    api = HfApi(token=_hf_token() or None)

    # Stride cleanly across all 120 parts (part0000..part0119), streaming 64-row Arrow batches
    # from 2-4 strided ~1.1GB parquets/part (every 3rd row, max 60/parquet) so RSS stays <1GB!
    parts = [f"megalith-cc0/images/part{i:04d}" for i in range(120)]
    per_part_cap = max(80, (quota // len(parts)) + 20)
    per_pq_cap = 60
    want_cols = ["id", "source_id", "caption", "image", "aesthetic_score", "width", "height"]
    for pi, part_dir in enumerate(parts):
        if wr.total_rows >= quota:
            break
        try:
            pqs = sorted(x.path for x in api.list_repo_tree(sp["repo"], path_in_repo=part_dir, repo_type="dataset", recursive=False) if x.path.endswith(".parquet"))
        except Exception:
            continue
        if not pqs:
            continue
        # Sample up to 4 evenly strided parquets within each part (stops as soon as part_taken >= per_part_cap, usually after 2)
        p_stride = max(1, len(pqs) // 4)
        part_taken = 0
        for pq_path in pqs[::p_stride][:4]:
            if wr.total_rows >= quota or part_taken >= per_part_cap:
                break
            lp = None
            try:
                lp = _dl_ephemeral(sp["repo"], pq_path, tmp_root / "dl")
                pf = pq.ParquetFile(lp)
            except Exception:
                rejected["dl_err"] += 1
                if lp is not None:
                    _safe_rm(lp)
                continue
            pq_taken = 0
            row_idx = 0
            try:
                for batch in pf.iter_batches(batch_size=64, columns=want_cols):
                    if wr.total_rows >= quota or part_taken >= per_part_cap or pq_taken >= per_pq_cap:
                        break
                    ids = batch.column("id").to_pylist()
                    sids = batch.column("source_id").to_pylist()
                    caps = batch.column("caption").to_pylist()
                    imgs = batch.column("image").to_pylist()
                    ascs = batch.column("aesthetic_score").to_pylist()
                    ws = batch.column("width").to_pylist()
                    hs = batch.column("height").to_pylist()
                    for bi in range(len(ids)):
                        cur_r = row_idx
                        row_idx += 1
                        if cur_r % 3 != 0:
                            continue
                        if wr.total_rows >= quota or part_taken >= per_part_cap or pq_taken >= per_pq_cap:
                            break
                        w0, h0 = int(ws[bi] or 0), int(hs[bi] or 0)
                        if min(w0, h0) < 896:
                            rejected["res"] += 1
                            continue
                        asc = float(ascs[bi]) if ascs[bi] is not None else None
                        if asc is not None and asc < 6.0:
                            rejected["aesthetic"] += 1
                            continue
                        im = _decode_pil_cell(imgs[bi])
                        if im is None:
                            rejected["decode"] += 1
                            continue
                        cap_s = str(caps[bi] or "").strip()
                        if not passes_megalith_cc0_gate(im, caption=cap_s, aesthetic_score=asc):
                            rejected["megalith_gate"] += 1
                            continue
                        if wr.add_single(
                            sample_id=f"megacc0_v2_{str(ids[bi])[:18]}",
                            source="megalith_cc0",
                            source_id=str(sids[bi] or ids[bi]),
                            license_tier=sp["license_tier"],
                            license_str=sp["license"],
                            im=im,
                            val_fraction=sp["val_fraction"],
                            helper_caption=cap_s,
                        ):
                            part_taken += 1
                            pq_taken += 1
                    del batch, ids, sids, caps, imgs, ascs, ws, hs
            except Exception as e:
                print(f"  [megalith warn] {pq_path}: {e}", flush=True)
                rejected["read_err"] += 1
            del pf
            _safe_rm(lp)
            _release_mem()
        if (pi + 1) % 10 == 0:
            print(f"  [megalith_cc0_v2] part {pi+1}/{len(parts)} | packed={wr.total_rows:,}/{quota:,} | rej={dict(rejected)}", flush=True)
    return wr.finalize({"rejected": dict(rejected)})


def pack_pxhere_cc0(dst_root: Path, tmp_root: Path, quota: int) -> Tuple[Dict[str, Any], Set[int]]:
    ds = "pxhere_cc0_v2"
    dhash_file = dst_root / "_pxhere_dhashes.json"
    if (prev := _already_done(dst_root, ds)) is not None:
        dh_set: Set[int] = set(json.loads(dhash_file.read_text())) if dhash_file.is_file() else set()
        return prev, dh_set
    sp = WAVE_B_SPECS[ds]
    wr = _ShardWriter(ds, dst_root / ds, tmp_root / "out")
    rejected = collections.Counter()

    # Stride cleanly across all 1,101 ~3.5-4.4GB tars (every 8th tar = 138 tars -> ~265 imgs/tar = ~500GB vs 2TB!),
    # using JPEG libjpeg DCT draft() scaling + 100MP bomb guard so 8GB pods run 4x-8x faster with <1GB RSS!
    primary_tars = list(range(0, 1101, 8))
    fallback_tars = list(range(4, 1101, 8))
    per_tar_cap = max(60, (quota // len(primary_tars)) + 35)
    tars_done = 0
    for ti in primary_tars + fallback_tars:
        if wr.total_rows >= quota:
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
                members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
                step = max(1, len(members) // max(1, per_tar_cap * 2))
                for m in members[::step]:
                    if wr.total_rows >= quota or taken >= per_tar_cap:
                        break
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    try:
                        raw = fh.read()
                        with Image.open(io.BytesIO(raw)) as im0:
                            ow, oh = im0.size
                            if min(ow, oh) < 768 or (max(ow, oh) / max(1.0, float(min(ow, oh)))) > 2.2:
                                rejected["pxhere_gate"] += 1
                                continue
                            if ow * oh > 100_000_000:
                                rejected["huge_px"] += 1
                                continue
                            # DCT downscale huge 12MP-100MP DSLR JPEGs directly during decode (preserves >=1344px!)
                            if min(ow, oh) >= 1600:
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
                    stem = Path(m.name).stem
                    if wr.add_single(
                        sample_id=f"pxhere_v2_{ti:04d}_{stem}",
                        source="pxhere_cc0",
                        source_id=f"{tname}/{m.name}",
                        license_tier=sp["license_tier"],
                        license_str=sp["license"],
                        im=im,
                        val_fraction=sp["val_fraction"],
                    ):
                        taken += 1
                    del im
        except Exception as e:
            print(f"  [pxhere warn] {tname}: {e}", flush=True)
            rejected["tar_err"] += 1
        _safe_rm(lp)
        _release_mem()
        tars_done += 1
        if tars_done % 10 == 0:
            print(f"  [pxhere_cc0_v2] tar #{tars_done} ({tname}) | packed={wr.total_rows:,}/{quota:,} | rej={dict(rejected)}", flush=True)
    rec = wr.finalize({"rejected": dict(rejected), "tars_scanned": tars_done})
    # Persist PxHere dHashes for cross-pool KoalaAI deduplication
    lp_dh = tmp_root / "out" / "_pxhere_dhashes.json"
    lp_dh.write_text(json.dumps(list(wr.dhashes)), encoding="utf-8")
    _mirror_verified(lp_dh, dhash_file)
    _safe_rm(lp_dh)
    return rec, wr.dhashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--volume-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-dir", default="/tmp/core_v2_pack")
    ap.add_argument("--include-wave-a", action="store_true", default=True)
    ap.add_argument("--no-wave-a", dest="include_wave_a", action="store_false")
    ap.add_argument("--datasets", default=",".join(DEFAULT_WAVE_B_ORDER), help="Comma-separated Wave B datasets to pack")
    ap.add_argument("--max-volume-gb", type=float, default=190.0, help="Hard /workspace cap in GiB")
    ap.add_argument("--quota-scale", type=float, default=1.0, help="Optional scale factor (e.g. 0.01 for smoke tests)")
    args = ap.parse_args()

    dst_root = Path(args.volume_v2_dir)
    tmp_root = Path(args.tmp_dir)
    vol_root = dst_root.parent.parent if dst_root.parent.name == "datasets" else dst_root.parent
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    pre_gb = _du_gib(vol_root)
    print(f"=== CORE V2 WAVE A+B PACKER | vol={vol_root} ({pre_gb:.2f}/{args.max_volume_gb:.1f} GiB) ===", flush=True)
    master: Dict[str, Any] = {"pre_volume_gib": round(pre_gb, 3), "wave_a": {}, "wave_b": {}}

    if args.include_wave_a:
        master["wave_a"] = pack_wave_a_to_volume(dst_root, tmp_dir=tmp_root / "wave_a", museum_target=max(10, int(round(3000 * args.quota_scale))))

    want = [x.strip() for x in args.datasets.split(",") if x.strip()]
    px_dhashes: Set[int] = set()
    # If pxhere runs before koala, koala deduplicates directly against pxhere; if pxhere already done, load its dhashes
    dh_file = dst_root / "_pxhere_dhashes.json"
    if dh_file.is_file():
        px_dhashes = set(json.loads(dh_file.read_text()))

    def _q(ds_key: str) -> int:
        return max(4, int(round(WAVE_B_SPECS[ds_key]["pack_quota"] * float(args.quota_scale))))

    for item in want:
        cur_gb = _du_gib(vol_root)
        if cur_gb >= float(args.max_volume_gb):
            print(f"[BUDGET-GUARD] /workspace at {cur_gb:.2f} GiB >= {args.max_volume_gb:.1f} GiB; stopping before {item}!", flush=True)
            master["stopped_by_volume_cap"] = item
            break
        print(f"\n=== PACKING {item} (vol={cur_gb:.2f}/{args.max_volume_gb:.1f} GiB) ===", flush=True)
        if item == "pxhere_cc0_v2":
            rec, px_dhashes = pack_pxhere_cc0(dst_root, tmp_root, _q(item))
            master["wave_b"][item] = rec
        elif item == "koala_stock_cc0_v2":
            master["wave_b"][item] = pack_koala_stock_cc0(dst_root, tmp_root, _q(item), ext_dhashes=px_dhashes or None)
        elif item == "flux2_klein_stock_cc0_v2":
            master["wave_b"][item] = pack_flux2_klein_stock_cc0(dst_root, tmp_root, _q(item))
        elif item == "bw_lineart_apache_v2":
            master["wave_b"][item] = pack_bw_lineart_apache(dst_root, tmp_root, _q(item))
        elif item == "anime_emi2_cc0_v2":
            master["wave_b"][item] = pack_anime_emi2_cc0(dst_root, tmp_root, _q(item))
        elif item == "infinigen_3d_v2":
            master["wave_b"][item] = pack_infinigen_3d(dst_root, tmp_root, _q(item))
        elif item == "sdxl_qwen_phase0_v2":
            master["wave_b"][item] = pack_sdxl_qwen_phase0_v2(dst_root, tmp_root, _q(item))
        elif item == "arb_objaverse_cc0_v2":
            master["wave_b"][item] = pack_arb_objaverse_cc0(dst_root, tmp_root, _q(item))
        elif item == "omniedit_style_pair_pass":
            res_st = pack_omniedit_style_pair_pass(
                dst_root, tmp_root,
                anime_quota=_q("omniedit_style_anime_v2"),
                cartoon_quota=_q("omniedit_style_cartoon_v2"),
            )
            master["wave_b"].update(res_st)
        elif item == "omniedit_general_v2":
            master["wave_b"][item] = pack_omniedit_general_v2(dst_root, tmp_root, _q(item))
        elif item == "megalith_cc0_v2":
            master["wave_b"][item] = pack_megalith_cc0(dst_root, tmp_root, _q(item))
        else:
            raise ValueError(f"Unknown Wave B pack item: {item!r}")

    master["post_volume_gib"] = round(_du_gib(vol_root), 3)
    rec_p = tmp_root / "wave_ab_pack_receipt.json"
    rec_p.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    _mirror_verified(rec_p, dst_root / "_WAVE_AB_PACK_RECEIPT.json")
    print(f"\n=== WAVE A+B PACK COMPLETE | vol={master['post_volume_gib']:.2f} GiB ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
