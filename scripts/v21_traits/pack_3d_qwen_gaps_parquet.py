#!/usr/bin/env python3
"""FP32 BiRefNet_HR Division B Compositor & Canonical Parquet Packer for `v21_3d_controlled_qwen_gaps`.

Takes the 3D-rig-guided `Qwen/Qwen-Image-Edit-2511` (`Apache-2.0`) weakspot outputs under
`/workspace/runs/v21_3d_controlled_pose_gaps_v1/`:
  - Keeps all studio `photo` rows (`domain="photo"`, `division="studio_photo"`),
  - Keeps all solid-backdrop `anime` rows (`domain="anime"`, `division="divA_solidbg"`),
  - Runs strict FP32 `ZhengPeng7/BiRefNet_HR` (`MIT`) on every `anime` frame (except reclining/chair
    with floor props if desired — wait: BiRefNet cleanly cuts subject + stool/mat too!) and
    superimposes it onto our 64 human-verified clean open-floor empty anime BGs (`domain="anime"`,
    `division="divB_compbg"`), preserving strict Division A vs Division B caption separation!
  - Packs all rows into `/workspace/datasets/core_v2_1_traits/v21_3d_controlled_qwen_gaps/shard_*.parquet`
    with exact `trie_pillar="pose"`, `trie_leaf=<bucket>`, `domain`, `gap_bucket`, `division`,
    and serialized 3D rig ground truth (`rig_3d_json`) + renders `_audit_sheet_24.png`!
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

PILOT_ROOT = Path("/workspace/runs/v21_anime_reset_pilot_v1")
PROD_ANIME_ROOT = Path("/workspace/runs/v21_anime_prod_v1")
DST_ROOT = Path("/workspace/datasets/core_v2_1_traits")

PILOT_BAD_BGS: Set[str] = {
    "bg03_wood_cafe_v0",
    "bg03_wood_cafe_v1",
    "bg04_classroom_v0",
    "bg04_classroom_v1",
}


def _dhash64(im: Image.Image) -> str:
    g = im.convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def _encode_webp(im: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def _save_audit_sheet(tiles: List[Tuple[str, Image.Image]], out_path: Path, cols: int = 6, cell: int = 256) -> None:
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    pad, hh = 8, 22
    canvas = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + hh + pad) + pad), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, (lbl, im) in enumerate(tiles[:24]):
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (cell + pad), pad + r * (cell + hh + pad)
        im_c = im.copy()
        im_c.thumbnail((cell, cell), Image.LANCZOS)
        canvas.paste(im_c, (x0 + (cell - im_c.width) // 2, y0 + hh + (cell - im_c.height) // 2))
        draw.text((x0 + 4, y0 + 4), lbl[:38], fill=(240, 244, 248))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _collect_clean_open_bgs() -> List[Dict[str, Any]]:
    bgs: List[Dict[str, Any]] = []
    p_man = PILOT_ROOT / "pilot_manifest.json"
    if p_man.is_file():
        pm = json.loads(p_man.read_text(encoding="utf-8"))
        for m in ("qwen_image_2512", "neta_lumina"):
            for b in pm.get("bg_jobs", []):
                if b["bg_id"] in PILOT_BAD_BGS:
                    continue
                p = PILOT_ROOT / m / "empty_bgs" / f"{b['bg_id']}.webp"
                if p.is_file():
                    bgs.append({"bg_uid": f"pilot_{m}_{b['bg_id']}", "path": p, "scene_id": b["scene_id"], "prompt": b["prompt"]})
    w_man = PROD_ANIME_ROOT / "prod_manifest.json"
    if w_man.is_file():
        wm = json.loads(w_man.read_text(encoding="utf-8"))
        for m in ("qwen_image_2512", "neta_lumina"):
            for b in wm.get("new_bg_jobs", []):
                p = PROD_ANIME_ROOT / "empty_bgs_new" / m / f"{b['bg_id']}.webp"
                if p.is_file():
                    bgs.append({"bg_uid": f"w1_{m}_{b['bg_id']}", "path": p, "scene_id": b["scene_id"], "prompt": b["prompt"]})
    return bgs


def _write_parquet_shards(rows: List[Dict[str, Any]], dst_dir: Path, split_name: str, rows_per_shard: int = 1000) -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    dst_dir.mkdir(parents=True, exist_ok=True)
    for old in dst_dir.glob("shard_*.parquet"):
        old.unlink()

    schema = pa.schema([
        ("sample_id", pa.string()),
        ("source", pa.string()),
        ("source_id", pa.string()),
        ("source_url", pa.string()),
        ("license_tier", pa.string()),
        ("license_str", pa.string()),
        ("image_webp", pa.binary()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("dhash64", pa.string()),
        ("split", pa.string()),
        ("helper_caption", pa.string()),
        ("gap_bucket", pa.string()),
        ("trie_pillar", pa.string()),
        ("trie_leaf", pa.string()),
        ("domain", pa.string()),
        ("division", pa.string()),
        ("rig_3d_json", pa.string()),
    ])

    n_shards = 0
    for i in range(0, len(rows), rows_per_shard):
        chunk = rows[i : i + rows_per_shard]
        tbl = pa.Table.from_pylist(chunk, schema=schema)
        out_p = dst_dir / f"shard_{n_shards:05d}.parquet"
        tmp_p = dst_dir / f".shard_{n_shards:05d}.tmp.parquet"
        pq.write_table(tbl, tmp_p, compression="zstd")
        os.replace(tmp_p, out_p)
        print(f"  [{split_name}] wrote {out_p.name} ({len(chunk)} rows, {out_p.stat().st_size/(1024*1024):.1f} MB)", flush=True)
        n_shards += 1

    # Purge any obsolete trailing shard_XXXXX.parquet left over from a previously larger pack (per bmo 922cf41)
    for old_p in sorted(dst_dir.glob("shard_*.parquet")):
        try:
            old_idx = int(old_p.stem.split("_")[-1])
        except ValueError:
            continue
        if old_idx >= n_shards:
            old_p.unlink(missing_ok=True)
            print(f"  [{split_name}] removed stale trailing shard {old_p.name}", flush=True)

    meta = {
        "schema": "v21_3d_controlled_qwen_gaps_pack_v1",
        "split_name": split_name,
        "total_rows": len(rows),
        "n_shards": n_shards,
        "split_flag_policy": "advisory_all_training_pack",
        "license": "Apache-2.0 (Qwen/Qwen-Image-Edit-2511 + Neta-Lumina v1.0 open BGs) + MIT (BiRefNet_HR)",
    }
    (dst_dir / "_DONE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/workspace/runs/v21_3d_controlled_pose_gaps_v1")
    ap.add_argument("--split-name", default="v21_3d_controlled_qwen_gaps")
    ap.add_argument("--compose-anime-divB", action="store_true", help="Also run FP32 BiRefNet_HR open-floor compositing for anime rows")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src_root = Path(args.src_root)
    divA_dir = src_root / "divA_3d_controlled"
    meta_dir = src_root / "meta_3d"
    meta_files = sorted(meta_dir.glob("*.json")) if meta_dir.is_dir() else []
    open_bgs = _collect_clean_open_bgs() if args.compose_anime_divB else []
    print(f"[PACK 3D-GAPS] src={src_root} meta_files={len(meta_files)} open_bgs={len(open_bgs)}", flush=True)
    if args.dry_run:
        return 0
    assert meta_files, f"No meta_3d/*.json files found under {src_root}"

    biref = None
    tfm = None
    if args.compose_anime_divB and open_bgs:
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        print("[BIREFNET-HR] Loading ZhengPeng7/BiRefNet_HR (MIT, strict FP32)...", flush=True)
        biref = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_HR", trust_remote_code=True)
        biref.float().to("cuda").eval()
        tfm = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    rows: List[Dict[str, Any]] = []
    audit_tiles: List[Tuple[str, Image.Image]] = []
    by_div = {"divA_solidbg": 0, "divB_compbg": 0, "studio_photo": 0}
    by_bucket: Dict[str, int] = {}

    def _strip_studio_backdrop_clauses(prompt_txt: str) -> str:
        """Strip obsolete uniform-studio backdrop phrases for Div B composited rows (per bmo d2c8ea0)."""
        import re
        clauses = [c.strip() for c in re.split(r"(?<=[.!?])\s+|,\s+(?=(?:plain|solid|uniform|studio|clean|neutral)\b)", str(prompt_txt or "")) if c.strip()]
        kept = [
            c for c in clauses
            if not re.search(r"\b(solid|uniform|plain|neutral|clean)\b.{0,28}\b(backdrop|background|studio)\b|\bstudio backdrop\b", c, flags=re.IGNORECASE)
        ]
        return " ".join(kept).strip()

    t0 = time.monotonic()
    n_comp = 0
    for idx, mp in enumerate(meta_files):
        m = json.loads(mp.read_text(encoding="utf-8"))
        jid = m["job_id"]
        img_p = divA_dir / f"{jid}.webp"
        if not img_p.is_file():
            continue
        im_fg = Image.open(img_p).convert("RGB")
        w, h = im_fg.size
        webp_raw = img_p.read_bytes()
        dh = _dhash64(im_fg)
        val_flag = "val" if (idx % 100 == 0) else "train"
        style = str(m.get("style") or "anime")
        bucket = str(m.get("bucket") or "pose")
        orig_prompt = str(m.get("prompt") or "")
        rig_json = json.dumps({
            "camera": m.get("camera"),
            "joints_3d": m.get("joints_3d"),
            "joints_2d": m.get("joints_2d"),
            "generation_prompt": orig_prompt,
        })
        div_tag = "divA_solidbg" if style == "anime" else "studio_photo"
        cap_prefix = (
            f"[Division A: clean solid studio backdrop 3D-rig anime | {bucket}] "
            if style == "anime"
            else f"[Studio full-body 3D-rig photograph | {bucket}] "
        )
        rows.append({
            "sample_id": f"v21_3dg_{jid}",
            "source": "qwen_edit_2511_3d_rig",
            "source_id": jid,
            "source_url": "apache2:Qwen/Qwen-Image-Edit-2511",
            "license_tier": "apache2",
            "license_str": "Apache-2.0",
            "image_webp": webp_raw,
            "width": w,
            "height": h,
            "dhash64": dh,
            "split": val_flag,
            "helper_caption": (cap_prefix + orig_prompt)[:1900],
            "gap_bucket": bucket,
            "trie_pillar": "pose",
            "trie_leaf": bucket,
            "domain": style,
            "division": div_tag,
            "rig_3d_json": rig_json,
        })
        by_div[div_tag] += 1
        by_bucket[bucket] = by_bucket.get(bucket, 0) + 1
        if len(audit_tiles) < 24 and (idx % max(1, len(meta_files) // 16) == 0):
            audit_tiles.append((f"{bucket[:20]}:{style[0]}A", im_fg.copy()))

        # Division B open-floor compositing for anime subjects (skip floor-seated/reclining so cutouts never float on perspective BGs)
        if biref is not None and style == "anime" and bucket not in {"leg_reclining_lying", "leg_seated_floor_or_cross"}:
            x_in = tfm(im_fg).unsqueeze(0).to("cuda", dtype=torch.float32)
            with torch.inference_mode():
                preds = biref(x_in)[-1].sigmoid()[0, 0].clamp(0.0, 1.0).cpu().numpy()
            alpha_im = Image.fromarray((preds * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR)
            alpha_im = alpha_im.filter(ImageFilter.GaussianBlur(radius=0.6))
            bg_rec = open_bgs[n_comp % len(open_bgs)]
            im_bg = Image.open(bg_rec["path"]).convert("RGB")
            # Cover-crop BG to exact (w, h)
            bw, bh = im_bg.size
            scale = max(w / bw, h / bh)
            nw, nh = int(round(bw * scale)), int(round(bh * scale))
            im_bg_r = im_bg.resize((nw, nh), Image.LANCZOS)
            lx, ty = (nw - w) // 2, (nh - h) // 2
            im_bg_c = im_bg_r.crop((lx, ty, lx + w, ty + h))
            im_comp = Image.composite(im_fg, im_bg_c, alpha_im)
            webp_b = _encode_webp(im_comp, quality=92)
            fg_subject_only = _strip_studio_backdrop_clauses(orig_prompt)
            rig_json_b = json.dumps({
                "camera": m.get("camera"),
                "joints_3d": m.get("joints_3d"),
                "joints_2d": m.get("joints_2d"),
                "generation_prompt": orig_prompt,
                "bg_uid": bg_rec["bg_uid"],
                "bg_scene_id": bg_rec["scene_id"],
            })
            cap_b = (
                f"[Division B: composited open-floor scene ({bg_rec['scene_id']}) | {bucket}] "
                f"Background scene: {bg_rec['prompt']}. Subject & pose: {fg_subject_only}"
            )[:1900]
            rows.append({
                "sample_id": f"v21_3dgB_{jid}",
                "source": "qwen_edit_2511_3d_rig_divB",
                "source_id": f"{jid}__on__{bg_rec['bg_uid']}",
                "source_url": "apache2:Qwen/Qwen-Image-Edit-2511+MIT:BiRefNet_HR",
                "license_tier": "apache2",
                "license_str": "Apache-2.0+MIT",
                "image_webp": webp_b,
                "width": w,
                "height": h,
                "dhash64": _dhash64(im_comp),
                "split": val_flag,
                "helper_caption": cap_b,
                "gap_bucket": bucket,
                "trie_pillar": "pose",
                "trie_leaf": bucket,
                "domain": "anime",
                "division": "divB_compbg",
                "rig_3d_json": rig_json_b,
            })
            by_div["divB_compbg"] += 1
            by_bucket[bucket] = by_bucket.get(bucket, 0) + 1
            n_comp += 1
            if len(audit_tiles) < 24 and (n_comp % 45 == 1):
                audit_tiles.append((f"{bucket[:18]}:aB", im_comp.copy()))
            if n_comp % 100 == 0:
                print(f"  [BIREFNET-HR 3D-GAPS] {n_comp} anime Div B composed ({time.monotonic()-t0:.0f}s)", flush=True)

    if biref is not None:
        del biref
        gc.collect()
        torch.cuda.empty_cache()

    dst_dir = DST_ROOT / args.split_name
    meta = _write_parquet_shards(rows, dst_dir, args.split_name, rows_per_shard=1000)
    meta["by_division"] = by_div
    meta["by_bucket"] = dict(sorted(by_bucket.items()))
    (dst_dir / "_DONE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _save_audit_sheet(audit_tiles, dst_dir / "_audit_sheet_24.png")
    print("[PACK 3D-GAPS COMPLETE]", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
