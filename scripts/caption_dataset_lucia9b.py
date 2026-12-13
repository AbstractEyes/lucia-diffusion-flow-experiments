#!/usr/bin/env python3
"""
Resumable 3-Model Big-Girl `Lucia 9B` Apache Captioner (`mega-liminal` & `COCO-2017`)
=====================================================================================

Runs the verified 3-model photo-only combo chain:
  1. `SmilingWolf/wd-eva02-large-tagger-v3` (strict fp32, BGR, gender/count stripped)
  2. Base `Qwen/Qwen3.5-9B` (`disable_adapter()`, photo-only, zero draft leak) -> plain English
  3. Merged `AbstractPhil/qwen3.5-9b-think-symbolic-image` (Lucia 9B v1.2, Apache-2.0) -> full scene doc

Writes resumable JSONL chunks on fast local NVMe (`--local-out`) and mirrors sequentially to
the persistent RunPod Global Volume (`--volume-mirror`, e.g. `/workspace/datasets/...`) after
every chunk so zero progress is lost and no live file handles are held on the Global Volume.

Examples:
  # Smoke test (16 images from mega-liminal)
  python scripts/caption_dataset_lucia9b.py --dataset mega-liminal --smoke

  # Full mega-liminal (all ~1,026 clean deduplicated watermark-free images)
  python scripts/caption_dataset_lucia9b.py --dataset mega-liminal --vlm-batch-size 12 \
      --volume-mirror /workspace/datasets/mega_liminal_lucia9b/captions_lucia9b.jsonl

  # Resumable COCO-2017 chunked captioning
  python scripts/caption_dataset_lucia9b.py --dataset coco2017 --max-images 10000 --vlm-batch-size 16 \
      --volume-mirror /workspace/datasets/coco2017_lucia9b/captions_lucia9b.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from PIL import Image

from geofractal.model.unified_flow_dit.helped_caption_pipeline import MAX_HELPER_TAGS, WDTaggerV3BatchRunner
from lucia_flow_exp.buckets import assign_bucket
from lucia_flow_exp.caption_9b import (
    SharedWeightLucia9BWriter,
    build_tri_caption_record,
    load_mega_liminal_clean_rows,
    resize_long_side,
)


def _load_done_ids(jsonl_path: Path) -> Set[str]:
    done: Set[str] = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("id"):
                    done.add(str(rec["id"]))
            except json.JSONDecodeError:
                continue
    return done


def _mirror_to_volume(src: Path, dst: Optional[Path]) -> None:
    """Copy sequentially to RunPod object-backed Global Volume using copyfile (no utime/chmod/rename)."""
    if dst is None or not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _restore_from_volume(local_out: Path, vol_mirror: Optional[Path]) -> None:
    """Restore existing JSONL (or recovered .tmp from interrupted prior run) from Global Volume."""
    if local_out.exists() or vol_mirror is None:
        return
    candidates = [vol_mirror, vol_mirror.with_suffix(vol_mirror.suffix + ".tmp")]
    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            print(f"[RESUME] Restoring existing captions from {cand} -> {local_out}", flush=True)
            shutil.copyfile(cand, local_out)
            return


def _prepare_mega_liminal_items(
    *,
    repo_id: str,
    local_raw_dir: Path,
    drop_watermarks: bool,
    max_images: int,
) -> List[Dict[str, Any]]:
    from huggingface_hub import snapshot_download

    rows = load_mega_liminal_clean_rows(repo_id=repo_id, drop_watermarks=drop_watermarks, max_images=max_images)
    print(f"[MEGA-LIMINAL] Downloading dataset files into {local_raw_dir} ({len(rows)} clean unique rows)...", flush=True)
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_raw_dir))

    items: List[Dict[str, Any]] = []
    for r in rows:
        rel = str(r["file_name"])
        cand = local_raw_dir / "data" / rel
        if not cand.exists():
            cand = local_raw_dir / rel
        if not cand.exists():
            continue
        items.append(
            {
                "id": str(r.get("sha256") or rel),
                "file_name": rel,
                "image_path": str(cand),
                "class_name": str(r.get("class") or ""),
                "existing_caption": str(r.get("text") or ""),
                "width": int(r.get("width") or 0),
                "height": int(r.get("height") or 0),
                "extra": {
                    "sha256": str(r.get("sha256") or ""),
                    "medium": str(r.get("medium") or ""),
                    "also_in": r.get("also_in") or [],
                },
            }
        )
    return items


def _prepare_coco_items(
    *,
    split: str,
    min_side: int,
    max_images: int,
    start_index: int,
) -> Tuple[List[Dict[str, Any]], Any]:
    from datasets import load_dataset

    print(f"[COCO-2017] Loading detection-datasets/coco split={split!r}...", flush=True)
    ds = load_dataset("detection-datasets/coco", split=split)
    n_total = len(ds)
    end_idx = n_total if max_images <= 0 else min(n_total, start_index + max_images)
    items: List[Dict[str, Any]] = []
    for idx in range(start_index, end_idx):
        row = ds[idx]
        w = int(row.get("width") or row["image"].width)
        h = int(row.get("height") or row["image"].height)
        if min(w, h) < min_side:
            continue
        img_id = str(row.get("image_id", idx))
        items.append(
            {
                "id": f"coco_{split}_{img_id}",
                "file_name": f"{split}/{img_id}.jpg",
                "ds_index": idx,
                "class_name": "coco",
                "existing_caption": "",
                "width": w,
                "height": h,
                "extra": {"coco_image_id": img_id, "coco_split": split},
            }
        )
    return items, ds


def _load_pil_for_item(item: Dict[str, Any], ds: Any = None) -> Image.Image:
    if "image_path" in item:
        with Image.open(item["image_path"]) as im:
            return im.convert("RGB")
    row = ds[int(item["ds_index"])]
    return row["image"].convert("RGB")


def _push_captions_dataset(jsonl_path: Path, repo_id: str, dataset_kind: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    if dataset_kind == "coco2017":
        license_yaml = "license: cc-by-nc-sa-4.0"
        source_note = "Derived from COCO-2017 (`detection-datasets/coco`); non-commercial share-alike."
    else:
        license_yaml = "license: other\nlicense_name: non-commercial-research"
        source_note = "Derived from `AbstractPhil/mega-liminal` (web-collected images); research and non-commercial use only."

    n_rows = sum(1 for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    card = (
        f"---\n{license_yaml}\ntags:\n- lucia-9b\n- scene-captions\n- text-to-image\n---\n\n"
        f"# Lucia 9B Apache Tri-Stream Captions (`{dataset_kind}`)\n\n"
        f"{n_rows} structured multi-view annotations generated with the 3-model photo-only pipeline:\n"
        f"1. `SmilingWolf/wd-eva02-large-tagger-v3` (tags)\n"
        f"2. Base `Qwen/Qwen3.5-9B` (plain English)\n"
        f"3. `AbstractPhil/qwen3.5-9b-think-symbolic-image` (Lucia 9B v1.2 structured scene document)\n\n"
        f"{source_note}\n"
    )
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Update dataset card",
    )
    api.upload_file(
        path_or_fileobj=str(jsonl_path),
        path_in_repo=jsonl_path.name,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload {jsonl_path.name} ({n_rows} rows)",
    )
    print(f"[HF-PUSH] Uploaded {n_rows} rows -> https://huggingface.co/datasets/{repo_id}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable 3-model Lucia 9B Apache captioner (mega-liminal & COCO-2017).")
    ap.add_argument("--dataset", choices=("mega-liminal", "coco2017"), default="mega-liminal")
    ap.add_argument("--mega-repo", default="AbstractPhil/mega-liminal")
    ap.add_argument("--coco-split", default="train")
    ap.add_argument("--coco-min-side", type=int, default=448)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--keep-watermarks", action="store_true")
    ap.add_argument("--writer", default="lucia_9b_v12", choices=("lucia_9b_v12", "lucia_4b_v12", "lucia_2b_v12"))
    ap.add_argument("--depth", default="medium", choices=("quick", "medium", "deep"))
    ap.add_argument("--max-long-side", type=int, default=1024)
    ap.add_argument("--vlm-batch-size", type=int, default=12)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--local-raw-dir", default="/content/mega_liminal_raw")
    ap.add_argument("--local-out", default="/content/cache/captions_lucia9b.jsonl")
    ap.add_argument("--volume-mirror", default="")
    ap.add_argument("--push-hf-dataset", default="")
    ap.add_argument("--hf-private", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Fast 16-image end-to-end verification run.")
    args = ap.parse_args()

    if args.smoke:
        args.max_images = 16
        args.chunk_size = 16
        args.vlm_batch_size = min(args.vlm_batch_size, 8)
        print("[SMOKE] Running 16-image Lucia 9B captioning smoke test.", flush=True)

    local_out = Path(args.local_out)
    local_out.parent.mkdir(parents=True, exist_ok=True)
    vol_mirror = Path(args.volume_mirror) if args.volume_mirror else None

    # Restore existing progress (or interrupted .tmp) from Global Volume if local file does not exist yet
    _restore_from_volume(local_out, vol_mirror)

    done_ids = _load_done_ids(local_out)
    print(f"[RESUME] Found {len(done_ids)} already-captioned rows in {local_out}", flush=True)

    ds_obj = None
    if args.dataset == "mega-liminal":
        all_items = _prepare_mega_liminal_items(
            repo_id=args.mega_repo,
            local_raw_dir=Path(args.local_raw_dir),
            drop_watermarks=not args.keep_watermarks,
            max_images=args.max_images,
        )
    else:
        all_items, ds_obj = _prepare_coco_items(
            split=args.coco_split,
            min_side=args.coco_min_side,
            max_images=args.max_images,
            start_index=args.start_index,
        )

    pending = [it for it in all_items if str(it["id"]) not in done_ids]
    print(f"[PLAN] Total items={len(all_items)} | already_done={len(all_items) - len(pending)} | pending={len(pending)}", flush=True)
    if not pending:
        print("[DONE] All requested items are already captioned!", flush=True)
        _mirror_to_volume(local_out, vol_mirror)
        if args.push_hf_dataset:
            _push_captions_dataset(local_out, args.push_hf_dataset, args.dataset, private=args.hf_private)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()

    # Pass 1: WD-EVA02-large v3 tags across ALL pending images (fast fp32 ViT, ~1.5 GB VRAM)
    print(f"\n=== PASS 1: WD-EVA02-large v3 tagging ({len(pending)} images) ===", flush=True)
    tagger = WDTaggerV3BatchRunner(device=dev)
    all_tags: List[str] = []
    for s0 in range(0, len(pending), args.chunk_size):
        chunk_items = pending[s0 : s0 + args.chunk_size]
        ims = [resize_long_side(_load_pil_for_item(it, ds_obj), max_long_side=args.max_long_side) for it in chunk_items]
        for it, im in zip(chunk_items, ims):
            if it["width"] <= 0 or it["height"] <= 0:
                it["width"], it["height"] = im.size
        all_tags.extend(tagger.tag_images_batch(ims, batch_size=64, max_tags=MAX_HELPER_TAGS))
        print(f"  [PASS1:WD-V3] {min(len(pending), s0 + len(chunk_items))}/{len(pending)} tagged", flush=True)
    tagger.unload()

    # Pass 2 (base Qwen3.5-9B, adapter disabled) -> Pass 3 (merged Lucia 9B v1.2)
    print(f"\n=== PASS 2: Base {args.writer} plain-English captions ({len(pending)} images) ===", flush=True)
    writer = SharedWeightLucia9BWriter(writer_key=args.writer, device=dev)
    all_plain: List[str] = []
    for s0 in range(0, len(pending), args.chunk_size):
        chunk_items = pending[s0 : s0 + args.chunk_size]
        ims = [resize_long_side(_load_pil_for_item(it, ds_obj), max_long_side=args.max_long_side) for it in chunk_items]
        all_plain.extend(
            writer.generate_plain_captions_batch(
                ims, preset="detailed", max_new_tokens=160, batch_size=args.vlm_batch_size
            )
        )

    print(f"\n=== PASS 3: Merged {args.writer} structured scene documents ({len(pending)} images) ===", flush=True)
    writer.merge_for_lucia()
    written = 0
    well_formed = 0
    for s0 in range(0, len(pending), args.chunk_size):
        s1 = min(len(pending), s0 + args.chunk_size)
        chunk_items = pending[s0:s1]
        ims = [resize_long_side(_load_pil_for_item(it, ds_obj), max_long_side=args.max_long_side) for it in chunk_items]
        docs = writer.generate_lucia_docs_batch(
            ims,
            all_plain[s0:s1],
            all_tags[s0:s1],
            depth=args.depth,
            full=True,
            max_new_tokens=384,
            batch_size=args.vlm_batch_size,
        )
        with open(local_out, "a", encoding="utf-8") as fh:
            for it, ht, pe, doc in zip(chunk_items, all_tags[s0:s1], all_plain[s0:s1], docs):
                b = assign_bucket(it["width"], it["height"])
                rec = build_tri_caption_record(
                    item_id=it["id"],
                    file_name=it["file_name"],
                    width=it["width"],
                    height=it["height"],
                    bucket_name=b.name,
                    existing_caption=it["existing_caption"],
                    helper_tags=ht,
                    plain_english_9b=pe,
                    doc=doc,
                    writer_key=args.writer,
                    class_name=it["class_name"],
                    extra=it.get("extra"),
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                well_formed += int(bool(doc.is_well_formed))
        _mirror_to_volume(local_out, vol_mirror)
        el = time.perf_counter() - t_start
        print(
            f"  [CHECKPOINT] {written}/{len(pending)} written & mirrored | "
            f"well_formed={well_formed}/{written} ({100.0*well_formed/max(written,1):.1f}%) | total {el:.0f}s",
            flush=True,
        )

    writer.unload()
    gc.collect()
    total_el = time.perf_counter() - t_start
    print(
        f"\n[COMPLETE] Captioned {written} images in {total_el:.1f}s "
        f"({written/max(total_el,1e-6):.2f} img/s) | well_formed={well_formed}/{written} "
        f"-> {local_out}" + (f" (mirrored -> {vol_mirror})" if vol_mirror else ""),
        flush=True,
    )

    if args.push_hf_dataset and not args.smoke:
        _push_captions_dataset(local_out, args.push_hf_dataset, args.dataset, private=args.hf_private)


if __name__ == "__main__":
    main()
