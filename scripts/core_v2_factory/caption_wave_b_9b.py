#!/usr/bin/env python3
"""Core v2 Wave B Multi-GPU 3-Model Lucia v1.2 9B Captioning Worker (~6,274 img/hr on 4x A40 / 4x A6000).

Processes packed WebP Parquet shards under `/workspace/datasets/commercial_highres_v2/<dataset>/`
using our proven 3-model photo-only pipeline (`WD-EVA02-v3` + `Qwen3.5-9B` + `Lucia 9B v1.2`),
checkpointing EVERY SINGLE SHARD (`~2,000` images = every ~15 min) directly to `/workspace`
so Community GPU runs have near-zero preemption loss!

Hard Vision + Text Safety Firewall (runs BEFORE Pass 2/3):
  - Pass 1 (WD-EVA02-v3): tags every image and immediately rejects any sample hitting `WD14_VISION_BLOCK_TAGS`.
  - Pass 2 (Base Qwen3.5-9B via `disable_adapter()`): writes rich grounded English description +
    immediately rejects any sample hitting `SAFETY_TEXT_BLOCK_RE`.
  - Pass 3 (Fused-GEMM merged `Lucia 9B v1.2` LoRA): writes structured 5-facet Pentachoron SceneDocs
    (`depth="medium"`, `full=True`, `max_new_tokens=384`), unmerging cleanly after each shard (<0.5s)
    so the next shard runs Pass 2 without reloading base weights!
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import gc
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import torch
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from wave_b_specs import (
    ANIME_BOORU_DATASETS,
    PURE_COMMERCIAL_TIERS,
    WAVE_B_SPECS,
    WAVE_D_TEXT_DATASETS,
    format_booru_then_english_prompt,
    is_anime_booru_target,
    text_has_anime_vision_defect,
    text_has_safety_block,
    wd14_tags_have_anime_sheet_block,
    wd14_tags_have_safety_block,
)
from multilingual_ocr_gate import (
    MultilingualOCRBatchRunner,
    empty_ocr_record,
    ensure_multilingual_ocr_grounding,
    format_ocr_helper_context,
)
from wave_d_text_prompts import normalize_ocr_text

EXTRACTION_REPO = "AbstractPhil/qwen-thinking-images"
V2_HF_PREFIX = "extractions/commercial_highres_v2"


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


def _mirror_verified(local_p: Path, remote_p: Path) -> None:
    remote_p.parent.mkdir(parents=True, exist_ok=True)
    lsz = local_p.stat().st_size
    lsha = _sha256_file(local_p)
    shutil.copyfile(local_p, remote_p)
    assert remote_p.stat().st_size == lsz, f"Size mismatch {remote_p}"
    assert _sha256_file(remote_p) == lsha, f"SHA-256 mismatch {remote_p}"


def discover_pending_shards(
    volume_v2_dir: Path,
    datasets: Optional[Sequence[str]] = None,
) -> List[Tuple[str, Path]]:
    """Return sorted `(dataset, parquet_path)` list for all Wave B shards lacking `caption_shards/<stem>.jsonl`."""
    want = list(datasets) if datasets else sorted(WAVE_B_SPECS.keys())
    pending: List[Tuple[str, Path]] = []
    for ds in want:
        ds_dir = volume_v2_dir / ds
        if not ds_dir.is_dir():
            continue
        is_edit = bool(WAVE_B_SPECS.get(ds, {}).get("is_edit_pair", False))
        pat = "pairs_*.parquet" if is_edit else "shard_*.parquet"
        cap_dir = ds_dir / "caption_shards"
        for pq_p in sorted(ds_dir.glob(pat)):
            done_jsonl = cap_dir / f"{pq_p.stem}.jsonl"
            if not done_jsonl.is_file():
                pending.append((ds, pq_p))
    return pending


def _load_items_from_parquet(ds: str, local_pq: Path, is_edit: bool) -> List[Dict[str, Any]]:
    tbl = pq.read_table(local_pq)
    names = set(tbl.schema.names)
    items: List[Dict[str, Any]] = []
    if is_edit:
        for i in range(tbl.num_rows):
            split = str(tbl["split"][i].as_py() or "train")
            tier = str(tbl["license_tier"][i].as_py() or "mit")
            lic = str(tbl["license"][i].as_py() or "MIT")
            src_name = str(tbl["source"][i].as_py() or ds)
            pid = str(tbl["pair_id"][i].as_py() or f"{ds}_{i}")
            instr = str(tbl["instruction"][i].as_py() or "") if "instruction" in names else ""
            edit_task = str(tbl["task"][i].as_py() or "") if "task" in names else ""
            diff_geom: Dict[str, Any] = {}
            if "edit_diff_geometry_json" in names:
                raw_dg = tbl["edit_diff_geometry_json"][i].as_py()
                if raw_dg:
                    try:
                        diff_geom = json.loads(str(raw_dg))
                    except Exception:
                        diff_geom = {}
            # Both src and dst enter the T2I caption corpus (1-to-1 with corpus.py index_volume_webp_parquets!)
            items.append({
                "sample_id": str(tbl["src_sample_id"][i].as_py()),
                "dataset": ds,
                "source": src_name,
                "source_id": f"{pid}-src",
                "pair_id": pid,
                "pair_role": "src",
                "edit_task": edit_task,
                "edit_instruction": instr,
                "edit_diff_geometry": diff_geom,
                "split": split,
                "license_tier": tier,
                "license": lic,
                "width": int(tbl["src_width"][i].as_py() or 1024),
                "height": int(tbl["src_height"][i].as_py() or 1024),
                "webp": tbl["src_image_webp"][i].as_py(),
            })
            items.append({
                "sample_id": str(tbl["dst_sample_id"][i].as_py()),
                "dataset": ds,
                "source": src_name,
                "source_id": f"{pid}-dst",
                "pair_id": pid,
                "pair_role": "dst",
                "edit_task": edit_task,
                "edit_instruction": instr,
                "edit_diff_geometry": diff_geom,
                "split": split,
                "license_tier": tier,
                "license": lic,
                "width": int(tbl["width"][i].as_py() or 1024),
                "height": int(tbl["height"][i].as_py() or 1024),
                "webp": tbl["dst_image_webp"][i].as_py(),
            })
    else:
        has_rtxt = "rendered_text" in names
        img_col = "image_webp" if "image_webp" in names else ("webp_bytes" if "webp_bytes" in names else "image_bytes")
        spec_d = WAVE_B_SPECS.get(ds, {})
        def_tier = str(spec_d.get("license_tier") or "apache_2_0")
        def_lic = str(spec_d.get("license") or "Apache-2.0")
        for i in range(tbl.num_rows):
            items.append({
                "sample_id": str(tbl["sample_id"][i].as_py()),
                "dataset": ds,
                "source": str(tbl["source"][i].as_py() or ds) if "source" in names else ds,
                "source_id": str(tbl["source_id"][i].as_py() or "") if "source_id" in names else "",
                "split": str(tbl["split"][i].as_py() or "train") if "split" in names else "train",
                "license_tier": str(tbl["license_tier"][i].as_py() or def_tier) if "license_tier" in names else def_tier,
                "license": str(tbl["license"][i].as_py() or def_lic) if "license" in names else def_lic,
                "width": int(tbl["width"][i].as_py() or 1024) if "width" in names else 1024,
                "height": int(tbl["height"][i].as_py() or 1024) if "height" in names else 1024,
                "rendered_text": str(tbl["rendered_text"][i].as_py() or "").strip() if has_rtxt else "",
                "webp": tbl[img_col][i].as_py(),
            })
    return items


def _ensure_verbatim_rendered_text(
    prompt_txt: str,
    caption_txt: str,
    raw_doc: str,
    rendered_text: str,
) -> Tuple[str, str, str]:
    """Guarantee verified rendered text appears verbatim inside prompt, caption, and Lucia SceneDoc."""
    rt = " ".join(str(rendered_text or "").strip().split())
    if not rt:
        return prompt_txt, caption_txt, raw_doc
    rt_norm = normalize_ocr_text(rt)
    if not rt_norm:
        return prompt_txt, caption_txt, raw_doc

    def _append_if_missing(s: str) -> str:
        s_clean = s.strip()
        if rt_norm in normalize_ocr_text(s_clean):
            return s_clean
        sep = "" if (not s_clean or s_clean.endswith((".", "!", "?"))) else "."
        return f"{s_clean}{sep} The visible text clearly reads \"{rt}\".".strip()

    out_prompt = _append_if_missing(prompt_txt)
    out_caption = _append_if_missing(caption_txt)
    out_doc = raw_doc.strip()
    if out_doc and (rt_norm not in normalize_ocr_text(out_doc)):
        lines = out_doc.splitlines()
        patched = False
        for idx, ln in enumerate(lines):
            if ln.strip().lower().startswith("check:"):
                lines[idx] = f"{ln.rstrip()} ; exact legible text \"{rt}\""
                patched = True
                break
        if not patched:
            lines.append(f"check: exact legible text \"{rt}\"")
        out_doc = "\n".join(lines)
    return out_prompt, out_caption, out_doc


def _caption_worker(args: argparse.Namespace) -> int:
    from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
        MAX_HELPER_TAGS,
        WDTaggerV3BatchRunner,
        build_describing_scene_text,
        clean_one_line,
        merge_helper_tags,
    )
    from lucia_flow_exp.caption_9b import SharedWeightLucia9BWriter, resize_long_side

    vol_dir = Path(args.volume_v2_dir)
    work_dir = Path(args.work_dir) / f"w{args.rank:02d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    want_ds = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None

    all_pending = discover_pending_shards(vol_dir, datasets=want_ds)
    my_shards = [x for i, x in enumerate(all_pending) if i % max(1, int(args.world)) == int(args.rank)]
    print(f"[CAP-V2 r{args.rank}/{args.world}] Pending shards: {len(my_shards)}/{len(all_pending)}", flush=True)
    if not my_shards:
        return 0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bs = int(args.batch_size)
    wd_bs = int(args.wd_batch_size)

    # Serialize 18GB checkpoint host-RAM materialization across multi-GPU workers via local /tmp flock
    lock_path = Path(args.work_dir) / "_model_load.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            # Load WD-EVA02-v3 (offloaded to CPU between shards so Qwen3.5-9B gets maximum KV-cache VRAM!)
            wd = WDTaggerV3BatchRunner(device=torch.device("cpu"))
            writer = SharedWeightLucia9BWriter("lucia_9b_v12", device=device)
            gc.collect()
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    t_global = time.monotonic()
    total_done = 0
    ocr_runner = MultilingualOCRBatchRunner(num_workers=2, intra_threads=2)
    print(f"[CAP-V2 r{args.rank}/{args.world}] Multilingual OCR ready: available={ocr_runner.available} backend={ocr_runner.backend}", flush=True)
    from concurrent.futures import ThreadPoolExecutor as _BgExec
    ocr_bg = _BgExec(max_workers=1)

    try:
      for sh_idx, (ds, rem_pq) in enumerate(my_shards):
        t_sh = time.monotonic()
        is_edit = bool(WAVE_B_SPECS.get(ds, {}).get("is_edit_pair", False))
        local_pq = work_dir / f"{ds}_{rem_pq.name}"
        shutil.copyfile(rem_pq, local_pq)
        items = _load_items_from_parquet(ds, local_pq, is_edit=is_edit)
        local_pq.unlink(missing_ok=True)
        if not items:
            continue

        # Decode images once per shard (bounded <= 1024px long side for VLM)
        imgs_all: List[Image.Image] = []
        for it in items:
            with Image.open(io.BytesIO(it["webp"])) as im0:
                im0.load()
                imgs_all.append(resize_long_side(im0.convert("RGB"), max_long_side=1024))
            it["webp"] = None  # free compressed bytes immediately

        # --- PASS 1: WD-EVA02-v3 Vision Tagging & Hard Age-23+/SFW Vision Gate ---
        wd.device = device
        wd.model.to(device)
        tags_all = wd.tag_images_batch(imgs_all, batch_size=wd_bs, max_tags=MAX_HELPER_TAGS)
        wd.model.to("cpu")
        wd.device = torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        is_anime_ds = ds in ANIME_BOORU_DATASETS
        pass1_reject: List[Optional[str]] = []
        surviving_idx: List[int] = []
        for i, tg in enumerate(tags_all):
            hit = wd14_tags_have_safety_block(tg)
            if hit is not None:
                pass1_reject.append(f"wd14_vision_safety:{hit}")
                continue
            if is_anime_ds:
                sh_hit = wd14_tags_have_anime_sheet_block(tg, dataset=ds)
                if sh_hit is not None:
                    pass1_reject.append(f"wd14_anime_sheet:{sh_hit}")
                    continue
            pass1_reject.append(None)
            surviving_idx.append(i)

        # --- PASS 1.5 (CPU async) + PASS 2 (GPU): Overlap Multilingual OCR with Base Qwen3.5-9B ---
        p2_imgs = [imgs_all[i] for i in surviving_idx]
        run_ocr_here = bool(ocr_runner.available and p2_imgs and ds not in WAVE_D_TEXT_DATASETS)
        ocr_fut = ocr_bg.submit(ocr_runner.read_batch, p2_imgs) if run_ocr_here else None
        p2_caps = (
            writer.generate_plain_captions_batch(p2_imgs, preset="detailed", max_new_tokens=160, batch_size=bs)
            if p2_imgs
            else []
        )
        ocr_list = ocr_fut.result() if ocr_fut is not None else [empty_ocr_record() for _ in p2_imgs]
        ocr_map: Dict[int, Dict[str, Any]] = {idx_orig: rec for idx_orig, rec in zip(surviving_idx, ocr_list)}

        plain_map: Dict[int, str] = {}
        pass2_survivors: List[int] = []
        for idx_orig, pc in zip(surviving_idx, p2_caps):
            plain_map[idx_orig] = pc
            if text_has_safety_block(pc):
                pass1_reject[idx_orig] = "pass2_qwen_vision_safety"
            elif is_anime_ds and (def_hit := text_has_anime_vision_defect(pc)) is not None:
                pass1_reject[idx_orig] = f"pass2_anime_defect:{def_hit}"
            else:
                pass2_survivors.append(idx_orig)

        # --- PASS 3: Fused-GEMM Merged Lucia 9B v1.2 Structured 5-Facet SceneDocs ---
        docs_map: Dict[int, Any] = {}
        if pass2_survivors:
            # Merge LoRA in-place for fast fused-GEMM Pass 3, then unmerge cleanly for next shard!
            if hasattr(writer.model, "merge_adapter"):
                writer.model.merge_adapter()
                writer._merged = True
            p3_imgs = [imgs_all[i] for i in pass2_survivors]
            p3_caps = []
            for i in pass2_survivors:
                hint = format_ocr_helper_context(ocr_map.get(i))
                p3_caps.append(f"{plain_map[i]} {hint}".strip() if hint else plain_map[i])
            p3_tags = [tags_all[i] for i in pass2_survivors]
            docs = writer.generate_lucia_docs_batch(
                p3_imgs,
                p3_caps,
                p3_tags,
                depth="medium",
                full=True,
                max_new_tokens=384,
                batch_size=bs,
            )
            for idx_orig, doc in zip(pass2_survivors, docs):
                docs_map[idx_orig] = doc
            if hasattr(writer.model, "unmerge_adapter"):
                writer.model.unmerge_adapter()
                writer._merged = False

        del imgs_all, p2_imgs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Emit canonical rows.jsonl matching corpus.py schema!
        local_out = work_dir / f"{ds}_{rem_pq.stem}.jsonl"
        n_kept = 0
        n_p3 = 0
        n_wf = 0
        n_ocr_nonlatin = 0
        rej_counts = collections.Counter()
        up_repo = str(WAVE_B_SPECS.get(ds, {}).get("repo") or "")
        with local_out.open("w", encoding="utf-8") as fh:
            for i, it in enumerate(items):
                tier = str(it["license_tier"])
                assert tier in PURE_COMMERCIAL_TIERS, f"Illegal tier {tier!r}"
                why = pass1_reject[i]
                tg = tags_all[i]
                pc = plain_map.get(i, "")
                doc = docs_map.get(i)
                ocr_rec = ocr_map.get(i) or empty_ocr_record()
                meta_d: Dict[str, Any] = {
                    "width": it["width"],
                    "height": it["height"],
                    "shard": rem_pq.name,
                    "upstream_repo": up_repo,
                }
                if ocr_rec.get("ocr_lines"):
                    meta_d["ocr_text"] = ocr_rec["ocr_text"]
                    meta_d["ocr_scripts"] = ocr_rec["ocr_scripts"]
                    meta_d["has_non_latin_text"] = bool(ocr_rec["has_non_latin_text"])
                    meta_d["ocr_boxes"] = ocr_rec["ocr_boxes"]
                if is_edit:
                    meta_d["pair_id"] = it["pair_id"]
                    meta_d["pair_role"] = "source" if it["pair_role"] == "src" else "edited"
                    meta_d["edit_instruction"] = it["edit_instruction"]
                    meta_d["edit_task"] = it.get("edit_task", "")
                    if it.get("edit_diff_geometry"):
                        meta_d["edit_diff_geometry"] = it["edit_diff_geometry"]
                img_spec: Dict[str, Any] = {
                    "kind": "volume_webp_parquet",
                    "volume_path": str(vol_dir / ds),
                    "shard": rem_pq.name,
                    "upstream_repo": up_repo,
                    "source_id": it["source_id"],
                }
                if why is None and doc is not None:
                    n_p3 += 1
                    raw_doc = (doc.raw_text or "").strip()
                    desc_txt = build_describing_scene_text(doc, fallback=pc)
                    w_map = dict(doc.wordings or {})
                    plain_prompt_txt = clean_one_line(w_map.get("prompt") or doc.caption or pc)
                    caption_txt = clean_one_line(w_map.get("caption") or doc.caption or pc)
                    doc_tags = clean_one_line(w_map.get("tags") or "")
                    comb_tags = ", ".join(merge_helper_tags(doc_tags, [t.strip() for t in tg.split(",") if t.strip()]))

                    # Anime Booru-First + Plain-English-Second contract:
                    # wordings["prompt"]  = "<canonical ordered booru tags>. <plain English>" (75% primary stream)
                    # wordings["caption"] = "<plain English>"                                 (25% plain-English stream)
                    # wordings["tags"]    = "<canonical ordered booru tags>"
                    anime_row = is_anime_booru_target(ds, tg, f"{plain_prompt_txt} {caption_txt}")
                    if anime_row:
                        prompt_txt, ordered_booru = format_booru_then_english_prompt(
                            wd_tags_raw=tg,
                            doc_tags=doc_tags,
                            plain_english=plain_prompt_txt or caption_txt,
                        )
                        final_tags = ordered_booru or comb_tags or tg
                        meta_d["prompt_format"] = "booru_then_english"
                    else:
                        prompt_txt = plain_prompt_txt
                        final_tags = comb_tags or tg
                        meta_d["prompt_format"] = "plain_english"

                    rtxt_gt = str(it.get("rendered_text") or "").strip()
                    if ds in WAVE_D_TEXT_DATASETS and rtxt_gt:
                        prompt_txt, caption_txt, raw_doc = _ensure_verbatim_rendered_text(
                            prompt_txt, caption_txt, raw_doc, rtxt_gt
                        )
                        meta_d["rendered_text"] = rtxt_gt
                        meta_d["prompt_format"] = "rendered_text_verbatim"
                    elif ocr_rec.get("ocr_lines"):
                        prompt_txt, caption_txt, raw_doc = ensure_multilingual_ocr_grounding(
                            prompt_txt, caption_txt, raw_doc, ocr_rec
                        )
                        if ocr_rec.get("has_non_latin_text"):
                            n_ocr_nonlatin += 1
                            extra_script_tags = ["visible_text_ocr", "has_non_latin_text"] + [
                                f"script:{sc}" for sc in ocr_rec.get("ocr_scripts", [])
                            ]
                            final_tags = ", ".join(merge_helper_tags(final_tags, extra_script_tags))

                    if not doc.is_well_formed:
                        why = "malformed_lucia_doc"
                    elif text_has_safety_block(f"{prompt_txt} {caption_txt} {raw_doc}"):
                        why = "pass3_lucia_safety"
                    elif anime_row and (def_hit := text_has_anime_vision_defect(f"{plain_prompt_txt} {caption_txt} {raw_doc}")) is not None:
                        why = f"pass3_anime_defect:{def_hit}"
                    else:
                        n_kept += 1
                        n_wf += 1
                    row = {
                        "sample_id": it["sample_id"],
                        "dataset": ds,
                        "source": it["source"],
                        "source_id": it["source_id"],
                        "split": it["split"],
                        "license_tier": tier,
                        "license": it["license"],
                        "depth": "medium",
                        "text": raw_doc or desc_txt,
                        "thoughts": [{"kind": th.step, "text": th.text} for th in (doc.thoughts or [])],
                        "wordings": {
                            **w_map,
                            "prompt": prompt_txt or caption_txt,
                            "caption": caption_txt or plain_prompt_txt,
                            "tags": final_tags,
                        },
                        "questions": [],
                        "scores": {"full_ok": bool(doc.is_well_formed), "n_sections": len(doc.sections())},
                        "rejected": why,
                        "pass1_qwen_text": pc,
                        "wd_tags": final_tags,
                        "ocr_text": ocr_rec.get("ocr_text", ""),
                        "ocr_scripts": ocr_rec.get("ocr_scripts", []),
                        "has_non_latin_text": bool(ocr_rec.get("has_non_latin_text", False)),
                        "image": {"width": it["width"], "height": it["height"]},
                        "image_spec": img_spec,
                        "metadata": meta_d,
                    }
                    if is_edit:
                        row["pair_id"] = it["pair_id"]
                        row["pair_role"] = it["pair_role"]
                        row["edit_instruction"] = it["edit_instruction"]
                else:
                    why = why or "missing_doc"
                    row = {
                        "sample_id": it["sample_id"],
                        "dataset": ds,
                        "source": it["source"],
                        "source_id": it["source_id"],
                        "split": it["split"],
                        "license_tier": tier,
                        "license": it["license"],
                        "depth": "medium",
                        "text": "",
                        "thoughts": [],
                        "wordings": {},
                        "questions": [],
                        "scores": {"full_ok": False},
                        "rejected": why,
                        "pass1_qwen_text": pc,
                        "wd_tags": tg,
                        "ocr_text": ocr_rec.get("ocr_text", ""),
                        "ocr_scripts": ocr_rec.get("ocr_scripts", []),
                        "has_non_latin_text": bool(ocr_rec.get("has_non_latin_text", False)),
                        "image": {"width": it["width"], "height": it["height"]},
                        "image_spec": img_spec,
                        "metadata": meta_d,
                    }
                if why is not None:
                    rej_counts[why] += 1
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        rem_out = vol_dir / ds / "caption_shards" / f"{rem_pq.stem}.jsonl"
        _mirror_verified(local_out, rem_out)
        local_out.unlink(missing_ok=True)
        total_done += len(items)
        dt_sh = time.monotonic() - t_sh
        rate_hr = len(items) / max(dt_sh, 1e-3) * 3600.0
        print(
            f"[CAP-V2 r{args.rank} {sh_idx+1}/{len(my_shards)}] {ds}/{rem_pq.name}: "
            f"{len(items):,} imgs | kept={n_kept:,} ({100.0*n_kept/max(1,len(items)):.1f}%) | "
            f"wf_p3={n_wf:,}/{n_p3:,} ({100.0*n_wf/max(1,n_p3):.1f}%) | nonlatin_ocr={n_ocr_nonlatin:,} | "
            f"{dt_sh:.1f}s ({rate_hr:.0f} img/hr/GPU) | rej={dict(rej_counts)}",
            flush=True,
        )
    finally:
        ocr_bg.shutdown(wait=False)
        ocr_runner.shutdown()

    dt_tot = time.monotonic() - t_global
    print(f"[CAP-V2 r{args.rank} COMPLETE] {total_done:,} imgs in {dt_tot/60:.1f} min ({total_done/max(dt_tot,1)*3600:.0f} img/hr/GPU)", flush=True)
    return 0


def merge_and_upload_completed_datasets(
    volume_v2_dir: Path,
    *,
    datasets: Optional[Sequence[str]] = None,
    upload_hf: bool = True,
) -> Dict[str, Any]:
    """Merge completed `caption_shards/*.jsonl` -> `<ds>/rows.jsonl` and upload atomically to HF."""
    from huggingface_hub import HfApi

    tok = _hf_token()
    api = HfApi(token=tok) if (upload_hf and tok) else None
    want = list(datasets) if datasets else sorted(WAVE_B_SPECS.keys())
    summary: Dict[str, Any] = {}

    for ds in want:
        ds_dir = volume_v2_dir / ds
        has_done = (ds_dir / "_DONE.json").is_file() or bool(list(ds_dir.glob("_receipt_*.json")))
        if not has_done:
            continue
        is_edit = bool(WAVE_B_SPECS.get(ds, {}).get("is_edit_pair", False))
        pat = "pairs_*.parquet" if is_edit else "shard_*.parquet"
        expected = sorted(ds_dir.glob(pat))
        if not expected:
            continue
        cap_dir = ds_dir / "caption_shards"
        cap_files = [cap_dir / f"{p.stem}.jsonl" for p in expected]
        if not all(cf.is_file() for cf in cap_files):
            done_n = sum(1 for cf in cap_files if cf.is_file())
            print(f"[MERGE PENDING] {ds}: {done_n}/{len(cap_files)} shards captioned", flush=True)
            summary[ds] = {"status": "partial", "shards_done": done_n, "shards_total": len(cap_files)}
            continue

        tmp_merged = Path("/tmp") / f"merge_{ds}_rows.jsonl"
        tot, kept = 0, 0
        seen: set[str] = set()
        with tmp_merged.open("w", encoding="utf-8") as out_fh:
            for cf in cap_files:
                with cf.open("r", encoding="utf-8") as in_fh:
                    for ln in in_fh:
                        s = ln.strip()
                        if not s:
                            continue
                        obj = json.loads(s)
                        sid = str(obj.get("sample_id") or "")
                        if not sid or sid in seen:
                            continue
                        seen.add(sid)
                        tot += 1
                        if obj.get("rejected") is None:
                            kept += 1
                        out_fh.write(s + "\n")

        _mirror_verified(tmp_merged, ds_dir / "rows.jsonl")
        if api is not None:
            api.upload_file(
                path_or_fileobj=str(tmp_merged),
                path_in_repo=f"{V2_HF_PREFIX}/CHV2_{ds}/rows.jsonl",
                repo_id=EXTRACTION_REPO,
                repo_type="dataset",
                commit_message=f"Core v2 Wave B Lucia 9B v1.2 captions: {ds} ({kept:,}/{tot:,} kept)",
            )
            print(f"[MERGE & HF UPLOADED] {ds}: {kept:,}/{tot:,} kept -> {EXTRACTION_REPO}::{V2_HF_PREFIX}/CHV2_{ds}/rows.jsonl", flush=True)
        tmp_merged.unlink(missing_ok=True)
        summary[ds] = {"status": "done", "total": tot, "kept": kept}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_w = sub.add_parser("worker")
    p_w.add_argument("--rank", type=int, required=True)
    p_w.add_argument("--world", type=int, required=True)
    p_w.add_argument("--volume-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    p_w.add_argument("--work-dir", default="/tmp/core_v2_cap9b")
    p_w.add_argument("--datasets", default="")
    p_w.add_argument("--batch-size", type=int, default=16)
    p_w.add_argument("--wd-batch-size", type=int, default=64)

    p_all = sub.add_parser("run-all", help="Pre-cache weights once, spawn 1 worker per GPU, then merge & upload to HF")
    p_all.add_argument("--volume-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    p_all.add_argument("--work-dir", default="/tmp/core_v2_cap9b")
    p_all.add_argument("--world", type=int, default=0, help="0 = auto-detect all visible GPUs")
    p_all.add_argument("--datasets", default="")
    p_all.add_argument("--batch-size", type=int, default=16)
    p_all.add_argument("--wd-batch-size", type=int, default=64)
    p_all.add_argument("--no-upload-hf", action="store_true")

    p_m = sub.add_parser("merge", help="Merge completed shard captions and upload to HF")
    p_m.add_argument("--volume-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    p_m.add_argument("--datasets", default="")
    p_m.add_argument("--no-upload-hf", action="store_true")

    args = ap.parse_args()
    if args.cmd == "worker":
        return _caption_worker(args)
    if args.cmd == "merge":
        ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None
        res = merge_and_upload_completed_datasets(Path(args.volume_v2_dir), datasets=ds_list, upload_hf=(not args.no_upload_hf))
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.cmd == "run-all":
        from huggingface_hub import snapshot_download

        tok = _hf_token()
        for repo_id in ("SmilingWolf/wd-eva02-large-tagger-v3", "Qwen/Qwen3.5-9B", "AbstractPhil/qwen3.5-9b-think-symbolic-image"):
            print(f"[PRECACHE] {repo_id}...", flush=True)
            snapshot_download(repo_id, token=tok or None)

        world = int(args.world) if int(args.world) > 0 else max(1, torch.cuda.device_count())
        procs = []
        for r in range(world):
            cmd = [
                sys.executable, __file__, "worker",
                "--rank", str(r), "--world", str(world),
                "--volume-v2-dir", args.volume_v2_dir,
                "--work-dir", args.work_dir,
                "--datasets", args.datasets,
                "--batch-size", str(args.batch_size),
                "--wd-batch-size", str(args.wd_batch_size),
            ]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(r)}
            procs.append(subprocess.Popen(cmd, env=env))
        rcs = [p.wait() for p in procs]
        ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()] if args.datasets else None
        res = merge_and_upload_completed_datasets(Path(args.volume_v2_dir), datasets=ds_list, upload_hf=(not args.no_upload_hf))
        print(json.dumps({"worker_rcs": rcs, "merged": res}, indent=2), flush=True)
        if any(rc != 0 for rc in rcs):
            return 1
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
