#!/usr/bin/env python3
"""High-Throughput Pure-Apache `SynthImage` Synthesizer (`AbstractPhil/synth-image`).

Powered by our verified `ZImageFastEngine` (`Tongyi-MAI/Z-Image-Turbo`, Apache-2.0: Per-Block
Compile + Selective Rowwise FP8 + Contiguous Compiled VAE + Bulk Phase-1 Qwen3-4B Encoding +
SageAttention with SDPA NaN fallback -> ~0.8-1.0s/img at native 1024px multi-aspect on RTX 5090!).

Supported `--task` modes (each lands in its own clean, transparent named split):
  - `w7_replacement`   -> `scenedoc_translated_w7_replacement` (scrubbed Lucia 9B SceneDocs of the 799
                           quarantined Wave 7 OmniEdit non-style + Flickr2K bases; zero source pixels)
  - `coco2017`         -> `scenedoc_translated_coco2017` (full high-res 1024px Apache-2.0 synthetic
                           COCO 2017 alternative from `AbstractPowered/lucia-9b-synth-scene-pretrain`
                           `data/coco2017_dual_v1_2/*.parquet`; zero COCO/Flickr pixels; preserves train/val!)
  - `omniedit`         -> `scenedoc_translated_omniedit` (non-style OmniEdit Lucia 9B SceneDocs ONLY;
                           hard-refuses CosXL-Edit / `omniedit_style_*`!)
  - `flickr2k`         -> `scenedoc_translated_flickr2k` (scrubbed Flickr2K Lucia 9B SceneDocs)
  - `docci`            -> `scenedoc_translated_docci` (scrubbed DOCCI spatial-reasoning Lucia 9B SceneDocs)
  - `simple_prompt_t2i`-> `simple_prompt_t2i_v1` (concise natural user prompts across 5 domains)

Writes:
  1. Volume-resumable WebP Parquet shards to `--volume-out-dir/<split_name>/shard_XXXXX.parquet`
     (compatible with `caption_wave_b_9b.py` and the Chicken-Run 1024px trainer).
  2. Native HF Dataset Viewer Parquet shards directly to `AbstractPhil/synth-image :: data/<split_name>/shard-XXXXX.parquet`
     (when `--push-hf` is enabled), plus a 24-tile Shard-0 visual audit sheet to `audits/<split_name>_shard0000_audit.png`!
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, list_repo_files
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (
    str(_THIS_DIR),
    str(_SCRIPTS_DIR),
    str(_SCRIPTS_DIR / "core_v2_factory"),
    str(_ROOT_DIR / "src"),
    "/home/antigravity/AbstractEyes/geofractal/src",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from publish_synth_image import TARGET_REPO, build_synth_image_arrow_table
from synth_flagship.taxonomy import (
    SYNTH_IMAGE_SPLIT_REGISTRY,
    build_simple_prompt_bank,
    sanitize_scenedoc_for_translation,
)
from wave_b_specs import compute_dhash64

PRETRAIN_HUB_REPO = "AbstractPowered/lucia-9b-synth-scene-pretrain"
QTI_REPO = "AbstractPhil/qwen-thinking-images"
Z_TURBO_MODEL = "Tongyi-MAI/Z-Image-Turbo"

ASPECT_1024_BUCKETS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "16:9": (1280, 768),
    "9:16": (768, 1280),
}

TASK_TO_SPLIT: Dict[str, str] = {
    "w7_replacement": "scenedoc_translated_w7_replacement",
    "coco2017": "scenedoc_translated_coco2017",
    "omniedit": "scenedoc_translated_omniedit",
    "flickr2k": "scenedoc_translated_flickr2k",
    "docci": "scenedoc_translated_docci",
    "simple_prompt_t2i": "simple_prompt_t2i_v1",
}


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        return tok
    for p in ("/home/antigravity/.cache/huggingface/token", "/home/antigravity/.huggingface/token"):
        if os.path.isfile(p):
            return Path(p).read_text(encoding="utf-8").strip()
    return ""


def map_dims_to_1024_bucket(w: Any, h: Any) -> Tuple[str, int, int]:
    """Map any source (width, height) cleanly to our native 1024px multi-aspect bucket."""
    try:
        wf = float(w or 1024)
        hf = float(h or 1024)
    except Exception:
        wf, hf = 1024.0, 1024.0
    if wf <= 0 or hf <= 0:
        return "1:1", 1024, 1024
    r = wf / hf
    if r >= 1.50:
        return "16:9", 1280, 768
    if r >= 1.16:
        return "4:3", 1152, 896
    if r <= 0.67:
        return "9:16", 768, 1280
    if r <= 0.86:
        return "3:4", 896, 1152
    return "1:1", 1024, 1024


def _seed_from_id(sample_id: str, base_seed: int = 20261222) -> int:
    h = int(hashlib.sha256(f"{base_seed}:{sample_id}".encode("utf-8")).hexdigest()[:8], 16)
    return h & 0x7FFFFFFF


def load_translation_plan(
    task: str,
    *,
    limit: int = 0,
    start_idx: int = 0,
    base_seed: int = 20261222,
    coco_val_first: bool = False,
) -> List[Dict[str, Any]]:
    """Deterministically build the scrubbed, zero-source-pixel generation plan for `--task`."""
    tok = _get_hf_token() or None
    if task == "simple_prompt_t2i":
        n = limit if limit > 0 else 4000
        bank = build_simple_prompt_bank(count=start_idx + n, seed=base_seed)
        plan = []
        for item in bank[start_idx : start_idx + n]:
            plan.append({
                "sample_id": item["sample_id"],
                "split_partition": "val" if (_seed_from_id(item["sample_id"]) % 25 == 0) else "train",
                "origin_dataset": f"simple_prompt_t2i_v1:{item['domain']}",
                "simple_prompt": item["simple_prompt"],
                "generation_prompt": item["generation_prompt"],
                "source_scenedoc": "",
                "wd_tags": "",
                "aspect": item["aspect"],
                "width": item["width"],
                "height": item["height"],
                "seed": item["seed"],
            })
        return plan

    if task == "w7_replacement":
        from lucia_flow_exp.chicken_run.corpus import row_has_quarantined_nc_lineage
        plan: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for fn in (
            "extractions/commercial_highres_v2/CHV2_wave7_apache_unseen_bases_v2/rows.jsonl",
            "extractions/commercial_highres_v2/CHV2_wave7_style9_apache_v2/rows.jsonl",
        ):
            lp = hf_hub_download(QTI_REPO, fn, repo_type="dataset", token=tok)
            with open(lp, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if not row_has_quarantined_nc_lineage(r):
                        continue
                    src = str(r.get("source") or r.get("dataset") or "")
                    sid = str(r.get("sample_id") or "")
                    if not sid or sid in seen_ids:
                        continue
                    # Never translate CosXL-Edit style outputs
                    if "cosxl" in src.lower() or "oestyle_" in sid.lower():
                        continue
                    sdoc_raw = str(r.get("lucia_scenedoc") or r.get("scenedoc") or r.get("text") or "")
                    plain_raw = str(r.get("prompt") or r.get("caption") or r.get("pass1_qwen_text") or "")
                    try:
                        cleaned = sanitize_scenedoc_for_translation(
                            scenedoc=sdoc_raw,
                            source_dataset=src,
                            source_id=sid,
                            plain_prompt=plain_raw,
                        )
                    except ValueError:
                        continue
                    if cleaned is None:
                        continue
                    seen_ids.add(sid)
                    spec = r.get("image_spec") if isinstance(r.get("image_spec"), dict) else {}
                    asp, w, h = map_dims_to_1024_bucket(
                        r.get("width") or spec.get("width"),
                        r.get("height") or spec.get("height"),
                    )
                    new_id = f"w7rep__{hashlib.sha256(sid.encode('utf-8')).hexdigest()[:14]}"
                    plan.append({
                        "sample_id": new_id,
                        "split_partition": str(r.get("split") or "train"),
                        "origin_dataset": f"w7_replacement_from_{src or 'quarantined_concept'}",
                        "simple_prompt": cleaned["simple_prompt"],
                        "generation_prompt": cleaned["generation_prompt"],
                        "source_scenedoc": sdoc_raw,
                        "wd_tags": str(r.get("wd_tags") or ""),
                        "aspect": asp,
                        "width": w,
                        "height": h,
                        "seed": _seed_from_id(new_id, base_seed),
                    })
        sliced = plan[start_idx : (start_idx + limit if limit > 0 else None)]
        return sliced

    # Parquets hosted in AbstractPowered/lucia-9b-synth-scene-pretrain
    if task == "coco2017":
        pq_files = [
            "data/coco2017_dual_v1_2/val-0000.parquet",
            "data/coco2017_dual_v1_2/train-0000.parquet",
            "data/coco2017_dual_v1_2/train-0001.parquet",
            "data/coco2017_dual_v1_2/train-0002.parquet",
        ] if coco_val_first else [
            "data/coco2017_dual_v1_2/train-0000.parquet",
            "data/coco2017_dual_v1_2/train-0001.parquet",
            "data/coco2017_dual_v1_2/train-0002.parquet",
            "data/coco2017_dual_v1_2/val-0000.parquet",
        ]
        allowed_ds = {"coco2017"}
    elif task == "omniedit":
        pq_files = [
            "data/apache_mit_cc0_t2i/train-0000.parquet",
            "data/apache_mit_cc0_t2i/train-0001.parquet",
            "data/apache_mit_cc0_t2i/train-0002.parquet",
            "data/apache_mit_cc0_t2i/train-0003.parquet",
            "data/apache_mit_cc0_t2i/train-0004.parquet",
            "data/apache_mit_cc0_t2i/val-0000.parquet",
        ]
        # STRICTLY non-style OmniEdit partitions ONLY (NEVER omniedit_style_anime_v2 or omniedit_style_cartoon_v2!)
        allowed_ds = {"omniedit_3d", "omniedit_w2", "omniedit_humans_w3", "omniedit_general_v2"}
    elif task == "flickr2k":
        pq_files = [
            "data/apache_mit_cc0_t2i/train-0000.parquet",
            "data/apache_mit_cc0_t2i/train-0001.parquet",
            "data/apache_mit_cc0_t2i/train-0002.parquet",
            "data/apache_mit_cc0_t2i/train-0003.parquet",
            "data/apache_mit_cc0_t2i/train-0004.parquet",
            "data/apache_mit_cc0_t2i/val-0000.parquet",
        ]
        allowed_ds = {"flickr2k_apache"}
    elif task == "docci":
        pq_files = [
            "data/cc_by_commercial_expansion/train-0000.parquet",
            "data/cc_by_commercial_expansion/train-0001.parquet",
            "data/cc_by_commercial_expansion/val-0000.parquet",
        ]
        allowed_ds = {"docci"}
    else:
        raise ValueError(f"Unknown task: {task!r}")

    plan = []
    seen_ids = set()
    want_end = (start_idx + limit) if limit > 0 else 10**9
    matched_idx = 0

    for pf in pq_files:
        if matched_idx >= want_end:
            break
        lp = hf_hub_download(PRETRAIN_HUB_REPO, pf, repo_type="dataset", token=tok)
        cols_want = ["sample_id", "dataset", "split", "prompt", "caption", "lucia_scenedoc", "width", "height"]
        sch = set(pq.read_schema(lp).names)
        t = pq.read_table(lp, columns=[c for c in cols_want if c in sch])
        d = {c: t.column(c).to_pylist() for c in t.column_names}
        for i in range(t.num_rows):
            ds = str(d["dataset"][i] or "")
            if ds not in allowed_ds:
                continue
            sid = str(d["sample_id"][i] or "")
            if not sid or sid in seen_ids:
                continue
            sdoc = str(d.get("lucia_scenedoc", [""] * t.num_rows)[i] or "")
            cap = str(d.get("caption", [""] * t.num_rows)[i] or d.get("prompt", [""] * t.num_rows)[i] or "")
            try:
                cleaned = sanitize_scenedoc_for_translation(
                    scenedoc=sdoc,
                    source_dataset=ds,
                    source_id=sid,
                    plain_prompt=cap,
                )
            except ValueError:
                continue
            if cleaned is None:
                continue
            seen_ids.add(sid)
            if matched_idx >= start_idx and matched_idx < want_end:
                asp, w, h = map_dims_to_1024_bucket(
                    d.get("width", [1024] * t.num_rows)[i],
                    d.get("height", [1024] * t.num_rows)[i],
                )
                new_id = f"{task}__{sid}"
                plan.append({
                    "sample_id": new_id,
                    "split_partition": str(d.get("split", ["train"] * t.num_rows)[i] or "train"),
                    "origin_dataset": f"scenedoc_translated_{ds}",
                    "simple_prompt": cleaned["simple_prompt"],
                    "generation_prompt": cleaned["generation_prompt"],
                    "source_scenedoc": sdoc,
                    "wd_tags": "",
                    "aspect": asp,
                    "width": w,
                    "height": h,
                    "seed": _seed_from_id(new_id, base_seed),
                })
            matched_idx += 1
            if matched_idx >= want_end:
                break
    return plan


def _encode_webp(im: Image.Image, quality: int = 94) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue()


def _passes_pixel_health(im: Image.Image) -> bool:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    if not np.isfinite(arr).all():
        return False
    if float(arr.std()) < 10.0:
        return False
    m = float(arr.mean())
    if m < 4.0 or m > 251.0:
        return False
    return True


def _make_audit_sheet(images: List[Tuple[Image.Image, str]], out_path: Path, cols: int = 6, tile: int = 320) -> None:
    if not images:
        return
    n = min(len(images), 24)
    rows_n = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows_n * (tile + 36)), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, (im, label) in enumerate(images[:n]):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile, r * (tile + 36)
        thumb = im.convert("RGB").copy()
        thumb.thumbnail((tile - 8, tile - 8), Image.LANCZOS)
        ox = x0 + (tile - thumb.size[0]) // 2
        oy = y0 + (tile - thumb.size[1]) // 2
        canvas.paste(thumb, (ox, oy))
        draw.text((x0 + 6, y0 + tile + 4), label[:42], fill=(230, 235, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _build_z_turbo_engine(
    *,
    device: torch.device,
    prompts: Sequence[str],
    fp8_mode: str = "native_rowwise",
    attn_backend: str = "sage",
    shift: float = 3.0,
    batch_size: int = 4,
    compile_blocks: bool = True,
    text_batch_size: int = 32,
) -> Tuple[Any, List[torch.Tensor], Dict[str, Any]]:
    from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline
    from z_image_fast_engine import (
        ZImageFastRunner,
        ZImageFastTransformer,
        apply_selective_fp8,
        bulk_encode_prompts_qwen3,
        get_sage_attn_fn,
    )

    t0 = time.monotonic()
    print(f"[SynthImageFactory] Loading {Z_TURBO_MODEL} for Phase-1 bulk Qwen3 encoding ({len(prompts):,} prompts)...", flush=True)
    pipe = ZImagePipeline.from_pretrained(Z_TURBO_MODEL, dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)

    t_te0 = time.monotonic()
    embs_list = bulk_encode_prompts_qwen3(
        pipe.tokenizer,
        pipe.text_encoder,
        list(prompts),
        device=device,
        batch_size=text_batch_size,
        store_on_cpu=True,
    )
    te_sec = time.monotonic() - t_te0
    print(
        f"[SynthImageFactory] Phase-1 encoded {len(prompts):,} prompts in {te_sec:.1f}s "
        f"({1000.0 * te_sec / max(1, len(prompts)):.2f} ms/prompt)",
        flush=True,
    )

    vae = pipe.vae
    tr_cfg = pipe.transformer.config
    diff_sd = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    del pipe.text_encoder, pipe.transformer, pipe
    gc.collect()
    torch.cuda.empty_cache()

    want_attn = str(attn_backend).lower().strip()
    if want_attn == "sage" and get_sage_attn_fn() is None:
        print("[SynthImageFactory] sageattention unavailable -> falling back to SDPA", flush=True)
        want_attn = "sdpa"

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
        attn_backend=want_attn,
    )
    fast.load_from_diffusers_state_dict(diff_sd)
    del diff_sd
    gc.collect()

    fast = fast.to(device=device, dtype=torch.bfloat16).eval()
    fp8_desc = apply_selective_fp8(fast, mode=str(fp8_mode)) if str(fp8_mode).lower() != "none" else "bf16_none"
    sched = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=float(shift),
        use_dynamic_shifting=False,
        use_beta_sigmas=False,
    )
    runner = ZImageFastRunner(
        fast,
        vae,
        sched,
        device=device,
        dtype=torch.bfloat16,
        compile_mode=("default" if compile_blocks else "none"),
        compile_dynamic=False,
        compile_vae=compile_blocks,
        vae_batch_size=batch_size,
    )
    meta = {
        "fp8_desc": fp8_desc,
        "attn_backend": want_attn,
        "shift": float(shift),
        "text_encode_sec": round(te_sec, 2),
        "setup_sec": round(time.monotonic() - t0, 2),
    }
    print(f"[SynthImageFactory] Engine ready in {meta['setup_sec']:.1f}s | {meta}", flush=True)
    return runner, embs_list, meta


def run_synthesis(args: argparse.Namespace) -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    split_name = TASK_TO_SPLIT[args.task]
    meta = SYNTH_IMAGE_SPLIT_REGISTRY[split_name]
    print(f"[SynthImageFactory] task={args.task} -> split={split_name} | start={args.start_idx} limit={args.limit} smoke={args.smoke}", flush=True)

    plan = load_translation_plan(
        args.task,
        limit=(12 if args.smoke else args.limit),
        start_idx=args.start_idx,
        base_seed=args.seed,
        coco_val_first=args.coco_val_first,
    )
    print(f"[SynthImageFactory] Built clean plan: {len(plan):,} prompts (zero source pixels)", flush=True)
    if not plan:
        return {"split_name": split_name, "generated": 0}

    tok = _get_hf_token() or None
    api = HfApi(token=tok) if args.push_hf else None
    if api is not None:
        api.create_repo(repo_id=args.target_repo, repo_type="dataset", exist_ok=True, private=False)

    vol_dir = Path(args.volume_out_dir) / split_name
    local_dir = Path(args.local_work_dir) / split_name
    vol_dir.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)

    rows_per_shard = 12 if args.smoke else int(args.rows_per_shard)
    shard_offset = int(args.shard_offset)

    # Filter out already-finished shards BEFORE Phase-1 encoding when --resume is set
    pending_shards: List[Tuple[int, List[Dict[str, Any]]]] = []
    for sh_local_idx, s0 in enumerate(range(0, len(plan), rows_per_shard)):
        g_idx = shard_offset + sh_local_idx
        vol_pq = vol_dir / f"shard_{g_idx:05d}.parquet"
        if args.resume and vol_pq.is_file() and vol_pq.stat().st_size > 1024:
            print(f"  [RESUME] Skipping already-completed shard {vol_pq.name}", flush=True)
            continue
        pending_shards.append((g_idx, plan[s0 : s0 + rows_per_shard]))

    if not pending_shards:
        print(f"[SynthImageFactory] All shards already completed for {split_name}!", flush=True)
        return {"task": args.task, "split_name": split_name, "generated": 0, "resumed_complete": True}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all0 = time.monotonic()
    total_gen = 0
    total_reject = 0
    audit_tiles: List[Tuple[Image.Image, str]] = []
    uploaded_shards: List[str] = []

    # Flatten all pending prompts for a single fast Phase-1 Qwen3 encode + single compiled Z-Turbo engine!
    flat_items: List[Dict[str, Any]] = []
    shard_ranges: List[Tuple[int, int, int]] = []
    for g_idx, sh_items in pending_shards:
        lo = len(flat_items)
        flat_items.extend(sh_items)
        shard_ranges.append((g_idx, lo, len(flat_items)))

    runner, prompt_embeds_list, engine_meta = _build_z_turbo_engine(
        device=device,
        prompts=[it["generation_prompt"] for it in flat_items],
        fp8_mode=args.fp8_mode,
        attn_backend=("sdpa" if args.no_sage else "sage"),
        shift=float(args.shift),
        batch_size=int(args.batch_size),
        compile_blocks=(not args.no_compile),
    )

    for g_idx, lo, hi in shard_ranges:
        vol_pq = vol_dir / f"shard_{g_idx:05d}.parquet"
        hf_rel = f"data/{split_name}/shard-{g_idx:05d}.parquet"
        by_dim: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
        for idx in range(lo, hi):
            it = flat_items[idx]
            by_dim[(int(it["width"]), int(it["height"]))].append(idx)

        vol_rows: List[Dict[str, Any]] = []
        hf_rows: List[Dict[str, Any]] = []
        t_sh0 = time.monotonic()

        for (w, h), idxs in sorted(by_dim.items()):
            b_embs = [prompt_embeds_list[k] for k in idxs]
            b_seeds = [int(flat_items[k]["seed"]) for k in idxs]
            imgs, _ = runner.generate_from_embeds(
                b_embs,
                b_seeds,
                height=h,
                width=w,
                num_inference_steps=int(args.steps),
                batch_size=int(args.batch_size),
                pad_bucket_cap=160,
            )
            for k, im in zip(idxs, imgs):
                it = flat_items[k]
                if not _passes_pixel_health(im):
                    total_reject += 1
                    continue
                webp_b = _encode_webp(im, quality=94)
                dh = format(compute_dhash64(im), "016x")
                total_gen += 1
                if len(audit_tiles) < 24:
                    audit_tiles.append((im.copy(), f"{it['aspect']} | {it['simple_prompt'][:34]}"))

                vol_rows.append({
                    "sample_id": it["sample_id"],
                    "dataset": split_name,
                    "split": it["split_partition"],
                    "source": it["origin_dataset"],
                    "license_tier": "apache_2_0",
                    "width": w,
                    "height": h,
                    "prompt": it["generation_prompt"],
                    "simple_prompt": it["simple_prompt"],
                    "scenedoc": it["source_scenedoc"],
                    "wd_tags": it["wd_tags"],
                    "generator_model": meta["generator_model"],
                    "translation_source_dataset": meta["translation_source_dataset"],
                    "dhash64": dh,
                    "webp_bytes": webp_b,
                })
                hf_rows.append({
                    "sample_id": it["sample_id"],
                    "image": {"bytes": webp_b, "path": f"{it['sample_id']}.webp"},
                    "split_name": split_name,
                    "split_group": meta["split_group"],
                    "split_partition": it["split_partition"],
                    "origin_dataset": it["origin_dataset"],
                    "prompt_type": meta["prompt_type"],
                    "simple_prompt": it["simple_prompt"],
                    "generation_prompt": it["generation_prompt"],
                    "scenedoc": it["source_scenedoc"],
                    "wd_tags": it["wd_tags"],
                    "generator_model": meta["generator_model"],
                    "caption_model": meta["caption_model"],
                    "translation_source_dataset": meta["translation_source_dataset"],
                    "has_source_pixels": False,
                    "width": w,
                    "height": h,
                    "aspect_bucket": it["aspect"],
                    "dhash64": dh,
                    "license": "apache-2.0",
                    "license_tier": "apache_2_0",
                })

        if vol_rows:
            local_vol_pq = local_dir / f"shard_{g_idx:05d}.parquet"
            pq.write_table(pa.Table.from_pylist(vol_rows), local_vol_pq, compression="zstd")
            shutil.copyfile(local_vol_pq, vol_pq)

            dt_sh = time.monotonic() - t_sh0
            print(
                f"  [SHARD {g_idx:05d}] {len(vol_rows):4d} imgs in {dt_sh:5.1f}s "
                f"({dt_sh / max(1, len(vol_rows)):.2f}s/img) -> {vol_pq}",
                flush=True,
            )

            if api is not None and not args.smoke:
                local_hf_pq = local_dir / f"hf_shard_{g_idx:05d}.parquet"
                pq.write_table(build_synth_image_arrow_table(hf_rows), local_hf_pq, compression="zstd")
                ops = [CommitOperationAdd(path_in_repo=hf_rel, path_or_fileobj=str(local_hf_pq))]
                if g_idx == shard_offset and audit_tiles:
                    sheet_p = local_dir / f"{split_name}_shard{g_idx:05d}_audit.png"
                    _make_audit_sheet(audit_tiles, sheet_p)
                    ops.append(CommitOperationAdd(path_in_repo=f"audits/{sheet_p.name}", path_or_fileobj=str(sheet_p)))
                for _att in range(6):
                    try:
                        api.create_commit(
                            repo_id=args.target_repo,
                            repo_type="dataset",
                            operations=ops,
                            commit_message=f"Add {split_name} shard {g_idx:05d} ({len(hf_rows)} imgs, Apache-2.0)",
                        )
                        break
                    except Exception as _ce:
                        if _att == 5:
                            raise
                        _wait = 3.0 * (2 ** _att) + (g_idx % 5)
                        print(f"  [HF COMMIT RETRY {_att+1}/6] {type(_ce).__name__}: {_ce} -> sleeping {_wait:.1f}s", flush=True)
                        time.sleep(_wait)
                uploaded_shards.append(hf_rel)
                local_hf_pq.unlink(missing_ok=True)
            local_vol_pq.unlink(missing_ok=True)

    if args.smoke and audit_tiles:
        sheet_p = local_dir / f"{split_name}_smoke_audit.png"
        _make_audit_sheet(audit_tiles, sheet_p)
        print(f"[SMOKE] Saved audit sheet -> {sheet_p}", flush=True)

    receipt = {
        "task": args.task,
        "split_name": split_name,
        "generated": total_gen,
        "rejected_pixel_health": total_reject,
        "elapsed_s": round(time.monotonic() - t_all0, 2),
        "sec_per_img": round((time.monotonic() - t_all0) / max(1, total_gen), 3),
        "engine_meta": engine_meta,
        "uploaded_shards": uploaded_shards,
        "smoke": bool(args.smoke),
    }
    (vol_dir / f"_receipt_{args.start_idx}_{args.limit}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("[SynthImageFactory] DONE:", json.dumps(receipt, indent=2), flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="High-throughput SynthImage synthesizer (SceneDoc translation + simple prompts).")
    ap.add_argument("--task", required=True, choices=sorted(TASK_TO_SPLIT.keys()))
    ap.add_argument("--target-repo", default=TARGET_REPO)
    ap.add_argument("--volume-out-dir", default="/workspace/datasets/synth_image")
    ap.add_argument("--local-work-dir", default="/tmp/synth_image_work")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--rows-per-shard", type=int, default=1000)
    ap.add_argument("--shard-offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--fp8-mode", default="native_rowwise")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--coco-val-first", action="store_true")
    ap.add_argument("--no-sage", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--push-hf", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_synthesis(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
