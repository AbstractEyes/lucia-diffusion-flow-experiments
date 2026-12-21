#!/usr/bin/env python3
"""Production Core v2 Wave C Pure Apache-2.0 Z-Image Synthesis Factory -> `/workspace/datasets/commercial_highres_v2/`.

Synthesizes native multi-aspect 1024px WebP Parquet shards using our verified `ZImageFastEngine`
(`RECOMMENDED_WAVE_C_PRESETS`: Per-Block Compile + Selective Rowwise FP8 + Contiguous Compiled
FLUX.1 VAE + Bulk Phase-1 Qwen3-4B Encoding + SageAttention with NaN->SDPA auto-fallback):

  - `z_anime_distill8_v2`   (5,000 imgs | SeeSee21/Z-Anime Distill-8 | FP8-Row + SDPA, 9s)
  - `z_anime_clear_v2`      (5,000 imgs | easygoing0114/Z-Image_clear_anime | FP8-Row + Sage, 10s)
  - `z_cartoon_saturday_v2` (4,000 imgs | Z-Turbo + Fused Saturday-Morning LoRA | FP8-Row + Sage, 8s)

Writes the EXACT `pack_wave_b.py` WebP Parquet shard schema (`shard_XXXX.parquet` + `_DONE.json`)
with SHA-256 readback verification on `/workspace`, making all Wave C shards immediately
discoverable by `caption_wave_b_9b.py` (WD-EVA02-v3 + Qwen3.5-9B + Lucia 9B v1.2 SceneDocs) and
the Core v2 1024px trainer!

Features:
  - Resumable per shard (`--rows-per-shard 500` -> mirrored every ~12 minutes; zero preemption loss!)
  - Multi-aspect native `BUCKETS_1024` synthesis (grouped by `(W, H)` + caption length bucket!)
  - Automatic Shard-0 24-tile visual audit sheet uploaded directly to HF (`audits/wave_c_live/`)
  - Per-image non-black/non-flat pixel gate (`std >= 10.0`) + 64-bit dHash recording
  - `--smoke` mode (`12` images across all 5 buckets -> validates full stack in <45s)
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from wave_b_specs import PURE_COMMERCIAL_TIERS, WAVE_B_SPECS, assign_v2_split, compute_dhash64
from wave_c_prompts import WaveCPromptItem, build_wave_c_prompt_plan
from z_image_fast_engine import (
    RECOMMENDED_WAVE_C_PRESETS,
    ZImageFastRunner,
    ZImageFastTransformer,
    apply_selective_fp8,
    bulk_encode_prompts_qwen3,
    get_sage_attn_fn,
)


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


def _encode_webp_exact(im: Image.Image, quality: int = 94) -> Tuple[bytes, int, int]:
    rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue(), rgb.size[0], rgb.size[1]


def _passes_synth_pixel_health(im: Image.Image) -> bool:
    """Reject solid-black, NaN-zeroed, or completely flat collapsed images."""
    arr = np.asarray(im.resize((128, 128), Image.BILINEAR).convert("RGB"), dtype=np.float32)
    if not np.isfinite(arr).all():
        return False
    if float(arr.std()) < 10.0:
        return False
    if float(arr.mean()) < 4.0 or float(arr.mean()) > 251.0:
        return False
    return True


def _render_and_upload_audit_sheet(
    pool: str,
    shard_idx: int,
    tiles: Sequence[Tuple[str, Image.Image]],
    out_path: Path,
    hf_repo: str,
    hf_prefix: str,
) -> None:
    """Render a 4x6 (up to 24 tiles) visual audit contact sheet preserving aspect ratio cleanly."""
    picked = list(tiles[:24])
    if not picked:
        return
    cols = 6
    rows = (len(picked) + cols - 1) // cols
    tw, th = 320, 320
    pad, hdr_h, cap_h = 8, 42, 20
    W = pad + cols * (tw + pad)
    H = hdr_h + rows * (th + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), f"WAVE C LIVE AUDIT — {pool} | shard_{shard_idx:04d} ({len(picked)} sampled tiles)", fill=(235, 242, 255))

    for i, (lbl, im) in enumerate(picked):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = hdr_h + r * (th + cap_h + pad)
        # Letterbox inside tw x th to preserve true multi-aspect framing!
        im_copy = im.convert("RGB").copy()
        im_copy.thumbnail((tw, th), Image.LANCZOS)
        ox = x + (tw - im_copy.size[0]) // 2
        oy = y + (th - im_copy.size[1]) // 2
        canvas.paste(im_copy, (ox, oy))
        draw.text((x + 2, y + th + 2), lbl[:44], fill=(195, 205, 220))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    print(f"[AUDIT SHEET] Saved {out_path} ({W}x{H})", flush=True)
    tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if tok and hf_repo:
        from huggingface_hub import HfApi

        HfApi(token=tok).upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=f"{hf_prefix.rstrip('/')}/{out_path.name}",
            repo_id=hf_repo,
            repo_type="dataset",
            commit_message=f"Wave C live audit sheet: {out_path.name}",
        )
        print(f"[HF] Uploaded {out_path.name} -> {hf_repo}::{hf_prefix}/{out_path.name}", flush=True)


def _load_pool_runner(
    pool: str,
    *,
    device: torch.device,
    all_items: Sequence[WaveCPromptItem],
    pending_indices: Sequence[int],
    batch_size: int,
    text_batch_size: int = 32,
) -> Tuple[ZImageFastRunner, Dict[int, torch.Tensor], Dict[str, Any]]:
    """Phase 1 (Bulk Qwen3 encode + evict) -> Phase 2 (Load + FP8 + Per-block compile)."""
    from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    preset = RECOMMENDED_WAVE_C_PRESETS[pool]
    t0 = time.monotonic()

    print(f"\n[{pool}] Loading Tongyi-MAI/Z-Image-Turbo base pipeline for Phase-1 Qwen3 encoding...", flush=True)
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Phase 1: Bulk-encode ONLY pending prompts (skips already-completed shards!)
    pending_prompts = [all_items[i].prompt for i in pending_indices]
    t_te0 = time.monotonic()
    embs_list = bulk_encode_prompts_qwen3(
        pipe.tokenizer,
        pipe.text_encoder,
        pending_prompts,
        device=device,
        batch_size=text_batch_size,
        store_on_cpu=True,
    )
    te_sec = time.monotonic() - t_te0
    embed_map = {idx: emb for idx, emb in zip(pending_indices, embs_list)}
    print(
        f"[{pool}] Phase-1 Bulk Qwen3 encoded {len(pending_prompts):,} prompts in {te_sec:.1f}s "
        f"({1000.0 * te_sec / max(1, len(pending_prompts)):.2f} ms/prompt)",
        flush=True,
    )

    # Extract FLUX.1 VAE + transformer config, optionally fuse Saturday-Morning LoRA before evicting base pipe!
    vae = pipe.vae
    tr_cfg = pipe.transformer.config
    fused_diff_sd: Optional[Dict[str, torch.Tensor]] = None
    comfy_path: Optional[str] = None

    if preset.get("fuse_lora"):
        print(f"[{pool}] Loading & folding LoRA {preset['lora_repo_id']} ({preset['lora_weight_name']})...", flush=True)
        pipe.load_lora_weights(preset["lora_repo_id"], weight_name=preset["lora_weight_name"])
        pipe.fuse_lora(lora_scale=1.0)
        pipe.unload_lora_weights()
        fused_diff_sd = {k: v.detach().cpu().clone() for k, v in pipe.transformer.state_dict().items()}
    else:
        print(f"[{pool}] Downloading checkpoint {preset['repo_id']} :: {preset['filename']}...", flush=True)
        comfy_path = hf_hub_download(preset["repo_id"], preset["filename"], repo_type="model")

    # Evict Qwen3-4B & Diffusers transformer completely -> +20 GB VRAM freed!
    del pipe.text_encoder, pipe.transformer, pipe
    gc.collect()
    torch.cuda.empty_cache()

    want_attn = str(preset["attn_backend"])
    if want_attn == "sage" and get_sage_attn_fn() is None:
        print(f"[{pool}] sageattention not available on this host; falling back cleanly to SDPA", flush=True)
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
    if comfy_path is not None:
        sd = load_file(comfy_path, device="cpu")
        fast.load_from_comfy_state_dict(sd)
        del sd
        gc.collect()
    elif fused_diff_sd is not None:
        fast.load_from_diffusers_state_dict(fused_diff_sd)
        del fused_diff_sd
        gc.collect()

    fast = fast.to(device=device, dtype=torch.bfloat16).eval()
    fp8_desc = apply_selective_fp8(fast, mode=str(preset["fp8_mode"]))
    sched = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=float(preset["shift"]),
        use_dynamic_shifting=False,
        use_beta_sigmas=bool(preset["use_beta_sigmas"]),
    )
    runner = ZImageFastRunner(
        fast,
        vae,
        sched,
        device=device,
        dtype=torch.bfloat16,
        compile_mode="default",
        compile_dynamic=False,
        compile_vae=True,
        vae_batch_size=batch_size,
    )
    setup_meta = {
        "fp8_desc": fp8_desc,
        "attn_backend": want_attn,
        "steps": int(preset["steps"]),
        "shift": float(preset["shift"]),
        "use_beta_sigmas": bool(preset["use_beta_sigmas"]),
        "text_encode_sec": round(te_sec, 2),
        "setup_total_sec": round(time.monotonic() - t0, 2),
    }
    print(f"[{pool}] Engine ready in {setup_meta['setup_total_sec']:.1f}s | {setup_meta}", flush=True)
    return runner, embed_map, setup_meta


def synthesize_pool(
    pool: str,
    *,
    dst_root: Path,
    tmp_root: Path,
    count: Optional[int] = None,
    rows_per_shard: int = 500,
    batch_size: int = 4,
    pad_bucket_cap: int = 160,
    webp_quality: int = 94,
    shard_start: int = 0,
    shard_end: Optional[int] = None,
    smoke: bool = False,
    hf_audit_repo: str = "AbstractPhil/qwen-image-edit-extractions-prep",
    hf_audit_prefix: str = "audits/wave_c_live",
) -> Dict[str, Any]:
    assert pool in WAVE_B_SPECS, f"Pool {pool!r} not registered in WAVE_B_SPECS"
    assert pool in RECOMMENDED_WAVE_C_PRESETS, f"Pool {pool!r} missing from RECOMMENDED_WAVE_C_PRESETS"
    spec = WAVE_B_SPECS[pool]
    assert spec["license_tier"] in PURE_COMMERCIAL_TIERS, f"Illegal tier for {pool}"

    total_target = 12 if smoke else int(count or spec["pack_quota"])
    eff_rps = 12 if smoke else int(rows_per_shard)
    ds_dir = dst_root / pool
    done_path = ds_dir / "_DONE.json"
    if not smoke and done_path.is_file():
        prev = json.loads(done_path.read_text(encoding="utf-8"))
        print(f"[SKIP] {pool} already complete ({prev.get('rows', 0):,} rows, {prev.get('total_gib', 0):.2f} GiB)", flush=True)
        return prev

    ds_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = tmp_root / pool
    tmp_out.mkdir(parents=True, exist_ok=True)

    all_items = build_wave_c_prompt_plan(pool, total_target)
    n_shards = (total_target + eff_rps - 1) // eff_rps
    s_end = n_shards if shard_end is None else min(n_shards, int(shard_end))

    # Discover which shards in [shard_start, s_end) are still missing on /workspace
    pending_shards: List[Tuple[int, int, int]] = []
    pending_indices: List[int] = []
    for sh_i in range(int(shard_start), s_end):
        i0 = sh_i * eff_rps
        i1 = min(total_target, i0 + eff_rps)
        rem_pq = ds_dir / f"shard_{sh_i:04d}.parquet"
        if not smoke and rem_pq.is_file() and rem_pq.stat().st_size > 1024:
            print(f"  [{pool}] Resume: shard_{sh_i:04d}.parquet already exists ({rem_pq.stat().st_size/(1024**2):.1f} MiB) -> skip", flush=True)
            continue
        pending_shards.append((sh_i, i0, i1))
        pending_indices.extend(range(i0, i1))

    t_pool0 = time.monotonic()
    setup_meta: Dict[str, Any] = {}
    total_rejected = 0

    if pending_shards:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 256
        device = torch.device("cuda")

        runner, embed_map, setup_meta = _load_pool_runner(
            pool,
            device=device,
            all_items=all_items,
            pending_indices=pending_indices,
            batch_size=batch_size,
        )
        steps = int(setup_meta["steps"])
        encode_pool = ThreadPoolExecutor(max_workers=8)
        try:
            for sh_i, i0, i1 in pending_shards:
                t_sh0 = time.monotonic()
                sh_items = all_items[i0:i1]
                # Group shard items by (width, height) so ZImageFastRunner runs clean static aspect buckets!
                by_wh: Dict[Tuple[int, int], List[WaveCPromptItem]] = collections.defaultdict(list)
                for it in sh_items:
                    by_wh[(it.width, it.height)].append(it)

                generated_pairs: List[Tuple[WaveCPromptItem, Image.Image]] = []
                shard_rejected = 0
                for (w, h), bucket_items in sorted(by_wh.items()):
                    b_embs = [embed_map[it.index] for it in bucket_items]
                    b_seeds = [it.seed for it in bucket_items]
                    imgs, _timing = runner.generate_from_embeds(
                        b_embs,
                        b_seeds,
                        height=h,
                        width=w,
                        num_inference_steps=steps,
                        batch_size=batch_size,
                        pad_bucket_cap=pad_bucket_cap if pad_bucket_cap > 0 else None,
                    )
                    for it, im in zip(bucket_items, imgs):
                        if _passes_synth_pixel_health(im):
                            generated_pairs.append((it, im))
                        else:
                            # Single deterministic retry with shifted seed before rejecting
                            retry_imgs, _ = runner.generate_from_embeds(
                                [embed_map[it.index]],
                                [it.seed + 10_000_000],
                                height=h,
                                width=w,
                                num_inference_steps=steps,
                                batch_size=1,
                                pad_bucket_cap=pad_bucket_cap if pad_bucket_cap > 0 else None,
                            )
                            if retry_imgs and _passes_synth_pixel_health(retry_imgs[0]):
                                generated_pairs.append((it, retry_imgs[0]))
                            else:
                                shard_rejected += 1
                                total_rejected += 1
                                print(f"  [REJECT PIXEL HEALTH] {it.sample_id} ({it.bucket_name})", flush=True)
                    # Free prompt embeddings immediately after bucket completes
                    for it in bucket_items:
                        embed_map.pop(it.index, None)

                max_allowed_rejects = max(2, len(sh_items) // 10)
                if shard_rejected > max_allowed_rejects or not generated_pairs:
                    raise RuntimeError(
                        f"[{pool}] Aborting shard_{sh_i:04d}: {shard_rejected}/{len(sh_items)} images failed pixel health gate!"
                    )

                # Restore deterministic sample_id ordering within shard
                generated_pairs.sort(key=lambda pair: pair[0].index)

                # Parallel WebP q=94 + dHash encoding on 8 CPU threads!
                def _pack_row(pair: Tuple[WaveCPromptItem, Image.Image]) -> Dict[str, Any]:
                    it, im = pair
                    dh = compute_dhash64(im)
                    wb, w_enc, h_enc = _encode_webp_exact(im, quality=webp_quality)
                    return {
                        "sample_id": it.sample_id,
                        "dataset": pool,
                        "source": pool,
                        "source_id": f"{it.category}:{it.bucket_name}:seed={it.seed}",
                        "split": assign_v2_split(it.sample_id, val_fraction=float(spec.get("val_fraction", 0.03))),
                        "license_tier": str(spec["license_tier"]),
                        "license": str(spec["license"]),
                        "width": w_enc,
                        "height": h_enc,
                        "helper_caption": it.prompt[:600],
                        "dhash64": str(dh),
                        "image_webp": wb,
                    }

                rows = list(encode_pool.map(_pack_row, generated_pairs))
                n_written = len(rows)

                # Upload 24-tile live audit contact sheet right after Shard 0 (or smoke)!
                if sh_i == 0 and generated_pairs:
                    step_pick = max(1, len(generated_pairs) // 24)
                    audit_tiles = [
                        (f"{it.category} | {it.bucket_name}", im)
                        for it, im in generated_pairs[::step_pick][:24]
                    ]
                    audit_name = f"wave_c_{pool}_{'smoke' if smoke else 'shard0000'}_audit.png"
                    _render_and_upload_audit_sheet(
                        pool, sh_i, audit_tiles, tmp_out / audit_name, hf_audit_repo, hf_audit_prefix
                    )

                # Write zstd Parquet locally on NVMe -> SHA-256 verified sequential mirror to /workspace!
                sh_name = f"shard_{sh_i:04d}.parquet"
                lp = tmp_out / f"{pool}_{sh_name}"
                rp = ds_dir / sh_name
                tbl = pa.Table.from_pylist(rows)
                pq.write_table(tbl, lp, compression="zstd")
                del tbl, rows, generated_pairs
                gc.collect()
                sz, sha = _mirror_verified(lp, rp)
                lp.unlink(missing_ok=True)
                dt_sh = time.monotonic() - t_sh0
                print(
                    f"  [{pool}] mirrored {sh_name}: {n_written} rows (rejected={shard_rejected}) | {sz/(1024**2):.1f} MiB | "
                    f"{dt_sh:.1f}s ({dt_sh/max(1, n_written):.2f} s/img | {3600.0*n_written/max(1e-3, dt_sh):.0f} img/hr)",
                    flush=True,
                )
        finally:
            encode_pool.shutdown(wait=True)
            del runner
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Check if ALL shards [0..n_shards-1] are present on /workspace -> write _DONE.json!
    shard_recs: List[Dict[str, Any]] = []
    all_present = True
    total_rows_on_disk = 0
    for sh_i in range(n_shards):
        rp = ds_dir / f"shard_{sh_i:04d}.parquet"
        if not rp.is_file():
            all_present = False
            break
        pf = pq.ParquetFile(rp)
        nrows = pf.metadata.num_rows
        total_rows_on_disk += nrows
        shard_recs.append({
            "file": rp.name,
            "rows": nrows,
            "size_bytes": rp.stat().st_size,
            "sha256": _sha256_file(rp),
        })

    result: Dict[str, Any] = {
        "dataset": pool,
        "rows": total_rows_on_disk,
        "shards": shard_recs,
        "total_gib": round(sum(s["size_bytes"] for s in shard_recs) / float(1024**3), 4),
        "elapsed_s": round(time.monotonic() - t_pool0, 1),
        "rejected_pixel_health": total_rejected,
        "smoke": bool(smoke),
        "engine": setup_meta,
    }
    if all_present and not smoke:
        lp_done = tmp_out / f"{pool}_DONE.json"
        lp_done.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _mirror_verified(lp_done, done_path)
        lp_done.unlink(missing_ok=True)
        print(f"[DONE] {pool}: {total_rows_on_disk:,} rows | {result['total_gib']:.3f} GiB -> {done_path}", flush=True)
    else:
        print(f"[PARTIAL/SMOKE] {pool}: {len(shard_recs)}/{n_shards} shards present ({total_rows_on_disk:,} rows)", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, choices=sorted(RECOMMENDED_WAVE_C_PRESETS.keys()))
    ap.add_argument("--dst-root", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-root", default="/tmp/wave_c_synth")
    ap.add_argument("--count", type=int, default=None, help="Override pool target image count")
    ap.add_argument("--rows-per-shard", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--pad-bucket-cap", type=int, default=160, help="Coalesce shorter caption lengths into one static compile bucket")
    ap.add_argument("--webp-quality", type=int, default=94)
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="Run 12-image multi-aspect end-to-end smoke check")
    ap.add_argument("--hf-audit-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-audit-prefix", default="audits/wave_c_live")
    args = ap.parse_args()

    res = synthesize_pool(
        args.pool,
        dst_root=Path(args.dst_root),
        tmp_root=Path(args.tmp_root),
        count=args.count,
        rows_per_shard=args.rows_per_shard,
        batch_size=args.batch_size,
        pad_bucket_cap=args.pad_bucket_cap,
        webp_quality=args.webp_quality,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        smoke=args.smoke,
        hf_audit_repo=args.hf_audit_repo,
        hf_audit_prefix=args.hf_audit_prefix,
    )
    print(json.dumps(res, indent=2), flush=True)
    print("=== WAVE_C_EXIT_0 ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
