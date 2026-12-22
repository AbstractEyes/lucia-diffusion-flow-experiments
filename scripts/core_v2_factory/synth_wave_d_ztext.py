#!/usr/bin/env python3
"""Wave D Pure Apache-2.0 Z-Image-Turbo OCR-Gated Scene-Text Factory (`z_text_scenes_v2` — 8,000 native 1024px).

Synthesizes native multi-aspect 1024px WebP Parquet shards using pure `Tongyi-MAI/Z-Image-Turbo`
(`Apache-2.0`, 0.8671 CVTG-2K word accuracy) on our fast `ZImageFastEngine` with a live
CPU-threaded `RapidOCR` (PP-OCRv4, Apache-2.0) exact-spelling gate + automatic seed retries!

Modes:
  - `--compare-smoke`: Runs 12 diverse text categories side-by-side under `bf16+SDPA` vs `FP8-Row+Sage`,
    scores both with RapidOCR, uploads `wave_d_ztext_smoke_compare.png` + metrics JSON to HF so we verify
    text sharpness & speed before burning full synthesis compute.
  - Production mode (`--shard-start`, `--shard-end`): Generates `rows_per_shard` OCR-verified images per
    shard (using +22% candidate headroom + up to `--max-retries` seed retries), mirrors SHA-256 verified
    zstd WebP Parquets directly to `/workspace/datasets/commercial_highres_v2/z_text_scenes_v2/`, and
    uploads Shard-0 24-tile visual audit contact sheet to HF.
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
from PIL import Image, ImageDraw, ImageOps

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from wave_b_specs import PURE_COMMERCIAL_TIERS, WAVE_B_SPECS, assign_v2_split, compute_dhash64
from wave_d_text_prompts import (
    WaveDTextItem,
    build_wave_d_text_plan,
    ocr_passes_strict_gate,
    score_ocr_against_target,
)
from z_image_fast_engine import (
    RECOMMENDED_WAVE_C_PRESETS,
    ZImageFastRunner,
    ZImageFastTransformer,
    apply_selective_fp8,
    bulk_encode_prompts_qwen3,
    get_sage_attn_fn,
)


import queue


class _RapidOCRRunner:
    """Thread-safe parallel RapidOCR wrapper (Apache-2.0 PP-OCRv4 on ONNXRuntime CPU).

    Caps ONNXRuntime intra/inter threads per instance (avoiding 256-512 thread futex
    thrashing on container cgroups) and runs a dedicated pool of workers for batch OCR.
    """

    def __init__(self, num_workers: int = 4, intra_threads: int = 2) -> None:
        self._num_workers = max(1, int(num_workers))
        self._pool: queue.Queue[Any] = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=self._num_workers)
        self.backend = "rapidocr_onnxruntime"

        def _make_engine() -> Any:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
                try:
                    return RapidOCR(intra_op_num_threads=int(intra_threads), inter_op_num_threads=1)
                except TypeError:
                    return RapidOCR()
            except Exception:
                from rapidocr import RapidOCR  # type: ignore
                self.backend = "rapidocr"
                return RapidOCR()

        for _ in range(self._num_workers):
            self._pool.put(_make_engine())

    @staticmethod
    def _extract_text(res: Any) -> str:
        # rapidocr_onnxruntime returns (list_of_[box, txt, score], elapse)
        if isinstance(res, tuple):
            items = res[0]
            if not items:
                return ""
            return " ".join(str(x[1]) for x in items if len(x) >= 2 and x[1])
        # rapidocr>=2 returns RapidOCROutput with .txts
        txts = getattr(res, "txts", None)
        if txts:
            return " ".join(str(t) for t in txts if t)
        return ""

    def read_text(self, im: Image.Image) -> str:
        arr = np.asarray(im.convert("RGB"))
        eng = self._pool.get()
        try:
            res = eng(arr)
        finally:
            self._pool.put(eng)
        return self._extract_text(res)

    def read_batch(self, imgs: Sequence[Image.Image]) -> List[str]:
        if not imgs:
            return []
        if len(imgs) == 1 or self._num_workers <= 1:
            return [self.read_text(im) for im in imgs]
        return list(self._executor.map(self.read_text, imgs))

    def close(self) -> None:
        self._executor.shutdown(wait=False)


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


def _passes_pixel_health(im: Image.Image) -> bool:
    arr = np.asarray(im.resize((128, 128), Image.Resampling.BILINEAR).convert("RGB"), dtype=np.float32)
    if not np.isfinite(arr).all():
        return False
    if float(arr.std()) < 10.0:
        return False
    if float(arr.mean()) < 4.0 or float(arr.mean()) > 251.0:
        return False
    return True


def _encode_webp(im: Image.Image, quality: int = 94) -> Tuple[bytes, int, int]:
    rgb = im.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue(), rgb.size[0], rgb.size[1]


def _upload_hf_audit(path: Path, hf_repo: str, hf_prefix: str, msg: str) -> None:
    tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if tok and hf_repo:
        from huggingface_hub import HfApi
        HfApi(token=tok).upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{hf_prefix.rstrip('/')}/{path.name}",
            repo_id=hf_repo,
            repo_type="dataset",
            commit_message=msg,
        )
        print(f"[HF] Uploaded {path.name} -> {hf_repo}::{hf_prefix}/{path.name}", flush=True)


def _render_24_audit_sheet(
    tiles: Sequence[Tuple[str, Image.Image]],
    out_path: Path,
    title: str,
) -> None:
    picked = list(tiles[:24])
    if not picked:
        return
    cols = 6
    rows = (len(picked) + cols - 1) // cols
    tw, th = 320, 320
    pad, hdr_h, cap_h = 8, 42, 24
    W = pad + cols * (tw + pad)
    H = hdr_h + rows * (th + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill=(235, 242, 255))
    for i, (lbl, im) in enumerate(picked):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = hdr_h + r * (th + cap_h + pad)
        thumb = ImageOps.contain(im.convert("RGB"), (tw, th), method=Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x + (tw - thumb.width) // 2, y + (th - thumb.height) // 2))
        draw.text((x + 2, y + th + 3), lbl[:44], fill=(195, 212, 230))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _build_z_turbo_runner(
    *,
    device: torch.device,
    all_items: Sequence[WaveDTextItem],
    pending_indices: Sequence[int],
    fp8_mode: str,
    attn_backend: str,
    steps: int,
    shift: float,
    batch_size: int,
    compile_blocks: bool = True,
    text_batch_size: int = 32,
) -> Tuple[ZImageFastRunner, Dict[int, torch.Tensor], Dict[str, Any]]:
    from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline

    t0 = time.monotonic()
    print(f"[z_text_scenes_v2] Loading Tongyi-MAI/Z-Image-Turbo for Phase-1 Qwen3 encoding...", flush=True)
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)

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
        f"[z_text_scenes_v2] Phase-1 Qwen3 encoded {len(pending_prompts):,} prompts in {te_sec:.1f}s "
        f"({1000.0 * te_sec / max(1, len(pending_prompts)):.2f} ms/prompt)",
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
        print("[z_text_scenes_v2] sageattention unavailable -> falling back to SDPA", flush=True)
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
        "steps": int(steps),
        "shift": float(shift),
        "text_encode_sec": round(te_sec, 2),
        "setup_sec": round(time.monotonic() - t0, 2),
    }
    print(f"[z_text_scenes_v2] Engine ready in {meta['setup_sec']:.1f}s | {meta}", flush=True)
    return runner, embed_map, meta


def run_compare_smoke(
    *,
    tmp_root: Path,
    steps: int = 9,
    shift: float = 3.0,
    batch_size: int = 4,
    hf_audit_repo: str = "AbstractPhil/qwen-image-edit-extractions-prep",
    hf_audit_prefix: str = "audits/wave_d_text",
) -> Dict[str, Any]:
    """Compare pure bf16+SDPA vs FP8-Row+Sage on 12 diverse text categories with RapidOCR accuracy."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    tmp_root.mkdir(parents=True, exist_ok=True)

    items = build_wave_d_text_plan("z_text_scenes_v2", 12, seed=20261222)
    # Use 1024x1024 for fair single-compile apples-to-apples speed + OCR check
    items_sq = [
        WaveDTextItem(
            index=it.index, sample_id=it.sample_id, pool=it.pool, category=it.category,
            bucket_name="1024x1024", width=1024, height=1024, seed=it.seed,
            target_text=it.target_text, target_lines=it.target_lines, prompt=it.prompt, style_hint=it.style_hint,
        )
        for it in items
    ]
    ocr = _RapidOCRRunner()
    arms = [
        ("bf16_sdpa", "none", "sdpa"),
        ("fp8row_sage", "native_rowwise", "sage"),
    ]
    arm_imgs: Dict[str, List[Image.Image]] = {}
    arm_stats: Dict[str, Any] = {}

    for arm_name, fp8_m, attn_m in arms:
        runner, emb_map, meta = _build_z_turbo_runner(
            device=device,
            all_items=items_sq,
            pending_indices=list(range(len(items_sq))),
            fp8_mode=fp8_m,
            attn_backend=attn_m,
            steps=steps,
            shift=shift,
            batch_size=batch_size,
            compile_blocks=True,
        )
        embs = [emb_map[i] for i in range(len(items_sq))]
        seeds = [it.seed for it in items_sq]
        # Warmup 4 images (compiled) then measure full 12
        _, _ = runner.generate_from_embeds(embs[:4], seeds[:4], height=1024, width=1024, num_inference_steps=steps, batch_size=batch_size, pad_bucket_cap=160)
        torch.cuda.synchronize()
        t_gen = time.monotonic()
        imgs, _ = runner.generate_from_embeds(embs, seeds, height=1024, width=1024, num_inference_steps=steps, batch_size=batch_size, pad_bucket_cap=160)
        torch.cuda.synchronize()
        gen_s = time.monotonic() - t_gen
        arm_imgs[arm_name] = imgs

        n_pass, n_exact = 0, 0
        char_accs, word_recs = [], []
        per_row = []
        for it, im in zip(items_sq, imgs):
            det = ocr.read_text(im)
            ok, sc = ocr_passes_strict_gate(it.target_text, det)
            n_pass += int(ok)
            n_exact += int(sc["exact"])
            char_accs.append(float(sc["char_acc"]))
            word_recs.append(float(sc["word_recall"]))
            per_row.append({"cat": it.category, "target": it.target_text, "ocr": det, "ok": ok, **sc})

        arm_stats[arm_name] = {
            "meta": meta,
            "sec_total": round(gen_s, 2),
            "sec_per_img": round(gen_s / len(items_sq), 3),
            "img_per_hr": round(3600.0 * len(items_sq) / max(gen_s, 1e-3), 1),
            "ocr_pass_rate": round(n_pass / len(items_sq), 4),
            "ocr_exact_rate": round(n_exact / len(items_sq), 4),
            "mean_word_recall": round(float(np.mean(word_recs)), 4),
            "mean_char_acc": round(float(np.mean(char_accs)), 4),
            "rows": per_row,
        }
        del runner, emb_map
        gc.collect()
        torch.cuda.empty_cache()

    # Render crisp side-by-side 6x4 (12 pairs) visual audit comparison sheet
    tw, th = 320, 320
    pad, hdr_h, cap_h = 8, 52, 34
    cols = 4  # 2 prompt pairs per row: (bf16, fp8) | (bf16, fp8)
    nrows = 6
    canvas = Image.new("RGB", (pad + cols * (tw + pad), hdr_h + nrows * (th + cap_h + pad) + pad), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    s_bf = arm_stats["bf16_sdpa"]
    s_fp = arm_stats["fp8row_sage"]
    draw.text(
        (12, 8),
        f"WAVE D Z-IMAGE-TURBO SMOKE COMPARE (1024px, {steps} steps) | "
        f"bf16+SDPA: {s_bf['ocr_pass_rate']*100:.0f}% pass ({s_bf['sec_per_img']:.2f}s/img) vs "
        f"FP8-Row+Sage: {s_fp['ocr_pass_rate']*100:.0f}% pass ({s_fp['sec_per_img']:.2f}s/img)",
        fill=(255, 226, 150),
    )
    draw.text((12, 30), "Col 1: bf16+SDPA | Col 2: FP8-Row+Sage || Col 3: bf16+SDPA | Col 4: FP8-Row+Sage", fill=(185, 200, 220))
    for i, it in enumerate(items_sq):
        r = i // 2
        base_c = (i % 2) * 2
        for off, aname in enumerate(("bf16_sdpa", "fp8row_sage")):
            x = pad + (base_c + off) * (tw + pad)
            y = hdr_h + r * (th + cap_h + pad)
            thumb = ImageOps.contain(arm_imgs[aname][i].convert("RGB"), (tw, th), method=Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x + (tw - thumb.width) // 2, y + (th - thumb.height) // 2))
            rr = arm_stats[aname]["rows"][i]
            badge = "PASS" if rr["ok"] else "FAIL"
            col_txt = (120, 240, 150) if rr["ok"] else (255, 115, 115)
            draw.text((x + 2, y + th + 2), f"[{badge}] {it.target_text}"[:42], fill=col_txt)
            draw.text((x + 2, y + th + 17), f"OCR: {rr['ocr']}"[:42], fill=(190, 200, 215))

    sheet_p = tmp_root / "wave_d_ztext_smoke_compare.png"
    canvas.save(sheet_p, format="PNG")
    metrics_p = tmp_root / "wave_d_ztext_smoke_metrics.json"
    rec = {
        "bf16_sdpa": {k: v for k, v in s_bf.items() if k != "rows"},
        "fp8row_sage": {k: v for k, v in s_fp.items() if k != "rows"},
        "recommended_mode": (
            "fp8row_sage"
            if (s_fp["ocr_pass_rate"] >= s_bf["ocr_pass_rate"] - 0.085 and s_fp["mean_char_acc"] >= s_bf["mean_char_acc"] - 0.03)
            else "bf16_sdpa"
        ),
        "details": {"bf16_sdpa": s_bf["rows"], "fp8row_sage": s_fp["rows"]},
    }
    metrics_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    _upload_hf_audit(sheet_p, hf_audit_repo, hf_audit_prefix, "Wave D Z-Image-Turbo smoke OCR compare sheet")
    _upload_hf_audit(metrics_p, hf_audit_repo, hf_audit_prefix, "Wave D Z-Image-Turbo smoke OCR metrics")
    return rec


def synthesize_ztext_pool(
    *,
    dst_root: Path,
    tmp_root: Path,
    count: int = 8000,
    rows_per_shard: int = 500,
    batch_size: int = 4,
    pad_bucket_cap: int = 160,
    webp_quality: int = 94,
    fp8_mode: str = "native_rowwise",
    attn_backend: str = "sage",
    steps: int = 9,
    shift: float = 3.0,
    max_retries: int = 2,
    shard_start: int = 0,
    shard_end: Optional[int] = None,
    hf_audit_repo: str = "AbstractPhil/qwen-image-edit-extractions-prep",
    hf_audit_prefix: str = "audits/wave_d_text",
) -> Dict[str, Any]:
    pool = "z_text_scenes_v2"
    spec = WAVE_B_SPECS[pool]
    assert spec["license_tier"] in PURE_COMMERCIAL_TIERS
    ds_dir = dst_root / pool
    done_path = ds_dir / "_DONE.json"
    if done_path.is_file():
        prev = json.loads(done_path.read_text(encoding="utf-8"))
        print(f"[SKIP] {pool} already complete ({prev.get('rows', 0):,} rows)", flush=True)
        return prev

    ds_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = tmp_root / pool
    tmp_out.mkdir(parents=True, exist_ok=True)

    # +22% candidate headroom per shard so OCR rejections still pack full 500-row shards cleanly!
    n_shards = (int(count) + int(rows_per_shard) - 1) // int(rows_per_shard)
    cand_per_shard = int(round(rows_per_shard * 1.22))
    all_items = build_wave_d_text_plan(pool, n_shards * cand_per_shard, seed=20261222)
    s_end = n_shards if shard_end is None else min(n_shards, int(shard_end))

    pending_shards: List[Tuple[int, int, int, int]] = []
    pending_indices: List[int] = []
    for sh_i in range(int(shard_start), s_end):
        target_sh = min(int(rows_per_shard), int(count) - sh_i * int(rows_per_shard))
        if target_sh <= 0:
            continue
        rem_pq = ds_dir / f"shard_{sh_i:04d}.parquet"
        if rem_pq.is_file() and rem_pq.stat().st_size > 1024:
            print(f"  [{pool}] Resume: shard_{sh_i:04d}.parquet already exists -> skip", flush=True)
            continue
        c0 = sh_i * cand_per_shard
        c1 = c0 + cand_per_shard
        pending_shards.append((sh_i, target_sh, c0, c1))
        pending_indices.extend(range(c0, c1))

    t_pool0 = time.monotonic()
    setup_meta: Dict[str, Any] = {}
    tot_ocr_pass, tot_ocr_retry_pass, tot_ocr_fail = 0, 0, 0

    if pending_shards:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 256
        device = torch.device("cuda")

        ocr_runner = _RapidOCRRunner()
        print(f"[{pool}] RapidOCR ready ({ocr_runner.backend})", flush=True)

        runner, embed_map, setup_meta = _build_z_turbo_runner(
            device=device,
            all_items=all_items,
            pending_indices=pending_indices,
            fp8_mode=fp8_mode,
            attn_backend=attn_backend,
            steps=steps,
            shift=shift,
            batch_size=batch_size,
        )
        encode_pool = ThreadPoolExecutor(max_workers=8)
        try:
            for sh_i, target_sh, c0, c1 in pending_shards:
                t_sh0 = time.monotonic()
                sh_cands = all_items[c0:c1]
                # Group candidates by (W, H) for zero-recompile static aspect buckets
                by_wh: Dict[Tuple[int, int], List[WaveDTextItem]] = collections.defaultdict(list)
                for it in sh_cands:
                    by_wh[(it.width, it.height)].append(it)

                accepted: List[Tuple[WaveDTextItem, Image.Image, str, Dict[str, Any]]] = []
                sh_pass_first, sh_pass_retry, sh_fail = 0, 0, 0

                for (w, h), bucket_items in sorted(by_wh.items()):
                    if len(accepted) >= target_sh:
                        for it in bucket_items:
                            embed_map.pop(it.index, None)
                        continue
                    retry_queue: List[WaveDTextItem] = []
                    # First pass in sub-batches of 32 so we can stop early once shard target is met!
                    for bi in range(0, len(bucket_items), 32):
                        if len(accepted) >= target_sh:
                            break
                        sub = bucket_items[bi : bi + 32]
                        b_embs = [embed_map[it.index] for it in sub]
                        b_seeds = [it.seed for it in sub]
                        imgs, _ = runner.generate_from_embeds(
                            b_embs, b_seeds, height=h, width=w,
                            num_inference_steps=steps, batch_size=batch_size,
                            pad_bucket_cap=pad_bucket_cap if pad_bucket_cap > 0 else None,
                        )
                        healthy_idx = [i for i, im in enumerate(imgs) if _passes_pixel_health(im)]
                        healthy_dets = ocr_runner.read_batch([imgs[i] for i in healthy_idx])
                        det_by_idx = dict(zip(healthy_idx, healthy_dets))
                        for i, (it, im) in enumerate(zip(sub, imgs)):
                            if i not in det_by_idx:
                                retry_queue.append(it)
                                continue
                            det = det_by_idx[i]
                            ok, sc = ocr_passes_strict_gate(it.target_text, det)
                            if ok:
                                accepted.append((it, im, det, sc))
                                sh_pass_first += 1
                            else:
                                retry_queue.append(it)

                    # Bucket-level batched retry rounds (keeps full batch_size=4, avoids B=1/2/3 churn)
                    for r_attempt in range(1, int(max_retries) + 1):
                        if not retry_queue or len(accepted) >= target_sh:
                            break
                        need = target_sh - len(accepted)
                        r_batch = retry_queue[: max(need + 16, batch_size)]
                        r_embs = [embed_map[it.index] for it in r_batch]
                        r_seeds = [it.seed + r_attempt * 10_000_000 for it in r_batch]
                        r_imgs, _ = runner.generate_from_embeds(
                            r_embs, r_seeds, height=h, width=w,
                            num_inference_steps=steps, batch_size=min(batch_size, len(r_batch)),
                            pad_bucket_cap=pad_bucket_cap if pad_bucket_cap > 0 else None,
                        )
                        healthy_idx = [i for i, im in enumerate(r_imgs) if _passes_pixel_health(im)]
                        healthy_dets = ocr_runner.read_batch([r_imgs[i] for i in healthy_idx])
                        det_by_idx = dict(zip(healthy_idx, healthy_dets))
                        next_retry: List[WaveDTextItem] = []
                        for i, (it, im) in enumerate(zip(r_batch, r_imgs)):
                            if i not in det_by_idx:
                                next_retry.append(it)
                                continue
                            det = det_by_idx[i]
                            ok, sc = ocr_passes_strict_gate(it.target_text, det)
                            if ok:
                                accepted.append((it, im, det, sc))
                                sh_pass_retry += 1
                            else:
                                next_retry.append(it)
                        retry_queue = next_retry
                    sh_fail += len(retry_queue)

                    print(
                        f"  [{pool}] shard_{sh_i:04d} {w}x{h}: acc={min(len(accepted), target_sh)}/{target_sh} "
                        f"(1st={sh_pass_first}, retry={sh_pass_retry}, rej={sh_fail}) | {time.monotonic()-t_sh0:.1f}s",
                        flush=True,
                    )
                    for it in bucket_items:
                        embed_map.pop(it.index, None)

                accepted = accepted[:target_sh]
                accepted.sort(key=lambda t: t[0].index)
                tot_ocr_pass += sh_pass_first
                tot_ocr_retry_pass += sh_pass_retry
                tot_ocr_fail += sh_fail

                if len(accepted) < max(8, int(target_sh * 0.70)):
                    raise RuntimeError(
                        f"[{pool}] Aborting shard_{sh_i:04d}: only {len(accepted)}/{target_sh} passed OCR gate "
                        f"(first={sh_pass_first}, retry={sh_pass_retry}, fail={sh_fail})"
                    )

                tier = str(spec["license_tier"])
                lic = str(spec["license"])
                val_frac = float(spec.get("val_fraction", 0.03))

                def _pack(entry: Tuple[WaveDTextItem, Image.Image, str, Dict[str, Any]]) -> Dict[str, Any]:
                    it, im, det, sc = entry
                    dh = compute_dhash64(im)
                    wb, w_enc, h_enc = _encode_webp(im, quality=webp_quality)
                    return {
                        "sample_id": it.sample_id,
                        "dataset": pool,
                        "source": pool,
                        "source_id": f"{it.category}:{it.bucket_name}:seed={it.seed}",
                        "split": assign_v2_split(it.sample_id, val_fraction=val_frac),
                        "license_tier": tier,
                        "license": lic,
                        "width": w_enc,
                        "height": h_enc,
                        "rendered_text": it.target_text,
                        "ocr_detected": det[:300],
                        "ocr_char_acc": float(sc.get("char_acc", 1.0)),
                        "helper_caption": it.prompt[:600],
                        "dhash64": str(dh),
                        "image_webp": wb,
                    }

                rows = list(encode_pool.map(_pack, accepted))
                if sh_i == 0 and accepted:
                    step_pick = max(1, len(accepted) // 24)
                    tiles = [
                        (f"{it.category[:12]} | \"{it.target_text[:22]}\" ({sc['char_acc']:.2f})", im)
                        for it, im, _, sc in accepted[::step_pick][:24]
                    ]
                    ap = tmp_out / f"wave_d_{pool}_shard0000_audit.png"
                    _render_24_audit_sheet(
                        tiles, ap,
                        f"WAVE D LIVE AUDIT — {pool} shard_0000 | OCR-Verified ({sh_pass_first} 1st + {sh_pass_retry} retry / {sh_fail} rej)",
                    )
                    _upload_hf_audit(ap, hf_audit_repo, hf_audit_prefix, f"Wave D live audit sheet: {ap.name}")

                sh_name = f"shard_{sh_i:04d}.parquet"
                lp = tmp_out / f"{pool}_{sh_name}"
                rp = ds_dir / sh_name
                pq.write_table(pa.Table.from_pylist(rows), lp, compression="zstd")
                del rows, accepted
                gc.collect()
                sz, _ = _mirror_verified(lp, rp)
                lp.unlink(missing_ok=True)
                dt_sh = time.monotonic() - t_sh0
                n_acc = sh_pass_first + sh_pass_retry
                print(
                    f"  [{pool}] mirrored {sh_name}: {min(n_acc, target_sh)}/{target_sh} OCR-verified "
                    f"(1st={sh_pass_first}, retry={sh_pass_retry}, rej={sh_fail}) | {sz/(1024**2):.1f} MiB | "
                    f"{dt_sh:.1f}s ({dt_sh/max(1, min(n_acc, target_sh)):.2f} s/kept)",
                    flush=True,
                )
        finally:
            encode_pool.shutdown(wait=True)
            ocr_runner.close()
            del runner
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    shard_recs: List[Dict[str, Any]] = []
    all_present = True
    tot_rows = 0
    for sh_i in range(n_shards):
        rp = ds_dir / f"shard_{sh_i:04d}.parquet"
        if not rp.is_file():
            all_present = False
            break
        pf = pq.ParquetFile(rp)
        nr = pf.metadata.num_rows
        tot_rows += nr
        shard_recs.append({"file": rp.name, "rows": nr, "size_bytes": rp.stat().st_size, "sha256": _sha256_file(rp)})

    result = {
        "dataset": pool,
        "rows": tot_rows,
        "shards": shard_recs,
        "total_gib": round(sum(s["size_bytes"] for s in shard_recs) / float(1024**3), 4),
        "elapsed_s": round(time.monotonic() - t_pool0, 1),
        "ocr_first_pass": tot_ocr_pass,
        "ocr_retry_pass": tot_ocr_retry_pass,
        "ocr_rejected": tot_ocr_fail,
        "engine": setup_meta,
    }
    if all_present:
        lp_done = tmp_out / f"{pool}_DONE.json"
        lp_done.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _mirror_verified(lp_done, done_path)
        lp_done.unlink(missing_ok=True)
        print(f"[DONE] {pool}: {tot_rows:,} OCR-verified rows | {result['total_gib']:.3f} GiB -> {done_path}", flush=True)
    else:
        print(f"[PARTIAL] {pool}: {len(shard_recs)}/{n_shards} shards present ({tot_rows:,} rows)", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dst-root", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-root", default="/tmp/wave_d_ztext")
    ap.add_argument("--count", type=int, default=8000)
    ap.add_argument("--rows-per-shard", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--pad-bucket-cap", type=int, default=160)
    ap.add_argument("--webp-quality", type=int, default=94)
    ap.add_argument("--fp8-mode", default="native_rowwise", choices=["none", "native_rowwise", "native_tensorwise"])
    ap.add_argument("--attn-backend", default="sage", choices=["sage", "sdpa"])
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=None)
    ap.add_argument("--compare-smoke", action="store_true", help="Compare bf16+SDPA vs FP8-Row+Sage on 12 text prompts")
    ap.add_argument("--hf-audit-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-audit-prefix", default="audits/wave_d_text")
    args = ap.parse_args()

    if args.compare_smoke:
        rec = run_compare_smoke(
            tmp_root=Path(args.tmp_root),
            steps=int(args.steps),
            shift=float(args.shift),
            batch_size=int(args.batch_size),
            hf_audit_repo=args.hf_audit_repo,
            hf_audit_prefix=args.hf_audit_prefix,
        )
        print(json.dumps(rec, indent=2), flush=True)
        print("=== WAVE_D_SMOKE_EXIT_0 ===", flush=True)
        return 0

    res = synthesize_ztext_pool(
        dst_root=Path(args.dst_root),
        tmp_root=Path(args.tmp_root),
        count=int(args.count),
        rows_per_shard=int(args.rows_per_shard),
        batch_size=int(args.batch_size),
        pad_bucket_cap=int(args.pad_bucket_cap),
        webp_quality=int(args.webp_quality),
        fp8_mode=str(args.fp8_mode),
        attn_backend=str(args.attn_backend),
        steps=int(args.steps),
        shift=float(args.shift),
        max_retries=int(args.max_retries),
        shard_start=int(args.shard_start),
        shard_end=args.shard_end,
        hf_audit_repo=args.hf_audit_repo,
        hf_audit_prefix=args.hf_audit_prefix,
    )
    print(json.dumps(res, indent=2), flush=True)
    print("=== WAVE_D_ZTEXT_EXIT_0 ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
