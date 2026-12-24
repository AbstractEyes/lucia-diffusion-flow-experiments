#!/usr/bin/env python3
"""Stage 0 Unified Multi-Aspect Triple-Depth Cache Builder for `chicken-run-v2` (417,207 rows).

Decoupled, shard-atomic, 100%-resumable multi-GPU DDP cache builder supporting:
  - `--phase index`:  Rank 0 builds verified master index + 722 shard metadata JSONs (~8s).
  - `--phase text`:   All ranks encode Qwen/Qwen3.5-2B + Lucia 2B LoRA prompt/caption + all 3
                      aligned SceneDoc depths (`quick`, `medium`, `deep`) into
                      `<cache_dir>/text_3depth/s{0000..0721}.pt` + `uncond.pt` + `val256_text.pt`.
                      Runs purely off `/workspace` Parquets (ZERO image downloads!).
  - `--phase vision`: All ranks stream each of the 722 HF Parquet shards ONCE (with background
                      HTTP/2 curl prefetch + PAR1 verification + hf_hub_download fallback and
                      immediate `/tmp` cleanup), decode WebPs in parallel, encode homogeneous-bucket
                      FLUX.2 VAE latents for ALL 3 resolutions (`256`, `512`, `1024` w/ min_side>=768),
                      and run Depth-Anything-V2-Small + GPU L0 + multi-threaded CPU L2 ONCE at the
                      512px bucket grid (`geo512`). Also caches `val256_vision_{256,512,1024}.pt`.
  - `--phase all`:    Runs `index -> text -> vision` end-to-end.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import gc
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageOps

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit.lucia_scene import (  # noqa: E402
    parse_lucia_document,
    render_with_section_spans,
)
from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    BUCKETS_256,
    BUCKETS_512,
    BUCKETS_1024,
    MAX_CLUSTERS,
    MAX_DOC_TOKENS,
    MAX_SCENE_SECTIONS,
    MAX_SEQ_LEN,
    _normalize_flux2_latents,
)
from lucia_flow_exp.chicken_run.core_v2_store import (  # noqa: E402
    BUCKET_LIST_BY_STAGE,
    bucket_index_for_stage,
    build_master_core_v2_index,
)
from lucia_flow_exp.chicken_run.reasoning_crucible import (  # noqa: E402
    render_scenedoc_truncated_to_quick_budget,
    render_scenedoc_without_optics,
)
from lucia_flow_exp.imprint_3d.blob_undertone import extract_undertone_from_real_image  # noqa: E402
from lucia_flow_exp.imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth  # noqa: E402
import train_chicken_run_apache_ddp as td  # noqa: E402


# --------------------------------------------------------------------------- Atomic Save & Fast Shard Download

def _atomic_torch_save(obj: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, dst)


def _verify_parquet_magic(path: Path) -> bool:
    try:
        sz = path.stat().st_size
        if sz < 16:
            return False
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(-4, os.SEEK_END)
            tail = f.read(4)
        return head == b"PAR1" and tail == b"PAR1"
    except OSError:
        return False


def download_hf_parquet_shard(
    repo_id: str,
    shard_path: str,
    dst_dir: Path,
    hf_token: str,
) -> Path:
    """Fast, stall-proof HTTP/2 curl download with PAR1 check + hf_hub_download fallback."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{repo_id.replace('/', '__')}__{shard_path.replace('/', '__')}"
    out_p = dst_dir / safe_name
    if out_p.is_file() and _verify_parquet_magic(out_p):
        return out_p

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{shard_path}"
    tmp_p = out_p.with_suffix(".parquet.dl")
    headers = ["-H", f"Authorization: Bearer {hf_token}"] if hf_token else []
    for attempt in range(4):
        try:
            cmd = [
                "curl", "-fsSL", "--http2",
                "--retry", "3", "--retry-delay", "2",
                "--connect-timeout", "20", "--speed-limit", "50000", "--speed-time", "30",
                "--max-time", "240",
                *headers, "-o", str(tmp_p), url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=260)
            if res.returncode == 0 and _verify_parquet_magic(tmp_p):
                os.replace(tmp_p, out_p)
                return out_p
        except Exception:
            pass
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        time.sleep(1.5 * (attempt + 1))

    # Fallback: huggingface_hub
    from huggingface_hub import hf_hub_download
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=shard_path,
            repo_type="dataset",
            token=hf_token or None,
        )
    )
    if not _verify_parquet_magic(cached):
        raise RuntimeError(f"Corrupt downloaded Parquet for {repo_id}/{shard_path}: {cached}")
    return cached


def _extract_img_bytes(val: Any) -> bytes:
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    if isinstance(val, dict) and val.get("bytes"):
        return bytes(val["bytes"])
    raise ValueError(f"Unsupported image cell type: {type(val)}")


def _decode_rgb_raw(raw_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def _fit_resize_rgb(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    if im.size == (target_w, target_h):
        return im
    return ImageOps.fit(im, (int(target_w), int(target_h)), method=Image.Resampling.LANCZOS)


def _fit_l2_worker(job: Tuple[np.ndarray, int, int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    d_np, lat_h, lat_w, seed_val = job
    bu2, _ = fit_primitive_blobs_from_masks_and_depth(
        torch.from_numpy(d_np),
        None,
        out_h=int(lat_h),
        out_w=int(lat_w),
        patch_size=2,
        max_instances=MAX_CLUSTERS,
        shape_policy="random",
        seed=int(seed_val),
    )
    return (
        bu2.undertone.to(dtype=torch.float16),
        bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8),
    )


def _load_latent_stats(stats_path: Path, hf_token: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if not stats_path.is_file():
        from huggingface_hub import hf_hub_download
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        dl = hf_hub_download("AbstractPhil/lucia-diffusion-chicken-run", "latent_stats_apache.json", token=hf_token or None)
        stats_path.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")
    d = json.loads(stats_path.read_text(encoding="utf-8"))
    return torch.tensor(d["mean_32"], dtype=torch.float32), torch.tensor(d["std_32"], dtype=torch.float32)


# --------------------------------------------------------------------------- Phase 1: Text + Triple-Depth SceneDocs

@torch.no_grad()
def run_text_phase_ddp(
    *,
    cache_root: Path,
    rank: int,
    world: int,
    device: torch.device,
    seed: int,
    prompt_bs: int = 128,
    doc_bs: int = 96,
    max_shards: int = 0,
) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    txt_dir = cache_root / "text_3depth"
    txt_dir.mkdir(parents=True, exist_ok=True)
    shard_specs = json.loads((cache_root / "shard_specs.json").read_text(encoding="utf-8"))
    if max_shards > 0:
        shard_specs = shard_specs[: int(max_shards)]

    my_pending: List[Dict[str, Any]] = []
    for sp in shard_specs:
        sid = int(sp["shard_id"])
        if sid % max(1, world) != rank:
            continue
        if not (txt_dir / f"s{sid:04d}.pt").is_file():
            my_pending.append(sp)

    need_uncond = (rank == 0) and (not (txt_dir / "uncond.pt").is_file())
    need_val = (rank == 0) and (not (txt_dir / "val256_text.pt").is_file())
    local_work = 1 if (my_pending or need_uncond or need_val) else 0
    if dist.is_initialized():
        w_t = torch.tensor([local_work], device=device, dtype=torch.int32)
        dist.all_reduce(w_t, op=dist.ReduceOp.MAX)
        if int(w_t.item()) == 0:
            if rank == 0:
                print(f"[TEXT-CACHE] All {len(shard_specs)} shards + uncond + val256_text already complete!", flush=True)
            return
    elif local_work == 0:
        print(f"[TEXT-CACHE] All {len(shard_specs)} shards + uncond + val256_text already complete!", flush=True)
        return

    t0 = time.monotonic()
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        if vram_gb < 44.0:
            prompt_bs = min(int(prompt_bs), 96)
            doc_bs = min(int(doc_bs), 64)
        if rank == 0:
            print(f"[TEXT-CACHE] VRAM={vram_gb:.1f}GB | prompt_bs={prompt_bs} | doc_bs={doc_bs} | world={world}", flush=True)
    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, lora_id).merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    def _encode_primary_ragged(texts: Sequence[str], bs: int = prompt_bs) -> Tuple[torch.Tensor, torch.Tensor]:
        n_t = len(texts)
        if n_t == 0:
            return torch.empty((0, 2048), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.int64)
        order = sorted(range(n_t), key=lambda i: len(texts[i] or ""))
        out_rows: List[Optional[torch.Tensor]] = [None] * n_t
        for s0 in range(0, n_t, bs):
            idxs = order[s0 : s0 + bs]
            sub = [texts[i] if (texts[i] and texts[i].strip()) else " " for i in idxs]
            enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            empty = am.sum(dim=1) == 0
            if bool(empty.any()):
                am[empty, 0] = 1
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16).cpu()
            am_c = am.bool().cpu()
            for bi, oi in enumerate(idxs):
                vl = max(1, int(am_c[bi].sum().item()))
                out_rows[oi] = h[bi, :vl].contiguous()
        chunks = [t for t in out_rows if t is not None]
        offs = [0]
        tot = 0
        for t in chunks:
            tot += int(t.shape[0])
            offs.append(tot)
        return torch.cat(chunks, dim=0), torch.tensor(offs, dtype=torch.int64)

    def _parse_and_render(raw_docs: Sequence[str], depth_hint: str) -> List[Tuple[str, List[Tuple[Any, int, int]]]]:
        out: List[Tuple[str, List[Tuple[Any, int, int]]]] = []
        for raw in raw_docs:
            if raw and raw.strip():
                doc = parse_lucia_document(raw, depth=depth_hint)
                rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
                out.append((rtxt if rtxt.strip() else "see: scene", spans[:MAX_SCENE_SECTIONS]))
            else:
                out.append(("see: scene", []))
        return out

    def _encode_rendered_scenedocs(
        rendered_and_spans: Sequence[Tuple[str, List[Tuple[Any, int, int]]]],
        bs: int = doc_bs,
    ) -> Dict[str, torch.Tensor]:
        n_d = len(rendered_and_spans)
        rendered = [x[0] for x in rendered_and_spans]
        span_lists = [x[1] for x in rendered_and_spans]
        order = sorted(range(n_d), key=lambda i: len(rendered[i]))
        per_row: List[List[Tuple[torch.Tensor, int, int, int]]] = [[] for _ in range(n_d)]

        for s0 in range(0, n_d, bs):
            idxs = order[s0 : s0 + bs]
            enc = tok(
                [rendered[i] for i in idxs],
                padding=True, truncation=True, max_length=MAX_DOC_TOKENS,
                return_offsets_mapping=True, return_tensors="pt",
            )
            offs_b = enc.pop("offset_mapping")
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
            am_c = am.bool().cpu()
            for bi, oi in enumerate(idxs):
                offs = offs_b[bi].tolist()
                vl = int(am_c[bi].sum().item())
                items_r: List[Tuple[torch.Tensor, int, int, int]] = []
                for sec, c0, c1 in span_lists[oi]:
                    if sec.provenance == "unknown":
                        continue
                    tidx = [ti for ti in range(vl) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0) and (offs[ti][0] < c1)]
                    if not tidx:
                        continue
                    sp_h = h[bi, tidx]
                    vec = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
                    items_r.append((vec, int(sec.role_id), int(sec.facet_id), int(sec.provenance_id)))
                per_row[oi] = items_r

        se_l, sr_l, sf_l, sp_l, offs_out, tot = [], [], [], [], [0], 0
        for row_items in per_row:
            for vec, rid, fid, pid in row_items:
                se_l.append(vec)
                sr_l.append(rid)
                sf_l.append(fid)
                sp_l.append(pid)
                tot += 1
            offs_out.append(tot)
        e_t = torch.stack(se_l, dim=0) if se_l else torch.empty((0, 2048), dtype=torch.bfloat16)
        return {
            "sec_embs": e_t,
            "sec_roles": torch.tensor(sr_l, dtype=torch.uint8),
            "sec_facets": torch.tensor(sf_l, dtype=torch.uint8),
            "sec_provs": torch.tensor(sp_l, dtype=torch.uint8),
            "sec_offsets": torch.tensor(offs_out, dtype=torch.int64),
        }

    if need_uncond:
        enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids_u, am_u = enc_u["input_ids"].to(device), enc_u["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            hu = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        mu = am_u.bool()
        _atomic_torch_save({"uncond_emb": (hu * mu.unsqueeze(-1).to(hu.dtype)).cpu(), "uncond_mask": mu.cpu()}, txt_dir / "uncond.pt")
        print("[TEXT-CACHE r0] Saved uncond.pt", flush=True)

    if need_val:
        val_rows = json.loads((cache_root / "holdout_rows.json").read_text(encoding="utf-8"))
        val_texts = [it["prompt"] if it["prompt"].strip() else it["caption"] for it in val_rows]
        val_nat_c, val_nat_off = _encode_primary_ragged(val_texts)
        val_q = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_quick"] for it in val_rows], "simple"))
        val_m = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_medium"] for it in val_rows], "medium"))
        val_d = _encode_rendered_scenedocs(_parse_and_render([it["scenedoc_deep"] for it in val_rows], "deep"))
        val_d_trunc = _encode_rendered_scenedocs([
            render_scenedoc_truncated_to_quick_budget(it["scenedoc_deep"], it["scenedoc_quick"]) for it in val_rows
        ])
        val_d_no_opt = _encode_rendered_scenedocs([
            render_scenedoc_without_optics(it["scenedoc_deep"]) for it in val_rows
        ])
        _atomic_torch_save({
            "sample_ids": [it["sample_id"] for it in val_rows],
            "repo_ids": [it["repo_id"] for it in val_rows],
            "split_names": [it["split_name"] for it in val_rows],
            "existing_depths": [it["existing_depth"] for it in val_rows],
            "prompts": val_texts,
            "scenedocs_quick": [it["scenedoc_quick"] for it in val_rows],
            "scenedocs_medium": [it["scenedoc_medium"] for it in val_rows],
            "scenedocs_deep": [it["scenedoc_deep"] for it in val_rows],
            "nat_cond": val_nat_c,
            "nat_offsets": val_nat_off,
            "sec_quick": val_q,
            "sec_medium": val_m,
            "sec_deep": val_d,
            "sec_deep_trunc": val_d_trunc,
            "sec_deep_no_optics": val_d_no_opt,
        }, txt_dir / "val256_text.pt")
        print(f"[TEXT-CACHE r0] Saved val256_text.pt ({len(val_rows)} holdout rows)", flush=True)

    done_rows = 0
    t_loop = time.monotonic()
    for si, sp in enumerate(my_pending):
        sid = int(sp["shard_id"])
        rows = json.loads((cache_root / "shard_rows" / f"s{sid:04d}_meta.json").read_text(encoding="utf-8"))
        rng_sh = random.Random(seed * 131 + sid * 37)
        primary_texts = [
            r["prompt"] if (rng_sh.random() < 0.75 or not r["caption"].strip()) else r["caption"]
            for r in rows
        ]
        nat_c, nat_off = _encode_primary_ragged(primary_texts)
        sq = _encode_rendered_scenedocs(_parse_and_render([r["scenedoc_quick"] for r in rows], "simple"))
        sm = _encode_rendered_scenedocs(_parse_and_render([r["scenedoc_medium"] for r in rows], "medium"))
        sd = _encode_rendered_scenedocs(_parse_and_render([r["scenedoc_deep"] for r in rows], "deep"))

        _atomic_torch_save({
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "sample_weight_v2": torch.tensor([float(r["sample_weight_v2"]) for r in rows], dtype=torch.float32),
            "is_holdout": torch.tensor([bool(r["is_holdout"]) for r in rows], dtype=torch.bool),
            "split_id": torch.tensor([int(r["split_id"]) for r in rows], dtype=torch.int16),
            "nat_cond": nat_c,
            "nat_offsets": nat_off,
            "sec_quick_embs": sq["sec_embs"], "sec_quick_roles": sq["sec_roles"], "sec_quick_facets": sq["sec_facets"], "sec_quick_provs": sq["sec_provs"], "sec_quick_offsets": sq["sec_offsets"],
            "sec_medium_embs": sm["sec_embs"], "sec_medium_roles": sm["sec_roles"], "sec_medium_facets": sm["sec_facets"], "sec_medium_provs": sm["sec_provs"], "sec_medium_offsets": sm["sec_offsets"],
            "sec_deep_embs": sd["sec_embs"], "sec_deep_roles": sd["sec_roles"], "sec_deep_facets": sd["sec_facets"], "sec_deep_provs": sd["sec_provs"], "sec_deep_offsets": sd["sec_offsets"],
        }, txt_dir / f"s{sid:04d}.pt")
        done_rows += len(rows)
        if rank == 0 and ((si + 1) % 10 == 0 or (si + 1) == len(my_pending) or si == 0):
            el = max(time.monotonic() - t_loop, 1e-3)
            rps = done_rows / el
            rem_sh = len(my_pending) - (si + 1)
            eta_m = (rem_sh * (el / (si + 1))) / 60.0
            print(
                f"  [TEXT-CACHE r0] shard {si+1:3d}/{len(my_pending)} (s{sid:04d}, {sp['split_name'][:20]}) | "
                f"{done_rows:,} rows ({rps:.1f} rows/s/gpu) | ETA={eta_m:.1f}m",
                flush=True,
            )

    del lm, bm, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print(f"[TEXT-CACHE DONE] All ranks finished in {(time.monotonic()-t0)/60.0:.2f}m!", flush=True)


# --------------------------------------------------------------------------- Phase 2: Vision (256+512+1024 VAE + 512 3D)

@torch.no_grad()
def run_vision_phase_ddp(
    *,
    cache_root: Path,
    latent_stats_json: Path,
    hf_token: str,
    rank: int,
    world: int,
    device: torch.device,
    seed: int,
    include_1024: bool = True,
    vae_dtype: str = "fp32",
    max_shards: int = 0,
) -> None:
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    vis_dir = cache_root / "vision"
    vis_dir.mkdir(parents=True, exist_ok=True)
    mean_32, std_32 = _load_latent_stats(latent_stats_json, hf_token)
    shard_specs = json.loads((cache_root / "shard_specs.json").read_text(encoding="utf-8"))
    if max_shards > 0:
        shard_specs = shard_specs[: int(max_shards)]

    stages_to_build = ("256", "512", "1024") if include_1024 else ("256", "512")

    def _shard_is_done(sid: int) -> bool:
        if not (vis_dir / f"s{sid:04d}_geo512.pt").is_file():
            return False
        for st_k in stages_to_build:
            if not (vis_dir / f"s{sid:04d}_lat{st_k}.pt").is_file():
                return False
        return True

    my_pending: List[Dict[str, Any]] = []
    for sp in shard_specs:
        sid = int(sp["shard_id"])
        if sid % max(1, world) != rank:
            continue
        if not _shard_is_done(sid):
            my_pending.append(sp)

    need_val_vis = (rank == 0) and any(
        not (vis_dir / f"val256_vision_{st_k}.pt").is_file() for st_k in stages_to_build
    )
    local_work = 1 if (my_pending or need_val_vis) else 0
    if dist.is_initialized():
        w_t = torch.tensor([local_work], device=device, dtype=torch.int32)
        dist.all_reduce(w_t, op=dist.ReduceOp.MAX)
        if int(w_t.item()) == 0:
            if rank == 0:
                print(f"[VISION-CACHE] All {len(shard_specs)} shards + val256_vision already complete!", flush=True)
            return
    elif local_work == 0:
        print(f"[VISION-CACHE] All {len(shard_specs)} shards + val256_vision already complete!", flush=True)
        return

    t0 = time.monotonic()
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / 1e9) if device.type == "cuda" else 0.0
    if vram_gb >= 75.0 or device.type != "cuda":
        bs_256, bs_512, bs_1024, bs_v1024 = 64, 24, 8, 6
    elif vram_gb >= 44.0:
        bs_256, bs_512, bs_1024, bs_v1024 = 48, 16, 4, 4
    else:
        bs_256, bs_512, bs_1024, bs_v1024 = 32, 12, 2, 2
    local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", str(max(1, world)))))
    decode_workers = min(8, max(2, (os.cpu_count() or 16) // local_world))
    if rank == 0:
        print(
            f"[VISION-CACHE] VRAM={vram_gb:.1f}GB | vae_dtype={vae_dtype} | world={world} | "
            f"bs=(256:{bs_256}, 512:{bs_512}, 1024:{bs_1024}) | decode_workers={decode_workers}",
            flush=True,
        )

    v_dt = torch.bfloat16 if (str(vae_dtype).lower() == "bf16" and device.type == "cuda") else torch.float32
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=v_dt).to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        vae = vae.to(memory_format=torch.channels_last)
    da_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    da_mod = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", dtype=torch.bfloat16).to(device).eval().requires_grad_(False)

    dl_dir = Path(tempfile.gettempdir()) / f"core_v2_vis_dl_r{rank}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    decode_pool = concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers)
    dl_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def _encode_vae_bucket(pils_b: Sequence[Image.Image], bs: int) -> torch.Tensor:
        out_chunks: List[torch.Tensor] = []
        for i0 in range(0, len(pils_b), bs):
            sub = pils_b[i0 : i0 + bs]
            arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in sub], axis=0)
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=v_dt)
            if device.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            z_raw = vae.encode(x).latent_dist.mean.float()
            z = _normalize_flux2_latents(z_raw, mean_32, std_32).to(dtype=torch.bfloat16, device="cpu")
            out_chunks.append(z)
        return torch.cat(out_chunks, dim=0)

    def _encode_geo512_bucket(
        pils_512: Sequence[Image.Image],
        lat_h: int,
        lat_w: int,
        seed_base: int,
        bs: int = 24,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_b = len(pils_512)
        gh, gw = lat_h // 2, lat_w // 2
        u0_out = torch.empty((n_b, 16, lat_h, lat_w), dtype=torch.float16)
        u2_out = torch.empty((n_b, 16, lat_h, lat_w), dtype=torch.float16)
        cm0_out = torch.empty((n_b, gh, gw), dtype=torch.uint8)
        cm2_out = torch.empty((n_b, gh, gw), dtype=torch.uint8)
        dstd_out = torch.empty((n_b,), dtype=torch.float32)

        for i0 in range(0, n_b, bs):
            sub = pils_512[i0 : i0 + bs]
            inp = da_proc(images=sub, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = da_mod(**inp).predicted_depth
            d_r = F.interpolate(pred.float().unsqueeze(1), size=(lat_h, lat_w), mode="bilinear", align_corners=False)[:, 0]
            flat = d_r.reshape(d_r.shape[0], -1)
            lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
            hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
            d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)
            d_norm_cpu = d_norm.cpu().numpy()

            l2_futs = [
                decode_pool.submit(_fit_l2_worker, (d_norm_cpu[bi], lat_h, lat_w, seed_base + i0 + bi))
                for bi in range(len(sub))
            ]
            for bi in range(len(sub)):
                gi = i0 + bi
                bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=lat_h, out_w=lat_w, patch_size=2)
                u0_out[gi].copy_(bu0.undertone.to(dtype=torch.float16, device="cpu"))
                cm0_out[gi].copy_(bu0.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"))
                dstd_out[gi] = float(bu0.undertone[0].float().std().item())
            for bi, fut in enumerate(l2_futs):
                gi = i0 + bi
                u2_h, cm2_u8 = fut.result()
                u2_out[gi].copy_(u2_h)
                cm2_out[gi].copy_(cm2_u8)
        return u0_out, u2_out, cm0_out, cm2_out, dstd_out

    def _read_shard_images(
        pq_path: Path,
        row_indices: Sequence[int],
        expected_sids: Optional[Sequence[str]] = None,
    ) -> List[Image.Image]:
        pf = pq.ParquetFile(pq_path)
        cols = set(pf.schema_arrow.names)
        img_col = "image" if "image" in cols else ("image_bytes" if "image_bytes" in cols else next(c for c in cols if "image" in c.lower()))
        has_sid = "sample_id" in cols and expected_sids is not None
        tbl = pf.read(columns=([img_col, "sample_id"] if has_sid else [img_col]))
        raw_col = tbl[img_col].to_pylist()
        if has_sid and expected_sids is not None:
            sid_col = tbl["sample_id"].to_pylist()
            for ri, exp_sid in zip(row_indices, expected_sids):
                act_sid = str(sid_col[int(ri)] or "").strip()
                if act_sid and act_sid != str(exp_sid).strip():
                    raise ValueError(f"Fail-closed image/row_index mismatch in {pq_path.name} row={ri}: actual={act_sid!r} expected={exp_sid!r}")
        raw_bytes = [_extract_img_bytes(raw_col[int(ri)]) for ri in row_indices]
        return list(decode_pool.map(_decode_rgb_raw, raw_bytes))

    # Prefetch-overlapped loop over assigned shards
    pref_fut: Optional[concurrent.futures.Future] = None
    if my_pending:
        sp0 = my_pending[0]
        pref_fut = dl_pool.submit(download_hf_parquet_shard, sp0["repo_id"], sp0["shard_path"], dl_dir, hf_token)

    done_imgs = 0
    t_loop = time.monotonic()
    for si, sp in enumerate(my_pending):
        sid = int(sp["shard_id"])
        assert pref_fut is not None
        pq_path = pref_fut.result()
        # Immediately kick off download of next shard while GPU encodes current shard!
        if si + 1 < len(my_pending):
            sp_nxt = my_pending[si + 1]
            pref_fut = dl_pool.submit(download_hf_parquet_shard, sp_nxt["repo_id"], sp_nxt["shard_path"], dl_dir, hf_token)
        else:
            pref_fut = None

        rows = json.loads((cache_root / "shard_rows" / f"s{sid:04d}_meta.json").read_text(encoding="utf-8"))
        n_rows = len(rows)
        raw_pils = _read_shard_images(
            pq_path,
            [int(r["row_index"]) for r in rows],
            [str(r["sample_id"]) for r in rows],
        )
        # Delete temporary downloaded Parquet immediately if it lives inside our temp dl_dir
        if dl_dir in pq_path.parents:
            try:
                pq_path.unlink(missing_ok=True)
            except OSError:
                pass

        # Resolve bucket indices defensively from actual decoded image dimensions if metadata width/height <= 0
        row_b256: List[int] = []
        row_b512: List[int] = []
        row_b1024: List[int] = []
        for li, r in enumerate(rows):
            iw, ih = raw_pils[li].size
            b256 = int(r["b256"])
            b512 = int(r["b512"])
            b1024 = int(r["b1024"])
            if b256 < 0:
                b256 = max(0, bucket_index_for_stage(iw, ih, "256"))
            if b512 < 0:
                b512 = max(0, bucket_index_for_stage(iw, ih, "512"))
            if b1024 < 0 and (int(r.get("width", 0)) <= 0 or int(r.get("height", 0)) <= 0):
                b1024 = bucket_index_for_stage(iw, ih, "1024")
            row_b256.append(b256)
            row_b512.append(b512)
            row_b1024.append(b1024)

        # 1. Shared 512px-grid 3D undertones + 512px latents (every row has a valid 512 bucket!)
        b512_groups: Dict[int, List[int]] = collections.defaultdict(list)
        for li, bi in enumerate(row_b512):
            b512_groups[bi].append(li)

        u0_by_b, u2_by_b, cm0_by_b, cm2_by_b = {}, {}, {}, {}
        lat512_by_b, idx512_by_b = {}, {}
        geo_row_bidx = torch.zeros((n_rows,), dtype=torch.int16)
        geo_row_bpos = torch.zeros((n_rows,), dtype=torch.int32)
        depth_std_all = torch.zeros((n_rows,), dtype=torch.float32)

        for bi, loc_idxs in sorted(b512_groups.items()):
            spec = BUCKETS_512[bi]
            pils_b = list(decode_pool.map(lambda li: _fit_resize_rgb(raw_pils[li], spec.width, spec.height), loc_idxs))
            lat512_by_b[spec.name] = _encode_vae_bucket(pils_b, bs=bs_512)
            idx512_by_b[spec.name] = torch.tensor(loc_idxs, dtype=torch.int32)
            u0_b, u2_b, cm0_b, cm2_b, dstd_b = _encode_geo512_bucket(
                pils_b, spec.lat_h, spec.lat_w, seed_base=seed + sid * 10000 + bi * 2000, bs=bs_512
            )
            u0_by_b[spec.name] = u0_b
            u2_by_b[spec.name] = u2_b
            cm0_by_b[spec.name] = cm0_b
            cm2_by_b[spec.name] = cm2_b
            for pos_i, li in enumerate(loc_idxs):
                geo_row_bidx[li] = bi
                geo_row_bpos[li] = pos_i
                depth_std_all[li] = dstd_b[pos_i]
            del pils_b

        _atomic_torch_save({
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "bucket_names": [b.name for b in BUCKETS_512],
            "row_bucket_idx": geo_row_bidx,
            "row_bucket_pos": geo_row_bpos,
            "depth_std": depth_std_all,
            "u_l0_by_bucket": u0_by_b,
            "u_l2_by_bucket": u2_by_b,
            "cm_l0_by_bucket": cm0_by_b,
            "cm_l2_by_bucket": cm2_by_b,
        }, vis_dir / f"s{sid:04d}_geo512.pt")

        _atomic_torch_save({
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "bucket_ids": torch.tensor(row_b512, dtype=torch.int16),
            "latents_by_bucket": lat512_by_b,
            "row_indices_by_bucket": idx512_by_b,
        }, vis_dir / f"s{sid:04d}_lat512.pt")
        del u0_by_b, u2_by_b, cm0_by_b, cm2_by_b, lat512_by_b, idx512_by_b

        # 2. 256px multi-aspect latents
        b256_groups: Dict[int, List[int]] = collections.defaultdict(list)
        for li, bi in enumerate(row_b256):
            b256_groups[bi].append(li)
        lat256_by_b, idx256_by_b = {}, {}
        for bi, loc_idxs in sorted(b256_groups.items()):
            spec = BUCKETS_256[bi]
            pils_b = list(decode_pool.map(lambda li: _fit_resize_rgb(raw_pils[li], spec.width, spec.height), loc_idxs))
            lat256_by_b[spec.name] = _encode_vae_bucket(pils_b, bs=bs_256)
            idx256_by_b[spec.name] = torch.tensor(loc_idxs, dtype=torch.int32)
            del pils_b
        _atomic_torch_save({
            "shard_id": torch.tensor(sid, dtype=torch.int32),
            "bucket_ids": torch.tensor(row_b256, dtype=torch.int16),
            "latents_by_bucket": lat256_by_b,
            "row_indices_by_bucket": idx256_by_b,
        }, vis_dir / f"s{sid:04d}_lat256.pt")
        del lat256_by_b, idx256_by_b

        # 3. 1024px multi-aspect latents (ONLY eligible rows with min_side >= 768!)
        if include_1024:
            if device.type == "cuda" and vram_gb < 44.0:
                torch.cuda.empty_cache()
            b1024_groups: Dict[int, List[int]] = collections.defaultdict(list)
            for li, bi in enumerate(row_b1024):
                if bi >= 0:
                    b1024_groups[bi].append(li)
            lat1024_by_b, idx1024_by_b = {}, {}
            for bi, loc_idxs in sorted(b1024_groups.items()):
                spec = BUCKETS_1024[bi]
                pils_b = list(decode_pool.map(lambda li: _fit_resize_rgb(raw_pils[li], spec.width, spec.height), loc_idxs))
                lat1024_by_b[spec.name] = _encode_vae_bucket(pils_b, bs=bs_1024)
                idx1024_by_b[spec.name] = torch.tensor(loc_idxs, dtype=torch.int32)
                del pils_b
            _atomic_torch_save({
                "shard_id": torch.tensor(sid, dtype=torch.int32),
                "bucket_ids": torch.tensor(row_b1024, dtype=torch.int16),
                "latents_by_bucket": lat1024_by_b,
                "row_indices_by_bucket": idx1024_by_b,
            }, vis_dir / f"s{sid:04d}_lat1024.pt")
            del lat1024_by_b, idx1024_by_b

        del raw_pils
        done_imgs += n_rows
        if rank == 0 and ((si + 1) % 5 == 0 or (si + 1) == len(my_pending) or si == 0):
            el = max(time.monotonic() - t_loop, 1e-3)
            ips = done_imgs / el
            rem_sh = len(my_pending) - (si + 1)
            eta_m = (rem_sh * (el / (si + 1))) / 60.0
            print(
                f"  [VISION-CACHE r0] shard {si+1:3d}/{len(my_pending)} (s{sid:04d}, {sp['split_name'][:20]}) | "
                f"{done_imgs:,} imgs ({ips:.1f} img/s/gpu) | ETA={eta_m:.1f}m",
                flush=True,
            )

    # Rank 0 builds square val256_vision_{256,512,1024}.pt for exact paired eval across all 3 stages!
    if need_val_vis:
        val_rows = json.loads((cache_root / "holdout_rows.json").read_text(encoding="utf-8"))
        # Group holdout rows by shard so each holdout shard is downloaded at most once
        by_sh: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
        for vi, r in enumerate(val_rows):
            by_sh[(r["repo_id"], r["shard_path"])].append((vi, int(r["row_index"])))
        val_raw_pils: List[Optional[Image.Image]] = [None] * len(val_rows)
        for (repo_id, shard_path), pairs in sorted(by_sh.items()):
            pq_p = download_hf_parquet_shard(repo_id, shard_path, dl_dir, hf_token)
            imgs = _read_shard_images(pq_p, [ri for _, ri in pairs])
            for (vi, _), im in zip(pairs, imgs):
                val_raw_pils[vi] = im
            if dl_dir in pq_p.parents:
                try:
                    pq_p.unlink(missing_ok=True)
                except OSError:
                    pass
        val_pils_clean = [im for im in val_raw_pils if im is not None]
        assert len(val_pils_clean) == len(val_rows)

        # Compute 512px square 3D once, then resize cleanly for 256px / 1024px val caches!
        pils_512_sq = [_fit_resize_rgb(im, 512, 512) for im in val_pils_clean]
        u0_512, u2_512, cm0_512, cm2_512, _ = _encode_geo512_bucket(pils_512_sq, 64, 64, seed_base=seed + 999999, bs=min(16, bs_512))

        for st_k, res_px, bs_v in (("256", 256, min(32, bs_256)), ("512", 512, min(16, bs_512)), ("1024", 1024, bs_v1024)):
            if st_k not in stages_to_build:
                continue
            out_vp = vis_dir / f"val256_vision_{st_k}.pt"
            if out_vp.is_file():
                continue
            pils_r = pils_512_sq if res_px == 512 else [_fit_resize_rgb(im, res_px, res_px) for im in val_pils_clean]
            lats_v = _encode_vae_bucket(pils_r, bs=bs_v)
            lat_s = res_px // 8
            g_s = res_px // 16
            if res_px == 512:
                u0_v, u2_v, cm0_v, cm2_v = u0_512, u2_512, cm0_512, cm2_512
            else:
                u0_v = F.interpolate(u0_512.float(), size=(lat_s, lat_s), mode="bilinear", align_corners=False).to(torch.float16)
                u2_v = F.interpolate(u2_512.float(), size=(lat_s, lat_s), mode="bilinear", align_corners=False).to(torch.float16)
                cm0_v = F.interpolate(cm0_512.float().unsqueeze(1), size=(g_s, g_s), mode="nearest")[:, 0].to(torch.uint8)
                cm2_v = F.interpolate(cm2_512.float().unsqueeze(1), size=(g_s, g_s), mode="nearest")[:, 0].to(torch.uint8)
            _atomic_torch_save({
                "latents": lats_v.to(torch.float16),
                "u_l0": u0_v,
                "u_l2": u2_v,
                "cm_l0": cm0_v,
                "cm_l2": cm2_v,
            }, out_vp)
            print(f"[VISION-CACHE r0] Saved {out_vp.name} ({len(val_rows)} rows @ {res_px}px)", flush=True)

    decode_pool.shutdown(wait=True)
    dl_pool.shutdown(wait=True)
    del vae, da_mod, da_proc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        receipt = {
            "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cache_root": str(cache_root),
            "include_1024": bool(include_1024),
            "vae_dtype": str(vae_dtype),
            "shards_checked": len(shard_specs),
            "vision_wall_min": round((time.monotonic() - t0) / 60.0, 2),
        }
        (cache_root / "vision_cache_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[VISION-CACHE DONE] All ranks finished in {receipt['vision_wall_min']:.2f}m!", flush=True)


# --------------------------------------------------------------------------- CLI

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=["index", "text", "vision", "all"])
    ap.add_argument("--balancer-v1-dir", default="/workspace/datasets/core_v2_balancer")
    ap.add_argument("--balancer-v2-dir", default="/workspace/datasets/core_v2_balancer_v2_crucible")
    ap.add_argument("--triple-depth-parquet", default="/workspace/datasets/core_v2_triple_depth/all_417k_triple_depth.parquet")
    ap.add_argument("--cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--exclude-splits", default="")
    ap.add_argument("--no-1024", action="store_true", default=False)
    ap.add_argument("--vae-dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--prompt-bs", type=int, default=128)
    ap.add_argument("--doc-bs", type=int, default=96)
    ap.add_argument("--max-shards", type=int, default=0, help="Debug cap (0 = all 722 shards)")
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    rank, world, _, device = td.init_dist_if_launched()
    cache_root = Path(args.cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    hf_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()

    if args.phase in ("index", "all"):
        if rank == 0:
            if not (cache_root / "cache_index.json").is_file() or args.phase == "index":
                excl = [s.strip() for s in str(args.exclude_splits).split(",") if s.strip()]
                idx = build_master_core_v2_index(
                    balancer_v1_dir=Path(args.balancer_v1_dir),
                    balancer_v2_dir=Path(args.balancer_v2_dir),
                    triple_depth_parquet=Path(args.triple_depth_parquet),
                    out_dir=cache_root,
                    exclude_splits=excl,
                )
                print(
                    f"[INDEX DONE] rows={idx['total_rows']:,} train={idx['train_rows']:,} "
                    f"holdout={idx['holdout_rows']} eligible_1024={idx['eligible_1024_train_rows']:,} "
                    f"({idx['eligible_1024_pct']}%) shards={idx['total_shards']}",
                    flush=True,
                )
            else:
                print(f"[INDEX] Reusing existing {cache_root / 'cache_index.json'}", flush=True)
        if dist.is_initialized():
            dist.barrier()

    if args.phase in ("text", "all"):
        run_text_phase_ddp(
            cache_root=cache_root,
            rank=rank,
            world=world,
            device=device,
            seed=int(args.seed),
            prompt_bs=int(args.prompt_bs),
            doc_bs=int(args.doc_bs),
            max_shards=int(args.max_shards),
        )

    if args.phase in ("vision", "all"):
        run_vision_phase_ddp(
            cache_root=cache_root,
            latent_stats_json=Path(args.latent_stats_json),
            hf_token=hf_tok,
            rank=rank,
            world=world,
            device=device,
            seed=int(args.seed),
            include_1024=(not bool(args.no_1024)),
            vae_dtype=str(args.vae_dtype),
            max_shards=int(args.max_shards),
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
