#!/usr/bin/env python3
"""Core v2 Triple-Depth (`quick` / `medium` / `deep`) Lucia 9B v1.2 SceneDoc Backfill Engine.

Fills the exact missing SceneDoc depths across all 417,207 commercial-clean rows of:
  - `AbstractPhil/lucia-diffusion-train-set` (311,790 rows, 17 splits, 614 shards)
  - `AbstractPhil/synth-image`               (105,417 rows, 15 splits, 108 shards)

So every single image carries all three aligned Lucia 9B v1.2 symbolic readings for the
`chicken-run-v2` Reasoning Strength Toggle (`low / mid / high`):
  - `scenedoc_quick`  (`depth="simple"`, "a quick look",  1-2 thoughts, ~105 tok)
  - `scenedoc_medium` (`depth="medium"`, "a closer look", 3-5 thoughts, ~195 tok)
  - `scenedoc_deep`   (`depth="deep"`,   "a long look",   6-10 thoughts + critique, ~430 tok)

Design highlights:
  1. Pass-3-only: Pass 1 (WD-EVA02-v3), Pass 2 (Qwen3.5-9B plain English), and Multilingual OCR
     are already stored on every shard — zero redundant Pass 1/2/OCR compute.
  2. Dual inference backend:
     - `vllm` (primary): loads pre-merged `bf16` (or online `fp8`) `/workspace/models/lucia-9b-v12-merged`
       with continuous batching, CUDA graphs, and exact `enable_thinking=False` chat template parity.
     - `hf`   (fallback): tuned `Qwen3_5ForConditionalGeneration` with OOM-safe dynamic batch halving.
  3. Zero image write amplification during GPU phase: writes tiny per-shard text sidecars
     (`/workspace/datasets/core_v2_triple_depth/<repo_short>/<split>/<shard_stem>.parquet`, ~220 MB total)
     with atomic local-NVMe build -> verified sequential copy to Global Volume `/workspace`.
  4. Strict OCR & rendered-text preservation: preserves existing `check: visible ... OCR text` and
     `check: exact legible text` verifications across all newly generated depths.
  5. Longest-Processing-Time-first (LPT) shard partitioning across `world` GPUs with background
     shard prefetching so all GPUs finish together with near-zero I/O bubbles.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import gc
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

# Ensure geofractal is importable whether installed or cloned at /tmp/geofractal
for _cand in (
    Path("/home/antigravity/AbstractEyes/geofractal/src"),
    Path("/tmp/geofractal/src"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from geofractal.model.unified_flow_dit.lucia_scene import (
    LUCIA_FACETS,
    LuciaSceneDocument,
    format_lucia_image_prompt,
    parse_lucia_document,
)

DEFAULT_REPOS: Tuple[str, ...] = (
    "AbstractPhil/lucia-diffusion-train-set",
    "AbstractPhil/synth-image",
)
BASE_MODEL_ID = "Qwen/Qwen3.5-9B"
LORA_ADAPTER_ID = "AbstractPhil/qwen3.5-9b-think-symbolic-image"
DEFAULT_MERGED_MODEL_DIR = "/workspace/models/lucia-9b-v12-merged"
DEFAULT_OUT_ROOT = "/workspace/datasets/core_v2_triple_depth"

DEPTH_ORDER: Tuple[str, ...] = ("simple", "medium", "deep")
DEPTH_COL_MAP: Dict[str, str] = {
    "simple": "scenedoc_quick",
    "medium": "scenedoc_medium",
    "deep": "scenedoc_deep",
}
DEPTH_MAX_NEW_TOKENS: Dict[str, int] = {
    "simple": 256,
    "medium": 448,
    "deep": 896,
}
DEPTH_EST_OUTPUT_TOKENS: Dict[str, int] = {
    "simple": 105,
    "medium": 195,
    "deep": 430,
}

# Splits known to already be depth="deep" from CHV1 / v1 (used ONLY for LPT work estimation;
# actual row-level generation ALWAYS checks `classify_existing_scenedoc_depth(scenedoc)` per row!)
KNOWN_V1_DEEP_SPLITS = frozenset({
    "v11_stilllife",
    "sdxl_qwen_phase0",
    "v11_anime_storybook",
    "v11_hands_anatomy",
    "pd12m_highres",
    "pd12m_modern_w2",
    "v11_diverse_portraits",
    "qwen_deepfashion_fused",
    "qwen_synth_characters_fused",
    "apply_texture_qwen",
    "edit_bases_scenedoc_qwen",
})

_OCR_CHECK_RE = re.compile(
    r"^\s*check\s*:\s*((?:.*?\b(?:ocr text|exact legible text)\b).*)$",
    re.IGNORECASE,
)
_QUOTED_STR_RE = re.compile(r'["“”]([^"“”]{2,})["“”]')
_VISIBLE_TEXT_SENTENCE_RE = re.compile(
    r'(Visible\s+[^.]{0,60}text\s+reads\s+"[^"]+"(?:,\s*"[^"]+")*\.?)',
    re.IGNORECASE,
)
_BOILERPLATE_PREFIX_RE = re.compile(r"\b(?:count|form|colour|color|place|light|mood)\s*:\s*", re.IGNORECASE)


def _hf_token() -> str:
    for k in ("HF_WRITE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    for p in ("/home/antigravity/.cache/huggingface/token", "/root/.cache/huggingface/token"):
        if os.path.isfile(p):
            return Path(p).read_text(encoding="utf-8").strip()
    return ""


def _repo_short(repo_id: str) -> str:
    return repo_id.split("/")[-1].strip()


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text.split()) * 1.33)))


def _normalize_alnum(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\u0080-\uffff]+", " ", (s or "").lower())).strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _copy_verified(src: Path, dst: Path) -> None:
    """Copy sequentially from local NVMe -> Global Volume `/workspace` and verify exact size + SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sz = src.stat().st_size
    src_sha = _sha256_file(src)
    shutil.copyfile(src, dst)
    if dst.stat().st_size != src_sz or _sha256_file(dst) != src_sha:
        raise IOError(f"Verified copy mismatch: {src} -> {dst}")


def classify_existing_scenedoc_depth(scenedoc_text: str) -> Tuple[str, LuciaSceneDocument]:
    """Inspect a row's existing SceneDoc and classify its extraction depth: `deep` | `medium` | `simple` | `none`."""
    raw = (scenedoc_text or "").strip()
    doc = parse_lucia_document(raw, depth="deep")
    if not raw or not doc.is_well_formed:
        return "none", doc
    has_critique = bool((doc.wordings.get("critique") or "").strip())
    n_thoughts = len(doc.thoughts)
    if has_critique or n_thoughts >= 6:
        return "deep", doc
    has_prompt_or_tags = bool((doc.wordings.get("prompt") or "").strip() or (doc.wordings.get("tags") or "").strip())
    if n_thoughts >= 3 or has_prompt_or_tags:
        return "medium", doc
    return "simple", doc


def missing_depths_for_row(
    existing_depth: str,
    target_depths: Sequence[str] = DEPTH_ORDER,
) -> List[str]:
    return [d for d in target_depths if d != existing_depth]


def extract_ocr_check_lines(existing_scenedoc: str) -> List[str]:
    """Return any explicit OCR / verbatim rendered-text verification lines from an existing SceneDoc."""
    out: List[str] = []
    for ln in (existing_scenedoc or "").splitlines():
        m = _OCR_CHECK_RE.match(ln.strip())
        if m:
            out.append(m.group(1).strip())
    return out


def carry_over_ocr_grounding(new_scenedoc: str, ocr_checks: Sequence[str]) -> str:
    """Guarantee verbatim OCR / rendered-text check lines are preserved in newly generated SceneDocs."""
    raw = (new_scenedoc or "").strip()
    if not raw or not ocr_checks:
        return raw
    norm_doc = _normalize_alnum(raw)
    missing_checks: List[str] = []
    for chk in ocr_checks:
        quoted = _QUOTED_STR_RE.findall(chk)
        if quoted:
            if all(_normalize_alnum(q) in norm_doc for q in quoted if _normalize_alnum(q)):
                continue
        elif _normalize_alnum(chk) in norm_doc:
            continue
        missing_checks.append(chk)
    if not missing_checks:
        return raw
    suffix = " ; ".join(missing_checks)
    lines = raw.splitlines()
    for idx, ln in enumerate(lines):
        if ln.strip().lower().startswith("check:"):
            lines[idx] = f"{ln.rstrip()} ; {suffix}"
            return "\n".join(lines)
    lines.append(f"check: {suffix}")
    return "\n".join(lines)


def _cap_tags(tags_raw: str, max_tags: int = 32) -> str:
    seen = set()
    out: List[str] = []
    for part in (tags_raw or "").split(","):
        t = " ".join(part.strip().split())
        tl = t.lower()
        if not t or tl in seen:
            continue
        seen.add(tl)
        out.append(t)
        if len(out) >= max_tags:
            break
    return ", ".join(out)


def extract_helper_context(
    row: Mapping[str, Any],
    repo_id: str,
    existing_doc: LuciaSceneDocument,
) -> Tuple[str, str, bool, List[str]]:
    """Build clean `(helper_caption, helper_tags, include_lettering, ocr_checks)` from existing shard columns."""
    existing_sd = str(row.get("scenedoc") or "").strip()
    ocr_checks = extract_ocr_check_lines(existing_sd)
    split_name = str(row.get("split_name") or "").strip()

    if repo_id.endswith("synth-image"):
        # For SceneDoc-translated splits, generation_prompt can include `form:` / `count:` boilerplate;
        # prefer the clean existing image-grounded Lucia caption + prompt, falling back to simple/gen prompt.
        c_existing = (existing_doc.caption or "").strip()
        p_existing = (existing_doc.wordings.get("prompt") or "").strip()
        sp = str(row.get("simple_prompt") or "").strip()
        gp = str(row.get("generation_prompt") or "").strip()
        if c_existing and p_existing and c_existing.lower() != p_existing.lower():
            helper_cap = f"{c_existing} ({p_existing})"
        else:
            helper_cap = c_existing or p_existing or sp or _BOILERPLATE_PREFIX_RE.sub("", gp)
        # Preserve any explicit visible-text cue from simple/gen prompt if omitted
        for src_t in (sp, gp):
            m = _VISIBLE_TEXT_SENTENCE_RE.search(src_t)
            if m and m.group(1).lower() not in helper_cap.lower():
                helper_cap = f"{helper_cap} {m.group(1)}".strip()
    else:
        p1 = str(row.get("pass1_qwen_text") or "").strip()
        cap = str(row.get("caption") or "").strip()
        pr = str(row.get("prompt") or "").strip()
        helper_cap = p1 or cap or pr or (existing_doc.caption or "").strip()
        for src_t in (cap, pr):
            m = _VISIBLE_TEXT_SENTENCE_RE.search(src_t)
            if m and m.group(1).lower() not in helper_cap.lower():
                helper_cap = f"{helper_cap} {m.group(1)}".strip()

    # Keep helper caption concise enough to avoid unnecessary prefill bloat while preserving full detail
    if len(helper_cap) > 900:
        helper_cap = helper_cap[:900].rsplit(" ", 1)[0].strip()

    wd = str(row.get("wd_tags") or "").strip()
    doc_tags = (existing_doc.wordings.get("tags") or "").strip()
    helper_tags = _cap_tags(f"{wd}, {doc_tags}" if (wd and doc_tags) else (wd or doc_tags), max_tags=32)

    has_say = any(t.step == "say" for t in existing_doc.thoughts)
    include_lettering = bool(
        ocr_checks
        or has_say
        or split_name.startswith("wave_d_")
        or ("visible " in helper_cap.lower() and "text reads" in helper_cap.lower())
    )
    return helper_cap, helper_tags, include_lettering, ocr_checks


def doc_quality_stats(scenedoc_text: str, depth: str) -> Dict[str, Any]:
    """Compute structural health + 5-facet coverage stats for one SceneDoc reading."""
    raw = (scenedoc_text or "").strip()
    doc = parse_lucia_document(raw, depth=depth)
    thought_facets = {sec.facet for sec in doc.sections(include_wordings=False, include_questions=False)}
    all_facets = {sec.facet for sec in doc.sections(include_wordings=True, include_questions=True)}
    return {
        "well_formed": bool(doc.is_well_formed),
        "n_thoughts": int(len(doc.thoughts)),
        "has_critique": bool((doc.wordings.get("critique") or "").strip()),
        "has_optics": "optics" in thought_facets,
        "has_layout": "layout" in thought_facets,
        "has_verify_thought": "verify" in thought_facets,
        "n_facets_thought": int(len(thought_facets)),
        "n_facets_all": int(len(all_facets)),
        "est_tokens": int(_est_tokens(raw)),
    }


def shard_sidecar_path(out_root: Path, repo_id: str, shard_rel_path: str) -> Path:
    """Map `(repo_id, 'data/<split>/<file>.parquet')` -> `<out_root>/<repo_short>/<split>/<stem>.parquet`."""
    parts = Path(shard_rel_path).parts
    if len(parts) >= 3 and parts[0] == "data":
        split_dir = parts[1]
        stem = Path(parts[-1]).stem
    else:
        split_dir = "root"
        stem = Path(shard_rel_path).stem
    return out_root / _repo_short(repo_id) / split_dir / f"{stem}.parquet"


def list_all_corpus_shards(
    repos: Sequence[str] = DEFAULT_REPOS,
    split_filter: Optional[Sequence[str]] = None,
    token: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Enumerate all Parquet shards across target HF dataset repos with estimated missing-token weights."""
    from huggingface_hub import HfApi

    api = HfApi(token=token or _hf_token())
    allow_splits = set(split_filter) if split_filter else None
    entries: List[Dict[str, Any]] = []
    for repo_id in repos:
        files = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
        for rel in files:
            parts = Path(rel).parts
            split_name = parts[1] if (len(parts) >= 3 and parts[0] == "data") else Path(rel).stem
            if allow_splits is not None and split_name not in allow_splits:
                continue
            # Estimate missing tokens per row for LPT load balancing:
            # v1 deep splits need quick (105) + medium (195) = 300 tok/row;
            # v2 medium splits need quick (105) + deep (430) = 535 tok/row;
            # synth-image shards typically have ~1000 rows, train-set shards ~500 rows.
            est_rows = 1000 if repo_id.endswith("synth-image") else 500
            est_tok_per_row = 300 if split_name in KNOWN_V1_DEEP_SPLITS else 535
            entries.append({
                "repo_id": repo_id,
                "split_name": split_name,
                "shard_path": rel,
                "est_missing_tokens": int(est_rows * est_tok_per_row),
            })
    return entries


def build_lpt_shard_plan(
    shards: Sequence[Dict[str, Any]],
    world: int,
) -> List[List[Dict[str, Any]]]:
    """Partition shards across `world` GPU ranks via Longest-Processing-Time-first greedy bin packing."""
    w = max(1, int(world))
    bins: List[List[Dict[str, Any]]] = [[] for _ in range(w)]
    loads: List[int] = [0] * w
    ordered = sorted(
        shards,
        key=lambda x: (-int(x.get("est_missing_tokens", 1)), str(x["repo_id"]), str(x["shard_path"])),
    )
    for item in ordered:
        r = min(range(w), key=lambda idx: (loads[idx], len(bins[idx]), idx))
        bins[r].append(item)
        loads[r] += int(item.get("est_missing_tokens", 1))
    return bins


def _decode_pil_bounded(img_cell: Any, max_side: int = 1024) -> Image.Image:
    if isinstance(img_cell, dict):
        raw = img_cell.get("bytes")
    elif isinstance(img_cell, (bytes, bytearray)):
        raw = bytes(img_cell)
    else:
        raise ValueError(f"Unsupported image cell type: {type(img_cell).__name__}")
    if not raw:
        raise ValueError("Empty image bytes")
    with Image.open(io.BytesIO(raw)) as im0:
        im0.load()
        im = im0.convert("RGB")
    if max(im.size) > int(max_side):
        im.thumbnail((int(max_side), int(max_side)), Image.Resampling.LANCZOS)
    return im


def merge_lucia_9b_model(
    out_dir: str = DEFAULT_MERGED_MODEL_DIR,
    base_model: str = BASE_MODEL_ID,
    lora_adapter: str = LORA_ADAPTER_ID,
    force: bool = False,
) -> Path:
    """Merge `Qwen/Qwen3.5-9B` + `AbstractPhil/qwen3.5-9b-think-symbolic-image` LoRA once to disk in bf16."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dst = Path(out_dir)
    done_marker = dst / "_MERGE_DONE.json"
    if done_marker.is_file() and not force:
        print(f"[MERGE] Cached merged Lucia 9B already ready at {dst}", flush=True)
        return dst

    t0 = time.monotonic()
    local_stage = Path("/tmp/lucia_9b_merge_stage")
    if local_stage.exists():
        shutil.rmtree(local_stage)
    local_stage.mkdir(parents=True, exist_ok=True)

    print(f"[MERGE] Loading processor from {lora_adapter}...", flush=True)
    processor = AutoProcessor.from_pretrained(lora_adapter)
    print(f"[MERGE] Loading base {base_model} in bf16 (CPU/auto)...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    print(f"[MERGE] Attaching and merging LoRA {lora_adapter}...", flush=True)
    peft_m = PeftModel.from_pretrained(base, lora_adapter)
    merged = peft_m.merge_and_unload()
    merged.eval()

    print(f"[MERGE] Saving merged safetensors to local NVMe {local_stage}...", flush=True)
    merged.save_pretrained(str(local_stage), safe_serialization=True, max_shard_size="4GB")
    processor.save_pretrained(str(local_stage))

    del merged, peft_m, base
    gc.collect()

    print(f"[MERGE] Copying merged checkpoint sequentially to {dst}...", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    copied_files: List[str] = []
    for p in sorted(local_stage.iterdir()):
        if p.is_file():
            _copy_verified(p, dst / p.name)
            copied_files.append(p.name)

    meta = {
        "base_model": base_model,
        "lora_adapter": lora_adapter,
        "dtype": "bfloat16",
        "files": copied_files,
        "merged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    tmp_marker = local_stage / "_MERGE_DONE.json"
    tmp_marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _copy_verified(tmp_marker, done_marker)
    shutil.rmtree(local_stage, ignore_errors=True)
    print(f"[MERGE] COMPLETE in {meta['elapsed_s']}s -> {dst} ({len(copied_files)} files)", flush=True)
    return dst


def stage_model_to_local_nvme(src_dir: str, local_dir: str = "/tmp/lucia_9b_merged_local") -> Path:
    """Copy merged checkpoint once from Global Volume `/workspace` -> fast local NVMe."""
    src = Path(src_dir)
    dst = Path(local_dir)
    done = dst / "_STAGE_OK"
    if done.is_file() and (dst / "config.json").is_file():
        return dst
    if not (src / "_MERGE_DONE.json").is_file():
        raise FileNotFoundError(f"Merged model not found at {src} (missing _MERGE_DONE.json)")
    t0 = time.monotonic()
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and not (dst / p.name).is_file():
            shutil.copyfile(p, dst / p.name)
    done.write_text("ok\n", encoding="utf-8")
    print(f"[STAGE] Copied {src} -> {dst} in {time.monotonic() - t0:.1f}s", flush=True)
    return dst


class VLLMLuciaEngine:
    """High-throughput continuous-batching vLLM engine for merged Lucia 9B v1.2."""

    def __init__(
        self,
        model_dir: str,
        *,
        quantization: Optional[str] = None,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 4096,
        max_num_seqs: int = 64,
        enable_prefix_caching: bool = False,
        enforce_eager: bool = False,
    ):
        from transformers import AutoProcessor
        from vllm import LLM

        self.processor = AutoProcessor.from_pretrained(model_dir)
        llm_kwargs: Dict[str, Any] = {
            "model": model_dir,
            "dtype": "bfloat16",
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": int(max_model_len),
            "max_num_seqs": int(max_num_seqs),
            "enable_prefix_caching": bool(enable_prefix_caching),
            "enforce_eager": bool(enforce_eager),
            "limit_mm_per_prompt": {"image": 1},
            "trust_remote_code": False,
        }
        if quantization and quantization.lower() not in ("none", "bf16", ""):
            llm_kwargs["quantization"] = quantization.lower()
        print(f"[VLLM] Initializing LLM with {json.dumps(llm_kwargs)}", flush=True)
        self.llm = LLM(**llm_kwargs)

    def format_prompt(self, user_text: str) -> str:
        return self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": user_text},
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )

    def generate_requests(
        self,
        requests: Sequence[Dict[str, Any]],
        *,
        max_new_tokens: int,
    ) -> Tuple[List[str], int]:
        """Execute a homogeneous-depth batch of `{'image': PIL.Image, 'user_text': str}` requests."""
        from vllm import SamplingParams

        if not requests:
            return [], 0
        inputs = [
            {
                "prompt": self.format_prompt(req["user_text"]),
                "multi_modal_data": {"image": req["image"]},
            }
            for req in requests
        ]
        params = SamplingParams(temperature=0.0, max_tokens=int(max_new_tokens))
        outputs = self.llm.generate(inputs, sampling_params=params, use_tqdm=False)
        texts: List[str] = []
        total_out_toks = 0
        for out in outputs:
            cand = out.outputs[0]
            texts.append((cand.text or "").strip())
            total_out_toks += len(cand.token_ids or [])
        return texts, total_out_toks


class HFLuciaEngine:
    """OOM-safe HuggingFace `transformers` fallback engine for merged Lucia 9B v1.2."""

    def __init__(
        self,
        model_dir: str,
        *,
        batch_size: int = 24,
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        attn_impl = "sdpa"
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except Exception:
            pass
        print(f"[HF] Loading merged Lucia 9B from {model_dir} (bf16, attn={attn_impl}, bs={self.batch_size})...", flush=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                model_dir,
                dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
            .to(self.device)
            .eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _gen_chunk(self, texts: List[str], imgs: List[Image.Image], max_new_tokens: int) -> Tuple[List[str], int]:
        import torch

        try:
            inputs = self.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(self.device)
            plen = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new_ids = gen[:, plen:]
            out_toks = int((new_ids != self.tokenizer.pad_token_id).sum().item())
            dec = [s.strip() for s in self.processor.batch_decode(new_ids, skip_special_tokens=True)]
            return dec, out_toks
        except torch.cuda.OutOfMemoryError:
            if len(texts) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(texts) // 2
            l_txt, l_tok = self._gen_chunk(texts[:mid], imgs[:mid], max_new_tokens)
            r_txt, r_tok = self._gen_chunk(texts[mid:], imgs[mid:], max_new_tokens)
            return l_txt + r_txt, l_tok + r_tok

    def generate_requests(
        self,
        requests: Sequence[Dict[str, Any]],
        *,
        max_new_tokens: int,
    ) -> Tuple[List[str], int]:
        if not requests:
            return [], 0
        out_all: List[str] = []
        tok_all = 0
        bs = self.batch_size
        for s0 in range(0, len(requests), bs):
            chunk = requests[s0 : s0 + bs]
            imgs = [r["image"] for r in chunk]
            texts = [
                self.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": r["user_text"]}]}],
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
                for r, im in zip(chunk, imgs)
            ]
            dec, ntok = self._gen_chunk(texts, imgs, max_new_tokens=max_new_tokens)
            out_all.extend(dec)
            tok_all += ntok
        return out_all, tok_all


def process_parquet_shard(
    engine: Any,
    local_pq: Path,
    *,
    repo_id: str,
    shard_path: str,
    split_name: str,
    max_side: int = 1024,
    chunk_images: int = 256,
    max_rows: int = 0,
    target_depths: Sequence[str] = DEPTH_ORDER,
) -> Tuple[pa.Table, Dict[str, Any]]:
    """Generate ONLY missing depths (`simple`, `medium`, `deep`) for every row of one Parquet shard."""
    t0 = time.monotonic()
    pf = pq.ParquetFile(local_pq)
    avail = set(pf.schema_arrow.names)
    want_cols = [
        c
        for c in (
            "sample_id",
            "image",
            "split_name",
            "prompt",
            "caption",
            "simple_prompt",
            "generation_prompt",
            "scenedoc",
            "wd_tags",
            "pass1_qwen_text",
        )
        if c in avail
    ]
    tbl = pq.read_table(local_pq, columns=want_cols)
    n_rows = tbl.num_rows
    if int(max_rows) > 0:
        n_rows = min(n_rows, int(max_rows))

    # Extract Python column lists once
    col_data = {c: tbl[c].slice(0, n_rows).to_pylist() for c in want_cols}
    del tbl

    out_rows: List[Dict[str, Any]] = []
    depth_stats = {d: {"generated": 0, "reused": 0, "well_formed": 0, "has_optics": 0, "has_critique": 0, "thoughts_sum": 0, "out_tokens": 0} for d in DEPTH_ORDER}
    ocr_preserved_count = 0
    ocr_total_count = 0

    for c0 in range(0, n_rows, int(chunk_images)):
        c1 = min(n_rows, c0 + int(chunk_images))
        chunk_meta: List[Dict[str, Any]] = []
        reqs_by_depth: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {d: [] for d in DEPTH_ORDER}

        # Decode images for this chunk in parallel threads
        def _decode_one(idx: int) -> Image.Image:
            return _decode_pil_bounded(col_data["image"][idx], max_side=max_side)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as dec_pool:
            chunk_imgs = list(dec_pool.map(_decode_one, range(c0, c1)))

        for local_i, row_idx in enumerate(range(c0, c1)):
            row = {c: col_data[c][row_idx] for c in want_cols if c != "image"}
            existing_sd = str(row.get("scenedoc") or "").strip()
            existing_depth, existing_doc = classify_existing_scenedoc_depth(existing_sd)
            hcap, htags, inc_let, ocr_checks = extract_helper_context(row, repo_id, existing_doc)
            if ocr_checks:
                ocr_total_count += 1

            docs_by_depth: Dict[str, str] = {}
            if existing_depth in DEPTH_ORDER:
                docs_by_depth[existing_depth] = existing_sd
                depth_stats[existing_depth]["reused"] += 1

            miss = missing_depths_for_row(existing_depth, target_depths=target_depths)
            for d in miss:
                user_text = format_lucia_image_prompt(
                    depth=d,
                    full=True,
                    include_lettering=inc_let,
                    helper_caption=hcap,
                    helper_tags=htags,
                )
                reqs_by_depth[d].append((local_i, {"image": chunk_imgs[local_i], "user_text": user_text}))

            chunk_meta.append({
                "row_idx": row_idx,
                "sample_id": str(row.get("sample_id") or f"{split_name}_{row_idx}"),
                "split_name": str(row.get("split_name") or split_name),
                "existing_depth": existing_depth,
                "ocr_checks": ocr_checks,
                "docs_by_depth": docs_by_depth,
            })

        # Run homogeneous depth batches so continuous batching has balanced sequence lengths
        for d in DEPTH_ORDER:
            pairs = reqs_by_depth[d]
            if not pairs:
                continue
            indices = [p[0] for p in pairs]
            reqs = [p[1] for p in pairs]
            gen_texts, n_toks = engine.generate_requests(reqs, max_new_tokens=DEPTH_MAX_NEW_TOKENS[d])
            depth_stats[d]["generated"] += len(gen_texts)
            depth_stats[d]["out_tokens"] += int(n_toks)
            for li, raw_txt in zip(indices, gen_texts):
                cm = chunk_meta[li]
                final_txt = carry_over_ocr_grounding(raw_txt, cm["ocr_checks"])
                cm["docs_by_depth"][d] = final_txt

        # Release PIL images immediately after generation
        del chunk_imgs, reqs_by_depth

        for cm in chunk_meta:
            dbd = cm["docs_by_depth"]
            q_txt = dbd.get("simple", "")
            m_txt = dbd.get("medium", "")
            d_txt = dbd.get("deep", "")
            q_st = doc_quality_stats(q_txt, "simple")
            m_st = doc_quality_stats(m_txt, "medium")
            d_st = doc_quality_stats(d_txt, "deep")

            for d_name, st_d in (("simple", q_st), ("medium", m_st), ("deep", d_st)):
                if dbd.get(d_name):
                    depth_stats[d_name]["well_formed"] += int(st_d["well_formed"])
                    depth_stats[d_name]["has_optics"] += int(st_d["has_optics"])
                    depth_stats[d_name]["has_critique"] += int(st_d["has_critique"])
                    depth_stats[d_name]["thoughts_sum"] += int(st_d["n_thoughts"])

            if cm["ocr_checks"]:
                # Verify deep (or medium) kept all quoted OCR strings
                ref_check = d_txt or m_txt
                ok_ocr = True
                norm_ref = _normalize_alnum(ref_check)
                for chk in cm["ocr_checks"]:
                    qs = _QUOTED_STR_RE.findall(chk)
                    if qs and not all(_normalize_alnum(q) in norm_ref for q in qs if _normalize_alnum(q)):
                        ok_ocr = False
                        break
                if ok_ocr:
                    ocr_preserved_count += 1

            out_rows.append({
                "sample_id": cm["sample_id"],
                "repo_id": repo_id,
                "split_name": cm["split_name"],
                "shard_path": shard_path,
                "row_index": int(cm["row_idx"]),
                "existing_depth": cm["existing_depth"],
                "scenedoc_quick": q_txt,
                "scenedoc_medium": m_txt,
                "scenedoc_deep": d_txt,
                "wf_quick": bool(q_st["well_formed"]),
                "wf_medium": bool(m_st["well_formed"]),
                "wf_deep": bool(d_st["well_formed"]),
                "thoughts_quick": int(q_st["n_thoughts"]),
                "thoughts_medium": int(m_st["n_thoughts"]),
                "thoughts_deep": int(d_st["n_thoughts"]),
                "has_optics_quick": bool(q_st["has_optics"]),
                "has_optics_medium": bool(m_st["has_optics"]),
                "has_optics_deep": bool(d_st["has_optics"]),
                "tokens_quick": int(q_st["est_tokens"]),
                "tokens_medium": int(m_st["est_tokens"]),
                "tokens_deep": int(d_st["est_tokens"]),
            })

    elapsed_s = time.monotonic() - t0
    out_tbl = pa.table(
        {
            "sample_id": pa.array([r["sample_id"] for r in out_rows], type=pa.string()),
            "repo_id": pa.array([r["repo_id"] for r in out_rows], type=pa.string()),
            "split_name": pa.array([r["split_name"] for r in out_rows], type=pa.string()),
            "shard_path": pa.array([r["shard_path"] for r in out_rows], type=pa.string()),
            "row_index": pa.array([r["row_index"] for r in out_rows], type=pa.int32()),
            "existing_depth": pa.array([r["existing_depth"] for r in out_rows], type=pa.string()),
            "scenedoc_quick": pa.array([r["scenedoc_quick"] for r in out_rows], type=pa.string()),
            "scenedoc_medium": pa.array([r["scenedoc_medium"] for r in out_rows], type=pa.string()),
            "scenedoc_deep": pa.array([r["scenedoc_deep"] for r in out_rows], type=pa.string()),
            "wf_quick": pa.array([r["wf_quick"] for r in out_rows], type=pa.bool_()),
            "wf_medium": pa.array([r["wf_medium"] for r in out_rows], type=pa.bool_()),
            "wf_deep": pa.array([r["wf_deep"] for r in out_rows], type=pa.bool_()),
            "thoughts_quick": pa.array([r["thoughts_quick"] for r in out_rows], type=pa.int16()),
            "thoughts_medium": pa.array([r["thoughts_medium"] for r in out_rows], type=pa.int16()),
            "thoughts_deep": pa.array([r["thoughts_deep"] for r in out_rows], type=pa.int16()),
            "has_optics_quick": pa.array([r["has_optics_quick"] for r in out_rows], type=pa.bool_()),
            "has_optics_medium": pa.array([r["has_optics_medium"] for r in out_rows], type=pa.bool_()),
            "has_optics_deep": pa.array([r["has_optics_deep"] for r in out_rows], type=pa.bool_()),
            "tokens_quick": pa.array([r["tokens_quick"] for r in out_rows], type=pa.int16()),
            "tokens_medium": pa.array([r["tokens_medium"] for r in out_rows], type=pa.int16()),
            "tokens_deep": pa.array([r["tokens_deep"] for r in out_rows], type=pa.int16()),
        }
    )
    total_gen_tokens = sum(depth_stats[d]["out_tokens"] for d in DEPTH_ORDER)
    summary = {
        "repo_id": repo_id,
        "split_name": split_name,
        "shard_path": shard_path,
        "n_rows": n_rows,
        "elapsed_s": round(elapsed_s, 2),
        "total_generated_tokens": int(total_gen_tokens),
        "out_tok_per_s": round(total_gen_tokens / max(elapsed_s, 1e-6), 1),
        "ocr_total": ocr_total_count,
        "ocr_preserved": ocr_preserved_count,
        "depths": depth_stats,
    }
    return out_tbl, summary


def _is_valid_parquet_file(path: Path) -> bool:
    try:
        sz = path.stat().st_size
        if sz < 12:
            return False
        with path.open("rb") as fh:
            head = fh.read(4)
            fh.seek(sz - 4)
            tail = fh.read(4)
        return head == b"PAR1" and tail == b"PAR1"
    except OSError:
        return False


def _download_hf_shard(repo_id: str, shard_path: str, local_dir: Path, token: str) -> Path:
    dst = local_dir / shard_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid_parquet_file(dst):
        return dst

    curl_bin = shutil.which("curl")
    if curl_bin:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quote(shard_path, safe='/')}"
        part = dst.with_name(dst.name + f".part.{os.getpid()}")
        last_err = ""
        for attempt in range(1, 6):
            part.unlink(missing_ok=True)
            cmd = [
                curl_bin,
                "-fsSL",
                "--retry", "3",
                "--retry-delay", "2",
                "--connect-timeout", "15",
                "--speed-limit", "250000",
                "--speed-time", "15",
                "-o", str(part),
            ]
            if token:
                cmd.extend(["-H", f"Authorization: Bearer {token}"])
            cmd.append(url)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and _is_valid_parquet_file(part):
                os.replace(part, dst)
                return dst
            last_err = f"attempt={attempt} rc={proc.returncode} stderr={proc.stderr.strip()[:200]}"
            part.unlink(missing_ok=True)
            time.sleep(min(10, 2 * attempt))
        print(f"[DL WARN] curl failed for {repo_id}/{shard_path} ({last_err}); falling back to hf_hub_download", flush=True)

    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(
        repo_id=repo_id,
        filename=shard_path,
        repo_type="dataset",
        token=token or None,
        local_dir=str(local_dir),
    )
    return Path(p)


def cmd_smoke(args: argparse.Namespace) -> int:
    """2-minute real-data benchmark & parity gate on 30 medium-only + 30 deep-only images."""
    tok = _hf_token()
    model_path = stage_model_to_local_nvme(args.model_dir, local_dir=args.local_model_dir)
    if args.engine == "vllm":
        engine: Any = VLLMLuciaEngine(
            str(model_path),
            quantization=args.quantization,
            gpu_memory_utilization=args.gpu_mem_util,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=bool(args.enable_prefix_caching),
            enforce_eager=bool(args.enforce_eager),
        )
    else:
        engine = HFLuciaEngine(str(model_path), batch_size=args.hf_batch_size)

    work = Path(args.work_dir) / "smoke"
    work.mkdir(parents=True, exist_ok=True)

    # Pull 1 real v2 medium-only shard (with OCR!) + 1 real v1 deep-only shard
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    train_files = sorted(f for f in api.list_repo_files(DEFAULT_REPOS[0], repo_type="dataset") if f.endswith(".parquet"))
    med_shard = next(f for f in train_files if "/megalith_cc0_v3/" in f)
    deep_shard = next(f for f in train_files if "/pd12m_modern_w2/" in f)

    p_med = _download_hf_shard(DEFAULT_REPOS[0], med_shard, work / "dl", tok)
    p_deep = _download_hf_shard(DEFAULT_REPOS[0], deep_shard, work / "dl", tok)

    # Warmup (4 images, excluded from steady-state tok/s measurement)
    print("[SMOKE] Running 4-image CUDA/kernel warmup...", flush=True)
    process_parquet_shard(
        engine, p_med, repo_id=DEFAULT_REPOS[0], shard_path=med_shard,
        split_name="megalith_cc0_v3", max_side=args.max_side, chunk_images=4, max_rows=4,
    )

    n_each = int(args.smoke_rows_each)
    print(f"[SMOKE] Benchmarking {n_each} megalith_cc0_v3 (medium->quick+deep) + {n_each} pd12m_modern_w2 (deep->quick+med)...", flush=True)
    tbl_m, sum_m = process_parquet_shard(
        engine, p_med, repo_id=DEFAULT_REPOS[0], shard_path=med_shard,
        split_name="megalith_cc0_v3", max_side=args.max_side, chunk_images=n_each, max_rows=n_each,
    )
    tbl_d, sum_d = process_parquet_shard(
        engine, p_deep, repo_id=DEFAULT_REPOS[0], shard_path=deep_shard,
        split_name="pd12m_modern_w2", max_side=args.max_side, chunk_images=n_each, max_rows=n_each,
    )

    tot_tok = sum_m["total_generated_tokens"] + sum_d["total_generated_tokens"]
    tot_s = sum_m["elapsed_s"] + sum_d["elapsed_s"]
    agg_tps = tot_tok / max(tot_s, 1e-6)
    # Full 417,207 corpus missing output token budget = 203.5M tokens
    est_gpu_hours_full = 203_500_000.0 / max(agg_tps, 1.0) / 3600.0

    dm_deep = sum_m["depths"]["deep"]
    dm_quick = sum_m["depths"]["simple"]
    dd_med = sum_d["depths"]["medium"]
    dd_quick = sum_d["depths"]["simple"]

    report = {
        "engine": args.engine,
        "quantization": args.quantization,
        "enable_prefix_caching": bool(args.enable_prefix_caching),
        "max_side": int(args.max_side),
        "smoke_rows_total": 2 * n_each,
        "elapsed_s_steady": round(tot_s, 2),
        "total_generated_tokens": int(tot_tok),
        "steady_out_tok_per_s_per_gpu": round(agg_tps, 1),
        "projected_single_gpu_hours_all_417k": round(est_gpu_hours_full, 2),
        "projected_4gpu_hours_all_417k": round(est_gpu_hours_full / 4.0, 2),
        "projected_8gpu_hours_all_417k": round(est_gpu_hours_full / 8.0, 2),
        "quality_gates": {
            "v2_new_deep_wf_pct": round(100.0 * dm_deep["well_formed"] / max(1, dm_deep["generated"]), 1),
            "v2_new_deep_optics_pct": round(100.0 * dm_deep["has_optics"] / max(1, dm_deep["generated"]), 1),
            "v2_new_deep_critique_pct": round(100.0 * dm_deep["has_critique"] / max(1, dm_deep["generated"]), 1),
            "v2_new_deep_avg_thoughts": round(dm_deep["thoughts_sum"] / max(1, dm_deep["generated"]), 2),
            "v1_new_med_wf_pct": round(100.0 * dd_med["well_formed"] / max(1, dd_med["generated"]), 1),
            "v1_new_med_avg_thoughts": round(dd_med["thoughts_sum"] / max(1, dd_med["generated"]), 2),
            "all_new_quick_wf_pct": round(
                100.0 * (dm_quick["well_formed"] + dd_quick["well_formed"]) / max(1, dm_quick["generated"] + dd_quick["generated"]),
                1,
            ),
            "all_new_quick_avg_thoughts": round(
                (dm_quick["thoughts_sum"] + dd_quick["thoughts_sum"]) / max(1, dm_quick["generated"] + dd_quick["generated"]),
                2,
            ),
            "ocr_preserved": f"{sum_m['ocr_preserved'] + sum_d['ocr_preserved']}/{sum_m['ocr_total'] + sum_d['ocr_total']}",
        },
        "megalith_sample_row0": {
            "sample_id": tbl_m["sample_id"][0].as_py(),
            "quick": tbl_m["scenedoc_quick"][0].as_py(),
            "medium_existing": tbl_m["scenedoc_medium"][0].as_py(),
            "deep_new": tbl_m["scenedoc_deep"][0].as_py(),
        },
        "pd12m_sample_row0": {
            "sample_id": tbl_d["sample_id"][0].as_py(),
            "quick_new": tbl_d["scenedoc_quick"][0].as_py(),
            "medium_new": tbl_d["scenedoc_medium"][0].as_py(),
            "deep_existing": tbl_d["scenedoc_deep"][0].as_py(),
        },
        "megalith_summary": sum_m,
        "pd12m_summary": sum_d,
    }

    out_json = Path(args.smoke_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SMOKE BENCHMARK REPORT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if "sample_row0" not in k}, indent=2), flush=True)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run shard-parallel triple-depth backfill for rank `args.rank` of `args.world`."""
    tok = _hf_token()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    repos = [x.strip() for x in args.repos.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()] if args.splits else None
    all_shards = list_all_corpus_shards(repos=repos, split_filter=splits, token=tok)

    # Filter already-completed shards BEFORE LPT assignment so resumed runs stay balanced!
    pending = [
        sh
        for sh in all_shards
        if not shard_sidecar_path(out_root, sh["repo_id"], sh["shard_path"]).is_file()
    ]
    plan = build_lpt_shard_plan(pending, world=int(args.world))
    my_shards = plan[int(args.rank)]
    print(
        f"[BACKFILL r{args.rank}/{args.world}] total_shards={len(all_shards)} | "
        f"pending={len(pending)} | my_shards={len(my_shards)}",
        flush=True,
    )
    if not my_shards:
        print(f"[BACKFILL r{args.rank}/{args.world}] Nothing pending — DONE!", flush=True)
        return 0

    model_path = stage_model_to_local_nvme(args.model_dir, local_dir=args.local_model_dir)
    if args.engine == "vllm":
        engine: Any = VLLMLuciaEngine(
            str(model_path),
            quantization=args.quantization,
            gpu_memory_utilization=args.gpu_mem_util,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=bool(args.enable_prefix_caching),
            enforce_eager=bool(args.enforce_eager),
        )
    else:
        engine = HFLuciaEngine(str(model_path), batch_size=args.hf_batch_size)

    work_dir = Path(args.work_dir) / f"r{args.rank:02d}"
    dl_dir = work_dir / "dl"
    stage_dir = work_dir / "out"
    dl_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Prefetch shard k+1 on a background thread while GPU processes shard k
    t_global = time.monotonic()
    tot_rows = 0
    tot_toks = 0
    done_cnt = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pf_exec:
        next_fut = pf_exec.submit(_download_hf_shard, my_shards[0]["repo_id"], my_shards[0]["shard_path"], dl_dir, tok)
        for idx, sh in enumerate(my_shards):
            dst_p = shard_sidecar_path(out_root, sh["repo_id"], sh["shard_path"])
            local_pq = next_fut.result()
            if idx + 1 < len(my_shards):
                nxt = my_shards[idx + 1]
                next_fut = pf_exec.submit(_download_hf_shard, nxt["repo_id"], nxt["shard_path"], dl_dir, tok)

            if dst_p.is_file():
                local_pq.unlink(missing_ok=True)
                continue

            out_tbl, summary = process_parquet_shard(
                engine,
                local_pq,
                repo_id=sh["repo_id"],
                shard_path=sh["shard_path"],
                split_name=sh["split_name"],
                max_side=args.max_side,
                chunk_images=args.chunk_images,
            )
            local_pq.unlink(missing_ok=True)

            local_out = stage_dir / f"{_repo_short(sh['repo_id'])}__{sh['split_name']}__{Path(sh['shard_path']).stem}.parquet"
            pq.write_table(out_tbl, local_out, compression="zstd")
            _copy_verified(local_out, dst_p)
            local_out.unlink(missing_ok=True)

            done_cnt += 1
            tot_rows += summary["n_rows"]
            tot_toks += summary["total_generated_tokens"]
            el = time.monotonic() - t_global
            avg_tps = tot_toks / max(el, 1e-6)
            rem = len(my_shards) - (idx + 1)
            eta_m = (el / max(done_cnt, 1)) * rem / 60.0
            d_deep = summary["depths"]["deep"]
            deep_opt = (100.0 * d_deep["has_optics"] / max(1, d_deep["generated"] + d_deep["reused"]))
            print(
                f"[r{args.rank}] [{done_cnt}/{len(my_shards)}] {sh['split_name']}/{Path(sh['shard_path']).name} | "
                f"rows={summary['n_rows']} | {summary['elapsed_s']:.1f}s | "
                f"shard={summary['out_tok_per_s']:.0f} tok/s (avg={avg_tps:.0f}) | "
                f"deep_optics={deep_opt:.0f}% | ocr={summary['ocr_preserved']}/{summary['ocr_total']} | "
                f"eta={eta_m:.1f}m",
                flush=True,
            )

    print(
        f"[BACKFILL r{args.rank}/{args.world}] FINISHED {done_cnt} shards, {tot_rows:,} rows, "
        f"{tot_toks:,} tokens in {(time.monotonic()-t_global)/60:.1f} min.",
        flush=True,
    )
    return 0


def cmd_audit_index(args: argparse.Namespace) -> int:
    """Verify 100% completion across all 722 sidecar shards and build consolidated columnar Parquet + JSON report."""
    out_root = Path(args.out_root)
    tok = _hf_token()
    repos = [x.strip() for x in args.repos.split(",") if x.strip()]
    all_shards = list_all_corpus_shards(repos=repos, token=tok)

    missing: List[str] = []
    tables: List[pa.Table] = []
    by_split: Dict[str, Dict[str, Any]] = {}
    for sh in all_shards:
        p = shard_sidecar_path(out_root, sh["repo_id"], sh["shard_path"])
        if not p.is_file():
            missing.append(f"{sh['repo_id']}::{sh['shard_path']}")
            continue
        t = pq.read_table(p)
        tables.append(t)
        sp = sh["split_name"]
        st = by_split.setdefault(
            sp,
            {
                "rows": 0, "shards": 0,
                "wf_quick": 0, "wf_medium": 0, "wf_deep": 0,
                "optics_quick": 0, "optics_medium": 0, "optics_deep": 0,
                "thoughts_quick": 0, "thoughts_medium": 0, "thoughts_deep": 0,
                "tok_quick": 0, "tok_medium": 0, "tok_deep": 0,
            },
        )
        n = t.num_rows
        st["rows"] += n
        st["shards"] += 1
        for k, col in (
            ("wf_quick", "wf_quick"), ("wf_medium", "wf_medium"), ("wf_deep", "wf_deep"),
            ("optics_quick", "has_optics_quick"), ("optics_medium", "has_optics_medium"), ("optics_deep", "has_optics_deep"),
            ("thoughts_quick", "thoughts_quick"), ("thoughts_medium", "thoughts_medium"), ("thoughts_deep", "thoughts_deep"),
            ("tok_quick", "tokens_quick"), ("tok_medium", "tokens_medium"), ("tok_deep", "tokens_deep"),
        ):
            st[k] += int(sum(int(v or 0) for v in t[col].to_pylist()))

    total_rows = sum(v["rows"] for v in by_split.values())
    summary = {
        "audited_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expected_shards": len(all_shards),
        "present_shards": len(tables),
        "missing_shards_count": len(missing),
        "missing_shards_sample": missing[:25],
        "total_rows": total_rows,
        "global_metrics": {
            "wf_quick_pct": round(100.0 * sum(v["wf_quick"] for v in by_split.values()) / max(1, total_rows), 2),
            "wf_medium_pct": round(100.0 * sum(v["wf_medium"] for v in by_split.values()) / max(1, total_rows), 2),
            "wf_deep_pct": round(100.0 * sum(v["wf_deep"] for v in by_split.values()) / max(1, total_rows), 2),
            "optics_quick_pct": round(100.0 * sum(v["optics_quick"] for v in by_split.values()) / max(1, total_rows), 2),
            "optics_medium_pct": round(100.0 * sum(v["optics_medium"] for v in by_split.values()) / max(1, total_rows), 2),
            "optics_deep_pct": round(100.0 * sum(v["optics_deep"] for v in by_split.values()) / max(1, total_rows), 2),
            "avg_thoughts_quick": round(sum(v["thoughts_quick"] for v in by_split.values()) / max(1, total_rows), 2),
            "avg_thoughts_medium": round(sum(v["thoughts_medium"] for v in by_split.values()) / max(1, total_rows), 2),
            "avg_thoughts_deep": round(sum(v["thoughts_deep"] for v in by_split.values()) / max(1, total_rows), 2),
            "avg_tokens_quick": round(sum(v["tok_quick"] for v in by_split.values()) / max(1, total_rows), 1),
            "avg_tokens_medium": round(sum(v["tok_medium"] for v in by_split.values()) / max(1, total_rows), 1),
            "avg_tokens_deep": round(sum(v["tok_deep"] for v in by_split.values()) / max(1, total_rows), 1),
        },
        "by_split": {
            sp: {
                "rows": v["rows"],
                "shards": v["shards"],
                "wf_q_m_d_pct": [
                    round(100.0 * v["wf_quick"] / max(1, v["rows"]), 1),
                    round(100.0 * v["wf_medium"] / max(1, v["rows"]), 1),
                    round(100.0 * v["wf_deep"] / max(1, v["rows"]), 1),
                ],
                "optics_q_m_d_pct": [
                    round(100.0 * v["optics_quick"] / max(1, v["rows"]), 1),
                    round(100.0 * v["optics_medium"] / max(1, v["rows"]), 1),
                    round(100.0 * v["optics_deep"] / max(1, v["rows"]), 1),
                ],
                "avg_tok_q_m_d": [
                    round(v["tok_quick"] / max(1, v["rows"]), 1),
                    round(v["tok_medium"] / max(1, v["rows"]), 1),
                    round(v["tok_deep"] / max(1, v["rows"]), 1),
                ],
            }
            for sp, v in sorted(by_split.items())
        },
    }

    if tables and args.write_consolidated:
        big = pa.concat_tables(tables)
        tmp_p = Path("/tmp/all_417k_triple_depth.parquet")
        pq.write_table(big, tmp_p, compression="zstd")
        _copy_verified(tmp_p, out_root / "all_417k_triple_depth.parquet")
        tmp_p.unlink(missing_ok=True)
        print(f"[AUDIT] Wrote consolidated {out_root / 'all_417k_triple_depth.parquet'} ({big.num_rows:,} rows)", flush=True)

    rep_p = Path(args.report_out) if args.report_out else (out_root / "triple_depth_audit_report.json")
    tmp_r = Path("/tmp/triple_depth_audit_report.json")
    tmp_r.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _copy_verified(tmp_r, rep_p)
    tmp_r.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_split"}, indent=2), flush=True)
    return 0 if not missing else 2


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Core v2 Triple-Depth Lucia 9B v1.2 SceneDoc Backfill")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("merge-model", help="Merge Qwen3.5-9B + Lucia 9B v1.2 LoRA to /workspace once")
    p_m.add_argument("--out-dir", default=DEFAULT_MERGED_MODEL_DIR)
    p_m.add_argument("--base-model", default=BASE_MODEL_ID)
    p_m.add_argument("--lora-adapter", default=LORA_ADAPTER_ID)
    p_m.add_argument("--force", action="store_true")

    def _add_engine_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--model-dir", default=DEFAULT_MERGED_MODEL_DIR)
        sp.add_argument("--local-model-dir", default="/tmp/lucia_9b_merged_local")
        sp.add_argument("--engine", default="vllm", choices=("vllm", "hf"))
        sp.add_argument("--quantization", default="none", help="vLLM quantization: none | fp8")
        sp.add_argument("--gpu-mem-util", type=float, default=0.90)
        sp.add_argument("--max-model-len", type=int, default=4096)
        sp.add_argument("--max-num-seqs", type=int, default=64)
        sp.add_argument("--enable-prefix-caching", action="store_true")
        sp.add_argument("--enforce-eager", action="store_true")
        sp.add_argument("--hf-batch-size", type=int, default=24)
        sp.add_argument("--max-side", type=int, default=1024)
        sp.add_argument("--work-dir", default="/tmp/td_work")

    p_s = sub.add_parser("smoke", help="Benchmark & quality-gate 2x30 real images across quick/medium/deep")
    _add_engine_args(p_s)
    p_s.add_argument("--smoke-rows-each", type=int, default=30)
    p_s.add_argument("--smoke-out", default=f"{DEFAULT_OUT_ROOT}/smoke_report.json")

    p_r = sub.add_parser("run", help="Execute shard-parallel triple-depth backfill for one GPU rank")
    _add_engine_args(p_r)
    p_r.add_argument("--repos", default=",".join(DEFAULT_REPOS))
    p_r.add_argument("--splits", default="")
    p_r.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p_r.add_argument("--rank", type=int, default=0)
    p_r.add_argument("--world", type=int, default=1)
    p_r.add_argument("--chunk-images", type=int, default=256)

    p_a = sub.add_parser("audit-index", help="Audit completeness & build consolidated 417k triple-depth Parquet")
    p_a.add_argument("--repos", default=",".join(DEFAULT_REPOS))
    p_a.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p_a.add_argument("--report-out", default="")
    p_a.add_argument("--write-consolidated", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "merge-model":
        merge_lucia_9b_model(
            out_dir=args.out_dir,
            base_model=args.base_model,
            lora_adapter=args.lora_adapter,
            force=bool(args.force),
        )
        return 0
    if args.cmd == "smoke":
        return cmd_smoke(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "audit-index":
        return cmd_audit_index(args)
    raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
