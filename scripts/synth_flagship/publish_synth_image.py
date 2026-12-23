#!/usr/bin/env python3
"""Curate & publish `AbstractPhil/synth-image` (SynthImage — Flagship Pure-Apache-2.0 Synthetic T2I Dataset).

Unifies ALL our SceneDoc-generated, simple-prompt, and SceneDoc-translated Apache-2.0 synthetic
T2I images under one transparent Hugging Face dataset banner (`AbstractPhil/synth-image`),
separated cleanly by origin split:

  - Native HF Dataset Viewer Parquet shards (`data/<split_name>/shard-XXXXX-of-YYYYY.parquet`)
    with embedded WebP `image` column (`has_source_pixels = False` enforced on every row!).
  - Full transparent lineage per row: `split_name`, `split_group`, `split_partition`,
    `origin_dataset`, `prompt_type`, `simple_prompt`, `generation_prompt`, `scenedoc`, `wd_tags`,
    `generator_model`, `caption_model`, `translation_source_dataset`, `width`, `height`,
    `aspect_bucket`, `dhash64`, `license`, `license_tier`.
  - Incremental split publishing + `--refresh-readme` automatically scans all published splits
    on `AbstractPhil/synth-image` and regenerates the complete YAML `configs:` + manifest + card!
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_THIS_DIR), str(_SCRIPTS_DIR), str(_ROOT_DIR / "src"), "/home/antigravity/AbstractEyes/geofractal/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from lucia_flow_exp.chicken_run.corpus import row_has_quarantined_nc_lineage
except ImportError:
    _QUARANTINED_DS_FALLBACK = frozenset({
        "omniedit_3d", "omniedit_w2", "omniedit_humans_w3", "omniedit_general_v2",
        "omniedit_style_cartoon_v2", "omniedit_style_anime_v2", "flickr2k_apache", "koala_stock_cc0_v2",
    })
    _QUARANTINED_RE_FALLBACK = re.compile(
        r"(cosxl|tier_a_omniedit|oestyle_|omniedit_unseen|omniedit_tier_a|"
        r"TIGER-Lab/OmniEdit|yangtao9009/Flickr2K|KoalaAI/StockImages|"
        r"^(?:omniedit-task_|flickr2k-)|"
        r"(?:^|[^a-z0-9])w\d+[ab]_(?:oe|omniedit|flickr2k)(?:$|[^a-z0-9])|"
        r"w7base_v2__(?:oe_|omniedit|flickr2k))",
        re.IGNORECASE,
    )

    def row_has_quarantined_nc_lineage(row: Dict[str, Any]) -> bool:
        ds = str(row.get("dataset") or "").strip()
        if ds in _QUARANTINED_DS_FALLBACK:
            return True
        if str(row.get("license_tier") or "").strip().lower() == "mit":
            return True
        for key in ("source", "source_id", "sample_id", "scene_family_id", "pair_id", "source_tag", "source_repo"):
            val = row.get(key)
            if val and _QUARANTINED_RE_FALLBACK.search(str(val)):
                return True
        spec = row.get("image_spec_json") or row.get("image_spec")
        if spec:
            spec_s = spec if isinstance(spec, str) else json.dumps(spec, sort_keys=True)
            if _QUARANTINED_RE_FALLBACK.search(spec_s):
                return True
        return False

from synth_flagship.taxonomy import SYNTH_IMAGE_SPLIT_REGISTRY, parse_scenedoc_sections

TARGET_REPO = "AbstractPhil/synth-image"
PREP_REPO = "AbstractPhil/qwen-image-edit-extractions-prep"


def _commit_with_retry(
    api: HfApi,
    *,
    repo_id: str,
    operations: List[CommitOperationAdd],
    commit_message: str,
    attempts: int = 6,
) -> Any:
    last_exc: Optional[Exception] = None
    for att in range(1, max(1, attempts) + 1):
        try:
            return api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=operations,
                commit_message=commit_message,
            )
        except Exception as exc:
            last_exc = exc
            if att >= attempts:
                raise
            sleep_s = min(60.0, (2.0 ** att) + random.uniform(0.5, 3.0))
            print(f"[SynthImage] HF commit attempt {att}/{attempts} failed ({type(exc).__name__}: {exc}); retrying in {sleep_s:.1f}s", flush=True)
            time.sleep(sleep_s)
    raise RuntimeError(f"Unreachable commit retry failure: {last_exc}")


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        return tok
    for p in ("/home/antigravity/.cache/huggingface/token", "/home/antigravity/.huggingface/token"):
        if os.path.isfile(p):
            return Path(p).read_text(encoding="utf-8").strip()
    return ""


def _aspect_bucket_label(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "1:1"
    r = float(w) / float(h)
    if r >= 1.55:
        return "16:9"
    if r >= 1.18:
        return "4:3"
    if r <= 0.65:
        return "9:16"
    if r <= 0.85:
        return "3:4"
    return "1:1"


def _derive_simple_prompt(scenedoc: str, fallback_prompt: str = "", max_chars: int = 180) -> str:
    fb = str(fallback_prompt or "").strip()
    if fb and len(fb) <= max_chars and "\n" not in fb:
        return fb
    secs = parse_scenedoc_sections(scenedoc)
    see = secs.get("SEE") or secs.get("NAME") or secs.get("BODY") or fb
    first = see.split(".")[0].strip()
    if len(first) > max_chars:
        first = first[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    elif first and not first.endswith("."):
        first += "."
    return first


def build_synth_image_arrow_table(rows: List[Dict[str, Any]]) -> pa.Table:
    """Build a Hugging Face Dataset-Viewer-compatible Arrow table with embedded `image` bytes."""
    for r in rows:
        if r.get("has_source_pixels", False):
            raise ValueError(f"HARD INVARIANT VIOLATION: SynthImage row {r.get('sample_id')} has_source_pixels=True!")

    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("sample_id", pa.string()),
        ("image", img_struct),
        ("split_name", pa.string()),
        ("split_group", pa.string()),
        ("split_partition", pa.string()),
        ("origin_dataset", pa.string()),
        ("prompt_type", pa.string()),
        ("simple_prompt", pa.string()),
        ("generation_prompt", pa.string()),
        ("scenedoc", pa.string()),
        ("wd_tags", pa.string()),
        ("generator_model", pa.string()),
        ("caption_model", pa.string()),
        ("translation_source_dataset", pa.string()),
        ("has_source_pixels", pa.bool_()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("aspect_bucket", pa.string()),
        ("dhash64", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
    ])
    hf_features = {}
    for field in schema:
        if field.name == "image":
            hf_features[field.name] = {"_type": "Image"}
        elif str(field.type) == "bool":
            hf_features[field.name] = {"dtype": "bool", "_type": "Value"}
        elif str(field.type) == "int32":
            hf_features[field.name] = {"dtype": "int32", "_type": "Value"}
        else:
            hf_features[field.name] = {"dtype": "string", "_type": "Value"}
    schema = schema.with_metadata({b"huggingface": json.dumps({"info": {"features": hf_features}}).encode("utf-8")})
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    return pa.Table.from_pydict(cols, schema=schema)


def upload_split_rows(
    *,
    api: HfApi,
    target_repo: str,
    split_name: str,
    rows: List[Dict[str, Any]],
    out_dir: Path,
    max_shard_mb: int = 240,
    dry_run: bool = False,
    shard_offset: int = 0,
) -> Dict[str, Any]:
    """Write sharded HF-Viewer Parquets for a single `SynthImage` split and push cleanly."""
    sp_dir = out_dir / "data" / split_name
    sp_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_shard_mb) * 1024 * 1024

    batches: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_b = 0
    for r in rows:
        ib = r["image"]["bytes"]
        cur.append(r)
        cur_b += len(ib) + 2048
        if cur_b >= max_bytes:
            batches.append(cur)
            cur = []
            cur_b = 0
    if cur:
        batches.append(cur)

    ops: List[CommitOperationAdd] = []
    written = 0
    for idx, batch in enumerate(batches):
        sh_idx = shard_offset + idx
        fname = f"shard-{sh_idx:05d}.parquet"
        local_pq = sp_dir / fname
        rel_pq = f"data/{split_name}/{fname}"
        tbl = build_synth_image_arrow_table(batch)
        pq.write_table(tbl, local_pq, compression="zstd")
        written += len(batch)
        ops.append(CommitOperationAdd(path_in_repo=rel_pq, path_or_fileobj=str(local_pq)))

    if not dry_run and ops:
        api.create_repo(repo_id=target_repo, repo_type="dataset", exist_ok=True, private=False)
        api.create_commit(
            repo_id=target_repo,
            repo_type="dataset",
            operations=ops,
            commit_message=f"Publish SynthImage split '{split_name}' ({written:,} rows, {len(ops)} shard(s))",
        )
        print(f"[SynthImage] Pushed {target_repo} :: data/{split_name}/ ({written:,} rows, {len(ops)} shards)")
    return {"split_name": split_name, "rows": written, "shards": len(batches)}


def grandfather_re_synthetic_bases(
    *,
    api: HfApi,
    prep_repo: str = PREP_REPO,
    target_repo: str = TARGET_REPO,
    work_dir: Path,
    prep_cache_dir: Optional[Path] = None,
    max_rows: int = 0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Grandfather all clean synthetic Qwen-Image / Qwen-Image-2512 SceneDoc base scenes from RE Waves 1-9."""
    tok = _get_hf_token()
    prep_dir = Path(prep_cache_dir) if prep_cache_dir else (work_dir / "prep_re_bases")
    prep_dir.mkdir(parents=True, exist_ok=True)
    scenes_pq = hf_hub_download(prep_repo, "compound/scenes.parquet", repo_type="dataset", local_dir=str(prep_dir), token=tok or None)
    ts = pq.read_table(scenes_pq)
    scols = {c: ts.column(c).to_pylist() for c in ts.column_names}

    meta = SYNTH_IMAGE_SPLIT_REGISTRY["edit_bases_scenedoc_qwen"]
    candidates: List[Dict[str, Any]] = []
    skipped_real_cc0 = 0
    skipped_quar = 0

    for i in range(ts.num_rows):
        srow = {c: scols[c][i] for c in scols}
        check_obj = {
            "license_tier": srow.get("license_tier") or "",
            "scene_family_id": srow.get("scene_family_id") or "",
            "source_id": srow.get("base_image_repo_path") or "",
            "source_tag": srow.get("canonical_base_tag") or "",
        }
        if row_has_quarantined_nc_lineage(check_obj):
            skipped_quar += 1
            continue
        tier = str(srow.get("license_tier") or "").lower()
        dm = str(srow.get("domain_mirror") or "").lower()
        # Exclude Wave 7 real CC0 photography (PD12M, CC0 museum art) — SynthImage is strictly 100% synthetic!
        # Wave 1-4 renders from PD12M/Flickr2K/OmniEdit SceneDocs (`tier == apache_2_0`, not `w7_*`) ARE synthetic Qwen-Image renders.
        if tier == "cc0_cdla" or any(k in dm for k in ("w7_unseen_pd12m", "w7_incorpus_pd12m", "w7_unseen_cc0art")):
            skipped_real_cc0 += 1
            continue
        rel = str(srow.get("base_image_repo_path") or "")
        if not rel:
            continue
        candidates.append(srow)

    if max_rows > 0:
        candidates = candidates[:max_rows]
    print(f"[SynthImage] edit_bases_scenedoc_qwen: {len(candidates):,} clean synthetic bases (skipped {skipped_real_cc0:,} real CC0, {skipped_quar:,} NC quarantined)")

    # Sync only needed base images
    repos = sorted({str(c.get("source_repo") or prep_repo) for c in candidates})
    repo_dirs: Dict[str, Path] = {}
    for r_id in repos:
        r_local = prep_dir / r_id.replace("/", "__")
        r_local.mkdir(parents=True, exist_ok=True)
        need = [str(c["base_image_repo_path"]) for c in candidates if str(c.get("source_repo") or prep_repo) == r_id]
        missing = [rel for rel in need if not (r_local / rel).is_file()]
        if missing:
            if len(missing) <= 400:
                for rel in missing:
                    hf_hub_download(r_id, rel, repo_type="dataset", local_dir=str(r_local), token=tok or None)
            else:
                snapshot_download(
                    repo_id=r_id,
                    repo_type="dataset",
                    local_dir=str(r_local),
                    allow_patterns=["extractions/relational_edit_v1/*/images/*base*.webp"],
                    max_workers=32,
                    token=tok or None,
                )
                # Fallback individual download for any non-*base*.webp filenames
                still = [rel for rel in need if not (r_local / rel).is_file()]
                for rel in still:
                    hf_hub_download(r_id, rel, repo_type="dataset", local_dir=str(r_local), token=tok or None)
        repo_dirs[r_id] = r_local

    rows: List[Dict[str, Any]] = []
    for c in candidates:
        r_id = str(c.get("source_repo") or prep_repo)
        p = repo_dirs[r_id] / str(c["base_image_repo_path"])
        if not p.is_file():
            continue
        raw_b = p.read_bytes()
        w = int(c.get("width") or 1024)
        h = int(c.get("height") or 1024)
        sdoc = str(c.get("base_scenedoc") or "")
        bprm = str(c.get("base_prompt") or "")
        sid = str(c.get("scene_family_id") or "")
        src_ds = str(c.get("source_dataset") or "")
        tr_note = (
            f"Lucia 9B SceneDoc concept from {src_ds} (text concept only; zero source pixels)"
            if any(k in src_ds.lower() for k in ("pd12m", "flickr2k", "omniedit", "coco", "docci"))
            else ""
        )
        rows.append({
            "sample_id": f"re_base__{sid}",
            "image": {"bytes": raw_b, "path": f"re_base__{sid}.webp"},
            "split_name": "edit_bases_scenedoc_qwen",
            "split_group": meta["split_group"],
            "split_partition": str(c.get("split") or "train"),
            "origin_dataset": str(c.get("domain_mirror") or meta["origin_dataset"]),
            "prompt_type": meta["prompt_type"],
            "simple_prompt": _derive_simple_prompt(sdoc, bprm),
            "generation_prompt": bprm or sdoc,
            "scenedoc": sdoc,
            "wd_tags": str(c.get("base_wd_tags") or ""),
            "generator_model": meta["generator_model"],
            "caption_model": meta["caption_model"],
            "translation_source_dataset": tr_note,
            "has_source_pixels": False,
            "width": w,
            "height": h,
            "aspect_bucket": str(c.get("aspect") or _aspect_bucket_label(w, h)),
            "dhash64": "",
            "license": "apache-2.0",
            "license_tier": "apache_2_0",
        })
    return upload_split_rows(
        api=api,
        target_repo=target_repo,
        split_name="edit_bases_scenedoc_qwen",
        rows=rows,
        out_dir=work_dir / "staged_synth_image",
        dry_run=dry_run,
    )


def grandfather_volume_dataset(
    *,
    api: HfApi,
    volume_dir: Path,
    dataset_name: str,
    split_name: str,
    target_repo: str = TARGET_REPO,
    work_dir: Path,
    rows_jsonl_path: Optional[Path] = None,
    max_rows: int = 0,
    dry_run: bool = False,
    stream_shards: bool = False,
    commit_every: int = 4,
) -> Dict[str, Any]:
    """Grandfather a volume-resident WebP Parquet dataset + Lucia 9B rows.jsonl into `AbstractPhil/synth-image`."""
    meta = SYNTH_IMAGE_SPLIT_REGISTRY.get(split_name)
    if meta is None:
        raise ValueError(f"Unknown SynthImage split_name={split_name!r}; register in SYNTH_IMAGE_SPLIT_REGISTRY first.")

    ds_dir = volume_dir / dataset_name
    pqs = sorted(ds_dir.glob("shard_*.parquet"))
    if not pqs:
        raise FileNotFoundError(f"No shard_*.parquet files found in {ds_dir}")

    # Load optional Lucia 9B SceneDoc captions sidecar
    is_translated_synth = str(meta.get("split_group") or "") == "scenedoc_translated"
    _cosxl_re = re.compile(r"(?:cosxl|oestyle_)", re.IGNORECASE)
    caption_by_id: Dict[str, Dict[str, Any]] = {}
    rejected_ids: set[str] = set()
    jsonl_cand = rows_jsonl_path if rows_jsonl_path else (ds_dir / "rows.jsonl")
    if jsonl_cand.is_file():
        with jsonl_cand.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                sid = str(rec.get("sample_id") or "")
                if rec.get("rejected") is not None:
                    if sid:
                        rejected_ids.add(sid)
                    continue
                if is_translated_synth:
                    if _cosxl_re.search(f"{sid} {rec.get('source', '')}"):
                        if sid:
                            rejected_ids.add(sid)
                        continue
                elif row_has_quarantined_nc_lineage(rec):
                    if sid:
                        rejected_ids.add(sid)
                    continue
                if sid:
                    caption_by_id[sid] = rec

    sp_dir = work_dir / "staged_synth_image" / "data" / split_name
    if stream_shards:
        sp_dir.mkdir(parents=True, exist_ok=True)
        if not dry_run:
            api.create_repo(repo_id=target_repo, repo_type="dataset", exist_ok=True, private=False)

    rows: List[Dict[str, Any]] = []
    pending_ops: List[CommitOperationAdd] = []
    pending_files: List[Path] = []
    stream_written = 0
    stream_shards_n = 0

    def _flush_stream() -> None:
        nonlocal pending_ops, pending_files
        if not pending_ops:
            return
        if not dry_run:
            _commit_with_retry(
                api,
                repo_id=target_repo,
                operations=pending_ops,
                commit_message=f"Update SynthImage split '{split_name}' ({len(pending_ops)} shard(s), verified Lucia 9B captions)",
            )
            print(f"[SynthImage] Flushed {len(pending_ops)} shard(s) to {target_repo} :: data/{split_name}/ (running total={stream_written:,} rows)", flush=True)
        for fp in pending_files:
            fp.unlink(missing_ok=True)
        pending_ops = []
        pending_files = []

    for pq_idx, pq_path in enumerate(pqs):
        t = pq.read_table(pq_path)
        d = {c: t.column(c).to_pylist() for c in t.column_names}
        img_col = d.get("webp_bytes") or d.get("image_webp") or d.get("image_bytes")
        if img_col is None:
            raise KeyError(f"No WebP bytes column ('webp_bytes'/'image_webp'/'image_bytes') in {pq_path}; cols={t.column_names}")
        shard_rows: List[Dict[str, Any]] = []
        for i in range(t.num_rows):
            sid = str(d["sample_id"][i] or "")
            if not sid or sid in rejected_ids:
                continue
            src_val = str(d.get("source", [""] * t.num_rows)[i] or "")
            row_check = {
                "dataset": dataset_name,
                "sample_id": sid,
                "source": src_val,
                "license_tier": str(d.get("license_tier", ["apache_2_0"] * t.num_rows)[i] or "apache_2_0"),
            }
            if is_translated_synth:
                if _cosxl_re.search(f"{sid} {src_val}"):
                    continue
            elif row_has_quarantined_nc_lineage(row_check):
                continue
            webp_b = img_col[i]
            if not webp_b:
                continue
            cap = caption_by_id.get(sid, {})
            wordings = cap.get("wordings") if isinstance(cap.get("wordings"), dict) else {}
            w = int(d.get("width", [1024] * t.num_rows)[i] or 1024)
            h = int(d.get("height", [1024] * t.num_rows)[i] or 1024)
            gen_p = str(
                d.get("prompt", [""] * t.num_rows)[i]
                or d.get("generation_prompt", [""] * t.num_rows)[i]
                or d.get("prompt_hint", [""] * t.num_rows)[i]
                or d.get("helper_caption", [""] * t.num_rows)[i]
                or cap.get("prompt")
                or cap.get("pass1_qwen_text")
                or ""
            )
            sdoc = str(
                cap.get("lucia_scenedoc")
                or cap.get("text")
                or d.get("scenedoc", [""] * t.num_rows)[i]
                or ""
            )
            simp = str(
                d.get("simple_prompt", [""] * t.num_rows)[i]
                or wordings.get("caption")
                or _derive_simple_prompt(sdoc, gen_p)
            )
            wd = str(cap.get("wd_tags") or d.get("wd_tags", [""] * t.num_rows)[i] or "")
            part = str(cap.get("split") or d.get("split", ["train"] * t.num_rows)[i] or "train")
            dh = str(d.get("dhash64", [""] * t.num_rows)[i] or "")
            rec_row = {
                "sample_id": sid,
                "image": {"bytes": bytes(webp_b), "path": f"{sid}.webp"},
                "split_name": split_name,
                "split_group": meta["split_group"],
                "split_partition": part,
                "origin_dataset": dataset_name,
                "prompt_type": meta["prompt_type"],
                "simple_prompt": simp,
                "generation_prompt": gen_p,
                "scenedoc": sdoc,
                "wd_tags": wd,
                "generator_model": str(d.get("generator_model", [""] * t.num_rows)[i] or meta["generator_model"]),
                "caption_model": meta["caption_model"],
                "translation_source_dataset": str(d.get("translation_source_dataset", [""] * t.num_rows)[i] or meta["translation_source_dataset"]),
                "has_source_pixels": False,
                "width": w,
                "height": h,
                "aspect_bucket": _aspect_bucket_label(w, h),
                "dhash64": dh,
                "license": "apache-2.0",
                "license_tier": "apache_2_0",
            }
            if stream_shards:
                shard_rows.append(rec_row)
            else:
                rows.append(rec_row)
            if max_rows > 0 and (stream_written + len(shard_rows) + len(rows)) >= max_rows:
                break
        if stream_shards and shard_rows:
            try:
                sh_num = int(pq_path.stem.split("_")[-1])
            except ValueError:
                sh_num = pq_idx
            fname = f"shard-{sh_num:05d}.parquet"
            local_pq = sp_dir / fname
            rel_pq = f"data/{split_name}/{fname}"
            pq.write_table(build_synth_image_arrow_table(shard_rows), local_pq, compression="zstd")
            stream_written += len(shard_rows)
            stream_shards_n += 1
            pending_ops.append(CommitOperationAdd(path_in_repo=rel_pq, path_or_fileobj=str(local_pq)))
            pending_files.append(local_pq)
            if len(pending_ops) >= max(1, int(commit_every)):
                _flush_stream()
        if max_rows > 0 and (stream_written + len(rows)) >= max_rows:
            break

    if stream_shards:
        _flush_stream()
        return {"split_name": split_name, "rows": stream_written, "shards": stream_shards_n, "rejected_filtered": len(rejected_ids)}

    return upload_split_rows(
        api=api,
        target_repo=target_repo,
        split_name=split_name,
        rows=rows,
        out_dir=work_dir / "staged_synth_image",
        dry_run=dry_run,
    )


def _remote_parquet_num_rows(repo_id: str, path_in_repo: str, token: str, work_dir: Path) -> int:
    """Read Parquet row count via tiny HTTP Range request on the file footer (avoids downloading 35GB+ of shards)."""
    import struct
    import urllib.request

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{path_in_repo}"
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        req = urllib.request.Request(url, headers={**hdrs, "Range": "bytes=-8"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            tail = resp.read()
            cr = resp.headers.get("Content-Range", "")
        if len(tail) == 8 and tail[4:] == b"PAR1" and "/" in cr:
            total_len = int(cr.rsplit("/", 1)[-1])
            flen = struct.unpack("<I", tail[:4])[0]
            start = max(0, total_len - flen - 8)
            req2 = urllib.request.Request(url, headers={**hdrs, "Range": f"bytes={start}-{total_len - 1}"})
            with urllib.request.urlopen(req2, timeout=30) as resp2:
                fbytes = resp2.read()
            # Build minimal valid in-memory Parquet buffer (PAR1 + footer + flen + PAR1) for pyarrow.read_metadata
            buf = b"PAR1" + fbytes
            return int(pq.read_metadata(io.BytesIO(buf)).num_rows)
    except Exception:
        pass
    lp = hf_hub_download(repo_id, path_in_repo, repo_type="dataset", local_dir=str(work_dir / "meta_scan"))
    return int(pq.read_metadata(lp).num_rows)


def refresh_synth_image_readme(
    *,
    api: HfApi,
    target_repo: str = TARGET_REPO,
    work_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Scan all published splits on `AbstractPhil/synth-image` and regenerate README.md + SYNTH_IMAGE_MANIFEST.json."""
    files = list(api.list_repo_files(target_repo, repo_type="dataset"))
    by_split: Dict[str, List[str]] = collections.defaultdict(list)
    for f in sorted(files):
        if f.startswith("data/") and f.endswith(".parquet"):
            parts = f.split("/")
            if len(parts) >= 3:
                by_split[parts[1]].append(f)

    tok = _get_hf_token()
    split_stats: Dict[str, Dict[str, Any]] = {}
    total_rows = 0
    for sp, pqs in sorted(by_split.items()):
        sp_rows = 0
        for p in pqs:
            sp_rows += _remote_parquet_num_rows(target_repo, p, tok, work_dir)
        meta = SYNTH_IMAGE_SPLIT_REGISTRY.get(sp, {
            "split_group": "other_synthetic",
            "origin_dataset": sp,
            "prompt_type": "scenedoc",
            "generator_model": "Apache-2.0 synthetic generator (synthesized images only)",
            "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
            "translation_source_dataset": "",
            "description": f"Synthetic Apache-2.0 split `{sp}`.",
        })
        split_stats[sp] = {"rows": sp_rows, "shards": len(pqs), **meta}
        total_rows += sp_rows

    yaml_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- text-to-image",
        "language:",
        "- en",
        "pretty_name: SynthImage (Pure Apache-2.0 SceneDoc & Simple-Prompt Synthetic T2I Dataset)",
        "tags:",
        "- text-to-image",
        "- synthetic",
        "- scenedoc",
        "- apache-2.0",
        "- coco-alternative",
        "- lucia-diffusion",
        "configs:",
        "- config_name: default",
        "  default: true",
        "  data_files:",
    ]
    for sp in sorted(split_stats.keys()):
        yaml_lines.append(f"  - split: {sp}")
        yaml_lines.append(f"    path: data/{sp}/shard-*.parquet")
    yaml_lines.append("---")

    table_rows = []
    for sp, st in sorted(split_stats.items()):
        tr = st.get("translation_source_dataset") or "Original prompts (scratch)"
        table_rows.append(
            f"| `{sp}` | `{st['split_group']}` | {st['rows']:,} | `{st['prompt_type']}` | "
            f"{st['generator_model']} | {tr} |"
        )

    body = f"""
# SynthImage (`AbstractPhil/synth-image`)

**SynthImage** is the unified, pure-Apache-2.0 synthetic Text-to-Image dataset curated under `AbstractPhil/` (staging ground prior to official `AbstractPowered/` release). Everything synthetic we have generated using SceneDoc prompts, simple natural user prompts, and SceneDoc translations of external concept datasets lives cleanly under this single banner, separated into transparent splits so the exact origin, generator, and prompt process of every single image is plain as day.

- **Total Published Synthetic Images:** **{total_rows:,}** across **{len(split_stats)}** named splits
- **Source Pixels Included:** **0** (`has_source_pixels = False` enforced on every row)
- **License:** `Apache-2.0`

## Splits & Full Provenance Registry

| Split | Group | Images | Prompt Type | Generator Model (Images Only, No Weights Packed) | Translation / Prompt Source |
|---|---|---:|---|---|---|
{chr(10).join(table_rows)}

## What Every Row Contains

- `image`: Native WebP image embedded directly in Parquet (zero external links; renders directly in HF Dataset Viewer).
- `simple_prompt`: Concise plain-English user prompt.
- `generation_prompt`: Exact verbatim prompt fed into the Apache-2.0 generator.
- `scenedoc`: Grounded Lucia v1.2 9B structured SceneDoc (`see`, `name`, `place`, `hold`, `light`, `feel`).
- `wd_tags`: WD-EVA02-v3 tags.
- `generator_model`, `caption_model`, `translation_source_dataset`, `has_source_pixels` (`False`), `license` (`apache-2.0`).

## Quickstart

```python
from datasets import load_dataset

# Load any split directly
ds = load_dataset("AbstractPhil/synth-image", split="edit_bases_scenedoc_qwen")
print(ds[0]["simple_prompt"])
print(ds[0]["scenedoc"])
```

## Provenance & Licensing Guarantees

1. **Zero non-commercial or real-photo pixels:** Every image in `SynthImage` is freshly synthesized by an `Apache-2.0` generator (or programmatic SIL OFL typography renderer).
2. **SceneDoc-Translated Splits (e.g. `scenedoc_translated_coco2017`, `scenedoc_translated_w7_replacement`, `scenedoc_translated_omniedit`, `scenedoc_translated_flickr2k`):** Derived strictly from scrubbed Lucia 9B text concepts (proper nouns, brands, watermarks, studios, living artists, and safety terms removed) with **zero source pixels** and **zero CosXL-Edit outputs** ever touched.
3. **Generator Disclosure:** Community `Apache-2.0` generators (`SeeSee21/Z-Anime`, `easygoing0114/Z-Image_clear_anime`, `renderartist/Saturday-Morning-Z-Image-Turbo`, `Tongyi-MAI/Z-Image-Turbo`, `Qwen/Qwen-Image-2512`) are used strictly to synthesize images; no third-party model weights, LoRAs, or NC upscalers are bundled.
"""
    readme = "\n".join(yaml_lines) + "\n" + body.lstrip()
    out_dir = work_dir / "staged_synth_image"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    manifest = {
        "repo_id": target_repo,
        "license": "apache-2.0",
        "total_images": total_rows,
        "splits": split_stats,
    }
    (out_dir / "SYNTH_IMAGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if not dry_run:
        _commit_with_retry(
            api,
            repo_id=target_repo,
            operations=[
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(out_dir / "README.md")),
                CommitOperationAdd(path_in_repo="SYNTH_IMAGE_MANIFEST.json", path_or_fileobj=str(out_dir / "SYNTH_IMAGE_MANIFEST.json")),
            ],
            commit_message=f"Refresh SynthImage manifest & README ({total_rows:,} images across {len(split_stats)} splits)",
        )
        print(f"[SynthImage] Updated README & manifest ({total_rows:,} images across {len(split_stats)} splits)")
    return manifest


VOLUME_GRANDFATHER_MAP: Tuple[Tuple[str, str], ...] = (
    ("apache_v11_stilllife", "v11_stilllife"),
    ("apache_v11_anime_storybook", "v11_anime_storybook"),
    ("apache_v11_hands_anatomy", "v11_hands_anatomy"),
    ("apache_v11_diverse_portraits", "v11_diverse_portraits"),
    ("z_anime_distill8_v2", "wave_c_z_anime_distill8"),
    ("z_anime_clear_v2", "wave_c_z_anime_clear"),
    ("z_cartoon_saturday_v2", "wave_c_z_cartoon_saturday"),
    ("synth_glyph_cards_v2", "wave_d_synth_glyph_cards"),
    ("z_text_scenes_v2", "wave_d_z_text_scenes"),
)


def grandfather_all_volume_datasets(
    *,
    api: HfApi,
    volume_roots: Sequence[Path],
    target_repo: str = TARGET_REPO,
    work_dir: Path,
    skip_existing_remote: bool = True,
    exclude_splits: Optional[Sequence[str]] = None,
    max_rows: int = 0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    existing_splits: set[str] = set()
    excl = {str(x).strip() for x in (exclude_splits or ()) if str(x).strip()}
    if skip_existing_remote and not dry_run:
        try:
            for f in api.list_repo_files(target_repo, repo_type="dataset"):
                if f.startswith("data/") and f.endswith(".parquet"):
                    existing_splits.add(f.split("/")[1])
        except Exception:
            pass

    results: Dict[str, Any] = {}
    for ds_name, sp_name in VOLUME_GRANDFATHER_MAP:
        if sp_name in excl or ds_name in excl:
            print(f"[SynthImage] Excluding volume split '{sp_name}' by request")
            results[sp_name] = {"skipped": "excluded"}
            continue
        if skip_existing_remote and sp_name in existing_splits:
            print(f"[SynthImage] Skipping already-published volume split '{sp_name}'")
            results[sp_name] = {"skipped": "already_on_hf"}
            continue
        found_root: Optional[Path] = None
        for root in volume_roots:
            cand = root / ds_name
            if cand.is_dir() and list(cand.glob("shard_*.parquet")):
                found_root = root
                break
        if found_root is None:
            print(f"[SynthImage] Volume dataset '{ds_name}' not found under {[str(r) for r in volume_roots]} (skipping)")
            results[sp_name] = {"skipped": "not_found_on_volume"}
            continue
        print(f"[SynthImage] Grandfathering volume dataset {found_root / ds_name} -> split '{sp_name}' ...")
        results[sp_name] = grandfather_volume_dataset(
            api=api,
            volume_dir=found_root,
            dataset_name=ds_name,
            split_name=sp_name,
            target_repo=target_repo,
            work_dir=work_dir,
            max_rows=max_rows,
            dry_run=dry_run,
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Grandfather & publish splits into AbstractPhil/synth-image.")
    ap.add_argument("--target-repo", default=TARGET_REPO)
    ap.add_argument("--work-dir", default="/tmp/synth_image_staging")
    ap.add_argument("--prep-cache-dir", default=None, help="Optional existing SynthEdit prep_cache dir to reuse WebPs.")
    ap.add_argument("--from-re-bases", action="store_true", help="Grandfather clean synthetic RE base scenes.")
    ap.add_argument("--from-volume-dataset", default=None, help="Volume dataset folder name under --volume-dir.")
    ap.add_argument("--grandfather-all-volume", action="store_true", help="Scan volume roots and grandfather all synthetic splits.")
    ap.add_argument("--exclude-splits", nargs="*", default=None, help="Splits/datasets to skip during --grandfather-all-volume.")
    ap.add_argument("--volume-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--extra-volume-dirs", nargs="*", default=[
        "/workspace/datasets/commercial_highres_v1",
        "/workspace/datasets/chicken_run_apache",
        "/workspace/datasets/core_v2",
    ])
    ap.add_argument("--split-name", default=None, help="Target split name in SynthImage for --from-volume-dataset.")
    ap.add_argument("--rows-jsonl", default=None, help="Optional explicit path to Lucia 9B rows.jsonl.")
    ap.add_argument("--refresh-readme", action="store_true", help="Regenerate README.md + manifest from live HF splits.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stream-shards", action="store_true", help="Stream 1-to-1 shards in 4-shard commits (low RAM, zero orphan shards).")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    api = HfApi(token=_get_hf_token() or None)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {}

    if args.from_re_bases:
        res["edit_bases_scenedoc_qwen"] = grandfather_re_synthetic_bases(
            api=api,
            target_repo=args.target_repo,
            work_dir=work_dir,
            prep_cache_dir=Path(args.prep_cache_dir) if args.prep_cache_dir else None,
            max_rows=args.max_rows,
            dry_run=args.dry_run,
        )
    if args.grandfather_all_volume:
        roots = [Path(args.volume_dir)] + [Path(x) for x in (args.extra_volume_dirs or ())]
        res["volume_grandfathered"] = grandfather_all_volume_datasets(
            api=api,
            volume_roots=roots,
            target_repo=args.target_repo,
            work_dir=work_dir,
            skip_existing_remote=(not args.force),
            exclude_splits=args.exclude_splits,
            max_rows=args.max_rows,
            dry_run=args.dry_run,
        )
    if args.from_volume_dataset:
        if not args.split_name:
            raise SystemExit("--split-name is required with --from-volume-dataset")
        res[args.split_name] = grandfather_volume_dataset(
            api=api,
            volume_dir=Path(args.volume_dir),
            dataset_name=args.from_volume_dataset,
            split_name=args.split_name,
            target_repo=args.target_repo,
            work_dir=work_dir,
            rows_jsonl_path=Path(args.rows_jsonl) if args.rows_jsonl else None,
            max_rows=args.max_rows,
            dry_run=args.dry_run,
            stream_shards=args.stream_shards,
        )
    if args.refresh_readme:
        res["manifest"] = refresh_synth_image_readme(api=api, target_repo=args.target_repo, work_dir=work_dir, dry_run=args.dry_run)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
