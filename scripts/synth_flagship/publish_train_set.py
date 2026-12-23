#!/usr/bin/env python3
"""Publish `AbstractPhil/lucia-diffusion-train-set` — Self-Hosted Commercial-Clean Sourced Training Corpus.

Houses ALL externally sourced pure commercial-clean (`CC0-1.0`, `Apache-2.0`, `MIT`, `BSD-3-Clause`)
datasets with BOTH their embedded WebP pixels AND their verified Lucia 9B v1.2 SceneDocs, captions,
and WD14 tags under one durable Hugging Face dataset banner so replication never breaks due to
upstream link rot or third-party repo teardowns.

Hard Provenance Firewall (enforced at import & publish time):
  - Strictly REFUSES OmniEdit, Flickr2K, KoalaAI, NHR-Edit, all CC-BY splits (`commoncatalog_*`,
    `openimages_bbox`, `abo_objects`, `fashionpedia_highres`, `docci`, `localized_narratives`),
    FFHQ, DeepFashion real photos, COCO real pixels, and `megalith_cc0_v2` detected-object crops
    (superseded by whole-photo `megalith_cc0_v3`).
  - Only rows with `rejected is None` AND verified Lucia 9B SceneDoc + caption are shipped
    (unless `--allow-uncaptioned` is explicitly requested for staging).
  - Supports incremental split-by-split publishing (`--splits ...`, `--grandfather-clean-volume`,
    `--refresh-readme`) with native HF Dataset Viewer `Image()` Parquet shards + `PROVENANCE_LEDGER.json`.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import io
import json
import os
import random
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_THIS_DIR), str(_SCRIPTS_DIR), str(_ROOT_DIR / "src"), "/home/antigravity/AbstractEyes/geofractal/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from lucia_flow_exp.chicken_run.corpus import (
        EDIT_OFFSET_ONLY_DATASETS,
        QUARANTINED_NON_COMMERCIAL_DATASETS,
        row_has_quarantined_nc_lineage,
    )
except ModuleNotFoundError:
    # Zero-torch CPU pod fallback — kept 1-to-1 identical with lucia_flow_exp.chicken_run.corpus
    QUARANTINED_NON_COMMERCIAL_DATASETS: frozenset[str] = frozenset({
        "omniedit_3d",
        "omniedit_w2",
        "omniedit_humans_w3",
        "omniedit_general_v2",
        "omniedit_style_cartoon_v2",
        "omniedit_style_anime_v2",
        "flickr2k_apache",
        "koala_stock_cc0_v2",
    })
    EDIT_OFFSET_ONLY_DATASETS: frozenset[str] = frozenset({
        "nhr_edit",
        "nhr_edit_w2",
    })
    _QUARANTINED_LINEAGE_RE = re.compile(
        r"(cosxl|tier_a_omniedit|oestyle_|omniedit_unseen|omniedit_tier_a|"
        r"TIGER-Lab/OmniEdit|yangtao9009/Flickr2K|KoalaAI/StockImages|"
        r"^(?:omniedit-task_|flickr2k-)|"
        r"(?:^|[^a-z0-9])w\d+[ab]_(?:oe|omniedit|flickr2k)(?:$|[^a-z0-9])|"
        r"w7base_v2__(?:oe_|omniedit|flickr2k))",
        re.IGNORECASE,
    )

    def row_has_quarantined_nc_lineage(row: Dict[str, Any]) -> bool:
        ds = str(row.get("dataset") or "").strip()
        if ds in QUARANTINED_NON_COMMERCIAL_DATASETS:
            return True
        tier = str(row.get("license_tier") or "").strip().lower()
        if tier == "mit":
            return True
        for key in ("source", "source_id", "sample_id", "scene_family_id", "pair_id", "source_tag", "source_repo"):
            val = row.get(key)
            if val and _QUARANTINED_LINEAGE_RE.search(str(val)):
                return True
        spec = row.get("image_spec_json") or row.get("image_spec")
        if spec:
            spec_s = spec if isinstance(spec, str) else json.dumps(spec, sort_keys=True)
            if _QUARANTINED_LINEAGE_RE.search(spec_s):
                return True
        return False

TARGET_REPO = "AbstractPhil/lucia-diffusion-train-set"
CAPTION_HUB_REPO = "AbstractPowered/lucia-9b-synth-scene-pretrain"

# Hard-excluded splits (NC, CC-BY, dropped, edit-offset-only, or superseded object crops)
FORBIDDEN_TRAIN_SET_SPLITS: frozenset[str] = frozenset(
    set(QUARANTINED_NON_COMMERCIAL_DATASETS)
    | set(EDIT_OFFSET_ONLY_DATASETS)
    | {
        "koala_stock_cc0_v2",
        "anime_emi2_cc0_v2",
        "megalith_cc0_v2",  # superseded by whole-photo megalith_cc0_v3 (pd-extended held object crops)
        "infinigen_3d_v2",  # superseded by moving-camera-only infinigen_3d_v2_clean
        "commoncatalog_sq",
        "commoncatalog_ar",
        "openimages_bbox",
        "abo_objects",
        "fashionpedia_highres",
        "docci",
        "localized_narratives",
        "coco2017",
        "ffhq_adult",
        "deepfashion_core_orig",
        "mega_liminal",
        "xl12_misc_nc",
    }
)

# Canonical registry of clean commercial sourced splits allowed into `AbstractPhil/lucia-diffusion-train-set`
SOURCED_SPLIT_REGISTRY: Dict[str, Dict[str, Any]] = {
    # ---- New Audited Real Photography Rebalance Splits (Wave E) ----
    "megalith_cc0_v3": {
        "vol_root": "v2",
        "domain_group": "real_photography",
        "upstream_repo": "Spawning/megalith-cc0",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "Whole-frame high-res DSLR photographs (median short side 3,000px; Flickr PDM stripped; AWS Open Data S3; gap-oversampled for indoors/night/food/action; deduped vs megalith_cc0_v2).",
    },
    "pd12m_wikimedia_modern_cc0": {
        "vol_root": "v2",
        "domain_group": "real_photography",
        "upstream_repo": "Spawning/PD12M",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "Wikimedia Commons modern photographs filtered strictly on `/publicdomain/zero/1.0/` in PD12M metadata Parquets (PDM and None excluded; flat scans rejected).",
    },
    "pd12m_inaturalist_cc0": {
        "vol_root": "v2",
        "domain_group": "real_photography",
        "upstream_repo": "Spawning/PD12M",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "iNaturalist wildlife, birds, mammals, insects, mushrooms, and flora filtered strictly on `/publicdomain/zero/1.0/` in PD12M metadata Parquets (herbarium sheets/blur rejected).",
    },
    "pxhere_cc0_v3": {
        "vol_root": "v2",
        "domain_group": "real_photography",
        "upstream_repo": "nyuuzyou/pxhere",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "Untouched PxHere tar strides (1,2,3,5,6,7 mod 8) gated by Claude-verified anti-AI filter (uploaded <= 2018 AND camera_model present in exif_info).",
    },
    "infinigen_3d_v2_clean": {
        "vol_root": "v2",
        "domain_group": "procedural_3d",
        "upstream_repo": "juliadollis/infinigen-curvatura-v2",
        "license": "BSD-3-Clause",
        "license_tier": "bsd_3_clause",
        "notes": "Moving-camera Infinigen curvatura-v2 procedural 3D scenes only (static v1 frames excluded).",
    },
    # ---- Grandfathered Clean Commercial Sourced Splits (Already Packed & Captioned on /workspace) ----
    "pxhere_cc0_v2": {
        "vol_root": "v2",
        "domain_group": "real_photography",
        "upstream_repo": "nyuuzyou/pxhere",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "PxHere CC0 modern DSLR photographs (strides 0 & 4 mod 8), Age-23+/SFW vision-gated.",
    },
    "pd12m_highres": {
        "vol_root": "v1",
        "domain_group": "real_photography",
        "upstream_repo": "Spawning/PD12M",
        "license": "CDLA-Permissive-2.0 / CC0-1.0 / PDM-1.0",
        "license_tier": "cc0_cdla",
        "notes": "High-resolution public domain / CC0 photographs from Spawning/PD12M.",
    },
    "pd12m_modern_w2": {
        "vol_root": "v1",
        "domain_group": "real_photography",
        "upstream_repo": "Spawning/PD12M",
        "license": "CDLA-Permissive-2.0 / CC0-1.0 / PDM-1.0",
        "license_tier": "cc0_cdla",
        "notes": "Modern-color gated Spawning/PD12M photographs (Wave 2).",
    },
    "arb_objaverse_cc0_v2": {
        "vol_root": "v2",
        "domain_group": "procedural_3d",
        "upstream_repo": "lizb6626/Arb-Objaverse",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "Multi-view 3D PBR renders strictly filtered UID-by-UID to allenai/objaverse `license == cc0`.",
    },
    "cc0_museum_art_color_v2": {
        "vol_root": "v2",
        "domain_group": "museum_art",
        "upstream_repo": "National Gallery of Art / Cleveland Museum of Art / The Met Open Access",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "Institutional CC0 open-access color fine art & paintings.",
    },
    "flux2_klein_stock_cc0_v2": {
        "vol_root": "v2",
        "domain_group": "sourced_apache_synthetic",
        "upstream_repo": "agentlans/FLUX.2-klein-4B-stock-photos",
        "license": "CC0-1.0",
        "license_tier": "cc0_cdla",
        "notes": "CC0 synthetic stock-style photography generated by FLUX.2-klein-4B (Apache-2.0).",
    },
    "bw_lineart_apache_v2": {
        "vol_root": "v2",
        "domain_group": "sourced_illustration",
        "upstream_repo": "anokimchen/100k_BW_illustrations_i2i",
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
        "notes": "Verified FLUX.2-klein-4B (Apache-2.0) paired with Kaggle rturley CC0 vintage illustrations.",
    },
    "sdxl_qwen_phase0": {
        "vol_root": "v1",
        "domain_group": "sourced_apache_synthetic",
        "upstream_repo": "AbstractPhil/sdxl-qwen-phase0",
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
        "notes": "Qwen-Image (Apache-2.0) Phase 0 T2I set (v1 shards).",
    },
    "sdxl_qwen_phase0_v2": {
        "vol_root": "v2",
        "domain_group": "sourced_apache_synthetic",
        "upstream_repo": "AbstractPhil/sdxl-qwen-phase0",
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
        "notes": "Qwen-Image (Apache-2.0) Phase 0 T2I set (disjoint v2 shards).",
    },
    "apply_texture_qwen": {
        "vol_root": "v1",
        "domain_group": "sourced_apache_synthetic",
        "upstream_repo": "AbstractPhil/apply-texture-qwen",
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
        "notes": "Qwen-Image & Qwen-Image-Edit-2509 (Apache-2.0) material/texture scenes.",
    },
    "qwen_deepfashion_fused": {
        "vol_root": "v1",
        "domain_group": "sourced_apache_synthetic",
        "upstream_repo": "AbstractPhil/qwen-deepfashion-fused",
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
        "notes": "Qwen-Image (Apache-2.0) adult fashion renders drawn from text prompts only (zero source photos; strict Age-23+ gate).",
    },
    "qwen_synth_characters_fused": {
        "vol_root": "v1",
        "domain_group": "sourced_apache_synthetic",
        "upstream_repo": "AbstractPhil/qwen-synth-characters-fused",
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
        "notes": "Qwen-Image (Apache-2.0) adult character portraits drawn from text prompts only (zero FFHQ photos; strict Age-23+ gate).",
    },
}

# Hard firewall assertion at import time
for _sp_k in SOURCED_SPLIT_REGISTRY:
    assert _sp_k not in FORBIDDEN_TRAIN_SET_SPLITS, f"Forbidden split leaked into SOURCED_SPLIT_REGISTRY: {_sp_k}"


def _get_hf_token() -> str:
    for k in ("HF_WRITE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    for p in ("/home/antigravity/.cache/huggingface/token", "/root/.cache/huggingface/token"):
        if os.path.isfile(p):
            return Path(p).read_text(encoding="utf-8").strip()
    return ""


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
            print(
                f"[TRAIN-SET] HF commit attempt {att}/{attempts} failed ({type(exc).__name__}: {exc}); retrying in {sleep_s:.1f}s",
                flush=True,
            )
            time.sleep(sleep_s)
    raise RuntimeError(f"Unreachable commit retry failure: {last_exc}")


def _remote_parquet_num_rows(repo_id: str, path_in_repo: str, token: str, out_dir: Path) -> int:
    """Read Parquet row count via tiny HTTP Range request on the footer (avoids downloading multi-GB shards)."""
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{path_in_repo}"
    hdrs = {"Authorization": f"Bearer {token}"} if token else {}
    for att in range(3):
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
                buf = b"PAR1" + fbytes
                return int(pq.read_metadata(io.BytesIO(buf)).num_rows)
        except Exception:
            if att < 2:
                time.sleep(1.0 + att)
    lp = hf_hub_download(repo_id, path_in_repo, repo_type="dataset", token=token or None, local_dir=str(out_dir / "meta_scan"))
    n = int(pq.read_metadata(lp).num_rows)
    try:
        Path(lp).unlink(missing_ok=True)
    except Exception:
        pass
    return n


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


def build_train_set_arrow_table(rows: List[Dict[str, Any]]) -> pa.Table:
    """Build HF Dataset-Viewer-compatible Arrow table with embedded WebP `image` + SceneDocs & captions."""
    for r in rows:
        if r.get("split_name") in FORBIDDEN_TRAIN_SET_SPLITS:
            raise ValueError(f"HARD FIREWALL: forbidden split {r.get('split_name')!r}")
        if row_has_quarantined_nc_lineage({
            "dataset": r.get("split_name", ""),
            "source": r.get("source", ""),
            "sample_id": r.get("sample_id", ""),
            "license_tier": r.get("license_tier", ""),
        }):
            raise ValueError(f"HARD FIREWALL: quarantined NC lineage on {r.get('sample_id')!r}")

    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("sample_id", pa.string()),
        ("image", img_struct),
        ("split_name", pa.string()),
        ("domain_group", pa.string()),
        ("split_partition", pa.string()),
        ("upstream_repo", pa.string()),
        ("source", pa.string()),
        ("source_id", pa.string()),
        ("source_url", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
        ("prompt", pa.string()),
        ("caption", pa.string()),
        ("scenedoc", pa.string()),
        ("wd_tags", pa.string()),
        ("pass1_qwen_text", pa.string()),
        ("caption_model", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("aspect_bucket", pa.string()),
        ("dhash64", pa.string()),
        ("gap_bucket", pa.string()),
    ])
    hf_features = {}
    for field in schema:
        if field.name == "image":
            hf_features[field.name] = {"_type": "Image"}
        elif str(field.type) == "int32":
            hf_features[field.name] = {"dtype": "int32", "_type": "Value"}
        else:
            hf_features[field.name] = {"dtype": "string", "_type": "Value"}
    schema = schema.with_metadata({b"huggingface": json.dumps({"info": {"features": hf_features}}).encode("utf-8")})
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    return pa.Table.from_pydict(cols, schema=schema)


def _load_captions_for_split(
    split_name: str,
    ds_dir: Path,
    *,
    caption_hub_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    hf_token: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Load verified Lucia 9B SceneDocs & captions from local `rows.jsonl`, `caption_shards/*.jsonl`, or HF hub."""
    out: Dict[str, Dict[str, Any]] = {}

    def _ingest_jsonl(p: Path) -> None:
        with p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if obj.get("rejected") is not None:
                    continue
                sid = str(obj.get("sample_id") or "")
                if not sid:
                    continue
                w = obj.get("wordings") or {}
                tags = obj.get("wd_tags") or w.get("tags") or ""
                if isinstance(tags, list):
                    tags = ", ".join(str(x) for x in tags)
                out[sid] = {
                    "prompt": str(w.get("prompt") or ""),
                    "caption": str(w.get("caption") or ""),
                    "scenedoc": str(obj.get("text") or ""),
                    "wd_tags": str(tags),
                    "pass1_qwen_text": str(obj.get("pass1_qwen_text") or ""),
                    "caption_model": "AbstractPhil/qwen3.5-9b-think-symbolic-image",
                }

    rows_jsonl = ds_dir / "rows.jsonl"
    if rows_jsonl.is_file():
        _ingest_jsonl(rows_jsonl)
    else:
        cap_dir = ds_dir / "caption_shards"
        if cap_dir.is_dir():
            for jf in sorted(cap_dir.glob("*.jsonl")):
                _ingest_jsonl(jf)

    if out:
        return out

    # Fallback for grandfathered v1 clean splits whose Lucia 9B SceneDocs live in AbstractPowered/lucia-9b-synth-scene-pretrain
    if caption_hub_cache is not None and split_name in caption_hub_cache:
        return caption_hub_cache[split_name]

    if caption_hub_cache is None or "__hub_loaded__" not in caption_hub_cache:
        api = HfApi(token=hf_token or None)
        try:
            hub_files = [
                f for f in api.list_repo_files(CAPTION_HUB_REPO, repo_type="dataset")
                if f.startswith("data/apache_mit_cc0_t2i/") and f.endswith(".parquet")
            ]
            allowed_v1 = {k for k, v in SOURCED_SPLIT_REGISTRY.items() if v.get("vol_root") == "v1"}
            target_set = allowed_v1 | {split_name}
            loaded_by_ds: Dict[str, Dict[str, Any]] = {k: {} for k in target_set}
            for hf_f in sorted(hub_files):
                lp = hf_hub_download(CAPTION_HUB_REPO, hf_f, repo_type="dataset", token=hf_token or None)
                pf = pq.ParquetFile(lp)
                cols = [
                    c for c in (
                        "sample_id", "dataset", "prompt", "caption",
                        "lucia_scenedoc", "scenedoc", "text", "wd_tags",
                        "pass1_visual_notes", "pass1_qwen_text",
                    )
                    if c in pf.schema.names
                ]
                t = pf.read(columns=cols)
                for row in t.to_pylist():
                    rds = str(row.get("dataset") or "")
                    if rds not in loaded_by_ds:
                        continue
                    sid = str(row.get("sample_id") or "")
                    if not sid:
                        continue
                    tags = row.get("wd_tags") or ""
                    if isinstance(tags, list):
                        tags = ", ".join(str(x) for x in tags)
                    loaded_by_ds[rds][sid] = {
                        "prompt": str(row.get("prompt") or ""),
                        "caption": str(row.get("caption") or ""),
                        "scenedoc": str(row.get("lucia_scenedoc") or row.get("scenedoc") or row.get("text") or ""),
                        "wd_tags": str(tags),
                        "pass1_qwen_text": str(row.get("pass1_visual_notes") or row.get("pass1_qwen_text") or ""),
                        "caption_model": "AbstractPhil/qwen3.5-9b-think-symbolic-image",
                    }
                del t
            if caption_hub_cache is not None:
                caption_hub_cache.update(loaded_by_ds)
                caption_hub_cache["__hub_loaded__"] = {}
            out = loaded_by_ds.get(split_name, {})
        except Exception as e:
            print(f"  [caption hub fallback warn] {split_name}: {e}", flush=True)
    elif caption_hub_cache is not None:
        out = caption_hub_cache.get(split_name, {})
    return out


def publish_single_split(
    *,
    api: HfApi,
    split_name: str,
    v1_dir: Path,
    v2_dir: Path,
    out_dir: Path,
    target_repo: str = TARGET_REPO,
    max_shard_mb: int = 240,
    allow_uncaptioned: bool = False,
    skip_existing: bool = True,
    dry_run: bool = False,
    caption_hub_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    hf_token: str = "",
) -> Dict[str, Any]:
    if split_name in FORBIDDEN_TRAIN_SET_SPLITS:
        raise ValueError(f"HARD FIREWALL: refusing forbidden split {split_name!r}")
    if split_name not in SOURCED_SPLIT_REGISTRY:
        raise ValueError(f"Unregistered split {split_name!r}; register explicitly in SOURCED_SPLIT_REGISTRY first.")

    spec = SOURCED_SPLIT_REGISTRY[split_name]
    ds_dir = (v1_dir if spec["vol_root"] == "v1" else v2_dir) / split_name
    if not ds_dir.is_dir():
        return {"split": split_name, "status": "missing_on_volume", "rows": 0}

    pqs = sorted(ds_dir.glob("shard_*.parquet"))
    if not pqs:
        pqs = sorted(ds_dir.glob("pairs_*.parquet"))
    if not pqs:
        return {"split": split_name, "status": "no_parquets", "rows": 0}

    caps = _load_captions_for_split(split_name, ds_dir, caption_hub_cache=caption_hub_cache, hf_token=hf_token)
    if not caps and not allow_uncaptioned:
        print(f"[SKIP] {split_name}: 0 verified Lucia 9B captions found (wait for captioning).", flush=True)
        return {"split": split_name, "status": "pending_captions", "rows": 0}

    existing_remote: set[str] = set()
    if not dry_run:
        api.create_repo(target_repo, repo_type="dataset", exist_ok=True)
        if skip_existing:
            try:
                existing_remote = {
                    f for f in api.list_repo_files(target_repo, repo_type="dataset")
                    if f.startswith(f"data/{split_name}/") and f.endswith(".parquet")
                }
            except Exception:
                existing_remote = set()

    print(
        f"[TRAIN-SET] Publishing split `{split_name}` from {len(pqs)} volume shards "
        f"(verified captions={len(caps):,}, already_remote={len(existing_remote)})...",
        flush=True,
    )

    sp_out = out_dir / "data" / split_name
    sp_out.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_shard_mb) * 1024 * 1024

    total_written = 0
    skipped_uncap = 0
    skipped_remote = 0
    shards_uploaded = 0
    pending_ops: List[Tuple[str, Path]] = []

    def _flush_remote_batch() -> None:
        nonlocal pending_ops, shards_uploaded
        if not pending_ops or dry_run:
            pending_ops = []
            return
        ops = [
            CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=str(lp))
            for rpath, lp in pending_ops
        ]
        _commit_with_retry(
            api,
            repo_id=target_repo,
            operations=ops,
            commit_message=f"Publish train-set split '{split_name}' (+{len(ops)} shards, {total_written:,} rows so far)",
        )
        shards_uploaded += len(ops)
        print(
            f"  [COMMIT] {target_repo} :: {split_name} +{len(ops)} shards "
            f"(uploaded={shards_uploaded}, new_rows={total_written:,})",
            flush=True,
        )
        for _, lp in pending_ops:
            lp.unlink(missing_ok=True)
        pending_ops = []

    for pq_p in pqs:
        stem = pq_p.stem  # e.g., shard_00000 or pairs_0000
        # If any remote shard for this exact volume shard already exists, skip cleanly (100% idempotent Batch 1 -> Batch 2!)
        if skip_existing and any(
            rf.startswith(f"data/{split_name}/{stem}_p") or rf == f"data/{split_name}/{stem}.parquet"
            for rf in existing_remote
        ):
            skipped_remote += 1
            continue

        pf = pq.ParquetFile(pq_p)
        schema_names = set(pf.schema.names)
        is_pair_pq = ("src_sample_id" in schema_names and "src_image_webp" in schema_names)
        part_idx = 0
        cur: List[Dict[str, Any]] = []
        cur_b = 0

        def _write_cur_part() -> None:
            nonlocal part_idx, cur, cur_b
            if not cur:
                return
            fname = f"{stem}_p{part_idx:02d}.parquet"
            fp = sp_out / fname
            tbl_out = build_train_set_arrow_table(cur)
            pq.write_table(tbl_out, fp, compression="zstd", compression_level=3)
            del tbl_out
            cur = []
            cur_b = 0
            part_idx += 1
            pending_ops.append((f"data/{split_name}/{fname}", fp))
            gc.collect()

        for rb in pf.iter_batches(batch_size=250):
            batch_in = rb.to_pylist()
            del rb
            expanded: List[Dict[str, Any]] = []
            for r in batch_in:
                if is_pair_pq:
                    pid = str(r.get("pair_id") or "")
                    base_meta = {
                        "split": str(r.get("split") or "train"),
                        "source": str(r.get("source") or split_name),
                        "source_url": str(r.get("source_url") or ""),
                        "dhash64": str(r.get("dhash64") or ""),
                        "gap_bucket": str(r.get("gap_bucket") or ""),
                        "helper_caption": str(r.get("instruction") or ""),
                    }
                    expanded.append({
                        **base_meta,
                        "sample_id": str(r.get("src_sample_id") or ""),
                        "source_id": f"{pid}-src" if pid else str(r.get("source_id") or ""),
                        "image_webp": r.get("src_image_webp"),
                        "width": int(r.get("src_width") or r.get("width") or 1024),
                        "height": int(r.get("src_height") or r.get("height") or 1024),
                    })
                    expanded.append({
                        **base_meta,
                        "sample_id": str(r.get("dst_sample_id") or ""),
                        "source_id": f"{pid}-dst" if pid else str(r.get("source_id") or ""),
                        "image_webp": r.get("dst_image_webp"),
                        "width": int(r.get("dst_width") or r.get("width") or 1024),
                        "height": int(r.get("dst_height") or r.get("height") or 1024),
                    })
                else:
                    expanded.append(r)
            del batch_in

            for r in expanded:
                sid = str(r.get("sample_id") or "")
                cap_rec = caps.get(sid)
                if cap_rec is None:
                    if not allow_uncaptioned:
                        skipped_uncap += 1
                        continue
                    cap_rec = {
                        "prompt": str(r.get("helper_caption") or ""),
                        "caption": str(r.get("helper_caption") or ""),
                        "scenedoc": "",
                        "wd_tags": "",
                        "pass1_qwen_text": "",
                        "caption_model": "pending_lucia_9b",
                    }
                webp_b = r.get("image_webp")
                if not webp_b:
                    continue
                w = int(r.get("width") or 1024)
                h = int(r.get("height") or 1024)
                rec = {
                    "sample_id": sid,
                    "image": {"bytes": bytes(webp_b), "path": f"{sid}.webp"},
                    "split_name": split_name,
                    "domain_group": spec["domain_group"],
                    "split_partition": str(r.get("split") or "train"),
                    "upstream_repo": spec["upstream_repo"],
                    "source": str(r.get("source") or split_name),
                    "source_id": str(r.get("source_id") or ""),
                    "source_url": str(r.get("source_url") or ""),
                    "license": spec["license"],
                    "license_tier": spec["license_tier"],
                    "prompt": cap_rec["prompt"],
                    "caption": cap_rec["caption"],
                    "scenedoc": cap_rec["scenedoc"],
                    "wd_tags": cap_rec["wd_tags"],
                    "pass1_qwen_text": cap_rec["pass1_qwen_text"],
                    "caption_model": cap_rec["caption_model"],
                    "width": w,
                    "height": h,
                    "aspect_bucket": _aspect_bucket_label(w, h),
                    "dhash64": str(r.get("dhash64") or ""),
                    "gap_bucket": str(r.get("gap_bucket") or ""),
                }
                cur.append(rec)
                cur_b += len(webp_b) + 1200
                total_written += 1
                if cur_b >= max_bytes:
                    _write_cur_part()
            del expanded
        _write_cur_part()
        if len(pending_ops) >= 3:
            _flush_remote_batch()
        del pf
        gc.collect()

    _flush_remote_batch()
    if caption_hub_cache is not None and split_name in caption_hub_cache:
        caption_hub_cache.pop(split_name, None)
    del caps
    gc.collect()
    print(
        f"  [DONE] {target_repo} :: data/{split_name}/ "
        f"(new_rows={total_written:,}, uploaded_shards={shards_uploaded}, skipped_remote={skipped_remote}, skipped_uncap={skipped_uncap:,})",
        flush=True,
    )
    return {
        "split": split_name,
        "status": "published" if not dry_run else "dry_run",
        "new_rows": total_written,
        "uploaded_shards": shards_uploaded,
        "skipped_remote_shards": skipped_remote,
        "skipped_uncap": skipped_uncap,
        "license": spec["license"],
        "upstream_repo": spec["upstream_repo"],
    }


def refresh_train_set_readme_and_ledger(
    *,
    api: HfApi,
    target_repo: str = TARGET_REPO,
    out_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Scan all live splits in `AbstractPhil/lucia-diffusion-train-set` and write README + PROVENANCE_LEDGER.json."""
    api.create_repo(target_repo, repo_type="dataset", exist_ok=True)
    remote = sorted(api.list_repo_files(target_repo, repo_type="dataset"))
    by_split: Dict[str, List[str]] = collections.defaultdict(list)
    for f in remote:
        if f.startswith("data/") and f.endswith(".parquet"):
            parts = f.split("/")
            if len(parts) >= 3:
                by_split[parts[1]].append(f)

    tok = _get_hf_token()
    all_pqs = [(sp, p) for sp in sorted(by_split.keys()) for p in sorted(by_split[sp])]
    rows_by_split: Dict[str, int] = collections.defaultdict(int)
    if all_pqs:
        print(f"[TRAIN-SET] Counting exact rows across {len(all_pqs)} remote shards via HTTP Range footers...", flush=True)
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [(sp, ex.submit(_remote_parquet_num_rows, target_repo, p, tok, out_dir)) for sp, p in all_pqs]
            for sp, fut in futs:
                rows_by_split[sp] += int(fut.result())

    data_files_yaml = []
    ledger_splits = {}
    table_rows = []
    total_rows = 0
    total_shards = 0
    for sp in sorted(by_split.keys()):
        spec = SOURCED_SPLIT_REGISTRY.get(sp, {})
        shs = sorted(by_split[sp])
        sp_rows = int(rows_by_split.get(sp, 0))
        total_rows += sp_rows
        total_shards += len(shs)
        data_files_yaml.append(f"  - split: {sp}\n    path: data/{sp}/*.parquet")
        ledger_splits[sp] = {
            "rows": sp_rows,
            "shards": len(shs),
            "domain_group": spec.get("domain_group", "unknown"),
            "upstream_repo": spec.get("upstream_repo", "unknown"),
            "license": spec.get("license", "CC0-1.0 / Apache-2.0"),
            "license_tier": spec.get("license_tier", "cc0_cdla"),
            "notes": spec.get("notes", ""),
        }
        table_rows.append(
            f"| `{sp}` | {spec.get('domain_group', '—')} | `{spec.get('license', 'CC0-1.0')}` | "
            f"`{spec.get('upstream_repo', '—')}` | {sp_rows:,} | {len(shs)} | {spec.get('notes', '')} |"
        )

    configs_block = ""
    if data_files_yaml:
        configs_block = "configs:\n- config_name: default\n  default: true\n  data_files:\n" + "\n".join(data_files_yaml) + "\n"

    readme = f"""---
license: apache-2.0
task_categories:
- text-to-image
- image-to-text
language:
- en
tags:
- lucia-diffusion
- scenedoc
- cc0
- apache-2.0
- replication-archive
{configs_block}---

# Lucia Diffusion Train Set (`AbstractPhil/lucia-diffusion-train-set`)

**Self-hosted, replication-proof commercial-clean sourced training corpus** for the **Lucia Diffusion** foundation series.

- **Total Published Verified Rows:** **{total_rows:,}** across **{len(by_split)}** named splits (**{total_shards:,}** Parquet shards)
- **Strict Provenance:** 100% `CC0-1.0` / `Apache-2.0` / `BSD-3-Clause` / `CDLA-Permissive-2.0` (zero NC, zero CC-BY, zero unverified scrapes)

Every split in this repository bundles **BOTH the verified image pixels (native HF Dataset Viewer WebP)** **AND its structured Lucia 9B v1.2 SceneDoc, grounded English caption, prompt, and WD14 tags** — strictly audited under our **Apache-2.0 / MIT / CC0-1.0 / BSD-3-Clause** firewall so future training runs and public replications survive upstream link rot or third-party dataset teardowns.

## Companion Flagship Repositories
- **`AbstractPhil/lucia-diffusion-train-set`** *(this repo)*: Self-hosted commercial-clean **sourced** real photography, museum art, procedural 3D, and third-party Apache datasets + Lucia 9B SceneDocs.
- **`AbstractPhil/synth-image`**: All our own SceneDoc-generated, simple-prompt, and SceneDoc-translated Apache-2.0 synthetic T2I splits (`has_source_pixels = False`).
- **`AbstractPhil/synth-edit`**: All our own pure-Apache-2.0 directed edit pairs organized by task split with explicit masking guides.

## Strict Provenance Firewall (Zero NC / Zero CC-BY / Zero Unverified Scrapes)
- **Strictly EXCLUDED:** OmniEdit (LAION-5B/OpenImages/CosXL-NC), Flickr2K, KoalaAI/StockImages-CC0, NHR-Edit, Pexels/Unsplash/Pixabay, `nyuuzyou/publicdomainpictures`, all CC-BY pools (`CommonCatalog`, `OpenImages`, `ABO`, `Fashionpedia`, `DOCCI`), FFHQ, DeepFashion real photos, COCO real pixels, and `megalith_cc0_v2` detected-object crops.
- Every human-containing photo split passes our mandatory **WD-EVA02-v3 + Qwen3.5-9B + Lucia 9B** vision/text safety & Age-23+ firewall; only rows with `rejected is None` are published.

## Live Splits ({len(by_split)} published, {total_rows:,} verified rows)

| Split | Domain | Upstream License | Upstream Source | Rows | Shards | Provenance & Filter Notes |
|---|---|---|---:|---:|---:|---|
{chr(10).join(table_rows) if table_rows else "| *(initializing)* | — | — | — | 0 | 0 | First splits uploading |"}

## Quick Load
```python
from datasets import load_dataset
ds = load_dataset("AbstractPhil/lucia-diffusion-train-set", split="megalith_cc0_v3", streaming=True)
row = next(iter(ds))
print(row["license"], row["upstream_repo"], row["prompt"][:120])
```
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    readme_p = out_dir / "README.md"
    ledger_p = out_dir / "PROVENANCE_LEDGER.json"
    readme_p.write_text(readme, encoding="utf-8")
    ledger_obj = {
        "repo_id": target_repo,
        "wrapper_license": "apache-2.0",
        "total_rows": total_rows,
        "total_shards": total_shards,
        "forbidden_splits_enforced": sorted(FORBIDDEN_TRAIN_SET_SPLITS),
        "published_splits": ledger_splits,
    }
    ledger_p.write_text(json.dumps(ledger_obj, indent=2) + "\n", encoding="utf-8")

    if not dry_run:
        info = _commit_with_retry(
            api,
            repo_id=target_repo,
            operations=[
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_p)),
                CommitOperationAdd(path_in_repo="PROVENANCE_LEDGER.json", path_or_fileobj=str(ledger_p)),
            ],
            commit_message=f"Refresh AbstractPhil/lucia-diffusion-train-set README & provenance ledger ({total_rows:,} rows across {len(by_split)} splits)",
        )
        print(
            f"[REFRESHED] {target_repo} README.md & PROVENANCE_LEDGER.json "
            f"({total_rows:,} rows across {len(by_split)} splits, {total_shards} shards, commit={getattr(info, 'oid', '')})",
            flush=True,
        )
    return ledger_obj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1-dir", default="/workspace/datasets/commercial_highres_v1")
    ap.add_argument("--v2-dir", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--work-dir", default="/tmp/train_set_publish")
    ap.add_argument("--target-repo", default=TARGET_REPO)
    ap.add_argument("--splits", default="", help="Comma-separated splits to publish")
    ap.add_argument("--grandfather-clean-volume", action="store_true", help="Publish all grandfathered clean splits present on /workspace")
    ap.add_argument("--max-shard-mb", type=int, default=240)
    ap.add_argument("--allow-uncaptioned", action="store_true")
    ap.add_argument("--refresh-readme", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tok = _get_hf_token()
    api = HfApi(token=tok or None)
    v1_dir = Path(args.v1_dir)
    v2_dir = Path(args.v2_dir)
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits: List[str] = []
    if args.grandfather_clean_volume:
        splits.extend([
            "pxhere_cc0_v2",
            "pd12m_highres",
            "pd12m_modern_w2",
            "arb_objaverse_cc0_v2",
            "cc0_museum_art_color_v2",
            "flux2_klein_stock_cc0_v2",
            "bw_lineart_apache_v2",
            "sdxl_qwen_phase0",
            "sdxl_qwen_phase0_v2",
            "apply_texture_qwen",
            "qwen_deepfashion_fused",
            "qwen_synth_characters_fused",
        ])
    if args.splits:
        for s in args.splits.split(","):
            s = s.strip()
            if s and s not in splits:
                splits.append(s)

    cap_cache: Dict[str, Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []
    for sp in splits:
        results.append(
            publish_single_split(
                api=api,
                split_name=sp,
                v1_dir=v1_dir,
                v2_dir=v2_dir,
                out_dir=out_dir,
                target_repo=args.target_repo,
                max_shard_mb=args.max_shard_mb,
                allow_uncaptioned=args.allow_uncaptioned,
                dry_run=args.dry_run,
                caption_hub_cache=cap_cache,
                hf_token=tok,
            )
        )

    if args.refresh_readme or (splits and not args.dry_run):
        refresh_train_set_readme_and_ledger(
            api=api, target_repo=args.target_repo, out_dir=out_dir, dry_run=args.dry_run
        )

    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
