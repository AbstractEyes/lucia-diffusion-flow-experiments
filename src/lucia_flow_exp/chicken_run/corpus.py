"""Clean-Room Apache-2.0 (`chicken-run-apache`) Corpus Joiner, 4-GPU Parallel Cache & Mmap Store.

Joins verified `q=95` WebP Parquet shards on RunPod Global Volume `thick_yellow_salamander`
(`/workspace/datasets/commercial_highres_v1/<dataset>/`) 1-to-1 by `sample_id` against Dual-Pass
Lucia 9B v1.2 extractions in `AbstractPhil/qwen-thinking-images` (`extractions/commercial_highres_v1/`).

Hard Invariants:
  1. Pure Apache-2.0 / MIT / CC0-CDLA Base (by default, `allow_cc_by=False`):
     - ONLY `license_tier in {"apache_2_0", "mit", "cc0_cdla"}` and verified pure-Apache datasets
       (`nhr_edit`, `nhr_edit_w2`, `omniedit_3d`, `omniedit_w2`, `pd12m_highres`, `pd12m_modern_w2`,
       `flickr2k_apache`, `apply_texture_qwen`) may enter the manifest.
     - ZERO COCO, ZERO FFHQ, ZERO NC, ZERO CC-BY contamination!
  2. Whole-Piece Dual Conditioning Cached Together (ZERO dormant organs!):
     - Primary text: Lucia `prompt:` / `caption:` penultimate hidden states (`[T, 2048] bf16`, ragged).
     - Structured SceneDoc: parsed 24-role / 5-facet Pentachoron `LuciaSceneDocument` section vectors
       (`sec_embs [S, 2048] bf16`, `sec_roles`, `sec_facets`, `sec_provs`, ragged) extracted from the
       exact same Lucia 2B (`Qwen/Qwen3.5-2B` + `qwen3.5-2b-think-symbolic-image`) pass!
     - 3D Imprint Geometry: `Depth-Anything-V2-Small-hf` (`Apache-2.0`) exact `u_l0`, analytical Level-2
       primitive blobs (`u_l2`, `cm_l2`), AND pixel-aligned edit-mask bounding box (`edit_bbox [4]`)!
  3. Consistent Latent Normalization Across Stages (`256 -> 512 -> 768 -> 1024`):
     - Computes clean empirical FLUX.2 `32-ch` `mean` / `std` once on the pure-Apache corpus (or loads
       saved `latent_stats.json` from an earlier stage so latent scaling never shifts across stages!).
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from PIL import Image, ImageOps

from geofractal.model.unified_flow_dit.lucia_scene import (
    PROVENANCE_TO_ID,
    parse_lucia_document,
    render_with_section_spans,
)
from ..imprint_3d.blob_undertone import extract_undertone_from_real_image
from ..imprint_3d.primitive_blob_fitter import fit_primitive_blobs_from_masks_and_depth

# --------------------------------------------------------------------------- License & Dataset Registry

APACHE_BASE_TIERS: frozenset[str] = frozenset({"apache_2_0", "mit", "cc0_cdla", "bsd_3_clause"})
CC_BY_TIERS: frozenset[str] = frozenset({"apache_2_0", "mit", "cc0_cdla", "bsd_3_clause", "cc_by"})

# Permanently quarantined (2026-12-22 upstream provenance audit):
# - TIGER-Lab/OmniEdit-Filtered-1.2M (HF-badged MIT): source photos from LAION-5B + OpenImages V6
#   (arXiv:2411.07199v2), undisclosed SD specialists, and CosXL-Edit (`cosxl-nc-community` NC) on `style` shards.
# - yangtao9009/Flickr2K (HF-badged Apache-2.0): collected via Flickr API (`EDSR-PyTorch`), Flickr photo licenses.
# - KoalaAI/StockImages-CC0 (HF-badged CC0): zero source URLs or upstream provenance documentation (dropped by Phil).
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

# Legally Apache-2.0 synthetic edit pairs held OUT of T2I pretraining due to counterfactual limb defects;
# reserved strictly for opt-in edit-offset / defect-invariance experiments (`allow_edit_offset_datasets=True`).
EDIT_OFFSET_ONLY_DATASETS: frozenset[str] = frozenset({
    "nhr_edit",
    "nhr_edit_w2",
})

# Matches real OmniEdit / Flickr2K / CosXL photo roots (including Wave 7 `w7a_oe_*`, `w7b_flickr2k_*`,
# and bare `omniedit-task_*` / `flickr2k-*` IDs) while NOT false-positiving on Wave 1-6 text-caption-only synthetic renders
# where the Lucia caption ID is embedded inside `RE_apache_*` / `RE_wave[1-6]*` synthetic IDs.
_QUARANTINED_LINEAGE_RE = re.compile(
    r"(cosxl|tier_a_omniedit|oestyle_|omniedit_unseen|omniedit_tier_a|"
    r"TIGER-Lab/OmniEdit|yangtao9009/Flickr2K|KoalaAI/StockImages|"
    r"^(?:omniedit-task_|flickr2k-)|"
    r"(?:^|[^a-z0-9])w\d+[ab]_(?:oe|omniedit|flickr2k)(?:$|[^a-z0-9])|"
    r"w7base_v2__(?:oe_|omniedit|flickr2k))",
    re.IGNORECASE,
)


def row_has_quarantined_nc_lineage(row: Dict[str, Any]) -> bool:
    """Return True if a row belongs to a quarantined dataset or carries real OmniEdit/Flickr2K/CosXL photo lineage."""
    ds = str(row.get("dataset") or "").strip()
    if ds in QUARANTINED_NON_COMMERCIAL_DATASETS:
        return True
    # Every `mit`-tiered row in the pretrain hub & Wave 7 edit prep is OmniEdit (LAION-5B + OpenImages V6)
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


CORE_V2_WAVE_A_DATASETS: Tuple[str, ...] = (
    "wave7_apache_unseen_bases_v2",
    "wave7_style9_apache_v2",
    "cc0_museum_art_color_v2",
)

CORE_V2_WAVE_B_DATASETS: Tuple[str, ...] = (
    "pxhere_cc0_v2",
    "megalith_cc0_v2",
    "sdxl_qwen_phase0_v2",
    "arb_objaverse_cc0_v2",
    "flux2_klein_stock_cc0_v2",
    "infinigen_3d_v2",
    "bw_lineart_apache_v2",
)

CORE_V2_WAVE_C_DATASETS: Tuple[str, ...] = (
    "z_anime_distill8_v2",
    "z_anime_clear_v2",
    "z_cartoon_saturday_v2",
)

CORE_V2_WAVE_D_TEXT_DATASETS: Tuple[str, ...] = (
    "z_text_scenes_v2",
    "synth_glyph_cards_v2",
)

CORE_V2_WAVE_E_REAL_DATASETS: Tuple[str, ...] = (
    "megalith_cc0_v3",
    "pd12m_wikimedia_modern_cc0",
    "pd12m_inaturalist_cc0",
    "pxhere_cc0_v3",
    "infinigen_3d_v2_clean",
)

APACHE_BASE_DATASETS: Tuple[str, ...] = (
    "qwen_deepfashion_fused",
    "qwen_synth_characters_fused",
    "sdxl_qwen_phase0",
    "pd12m_highres",
    "pd12m_modern_w2",
    "apply_texture_qwen",
    "apache_v11_stilllife",
    "apache_v11_anime_storybook",
    "apache_v11_hands_anatomy",
    "apache_v11_diverse_portraits",
    "relational_edit_v1_apache",
    *CORE_V2_WAVE_A_DATASETS,
    *CORE_V2_WAVE_B_DATASETS,
    *CORE_V2_WAVE_C_DATASETS,
    *CORE_V2_WAVE_D_TEXT_DATASETS,
    *CORE_V2_WAVE_E_REAL_DATASETS,
)

# Import-time quarantine invariants: ZERO OmniEdit/Flickr2K/Koala AND ZERO nhr_edit* in T2I base registry!
assert not (set(APACHE_BASE_DATASETS) & QUARANTINED_NON_COMMERCIAL_DATASETS), (
    "Quarantined datasets must NEVER appear in APACHE_BASE_DATASETS!"
)
assert not (set(APACHE_BASE_DATASETS) & EDIT_OFFSET_ONLY_DATASETS), (
    "Edit-offset-only datasets (nhr_edit*) must NEVER appear in T2I APACHE_BASE_DATASETS!"
)

CC_BY_EXTRA_DATASETS: Tuple[str, ...] = (
    "commoncatalog_sq",
    "commoncatalog_ar",
    "openimages_bbox",
    "abo_objects",
    "fashionpedia_highres",
)

EDIT_PAIR_DATASET_SET: frozenset[str] = frozenset({
    "nhr_edit",
    "nhr_edit_w2",
    "apply_texture_qwen",
})

# Historical integer IDs kept immutable so existing cached mmap shards remain decodable
SOURCE_TO_INT: Dict[str, int] = {
    "nhr_edit": 0,
    "nhr_edit_w2": 1,
    "omniedit_3d": 2,                  # quarantined NC 2026-12-22
    "omniedit_w2": 3,                  # quarantined NC 2026-12-22
    "pd12m_highres": 4,
    "pd12m_modern_w2": 5,
    "flickr2k_apache": 6,              # quarantined NC 2026-12-22
    "apply_texture_qwen": 7,
    "commoncatalog_sq": 8,
    "commoncatalog_ar": 9,
    "openimages_bbox": 10,
    "abo_objects": 11,
    "fashionpedia_highres": 12,
    "omniedit_humans_w3": 13,          # quarantined NC 2026-12-22
    "qwen_deepfashion_fused": 14,
    "qwen_synth_characters_fused": 15,
    "sdxl_qwen_phase0": 16,
    "apache_v11_stilllife": 17,
    "apache_v11_anime_storybook": 18,
    "apache_v11_hands_anatomy": 19,
    "apache_v11_diverse_portraits": 20,
    "relational_edit_v1_apache": 21,
    "wave7_apache_unseen_bases_v2": 22,
    "wave7_style9_apache_v2": 23,
    "cc0_museum_art_color_v2": 24,
    "pxhere_cc0_v2": 25,
    "omniedit_general_v2": 26,         # quarantined NC 2026-12-22
    "megalith_cc0_v2": 27,
    "anime_emi2_cc0_v2": 28,           # quarantined quality 2026-12-21
    "omniedit_style_cartoon_v2": 29,   # quarantined CosXL-Edit NC 2026-12-22
    "sdxl_qwen_phase0_v2": 30,
    "arb_objaverse_cc0_v2": 31,
    "omniedit_style_anime_v2": 32,     # quarantined CosXL-Edit NC 2026-12-22
    "flux2_klein_stock_cc0_v2": 33,
    "koala_stock_cc0_v2": 34,          # dropped unverified source 2026-12-22
    "infinigen_3d_v2": 35,
    "bw_lineart_apache_v2": 36,
    "z_anime_distill8_v2": 37,
    "z_anime_clear_v2": 38,
    "z_cartoon_saturday_v2": 39,
    "z_text_scenes_v2": 40,
    "synth_glyph_cards_v2": 41,
    "megalith_cc0_v3": 42,
    "pd12m_wikimedia_modern_cc0": 43,
    "pd12m_inaturalist_cc0": 44,
    "pxhere_cc0_v3": 45,
    "infinigen_3d_v2_clean": 46,
}
INT_TO_SOURCE: Dict[int, str] = {v: k for k, v in SOURCE_TO_INT.items()}

MAX_CLUSTERS = 6
MAX_SEQ_LEN = 128
MAX_SCENE_SECTIONS = 24
MAX_DOC_TOKENS = 640

_SAFETY_BLOCK_RE = re.compile(
    r"\b(child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"kindergarten|newborn|youth|minor|minors|adolescent|loli|shota|"
    r"nude|naked|lingerie|bikini|underwear|bra|panties|nsfw|erotic|topless|genitals)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- Multi-Stage Resolution Buckets

@dataclass(frozen=True)
class BucketSpec:
    name: str
    width: int   # divisible by 16
    height: int  # divisible by 16
    stage: str   # "256" | "512" | "768" | "1024"
    flow_shift: float

    @property
    def lat_h(self) -> int:
        return self.height // 8

    @property
    def lat_w(self) -> int:
        return self.width // 8

    @property
    def gh(self) -> int:
        return self.height // 16

    @property
    def gw(self) -> int:
        return self.width // 16

    @property
    def aspect(self) -> float:
        return float(self.width) / float(self.height)


BUCKETS_256: Tuple[BucketSpec, ...] = (
    BucketSpec("256x256", 256, 256, "256", 1.5),
    BucketSpec("320x224", 320, 224, "256", 1.5),
    BucketSpec("224x320", 224, 320, "256", 1.5),
    BucketSpec("320x192", 320, 192, "256", 1.5),
    BucketSpec("192x320", 192, 320, "256", 1.5),
)

BUCKETS_512: Tuple[BucketSpec, ...] = (
    BucketSpec("512x512", 512, 512, "512", 2.5),
    BucketSpec("640x448", 640, 448, "512", 2.5),
    BucketSpec("448x640", 448, 640, "512", 2.5),
    BucketSpec("640x384", 640, 384, "512", 2.5),
    BucketSpec("384x640", 384, 640, "512", 2.5),
)

BUCKETS_768: Tuple[BucketSpec, ...] = (
    BucketSpec("768x768", 768, 768, "768", 3.1),
    BucketSpec("896x640", 896, 640, "768", 3.1),
    BucketSpec("640x896", 640, 896, "768", 3.1),
    BucketSpec("960x576", 960, 576, "768", 3.1),
    BucketSpec("576x960", 576, 960, "768", 3.1),
)

BUCKETS_1024: Tuple[BucketSpec, ...] = (
    BucketSpec("1024x1024", 1024, 1024, "1024", 3.5),
    BucketSpec("1152x896", 1152, 896, "1024", 3.5),
    BucketSpec("896x1152", 896, 1152, "1024", 3.5),
    BucketSpec("1280x768", 1280, 768, "1024", 3.5),
    BucketSpec("768x1280", 768, 1280, "1024", 3.5),
)

STAGE_BUCKETS: Dict[str, Tuple[BucketSpec, ...]] = {
    "256": BUCKETS_256,
    "512": BUCKETS_512,
    "768": BUCKETS_768,
    "1024": BUCKETS_1024,
}

ALL_CHICKEN_BUCKETS: Dict[str, BucketSpec] = {
    b.name: b for pool in STAGE_BUCKETS.values() for b in pool
}


def assign_stage_bucket(orig_w: int, orig_h: int, stage: str) -> Optional[BucketSpec]:
    """Assign closest aspect-ratio bucket for `stage` with native-resolution safety gates."""
    if orig_w <= 0 or orig_h <= 0:
        return None
    if stage not in STAGE_BUCKETS:
        raise ValueError(f"Unsupported stage={stage!r}; expected one of {sorted(STAGE_BUCKETS)}")
    min_side = min(orig_w, orig_h)
    if stage == "768" and min_side < 640:
        return None
    if stage == "1024" and min_side < 768:
        return None
    ar = float(orig_w) / float(orig_h)
    return min(STAGE_BUCKETS[stage], key=lambda b: abs(math.log(ar / b.aspect)))


# --------------------------------------------------------------------------- Volume Parquet Indexer & HF Caption Joiner

def _normalize_volume_dirs(volume_dir: Path | str | Sequence[Path | str]) -> List[Path]:
    if isinstance(volume_dir, (str, os.PathLike)):
        parts = [p.strip() for p in str(volume_dir).split(",") if p.strip()]
        return [Path(p) for p in parts]
    return [Path(p) for p in volume_dir]


def index_volume_webp_parquets(
    volume_dir: Path | str | Sequence[Path | str],
    allowed_datasets: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Index packed `commercial_highres_v1` / `commercial_highres_v2` WebP Parquets into `sample_id -> location`."""
    vol_dirs = _normalize_volume_dirs(volume_dir)
    index: Dict[str, Dict[str, Any]] = {}
    for vdir in vol_dirs:
        for ds in allowed_datasets:
            ds_dir = vdir / ds
            if not ds_dir.is_dir():
                continue
            is_edit = ds in EDIT_PAIR_DATASET_SET
            pattern = "pairs_*.parquet" if is_edit else "shard_*.parquet"
            for pq_path in sorted(ds_dir.glob(pattern)):
                pf = pq.ParquetFile(pq_path)
                names = set(pf.schema_arrow.names)
                if is_edit:
                    want = [c for c in ("src_sample_id", "dst_sample_id", "width", "height", "src_width", "src_height", "edit_diff_geometry_json") if c in names]
                else:
                    want = [c for c in ("sample_id", "width", "height") if c in names]
                tbl = pf.read(columns=want)
                n = len(tbl)
                cols = {c: tbl.column(c).to_pylist() for c in want}
                if is_edit:
                    src_ids = cols["src_sample_id"]
                    dst_ids = cols["dst_sample_id"]
                    ws = cols.get("width", [1024] * n)
                    hs = cols.get("height", [1024] * n)
                    sws = cols.get("src_width", ws)
                    shs = cols.get("src_height", hs)
                    ed_js = cols.get("edit_diff_geometry_json", [""] * n)
                    for row_i in range(n):
                        diff_bbox = [0.0, 0.0, 0.0, 0.0]
                        is_loc = False
                        if ed_js[row_i]:
                            try:
                                dg = json.loads(ed_js[row_i])
                                bb = dg.get("diff_bbox_norm")
                                if isinstance(bb, list) and len(bb) == 4 and bool(dg.get("is_localized_edit")):
                                    diff_bbox = [float(v) for v in bb]
                                    is_loc = True
                            except Exception:
                                pass
                        s_sid = str(src_ids[row_i])
                        d_sid = str(dst_ids[row_i])
                        index[s_sid] = {
                            "pq": str(pq_path),
                            "row": row_i,
                            "col": "src_image_webp",
                            "w": int(sws[row_i] or ws[row_i] or 1024),
                            "h": int(shs[row_i] or hs[row_i] or 1024),
                            "dataset": ds,
                            "edit_bbox": diff_bbox if is_loc else [0.0, 0.0, 0.0, 0.0],
                            "is_localized_edit": is_loc,
                        }
                        index[d_sid] = {
                            "pq": str(pq_path),
                            "row": row_i,
                            "col": "dst_image_webp",
                            "w": int(ws[row_i] or 1024),
                            "h": int(hs[row_i] or 1024),
                            "dataset": ds,
                            "edit_bbox": diff_bbox if is_loc else [0.0, 0.0, 0.0, 0.0],
                            "is_localized_edit": is_loc,
                        }
                else:
                    sids = cols["sample_id"]
                    ws = cols.get("width", [1024] * n)
                    hs = cols.get("height", [1024] * n)
                    for row_i in range(n):
                        index[str(sids[row_i])] = {
                            "pq": str(pq_path),
                            "row": row_i,
                            "col": "image_webp",
                            "w": int(ws[row_i] or 1024),
                            "h": int(hs[row_i] or 1024),
                            "dataset": ds,
                            "edit_bbox": [0.0, 0.0, 0.0, 0.0],
                            "is_localized_edit": False,
                        }
    return index


def load_hf_extraction_rows(
    *,
    dataset_repo: str = "AbstractPhil/qwen-thinking-images",
    prefix: str = "extractions/commercial_highres_v1/",
    include_partial_chunks: bool = True,
    hf_token: Optional[str] = None,
    local_jsonl_paths: Optional[Sequence[Path]] = None,
) -> List[Dict[str, Any]]:
    """Download & deduplicate Dual-Pass Lucia 9B v1.2 extraction rows from HF dataset repo (or local JSONLs)."""
    paths: List[Path] = []
    if local_jsonl_paths is not None:
        paths = [Path(p) for p in local_jsonl_paths]
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=hf_token or None)
        files = api.list_repo_files(dataset_repo, repo_type="dataset")
        prefs = [p.strip().strip("/") + "/" for p in str(prefix).split(",") if p.strip()]
        pick: List[str] = []
        for pref in prefs:
            rows_files = sorted(f for f in files if f.startswith(pref) and f.endswith("/rows.jsonl"))
            done_folders = {os.path.dirname(f) for f in rows_files}
            pick.extend(rows_files)
            if include_partial_chunks:
                chunks = sorted(
                    f for f in files
                    if f.startswith(pref)
                    and "/chunks/chunk_" in f
                    and f.endswith(".jsonl")
                    and f.split("/chunks/")[0] not in done_folders
                )
                pick.extend(chunks)
        for rf in pick:
            lp = hf_hub_download(dataset_repo, rf, repo_type="dataset", token=hf_token or None)
            paths.append(Path(lp))

    by_id: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                sid = str(r.get("sample_id") or "")
                if sid:
                    by_id[sid] = r
    return [by_id[k] for k in sorted(by_id.keys())]


def stage_apache_base_manifest(
    *,
    volume_dir: Path | str | Sequence[Path | str],
    out_dir: Path,
    stage: str = "256",
    allow_cc_by: bool = False,
    allow_quarantined_nc: bool = False,
    allow_edit_offset_datasets: bool = False,
    exclude_datasets: Optional[Sequence[str]] = None,
    dataset_repo: str = "AbstractPhil/qwen-thinking-images",
    prefix: str = "extractions/commercial_highres_v1/",
    include_partial_chunks: bool = True,
    hf_token: Optional[str] = None,
    local_jsonl_paths: Optional[Sequence[Path]] = None,
    max_val_eval: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Join volume WebP Parquets with HF Lucia 9B captions and emit clean train/val manifests."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_dirs = _normalize_volume_dirs(volume_dir)

    allowed_tiers = CC_BY_TIERS if allow_cc_by else APACHE_BASE_TIERS
    raw_allowed = (APACHE_BASE_DATASETS + CC_BY_EXTRA_DATASETS) if allow_cc_by else APACHE_BASE_DATASETS
    if allow_edit_offset_datasets:
        raw_allowed = raw_allowed + tuple(sorted(EDIT_OFFSET_ONLY_DATASETS))
    if allow_quarantined_nc:
        raw_allowed = raw_allowed + tuple(sorted(QUARANTINED_NON_COMMERCIAL_DATASETS))
    excl_set = {str(x).strip() for x in (exclude_datasets or ()) if str(x).strip()}
    if not allow_quarantined_nc:
        excl_set = excl_set | set(QUARANTINED_NON_COMMERCIAL_DATASETS)
    if not allow_edit_offset_datasets:
        excl_set = excl_set | set(EDIT_OFFSET_ONLY_DATASETS)
    allowed_datasets = tuple(ds for ds in raw_allowed if ds not in excl_set)
    allowed_ds_set = set(allowed_datasets)

    t0 = time.monotonic()
    vol_index = index_volume_webp_parquets(vol_dirs, allowed_datasets)
    raw_rows = load_hf_extraction_rows(
        dataset_repo=dataset_repo,
        prefix=prefix,
        include_partial_chunks=include_partial_chunks,
        hf_token=hf_token,
        local_jsonl_paths=local_jsonl_paths,
    )
    # Also merge any local <volume_dir>/<dataset>/rows.jsonl sidecars (e.g., v1.1 boosters or Core v2 Wave A/B)
    if local_jsonl_paths is None:
        extra_local = [
            vdir / ds / "rows.jsonl"
            for vdir in vol_dirs
            for ds in allowed_datasets
            if (vdir / ds / "rows.jsonl").is_file()
        ]
        if extra_local:
            by_id: Dict[str, Dict[str, Any]] = {
                str(r.get("sample_id") or ""): r for r in raw_rows if r.get("sample_id")
            }
            for lp in extra_local:
                with lp.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        r = json.loads(s)
                        sid = str(r.get("sample_id") or "")
                        if sid:
                            by_id[sid] = r
            raw_rows = [by_id[k] for k in sorted(by_id.keys())]

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    stats = collections.Counter()
    ds_train_counts = collections.Counter()
    ds_val_counts = collections.Counter()
    bucket_counts = collections.Counter()

    for r in raw_rows:
        if r.get("rejected") is not None:
            stats["skipped_rejected"] += 1
            continue
        tier = str(r.get("license_tier") or "")
        ds = str(r.get("dataset") or "")
        if not allow_quarantined_nc and row_has_quarantined_nc_lineage(r):
            stats["skipped_quarantined_nc_lineage"] += 1
            continue
        if tier not in allowed_tiers or ds not in allowed_ds_set:
            stats["skipped_license_or_dataset"] += 1
            continue
        sid = str(r.get("sample_id") or "")
        loc = vol_index.get(sid)
        if loc is None:
            stats["skipped_not_on_volume"] += 1
            continue
        wordings = r.get("wordings") or {}
        prompt_txt = str(wordings.get("prompt") or "").strip()
        caption_txt = str(wordings.get("caption") or "").strip()
        doc_txt = str(r.get("text") or "").strip()
        if not prompt_txt and not caption_txt:
            stats["skipped_empty_text"] += 1
            continue
        if _SAFETY_BLOCK_RE.search(f"{prompt_txt} {caption_txt}") is not None:
            stats["skipped_safety_gate"] += 1
            continue

        bkt = assign_stage_bucket(loc["w"], loc["h"], stage=stage)
        if bkt is None:
            stats["skipped_res_gate"] += 1
            continue

        # Hard license purity invariant — NEVER allow non-Apache/CC0 or quarantined NC into pure Apache base!
        assert tier in allowed_tiers, f"License violation: {tier!r} on {sid}"
        if not allow_cc_by:
            assert tier != "cc_by", f"CC-BY leaked into pure Apache base on {sid}"
        if not allow_quarantined_nc:
            assert ds not in QUARANTINED_NON_COMMERCIAL_DATASETS, f"Quarantined NC dataset {ds!r} leaked on {sid}"

        rec = {
            "sample_id": sid,
            "dataset": ds,
            "license_tier": tier,
            "split": str(r.get("split") or "train"),
            "bucket": bkt.name,
            "pq": loc["pq"],
            "row": loc["row"],
            "col": loc["col"],
            "orig_w": loc["w"],
            "orig_h": loc["h"],
            "prompt": prompt_txt or caption_txt,
            "caption": caption_txt or prompt_txt,
            "doc_text": doc_txt,
            "edit_bbox": loc["edit_bbox"],
            "is_localized_edit": bool(loc["is_localized_edit"]),
        }
        if rec["split"] == "val":
            val_rows.append(rec)
            ds_val_counts[ds] += 1
        else:
            train_rows.append(rec)
            ds_train_counts[ds] += 1
            bucket_counts[bkt.name] += 1

    # Hard train/val zero-leak check
    tr_ids = {x["sample_id"] for x in train_rows}
    va_ids = {x["sample_id"] for x in val_rows}
    assert not (tr_ids & va_ids), "Train/val sample_id overlap detected!"

    # Deterministic balanced eval subset from held-out val
    rng = random.Random(seed)
    val_eval = list(val_rows)
    rng.shuffle(val_eval)
    val_eval = val_eval[: int(max_val_eval)]

    train_p = out_dir / f"train_manifest_{stage}.json"
    val_p = out_dir / f"val_manifest_{stage}.json"
    eval_p = out_dir / f"eval_manifest_{stage}.json"
    summary = {
        "stage": stage,
        "allow_cc_by": bool(allow_cc_by),
        "allowed_tiers": sorted(allowed_tiers),
        "volume_indexed": len(vol_index),
        "hf_rows_loaded": len(raw_rows),
        "train_joined": len(train_rows),
        "val_joined": len(val_rows),
        "val_eval_selected": len(val_eval),
        "train_by_dataset": dict(sorted(ds_train_counts.items())),
        "val_by_dataset": dict(sorted(ds_val_counts.items())),
        "train_by_bucket": dict(sorted(bucket_counts.items())),
        "skip_counts": dict(stats),
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    train_p.write_text(json.dumps(train_rows, ensure_ascii=False), encoding="utf-8")
    val_p.write_text(json.dumps(val_rows, ensure_ascii=False), encoding="utf-8")
    eval_p.write_text(json.dumps(val_eval, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"manifest_summary_{stage}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- Fast Parquet WebP Reader

class _ParquetImageReader:
    """Caches all requested image columns for the currently-open Parquet file to avoid FUSE thrashing."""

    def __init__(self) -> None:
        self._cache_path: Optional[str] = None
        self._cols: Dict[str, List[bytes]] = {}

    def read_bytes(self, pq_path: str, row_idx: int, col: str) -> bytes:
        if self._cache_path != pq_path:
            self._cols.clear()
            self._cache_path = pq_path
        col_data = self._cols.get(col)
        if col_data is None:
            tbl = pq.read_table(pq_path, columns=[col])
            col_data = tbl.column(col).to_pylist()
            self._cols[col] = col_data
        return col_data[row_idx]

    @staticmethod
    def decode_rgb_bytes(raw_b: bytes, target_w: int, target_h: int) -> Image.Image:
        with Image.open(io.BytesIO(raw_b)) as im:
            rgb = im.convert("RGB")
            if rgb.size != (target_w, target_h):
                rgb = ImageOps.fit(rgb, (target_w, target_h), method=Image.LANCZOS)
            return rgb

    def read_rgb(self, pq_path: str, row_idx: int, col: str, target_w: int, target_h: int) -> Image.Image:
        return self.decode_rgb_bytes(self.read_bytes(pq_path, row_idx, col), target_w, target_h)

    def close(self) -> None:
        self._cache_path = None
        self._cols.clear()


# --------------------------------------------------------------------------- 4-GPU Parallel Sharded Pre-Cache

def _expand_32_to_128(v32: torch.Tensor) -> torch.Tensor:
    return v32.float().view(32, 1, 1).expand(32, 2, 2).reshape(128).contiguous()


def _normalize_flux2_latents(z: torch.Tensor, mean_32: torch.Tensor, std_32: torch.Tensor) -> torch.Tensor:
    m = mean_32.to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    s = std_32.to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1).clamp_min(1e-4)
    return (z - m) / s


def _bbox_for_fit_crop(orig_w: int, orig_h: int, dst_w: int, dst_h: int, bbox: Sequence[float]) -> List[float]:
    """Adjust normalized `[x0, y0, x1, y1]` for center-crop `ImageOps.fit`."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 <= x0 or y1 <= y0:
        return [0.0, 0.0, 0.0, 0.0]
    ar_src = float(orig_w) / max(float(orig_h), 1.0)
    ar_dst = float(dst_w) / max(float(dst_h), 1.0)
    if ar_src > ar_dst:
        # Left/right cropped
        keep = ar_dst / ar_src
        pad = 0.5 * (1.0 - keep)
        nx0 = max(0.0, min(1.0, (x0 - pad) / max(keep, 1e-6)))
        nx1 = max(0.0, min(1.0, (x1 - pad) / max(keep, 1e-6)))
        ny0, ny1 = y0, y1
    else:
        keep = ar_src / ar_dst
        pad = 0.5 * (1.0 - keep)
        ny0 = max(0.0, min(1.0, (y0 - pad) / max(keep, 1e-6)))
        ny1 = max(0.0, min(1.0, (y1 - pad) / max(keep, 1e-6)))
        nx0, nx1 = x0, x1
    if nx1 - nx0 < 0.02 or ny1 - ny0 < 0.02:
        return [0.0, 0.0, 0.0, 0.0]
    return [nx0, ny0, nx1, ny1]


@torch.no_grad()
def cache_apache_corpus_ddp(
    manifest_rows: Sequence[Dict[str, Any]],
    *,
    cache_root: Path,
    stage: str,
    rank: int,
    world_size: int,
    device: torch.device,
    latent_stats_path: Optional[Path] = None,
    seed: int = 42,
    max_rows_per_part: int = 4096,
    cpu_workers: int = 8,
) -> Tuple[Path, torch.Tensor, torch.Tensor]:
    """Multi-GPU parallel chunked pre-cache of FLUX.2 latents + Depth-Anything-V2-Small + Lucia 2B (Text + SceneDoc)."""
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import (
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForDepthEstimation,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    t0 = time.monotonic()
    cache_root = Path(cache_root)
    shards_dir = cache_root / f"shards_{stage}"
    shards_dir.mkdir(parents=True, exist_ok=True)
    stats_file = Path(latent_stats_path) if latent_stats_path else (cache_root / "latent_stats_apache.json")
    done_marker = shards_dir / f".rank{rank}_done.json"

    # Sort by (pq, col, row) and slice CONTIGUOUS blocks per rank so each GPU reads each Parquet AT MOST ONCE!
    by_bucket_all: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in manifest_rows:
        by_bucket_all[r["bucket"]].append(r)

    chunk_cap = max(256, int(max_rows_per_part))
    # Build deterministic list of (bname, chunk_idx, items_chunk, out_part_path)
    # Honor legacy monolithic `part_r{rank}.pt` so existing cached stages never re-run unnecessarily!
    my_chunks: List[Tuple[str, int, List[Dict[str, Any]], Path]] = []
    total_mine = 0
    for bname in sorted(by_bucket_all.keys()):
        rows_b = sorted(by_bucket_all[bname], key=lambda x: (x["pq"], x["col"], x["row"]))
        nb = len(rows_b)
        c0 = (nb * rank) // max(world_size, 1)
        c1 = (nb * (rank + 1)) // max(world_size, 1)
        sub = rows_b[c0:c1]
        if not sub:
            continue
        total_mine += len(sub)
        bdir = shards_dir / bname
        if (bdir / f"part_r{rank}.pt").is_file():
            continue
        for ci, start in enumerate(range(0, len(sub), chunk_cap)):
            part_p = bdir / f"part_r{rank}_c{ci:03d}.pt"
            if not part_p.is_file():
                my_chunks.append((bname, ci, sub[start : start + chunk_cap], part_p))

    local_need_work = bool(my_chunks) or (not stats_file.is_file()) or (not (shards_dir / "uncond.pt").is_file())
    if dist.is_initialized():
        nw_t = torch.tensor([1 if local_need_work else 0], device=device, dtype=torch.int32)
        dist.all_reduce(nw_t, op=dist.ReduceOp.MAX)
        any_need_work = bool(nw_t.item() > 0)
    else:
        any_need_work = local_need_work

    if not any_need_work:
        st_j = json.loads(stats_file.read_text(encoding="utf-8"))
        m32 = torch.tensor(st_j["mean_32"], dtype=torch.float32)
        s32 = torch.tensor(st_j["std_32"], dtype=torch.float32)
        if dist.is_initialized():
            dist.barrier()
        return shards_dir, m32, s32

    # Pre-fetch the 3 Apache-2.0 teachers ONCE on rank 0
    if rank == 0:
        print(f"[CACHE r0] Pre-fetching Apache-2.0 teachers (FLUX.2 VAE, Depth-Anything-V2-Small, Lucia 2B)...", flush=True)
        _v = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32)
        del _v
        _dp = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        _dm = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        del _dp, _dm
        _t = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
        try:
            _b = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        except Exception:
            _b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", torch_dtype=torch.bfloat16)
        _b = PeftModel.from_pretrained(_b, "AbstractPhil/qwen3.5-2b-think-symbolic-image")
        del _b, _t
        gc.collect()
    if dist.is_initialized():
        dist.barrier()

    reader = _ParquetImageReader()
    tmp_dir = cache_root / f"tmp_{stage}_r{rank}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(int(cpu_workers), os.cpu_count() or 4))

    # -----------------------------------------------------------------
    # PASS 1+2 FUSED (Chunked <= 4096 rows/part): FLUX.2 VAE + Depth-Anything-V2-Small
    # Reads every WebP Parquet from network FUSE AT MOST ONCE, caps host RAM at ~10 GiB!
    # -----------------------------------------------------------------
    vae = AutoencoderKLFlux2.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32
    ).to(device).eval()
    vae.requires_grad_(False)

    # Compute pure-Apache empirical mean/std in PARALLEL across ALL GPUs if not yet saved
    if not stats_file.is_file():
        ts = time.monotonic()
        rng_st = random.Random(seed)
        sample_pool = list(manifest_rows)
        rng_st.shuffle(sample_pool)
        sample_pool = sorted(
            sample_pool[: min(2048, len(sample_pool))],
            key=lambda x: (x["pq"], x["col"], x["row"]),
        )
        ns = len(sample_pool)
        s0 = (ns * rank) // max(world_size, 1)
        s1 = (ns * (rank + 1)) // max(world_size, 1)
        my_pool = sample_pool[s0:s1]
        sum_c = torch.zeros(32, dtype=torch.float64, device=device)
        sq_c = torch.zeros(32, dtype=torch.float64, device=device)
        cnt_t = torch.zeros(1, dtype=torch.float64, device=device)
        for i in range(0, len(my_pool), 32):
            ch = my_pool[i : i + 32]
            pils = [reader.read_rgb(it["pq"], it["row"], it["col"], 256, 256) for it in ch]
            arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in pils], axis=0)
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
            z = vae.encode(x).latent_dist.mean.double()  # [B, 32, 32, 32]
            sum_c += z.sum(dim=(0, 2, 3))
            sq_c += (z * z).sum(dim=(0, 2, 3))
            cnt_t += float(z.shape[0] * z.shape[2] * z.shape[3])
        if dist.is_initialized():
            dist.all_reduce(sum_c, op=dist.ReduceOp.SUM)
            dist.all_reduce(sq_c, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        if rank == 0:
            cnt_px = max(float(cnt_t.item()), 1.0)
            mean_32 = (sum_c.cpu() / cnt_px).float()
            var_32 = (sq_c.cpu() / cnt_px - mean_32.double().pow(2)).clamp_min(1e-6)
            std_32 = var_32.sqrt().float()
            stats_file.parent.mkdir(parents=True, exist_ok=True)
            stats_file.write_text(
                json.dumps({
                    "source": "pure_apache_base_empirical",
                    "n_images": len(sample_pool),
                    "mean_32": [round(float(x), 6) for x in mean_32.tolist()],
                    "std_32": [round(float(x), 6) for x in std_32.tolist()],
                }, indent=2),
                encoding="utf-8",
            )
            print(
                f"[CACHE r0] Saved empirical Apache FLUX.2 latent stats ({len(sample_pool)} imgs across {world_size} GPUs in {time.monotonic()-ts:.1f}s) -> {stats_file}",
                flush=True,
            )
        if dist.is_initialized():
            dist.barrier()

    st_j = json.loads(stats_file.read_text(encoding="utf-8"))
    mean_32 = torch.tensor(st_j["mean_32"], dtype=torch.float32)
    std_32 = torch.tensor(st_j["std_32"], dtype=torch.float32)

    da_id = "depth-anything/Depth-Anything-V2-Small-hf"
    da_proc = AutoImageProcessor.from_pretrained(da_id)
    da_mod = AutoModelForDepthEstimation.from_pretrained(da_id).to(device).eval()
    da_mod.requires_grad_(False)

    fused_bs_map = {"256": 64, "512": 32, "768": 16, "1024": 12}
    fused_bs = fused_bs_map[stage]

    def _fit_l2_worker(args_tuple: Tuple[np.ndarray, int, int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        d_np, lat_h_, lat_w_, seed_i = args_tuple
        bu2, _ = fit_primitive_blobs_from_masks_and_depth(
            d_np, None,
            out_h=lat_h_, out_w=lat_w_, patch_size=2,
            max_instances=MAX_CLUSTERS, shape_policy="random", seed=seed_i,
        )
        return (
            bu2.undertone.to(dtype=torch.float16, device="cpu"),
            bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"),
        )

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for bname, ci, items, _part_p in my_chunks:
            tag = f"{bname}_c{ci:03d}"
            lat_tmp = tmp_dir / f"{tag}_lat.pt"
            geo_tmp = tmp_dir / f"{tag}_geo.pt"
            if lat_tmp.is_file() and geo_tmp.is_file():
                continue
            spec = ALL_CHICKEN_BUCKETS[bname]
            N = len(items)
            lats = torch.empty((N, 32, spec.lat_h, spec.lat_w), dtype=torch.float16)
            u_l0 = torch.empty((N, 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
            u_l2 = torch.empty((N, 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
            cm_l0 = torch.empty((N, spec.gh, spec.gw), dtype=torch.uint8)
            cm_l2 = torch.empty((N, spec.gh, spec.gw), dtype=torch.uint8)
            edit_bb = torch.zeros((N, 4), dtype=torch.float32)
            tb = time.monotonic()
            next_log = 512

            for i in range(0, N, fused_bs):
                ch = items[i : i + fused_bs]
                raw_bytes = [reader.read_bytes(it["pq"], it["row"], it["col"]) for it in ch]
                pils = list(pool.map(lambda rb: _ParquetImageReader.decode_rgb_bytes(rb, spec.width, spec.height), raw_bytes))

                # 1) FLUX.2 VAE fp32 encode
                arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in pils], axis=0)
                x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
                z = _normalize_flux2_latents(vae.encode(x).latent_dist.mean, mean_32, std_32)
                lats[i : i + len(ch)].copy_(z.to(dtype=torch.float16, device="cpu"))

                # 2) Depth-Anything-V2-Small bf16 -> GPU L0 + multi-threaded CPU L2 + matched cm_l0 / cm_l2
                inp = da_proc(images=pils, return_tensors="pt").to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = da_mod(**inp).predicted_depth
                d_r = torch.nn.functional.interpolate(
                    pred.float().unsqueeze(1), size=(spec.lat_h, spec.lat_w), mode="bilinear", align_corners=False
                )[:, 0]
                flat = d_r.reshape(d_r.shape[0], -1)
                lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
                hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
                d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)
                d_norm_cpu = d_norm.cpu().numpy()

                # Dispatch CPU L2 fitting in parallel while GPU computes exact L0 undertones!
                l2_jobs = [
                    (d_norm_cpu[bi], spec.lat_h, spec.lat_w, seed + rank * 100000 + ci * chunk_cap + i + bi)
                    for bi in range(len(ch))
                ]
                l2_fut = [pool.submit(_fit_l2_worker, job) for job in l2_jobs]

                for bi, it in enumerate(ch):
                    gi = i + bi
                    bu0 = extract_undertone_from_real_image(d_norm[bi], out_h=spec.lat_h, out_w=spec.lat_w, patch_size=2)
                    u_l0[gi].copy_(bu0.undertone.to(dtype=torch.float16, device="cpu"))
                    cm_l0[gi].copy_(bu0.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"))
                    if it.get("is_localized_edit"):
                        adj = _bbox_for_fit_crop(it["orig_w"], it["orig_h"], spec.width, spec.height, it["edit_bbox"])
                        edit_bb[gi] = torch.tensor(adj, dtype=torch.float32)

                for bi, fut in enumerate(l2_fut):
                    gi = i + bi
                    u2_h, cm2_u8 = fut.result()
                    u_l2[gi].copy_(u2_h)
                    cm_l2[gi].copy_(cm2_u8)

                done_n = i + len(ch)
                if rank == 0 and done_n >= next_log and done_n < N:
                    rate = done_n / max(time.monotonic() - tb, 1e-3)
                    print(f"[CACHE r0 PASS1+2 VAE+3D] {tag}: {done_n:,}/{N:,} ({rate:.1f} img/s)", flush=True)
                    next_log += 512

            torch.save(lats, lat_tmp)
            torch.save({"u_l0": u_l0, "u_l2": u_l2, "cm_l0": cm_l0, "cm_l2": cm_l2, "edit_bbox": edit_bb}, geo_tmp)
            del lats, u_l0, u_l2, cm_l0, cm_l2, edit_bb
            if rank == 0:
                print(f"[CACHE r0 PASS1+2 VAE+3D] {tag}: {N:,} rows done in {time.monotonic()-tb:.1f}s", flush=True)

    reader.close()
    del vae, da_mod, da_proc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # PASS 3: Lucia 2B (Apache-2.0) -> Primary Text + Structured 5-Facet SceneDoc Sections
    # Finalizes & unlinks each 4096-row chunk immediately to bound disk & RAM!
    # -----------------------------------------------------------------
    base_id = "Qwen/Qwen3.5-2B"
    lora_id = "AbstractPhil/qwen3.5-2b-think-symbolic-image"
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        base_m = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    except Exception:
        base_m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    base_m = PeftModel.from_pretrained(base_m, lora_id).merge_and_unload()
    inner = getattr(base_m, "model", base_m)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    if rank == 0 and not (shards_dir / "uncond.pt").is_file():
        enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids_u = enc_u["input_ids"].to(device)
        am_u = enc_u["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            hu = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        mu = am_u.bool()
        hu = (hu * mu.unsqueeze(-1).to(hu.dtype)).cpu()
        torch.save({"uncond_emb": hu, "uncond_mask": mu.cpu()}, shards_dir / "uncond.pt")

    def _encode_primary_ragged(texts: Sequence[str], batch_size: int = 96) -> Tuple[torch.Tensor, torch.Tensor]:
        n_t = len(texts)
        if n_t == 0:
            return torch.empty((0, 2048), dtype=torch.bfloat16), torch.zeros((1,), dtype=torch.int64)
        # Length-sort for minimal pad waste on GPU, then scatter back to original row order!
        order = sorted(range(n_t), key=lambda idx: len(texts[idx] or ""))
        out_rows: List[Optional[torch.Tensor]] = [None] * n_t
        for st in range(0, n_t, batch_size):
            idxs = order[st : st + batch_size]
            sub = [texts[idx] if (texts[idx] and texts[idx].strip()) else " " for idx in idxs]
            enc = tok(sub, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            empty = am.sum(dim=1) == 0
            if bool(empty.any()):
                am[empty, 0] = 1
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
            h_cpu = h.cpu()
            am_cpu = am.bool().cpu()
            for bi, orig_idx in enumerate(idxs):
                vlen = max(1, int(am_cpu[bi].sum().item()))
                out_rows[orig_idx] = h_cpu[bi, :vlen].contiguous()
        c_chunks = [t for t in out_rows if t is not None]
        offsets = [0]
        tot = 0
        for t in c_chunks:
            tot += int(t.shape[0])
            offsets.append(tot)
        return torch.cat(c_chunks, dim=0), torch.tensor(offsets, dtype=torch.int64)

    def _encode_scenedoc_ragged(doc_texts: Sequence[str], batch_size: int = 64) -> Dict[str, torch.Tensor]:
        """Extract compact ragged section embeddings + role/facet/provenance IDs (length-sorted for 2.5x speedup)."""
        rendered: List[str] = []
        span_lists: List[List[Tuple[Any, int, int]]] = []
        for raw_doc in doc_texts:
            if raw_doc and raw_doc.strip():
                doc = parse_lucia_document(raw_doc, depth="deep")
                rtxt, spans = render_with_section_spans(doc, include_unknown=False, exclude_wordings=("caption",))
                rendered.append(rtxt if rtxt.strip() else "see: scene")
                span_lists.append(spans[:MAX_SCENE_SECTIONS])
            else:
                rendered.append("see: scene")
                span_lists.append([])

        n_d = len(rendered)
        order = sorted(range(n_d), key=lambda idx: len(rendered[idx]))
        per_row: List[List[Tuple[torch.Tensor, int, int, int]]] = [[] for _ in range(n_d)]

        for s0 in range(0, n_d, batch_size):
            idxs = order[s0 : s0 + batch_size]
            enc = tok(
                [rendered[idx] for idx in idxs],
                padding=True,
                truncation=True,
                max_length=MAX_DOC_TOKENS,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offs_batch = enc.pop("offset_mapping")
            ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            with torch.autocast("cuda", enabled=False):
                h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].float().cpu()
            am_cpu = am.bool().cpu()

            for bi, orig_idx in enumerate(idxs):
                offs = offs_batch[bi].tolist()
                vlen = int(am_cpu[bi].sum().item())
                row_items: List[Tuple[torch.Tensor, int, int, int]] = []
                for sec, c0, c1 in span_lists[orig_idx]:
                    if sec.provenance == "unknown":
                        continue
                    t_idxs = [ti for ti in range(vlen) if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c0) and (offs[ti][0] < c1)]
                    if not t_idxs:
                        continue
                    sp_h = h[bi, t_idxs]
                    vec = (0.5 * sp_h.mean(dim=0) + 0.5 * sp_h[-1]).to(torch.bfloat16)
                    row_items.append((vec, int(sec.role_id), int(sec.facet_id), int(sec.provenance_id)))
                per_row[orig_idx] = row_items

        sec_embs: List[torch.Tensor] = []
        sec_roles: List[int] = []
        sec_facets: List[int] = []
        sec_provs: List[int] = []
        offsets = [0]
        tot = 0
        for row_items in per_row:
            for vec, rid, fid, pid in row_items:
                sec_embs.append(vec)
                sec_roles.append(rid)
                sec_facets.append(fid)
                sec_provs.append(pid)
                tot += 1
            offsets.append(tot)

        e_t = torch.stack(sec_embs, dim=0) if sec_embs else torch.empty((0, 2048), dtype=torch.bfloat16)
        return {
            "sec_embs": e_t,
            "sec_roles": torch.tensor(sec_roles, dtype=torch.uint8),
            "sec_facets": torch.tensor(sec_facets, dtype=torch.uint8),
            "sec_provs": torch.tensor(sec_provs, dtype=torch.uint8),
            "sec_offsets": torch.tensor(offsets, dtype=torch.int64),
        }

    rng_txt = random.Random(seed + rank * 131)
    for bname, ci, items, part_p in my_chunks:
        tb = time.monotonic()
        tag = f"{bname}_c{ci:03d}"
        # 75% rich Lucia `prompt:`, 25% fluent `caption:` for plain-English generalization
        primary_texts = [
            it["prompt"] if (rng_txt.random() < 0.75 or not it.get("caption")) else it["caption"]
            for it in items
        ]
        nat_c, nat_off = _encode_primary_ragged(primary_texts)
        sd_dict = _encode_scenedoc_ragged([it.get("doc_text") or "" for it in items])

        lat_tmp = tmp_dir / f"{tag}_lat.pt"
        geo_tmp = tmp_dir / f"{tag}_geo.pt"
        lats = torch.load(lat_tmp, map_location="cpu", weights_only=True)
        geo = torch.load(geo_tmp, map_location="cpu", weights_only=True)
        src_ids = torch.tensor([SOURCE_TO_INT[it["dataset"]] for it in items], dtype=torch.int32)

        part_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "latents": lats,
            "u_l0": geo["u_l0"],
            "u_l2": geo["u_l2"],
            "cm_l0": geo["cm_l0"],
            "cm_l2": geo["cm_l2"],
            "edit_bbox": geo["edit_bbox"],
            "nat_cond": nat_c,
            "nat_offsets": nat_off,
            "sec_embs": sd_dict["sec_embs"],
            "sec_roles": sd_dict["sec_roles"],
            "sec_facets": sd_dict["sec_facets"],
            "sec_provs": sd_dict["sec_provs"],
            "sec_offsets": sd_dict["sec_offsets"],
            "source_id": src_ids,
        }, part_p)

        for fp in (lat_tmp, geo_tmp):
            try:
                fp.unlink()
            except OSError:
                pass
        del lats, geo, nat_c, sd_dict
        gc.collect()
        if rank == 0:
            print(f"[CACHE r0 PASS3 TEXT+SCENEDOC] {tag}: {len(items):,} rows finalized -> {part_p.name} in {time.monotonic()-tb:.1f}s", flush=True)

    del lm, base_m, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    done_marker.write_text(json.dumps({"rank": rank, "total": total_mine, "wall_sec": round(time.monotonic() - t0, 1)}), encoding="utf-8")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print(f"[CACHE STAGE {stage} ALL {world_size} RANKS DONE in {time.monotonic() - t0:.1f}s] -> {shards_dir}", flush=True)
    return shards_dir, mean_32, std_32


# --------------------------------------------------------------------------- Zero-Copy Apache Mmap Bucket Store

class ApacheMmapBucketStore:
    """Zero-copy `mmap=True` multi-shard bucket loader with Primary Text + Lucia 5-Facet SceneDoc + 3D + Edit-BBox."""

    def __init__(self, shards_dir: Path) -> None:
        self.shards_dir = Path(shards_dir)
        u = torch.load(self.shards_dir / "uncond.pt", map_location="cpu", weights_only=True)
        self.uncond_emb: torch.Tensor = u["uncond_emb"]     # [1, L, 2048] bf16
        self.uncond_mask: torch.Tensor = u["uncond_mask"]   # [1, L] bool

        self.buckets: Dict[str, List[Dict[str, torch.Tensor]]] = {}
        self.index_by_bucket_source: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
        self.bucket_totals: Dict[str, int] = {}

        for bname in sorted(ALL_CHICKEN_BUCKETS.keys()):
            bdir = self.shards_dir / bname
            if not bdir.is_dir():
                continue
            parts = sorted(bdir.glob("part_r*.pt"))
            if not parts:
                continue
            shards = []
            tot = 0
            for s_idx, fp in enumerate(parts):
                d = torch.load(fp, map_location="cpu", mmap=True, weights_only=True)
                shards.append(d)
                src_ids = d["source_id"].tolist()
                for loc_i, sid_int in enumerate(src_ids):
                    sname = INT_TO_SOURCE[int(sid_int)]
                    self.index_by_bucket_source[(bname, sname)].append((s_idx, loc_i))
                tot += len(src_ids)
            if tot > 0:
                self.buckets[bname] = shards
                self.bucket_totals[bname] = tot

    @property
    def total_samples(self) -> int:
        return sum(self.bucket_totals.values())

    def available_source_buckets(self, source_name: str) -> List[Tuple[str, int]]:
        out = []
        for (bname, sname), idx_list in sorted(self.index_by_bucket_source.items()):
            if sname == source_name and len(idx_list) > 0:
                out.append((bname, len(idx_list)))
        return out

    def sample_batch(
        self,
        bucket_name: str,
        source_name: str,
        batch_size: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        pool = self.index_by_bucket_source[(bucket_name, source_name)]
        shards = self.buckets[bucket_name]
        spec = ALL_CHICKEN_BUCKETS[bucket_name]

        chosen = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
        lats = torch.stack([shards[si]["latents"][li] for si, li in chosen], dim=0).float()
        u_l0 = torch.stack([shards[si]["u_l0"][li] for si, li in chosen], dim=0).float()
        u_l2 = torch.stack([shards[si]["u_l2"][li] for si, li in chosen], dim=0).float()
        cm_l2 = torch.stack([shards[si]["cm_l2"][li] for si, li in chosen], dim=0).long()
        cm_l0 = torch.stack(
            [shards[si]["cm_l0"][li] if "cm_l0" in shards[si] else shards[si]["cm_l2"][li] for si, li in chosen],
            dim=0,
        ).long()
        edit_bb = torch.stack([shards[si]["edit_bbox"][li] for si, li in chosen], dim=0).float()

        # Reconstruct padded primary text tokens [B, pad_l, 2048]
        c_rows = []
        max_l = 1
        for si, li in chosen:
            sh = shards[si]
            a0 = int(sh["nat_offsets"][li].item())
            a1 = int(sh["nat_offsets"][li + 1].item())
            cr = sh["nat_cond"][a0:a1]
            c_rows.append(cr)
            if cr.shape[0] > max_l:
                max_l = int(cr.shape[0])
        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((batch_size, pad_l, 2048), dtype=torch.bfloat16)
        cmask = torch.zeros((batch_size, pad_l), dtype=torch.bool)
        for bi, cr in enumerate(c_rows):
            L_i = min(pad_l, int(cr.shape[0]))
            if L_i > 0:
                cond[bi, :L_i].copy_(cr[:L_i])
                cmask[bi, :L_i] = True

        # Reconstruct padded Lucia SceneDoc sections [B, pad_s, 2048]
        s_rows = []
        max_s = 1
        for si, li in chosen:
            sh = shards[si]
            s0 = int(sh["sec_offsets"][li].item())
            s1 = int(sh["sec_offsets"][li + 1].item())
            s_rows.append((
                sh["sec_embs"][s0:s1],
                sh["sec_roles"][s0:s1],
                sh["sec_facets"][s0:s1],
                sh["sec_provs"][s0:s1],
            ))
            if (s1 - s0) > max_s:
                max_s = s1 - s0
        pad_s = min(MAX_SCENE_SECTIONS, max(1, max_s))
        sec_embs = torch.zeros((batch_size, pad_s, 2048), dtype=torch.bfloat16)
        sec_roles = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_facets = torch.zeros((batch_size, pad_s), dtype=torch.long)
        sec_provs = torch.full((batch_size, pad_s), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        sec_valid = torch.zeros((batch_size, pad_s), dtype=torch.bool)
        for bi, (se, sr, sf, sp) in enumerate(s_rows):
            S_i = min(pad_s, int(se.shape[0]))
            if S_i > 0:
                sec_embs[bi, :S_i].copy_(se[:S_i])
                sec_roles[bi, :S_i].copy_(sr[:S_i].long())
                sec_facets[bi, :S_i].copy_(sf[:S_i].long())
                sec_provs[bi, :S_i].copy_(sp[:S_i].long())
                sec_valid[bi, :S_i] = True

        return {
            "spec": spec,
            "latents": lats,
            "u_l0": u_l0,
            "u_l2": u_l2,
            "cm_l0": cm_l0,
            "cm_l2": cm_l2,
            "edit_bbox": edit_bb,
            "cond": cond,
            "cmask": cmask,
            "sec_embs": sec_embs,
            "sec_roles": sec_roles,
            "sec_facets": sec_facets,
            "sec_provs": sec_provs,
            "sec_valid": sec_valid,
        }
