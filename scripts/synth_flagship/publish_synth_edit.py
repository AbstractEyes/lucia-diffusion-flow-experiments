#!/usr/bin/env python3
"""Curate & publish `AbstractPhil/synth-edit` (SynthEdit — Flagship Pure-Apache-2.0 Synthetic Edit Dataset).

Grandfathers all verified pure-Apache-2.0 synthetic edit pairs (Waves 1-9+ from
`AbstractPhil/qwen-image-edit-extractions-prep` plus any newly synthesized targeted task batches)
under one clean Hugging Face dataset banner:

  - Hard NC provenance firewall (`row_has_quarantined_nc_lineage`): ZERO OmniEdit real photos,
    ZERO Flickr2K real photos, ZERO CosXL-Edit outputs, ZERO KoalaAI images.
  - Separated into 16 native HF-Viewer atomic task splits (`camera_angle`, `optics_shift`,
    `style_medium`, `style_material`, `style_grooming`, `spatial_remove`, `spatial_add`,
    `spatial_swap`, `mobility_3d`, `hand_repair`, `face_swap`, `object_align`, `occlusion_flip`,
    `grounding_physics`, `horizon_align`, `text_edit`) with embedded WebP `src_image` & `dst_image`,
    paired bidirectional `reverse_instruction` (zero 2x image bloat!), and explicit per-task
    masking specifications (`masking_strategy`, `mask_source`, `mask_dilation_frac`, `feather_px`,
    `loss_weight_inside`, `loss_weight_outside`, `bg_stability_target_l1`, `suggested_masking_process`).
  - Plus a `directed_graph` HF config (`cross_facet_camera`, `cross_facet_general`, `all_directed_pairs`,
    `scenes`) for O(k^2) multi-facet compositional edit graphs without duplicating pixel bytes.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_THIS_DIR), str(_SCRIPTS_DIR), str(_ROOT_DIR / "src"), "/home/antigravity/AbstractEyes/geofractal/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lucia_flow_exp.chicken_run.corpus import row_has_quarantined_nc_lineage
from synth_flagship.taxonomy import (
    MASKING_SPECS_BY_SPLIT,
    SYNTH_EDIT_SPLIT_ORDER,
    route_synth_edit_split,
)

TARGET_REPO = "AbstractPhil/synth-edit"
PREP_REPO = "AbstractPhil/qwen-image-edit-extractions-prep"
ATOMIC_SPLITS: Tuple[str, ...] = tuple(s for s in SYNTH_EDIT_SPLIT_ORDER if not s.startswith("cross_facet_"))


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        return tok
    for p in ("/home/antigravity/.cache/huggingface/token", "/home/antigravity/.huggingface/token"):
        if os.path.isfile(p):
            return Path(p).read_text(encoding="utf-8").strip()
    return ""


def _infer_generator_models(row: Dict[str, Any], base_origin_type: str) -> str:
    pid = str(row.get("pair_id") or "").lower()
    is_cam = bool(row.get("is_camera_orbit", False))
    edit_m = "Qwen/Qwen-Image-Edit-2511 + lightx2v/Qwen-Image-Edit-2511-Lightning"
    if is_cam or "multi_angle" in pid:
        edit_m += " + fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
    if base_origin_type == "synthetic_qwen":
        return f"base: Qwen/Qwen-Image-2512 (Apache-2.0) | edit: {edit_m} (Apache-2.0)"
    return f"base: Public-Domain CC0 ({base_origin_type}) | edit: {edit_m} (Apache-2.0)"


def _classify_base_origin(scene_row: Dict[str, Any]) -> str:
    tier = str(scene_row.get("license_tier") or "").strip().lower()
    dm = str(scene_row.get("domain_mirror") or "").lower()
    if tier == "cc0_cdla" or any(k in dm for k in ("w7_unseen_pd12m", "w7_incorpus_pd12m", "w7_unseen_cc0art")):
        return "public_domain_cc0_pd12m"
    src_ds = str(scene_row.get("source_dataset") or "").lower()
    if "z_image" in src_ds or "zimage" in dm or "scenedoc_translated" in dm:
        return "synthetic_z_image_or_qwen"
    return "synthetic_qwen"


def _build_atomic_arrow_table(rows: List[Dict[str, Any]]) -> pa.Table:
    """Build a Hugging Face Dataset-Viewer-compatible Arrow table with embedded `src_image` and `dst_image`."""
    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("pair_id", pa.string()),
        ("scene_family_id", pa.string()),
        ("task_split", pa.string()),
        ("task_group", pa.string()),
        ("split_partition", pa.string()),
        ("direction", pa.string()),
        ("op_type", pa.string()),
        ("src_image", img_struct),
        ("dst_image", img_struct),
        ("instruction", pa.string()),
        ("booru_tags", pa.string()),
        ("plain_english", pa.string()),
        ("avoid_terms", pa.string()),
        ("reverse_task_split", pa.string()),
        ("reverse_op_type", pa.string()),
        ("reverse_instruction", pa.string()),
        ("reverse_booru_tags", pa.string()),
        ("reverse_plain_english", pa.string()),
        ("src_scenedoc", pa.string()),
        ("dst_scenedoc", pa.string()),
        ("scenedoc_delta_json", pa.string()),
        ("is_camera_orbit", pa.bool_()),
        ("camera_azimuth_deg", pa.int32()),
        ("camera_elevation_deg", pa.int32()),
        ("camera_distance_factor", pa.float32()),
        ("camera_3d_vec_json", pa.string()),
        ("diff_bbox_xyxy_norm_json", pa.string()),
        ("edit_point_xy_json", pa.string()),
        ("diff_area_frac", pa.float32()),
        ("bg_stability_l1", pa.float32()),
        ("depth_corr_global", pa.float32()),
        ("masking_strategy", pa.string()),
        ("mask_source", pa.string()),
        ("mask_dilation_frac", pa.float32()),
        ("feather_px", pa.int32()),
        ("loss_weight_inside", pa.float32()),
        ("loss_weight_outside", pa.float32()),
        ("bg_stability_target_l1", pa.float32()),
        ("camera_3d_conditioned", pa.bool_()),
        ("suggested_masking_process", pa.string()),
        ("domain_mirror", pa.string()),
        ("source_tag", pa.string()),
        ("base_origin_type", pa.string()),
        ("generator_model", pa.string()),
        ("caption_model", pa.string()),
        ("license", pa.string()),
        ("license_tier", pa.string()),
    ])
    # Attach Hugging Face datasets Image feature metadata so HF Viewer renders src_image & dst_image natively!
    hf_features = {
        field.name: ({"_type": "Image"} if field.name in ("src_image", "dst_image") else {"dtype": str(field.type), "_type": "Value"})
        for field in schema
    }
    for k, v in hf_features.items():
        if v.get("_type") == "Value":
            dt = v["dtype"]
            if dt == "bool":
                v["dtype"] = "bool"
            elif dt == "float":
                v["dtype"] = "float32"
            elif dt == "int32":
                v["dtype"] = "int32"
            else:
                v["dtype"] = "string"
    meta = {b"huggingface": json.dumps({"info": {"features": hf_features}}).encode("utf-8")}
    schema = schema.with_metadata(meta)

    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    return pa.Table.from_pydict(cols, schema=schema)


def _render_synth_edit_readme(
    *,
    atomic_counts: Dict[str, int],
    atomic_shards: Dict[str, List[str]],
    graph_counts: Dict[str, int],
    total_atomic_rows: int,
    total_directed_rows: int,
    total_scenes: int,
    quarantined_refused: int,
    base_origin_breakdown: Dict[str, int],
    prep_sha: str,
) -> str:
    yaml_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- image-to-image",
        "language:",
        "- en",
        "pretty_name: SynthEdit (Pure Apache-2.0 Synthetic Image Editing Dataset)",
        "tags:",
        "- image-editing",
        "- synthetic",
        "- scenedoc",
        "- apache-2.0",
        "- camera-control",
        "- 3d-consistent",
        "- lucia-diffusion",
        "configs:",
        "- config_name: default",
        "  default: true",
        "  data_files:",
    ]
    for sp in ATOMIC_SPLITS:
        if atomic_counts.get(sp, 0) > 0:
            yaml_lines.append(f"  - split: {sp}")
            yaml_lines.append(f"    path: data/{sp}/shard-*.parquet")
    yaml_lines.extend([
        "- config_name: directed_graph",
        "  data_files:",
        "  - split: all_directed_pairs",
        "    path: graph/all_directed_pairs.parquet",
        "  - split: cross_facet_camera",
        "    path: graph/cross_facet_camera.parquet",
        "  - split: cross_facet_general",
        "    path: graph/cross_facet_general.parquet",
        "  - split: scenes",
        "    path: graph/scenes.parquet",
        "---",
    ])

    split_rows_md = []
    for sp in ATOMIC_SPLITS:
        n = atomic_counts.get(sp, 0)
        if n <= 0:
            continue
        ms = MASKING_SPECS_BY_SPLIT[sp]
        bg_s = f"`<= {ms.bg_stability_target_l1:.3f}`" if ms.bg_stability_target_l1 is not None else "global"
        split_rows_md.append(
            f"| `{sp}` | `{ms.task_group}` | {n:,} | `{ms.masking_strategy}` | "
            f"`+{int(ms.mask_dilation_frac * 100)}%` / `{ms.feather_px}px` | "
            f"`{ms.loss_weight_inside:.1f}x / {ms.loss_weight_outside:.2f}x` | {bg_s} |"
        )
    for sp in ("cross_facet_camera", "cross_facet_general"):
        n = graph_counts.get(sp, 0)
        if n <= 0:
            continue
        ms = MASKING_SPECS_BY_SPLIT[sp]
        split_rows_md.append(
            f"| `{sp}` *(directed_graph)* | `{ms.task_group}` | {n:,} | `{ms.masking_strategy}` | "
            f"`+{int(ms.mask_dilation_frac * 100)}%` / `{ms.feather_px}px` | "
            f"`{ms.loss_weight_inside:.1f}x / {ms.loss_weight_outside:.2f}x` | global/adaptive |"
        )

    masking_sections = []
    for sp in SYNTH_EDIT_SPLIT_ORDER:
        ms = MASKING_SPECS_BY_SPLIT[sp]
        masking_sections.append(
            f"- **`{sp}` (`{ms.masking_strategy}`):** {ms.suggested_masking_process}"
        )

    origin_md = "\n".join(f"- `{k}`: **{v:,}** atomic pairs" for k, v in sorted(base_origin_breakdown.items(), key=lambda x: -x[1]))

    body = f"""
# SynthEdit (`AbstractPhil/synth-edit`)

**SynthEdit** is the unified, pure-Apache-2.0 synthetic image-editing dataset curated under `AbstractPhil/` (staging ground prior to official `AbstractPowered/` release). All clean synthetic edit pairs across Waves 1–9+ are grandfathered under one roof, **separated strictly by task split**, and paired with explicit **suggested masking processes**, pixel-diff bounding boxes, 5D camera orbit vectors, bidirectional reverse instructions, and Lucia v1.2 9B SceneDocs.

## Key Numbers & Provenance Firewall

- **Atomic Paired Image Splits (`default` config, native HF Viewer WebPs):** **{total_atomic_rows:,}** bidirectional pairs across **{sum(1 for s in ATOMIC_SPLITS if atomic_counts.get(s, 0) > 0)}** task splits (each row carries embedded `src_image`, `dst_image`, forward `instruction`, and matched `reverse_instruction` so both edit directions train without 2x pixel duplication).
- **Full Directed Compositional Graph (`directed_graph` config):** **{total_directed_rows:,}** directed pairs (`forward` + `reverse` + `repair_to_base` + `cross_facet_camera` + `cross_facet_general`) across **{total_scenes:,}** canonical scene families.
- **Strict Non-Commercial Firewall:** **{quarantined_refused:,}** quarantined rows (Wave 7 OmniEdit real photos, Flickr2K real photos, CosXL-Edit outputs, and KoalaAI unverified stock photos) were **hard-refused** via `row_has_quarantined_nc_lineage`. Zero NC pixels exist anywhere in this dataset.
- **Compounded Source Snapshot:** `AbstractPhil/qwen-image-edit-extractions-prep@{prep_sha[:12]}`

### Base Image Origin Breakdown (100% Transparent)
{origin_md}

## Task Splits & Suggested Masking Matrix

| Task Split | Group | Rows | Suggested Masking Strategy | Dilation / Feather (1024px) | Loss Weight (In / Out) | Target Bg L1 |
|---|---|---:|---|---|---|---|
{chr(10).join(split_rows_md)}

## Suggested Masking Processes by Task

Every row also carries `masking_strategy`, `mask_source`, `mask_dilation_frac`, `feather_px`, `loss_weight_inside`, `loss_weight_outside`, `bg_stability_target_l1`, `diff_bbox_xyxy_norm_json`, and `suggested_masking_process` directly (plus machine-readable [`MASKING_GUIDE.json`](./MASKING_GUIDE.json)):

{chr(10).join(masking_sections)}

## Quickstart

```python
from datasets import load_dataset

# Load any task split with embedded src_image & dst_image + masking metadata
ds_rm = load_dataset("AbstractPhil/synth-edit", split="spatial_remove")
row = ds_rm[0]
print(row["instruction"], "| reverse:", row["reverse_instruction"])
print(row["masking_strategy"], "->", row["suggested_masking_process"])

# Load full multi-facet compositional graph (O(k^2) cross-facet edges)
ds_cf = load_dataset("AbstractPhil/synth-edit", "directed_graph", split="cross_facet_camera")
```

## Generators, Captioning & Licensing Disclosure

- **Base & Edit Generators:** `Qwen/Qwen-Image`, `Qwen/Qwen-Image-2512`, `Qwen/Qwen-Image-Edit-2511`, `lightx2v/Qwen-Image-Edit-2511-Lightning`, `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA` (all `Apache-2.0`; synthesized images only — no model or LoRA weights are redistributed here).
- **Captioner:** `AbstractPowered/lora-qwen3.5-9b-think-symbolic-image` on `Qwen/Qwen3.5-9B` (`Apache-2.0`).
- **Depth / Geometric QC:** `depth-anything/Depth-Anything-V2-Small-hf` (`Apache-2.0`).
- **License:** `Apache-2.0` (with public-domain `CC0` PD12M base scenes explicitly tagged under `base_origin_type = "public_domain_cc0_pd12m"`).
"""
    return "\n".join(yaml_lines) + "\n" + body.lstrip()


def publish_synth_edit(
    *,
    prep_repo: str = PREP_REPO,
    target_repo: str = TARGET_REPO,
    local_work_dir: Path,
    only_splits: Optional[Sequence[str]] = None,
    max_shard_mb: int = 240,
    max_rows_per_split: int = 0,
    synthetic_bases_only: bool = False,
    skip_metadata: bool = False,
    dry_run: bool = False,
    force_upload: bool = False,
) -> Dict[str, Any]:
    tok = _get_hf_token()
    api = HfApi(token=tok or None)

    prep_info = api.repo_info(prep_repo, repo_type="dataset")
    prep_sha = prep_info.sha
    print(f"[SynthEdit] Source prep repo: {prep_repo}@{prep_sha[:12]}")

    local_work_dir = Path(local_work_dir)
    prep_dir = local_work_dir / "prep_cache"
    out_dir = local_work_dir / "staged_synth_edit"
    prep_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs_pq = hf_hub_download(prep_repo, "compound/directed_pairs.parquet", repo_type="dataset", local_dir=str(prep_dir), token=tok or None)
    scenes_pq = hf_hub_download(prep_repo, "compound/scenes.parquet", repo_type="dataset", local_dir=str(prep_dir), token=tok or None)

    ts = pq.read_table(scenes_pq)
    sc_cols = {c: ts.column(c).to_pylist() for c in ts.column_names}
    clean_scenes: Dict[str, Dict[str, Any]] = {}
    quarantined_scenes = 0
    for i in range(ts.num_rows):
        srow = {c: sc_cols[c][i] for c in sc_cols}
        check_obj = {
            "license_tier": srow.get("license_tier") or "",
            "scene_family_id": srow.get("scene_family_id") or "",
            "source_id": srow.get("base_image_repo_path") or "",
            "source_tag": srow.get("canonical_base_tag") or "",
        }
        if row_has_quarantined_nc_lineage(check_obj):
            quarantined_scenes += 1
            continue
        srow["base_origin_type"] = _classify_base_origin(srow)
        if synthetic_bases_only and srow["base_origin_type"] != "synthetic_qwen":
            continue
        clean_scenes[str(srow["scene_family_id"])] = srow

    tp = pq.read_table(pairs_pq)
    pcols = {c: tp.column(c).to_pylist() for c in tp.column_names}
    n_raw = tp.num_rows
    has_src_repo = "src_repo" in pcols
    has_dst_repo = "dst_repo" in pcols
    has_avoid = "avoid_terms_str" in pcols

    # Index reverse instructions keyed by (scene_family_id, dst_image_repo_path -> src_image_repo_path)
    rev_lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    clean_all_directed: List[Dict[str, Any]] = []
    cross_camera_rows: List[Dict[str, Any]] = []
    cross_general_rows: List[Dict[str, Any]] = []
    atomic_by_split: Dict[str, List[Dict[str, Any]]] = {s: [] for s in ATOMIC_SPLITS}
    quarantined_refused = 0

    raw_clean_rows: List[Dict[str, Any]] = []
    for i in range(n_raw):
        fam_id = str(pcols["scene_family_id"][i] or "")
        pid = str(pcols["pair_id"][i] or "")
        src_rel = str(pcols["src_image_repo_path"][i] or "")
        dst_rel = str(pcols["dst_image_repo_path"][i] or "")
        if not src_rel or not dst_rel:
            continue
        check_obj = {
            "license_tier": str(pcols["license_tier"][i] or ""),
            "pair_id": pid,
            "scene_family_id": fam_id,
            "source_id": src_rel,
            "source_tag": str(pcols["source_tag"][i] or ""),
        }
        if row_has_quarantined_nc_lineage(check_obj) or (fam_id not in clean_scenes):
            quarantined_refused += 1
            continue
        row = {c: pcols[c][i] for c in pcols}
        row["task_split"] = route_synth_edit_split(row)
        raw_clean_rows.append(row)
        if str(row.get("direction") or "") == "reverse":
            rev_lookup[(fam_id, src_rel, dst_rel)] = row

    print(f"[SynthEdit] Filtered {n_raw:,} raw directed pairs -> {len(raw_clean_rows):,} clean ({quarantined_refused:,} NC quarantined refused)")

    needed_files_by_repo: Dict[str, set[str]] = collections.defaultdict(set)
    base_origin_breakdown: Dict[str, int] = collections.Counter()

    for r in raw_clean_rows:
        fam_id = str(r["scene_family_id"])
        sc = clean_scenes[fam_id]
        base_orig = sc["base_origin_type"]
        sp = r["task_split"]
        ms = MASKING_SPECS_BY_SPLIT[sp]
        d = str(r.get("direction") or "forward")
        src_repo = str(r.get("src_repo") or r.get("source_repo") or prep_repo)
        dst_repo = str(r.get("dst_repo") or r.get("source_repo") or prep_repo)
        src_rel = str(r["src_image_repo_path"])
        dst_rel = str(r["dst_image_repo_path"])

        graph_rec = {
            "pair_id": str(r["pair_id"]),
            "scene_family_id": fam_id,
            "task_split": sp,
            "task_group": ms.task_group,
            "split_partition": str(r.get("split") or "train"),
            "direction": d,
            "op_type": str(r.get("op_type") or ""),
            "src_repo": src_repo,
            "dst_repo": dst_repo,
            "src_image_repo_path": src_rel,
            "dst_image_repo_path": dst_rel,
            "instruction": str(r.get("instruction") or ""),
            "booru_tags": str(r.get("booru_tags_str") or ""),
            "plain_english": str(r.get("plain_english_primary") or ""),
            "avoid_terms": str(r.get("avoid_terms_str") or "") if has_avoid else "",
            "is_camera_orbit": bool(r.get("is_camera_orbit", False)),
            "camera_azimuth_deg": int(r.get("camera_azimuth_deg") if r.get("camera_azimuth_deg") is not None else -1),
            "camera_elevation_deg": int(r.get("camera_elevation_deg") if r.get("camera_elevation_deg") is not None else -999),
            "camera_distance_factor": float(r.get("camera_distance_factor") if r.get("camera_distance_factor") is not None else -1.0),
            "camera_3d_vec_json": str(r.get("camera_3d_vec_json") or "[]"),
            "diff_bbox_xyxy_norm_json": str(r.get("diff_bbox_xyxy_norm_json") or "[]"),
            "edit_point_xy_json": str(r.get("edit_point_xy_json") or "[0.5, 0.5]"),
            "diff_area_frac": float(r.get("diff_area_frac") or 0.0),
            "bg_stability_l1": float(r.get("bg_stability_l1") or 0.0),
            "depth_corr_global": float(r.get("depth_corr_global") if r.get("depth_corr_global") is not None else -1.0),
            "masking_strategy": ms.masking_strategy,
            "mask_source": ms.mask_source,
            "mask_dilation_frac": float(ms.mask_dilation_frac),
            "feather_px": int(ms.feather_px),
            "loss_weight_inside": float(ms.loss_weight_inside),
            "loss_weight_outside": float(ms.loss_weight_outside),
            "bg_stability_target_l1": float(ms.bg_stability_target_l1) if ms.bg_stability_target_l1 is not None else -1.0,
            "camera_3d_conditioned": bool(ms.camera_3d_conditioned),
            "suggested_masking_process": ms.suggested_masking_process,
            "domain_mirror": str(r.get("domain_mirror") or ""),
            "source_tag": str(r.get("source_tag") or ""),
            "base_origin_type": base_orig,
            "generator_model": _infer_generator_models(r, base_orig),
            "caption_model": "AbstractPowered/lora-qwen3.5-9b-think-symbolic-image",
            "license": "apache-2.0",
            "license_tier": str(r.get("license_tier") or "apache_2_0"),
        }
        clean_all_directed.append(graph_rec)
        if sp == "cross_facet_camera":
            cross_camera_rows.append(graph_rec)
        elif sp == "cross_facet_general":
            cross_general_rows.append(graph_rec)
        elif d in ("forward", "repair_to_base") and sp in atomic_by_split:
            rev = rev_lookup.get((fam_id, dst_rel, src_rel))
            atomic_rec = {
                **graph_rec,
                "reverse_task_split": str(rev["task_split"]) if rev else "",
                "reverse_op_type": str(rev.get("op_type") or "") if rev else "",
                "reverse_instruction": str(rev.get("instruction") or "") if rev else "",
                "reverse_booru_tags": str(rev.get("booru_tags_str") or "") if rev else "",
                "reverse_plain_english": str(rev.get("plain_english_primary") or "") if rev else "",
                "src_scenedoc": str(r.get("src_scenedoc") or ""),
                "dst_scenedoc": str(r.get("dst_scenedoc") or ""),
                "scenedoc_delta_json": str(r.get("scenedoc_delta_json") or "{}"),
                "_src_repo": src_repo,
                "_dst_repo": dst_repo,
                "_src_rel": src_rel,
                "_dst_rel": dst_rel,
            }
            atomic_by_split[sp].append(atomic_rec)
            base_origin_breakdown[base_orig] += 1

    active_splits = list(only_splits) if only_splits else [s for s in ATOMIC_SPLITS if atomic_by_split[s]]
    for sp in active_splits:
        if max_rows_per_split > 0:
            atomic_by_split[sp] = atomic_by_split[sp][:max_rows_per_split]
        for rec in atomic_by_split[sp]:
            needed_files_by_repo[rec["_src_repo"]].add(rec["_src_rel"])
            needed_files_by_repo[rec["_dst_repo"]].add(rec["_dst_rel"])

    # Download ONLY exact unique clean WebP images needed for active splits (skips 13k+ quarantined Wave 7 WebPs!)
    from concurrent.futures import ThreadPoolExecutor
    repo_dirs: Dict[str, Path] = {}
    for r_id, rel_set in needed_files_by_repo.items():
        r_slug = r_id.replace("/", "__")
        r_local = prep_dir / r_slug
        r_local.mkdir(parents=True, exist_ok=True)
        missing = sorted(rel for rel in rel_set if not (r_local / rel).is_file())
        if missing:
            print(f"[SynthEdit] Downloading {len(missing):,} exact clean WebPs from {r_id} -> {r_local} ...", flush=True)
            t0 = time.monotonic()
            done_c = 0
            def _dl_one(rel: str) -> None:
                hf_hub_download(r_id, rel, repo_type="dataset", local_dir=str(r_local), token=tok or None)
            with ThreadPoolExecutor(max_workers=48) as ex:
                for _ in ex.map(_dl_one, missing):
                    done_c += 1
                    if done_c % 1000 == 0 or done_c == len(missing):
                        dt = max(time.monotonic() - t0, 1e-3)
                        print(f"  [DL {r_id}] {done_c:,}/{len(missing):,} ({done_c/dt:.1f} img/s)", flush=True)
            print(f"[SynthEdit] Synced {len(missing):,} clean WebPs from {r_id} in {time.monotonic() - t0:.1f}s", flush=True)
        repo_dirs[r_id] = r_local

    if not dry_run:
        api.create_repo(repo_id=target_repo, repo_type="dataset", exist_ok=True, private=False)

    existing_remote = set()
    if not dry_run and not force_upload:
        try:
            existing_remote = set(api.list_repo_files(target_repo, repo_type="dataset"))
        except Exception:
            existing_remote = set()

    max_shard_bytes = int(max_shard_mb) * 1024 * 1024
    atomic_counts: Dict[str, int] = {}
    atomic_shards: Dict[str, List[str]] = {}
    missing_img_rows = 0

    for sp in active_splits:
        recs = atomic_by_split[sp]
        if not recs:
            continue
        sp_dir = out_dir / "data" / sp
        sp_dir.mkdir(parents=True, exist_ok=True)

        # Shard cleanly by approximate byte budget (~240 MB/parquet)
        shard_batches: List[List[Dict[str, Any]]] = []
        cur_batch: List[Dict[str, Any]] = []
        cur_bytes = 0
        for rec in recs:
            src_p = repo_dirs[rec["_src_repo"]] / rec["_src_rel"]
            dst_p = repo_dirs[rec["_dst_repo"]] / rec["_dst_rel"]
            if not src_p.is_file() or not dst_p.is_file():
                missing_img_rows += 1
                continue
            sb = src_p.read_bytes()
            db = dst_p.read_bytes()
            row_out = {k: v for k, v in rec.items() if not k.startswith("_")}
            row_out["src_image"] = {"bytes": sb, "path": f"{rec['pair_id']}__src.webp"}
            row_out["dst_image"] = {"bytes": db, "path": f"{rec['pair_id']}__dst.webp"}
            cur_batch.append(row_out)
            cur_bytes += len(sb) + len(db) + 4096
            if cur_bytes >= max_shard_bytes:
                shard_batches.append(cur_batch)
                cur_batch = []
                cur_bytes = 0
        if cur_batch:
            shard_batches.append(cur_batch)

        n_sh = len(shard_batches)
        sp_written = 0
        sp_paths: List[str] = []
        ops: List[CommitOperationAdd] = []
        for idx, batch in enumerate(shard_batches):
            fname = f"shard-{idx:05d}-of-{n_sh:05d}.parquet"
            local_pq = sp_dir / fname
            rel_pq = f"data/{sp}/{fname}"
            tbl = _build_atomic_arrow_table(batch)
            pq.write_table(tbl, local_pq, compression="zstd")
            sp_written += len(batch)
            sp_paths.append(rel_pq)
            if force_upload or rel_pq not in existing_remote:
                ops.append(CommitOperationAdd(path_in_repo=rel_pq, path_or_fileobj=str(local_pq)))
        atomic_counts[sp] = sp_written
        atomic_shards[sp] = sp_paths
        print(f"[SynthEdit] Split {sp:22s}: {sp_written:6,d} rows across {n_sh} shard(s)")

        if not dry_run and ops:
            api.create_commit(
                repo_id=target_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Publish SynthEdit task split '{sp}' ({sp_written:,} rows, {n_sh} shards)",
            )
            print(f"  [PUSHED] {target_repo} :: data/{sp}/ ({len(ops)} shards)")

    # Write graph/ parquets + MASKING_GUIDE.json + SYNTH_EDIT_MANIFEST.json + README.md
    graph_dir = out_dir / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(clean_all_directed), graph_dir / "all_directed_pairs.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(cross_camera_rows), graph_dir / "cross_facet_camera.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(cross_general_rows), graph_dir / "cross_facet_general.parquet", compression="zstd")
    scene_list = list(clean_scenes.values())
    pq.write_table(pa.Table.from_pylist(scene_list), graph_dir / "scenes.parquet", compression="zstd")

    masking_guide = {k: v.to_dict() for k, v in MASKING_SPECS_BY_SPLIT.items()}
    (out_dir / "MASKING_GUIDE.json").write_text(json.dumps(masking_guide, indent=2) + "\n", encoding="utf-8")

    graph_counts = {
        "all_directed_pairs": len(clean_all_directed),
        "cross_facet_camera": len(cross_camera_rows),
        "cross_facet_general": len(cross_general_rows),
        "scenes": len(scene_list),
    }
    manifest = {
        "repo_id": target_repo,
        "license": "apache-2.0",
        "source_prep_repo": prep_repo,
        "source_prep_commit": prep_sha,
        "total_atomic_rows": sum(atomic_counts.values()),
        "total_directed_rows": len(clean_all_directed),
        "total_scenes": len(scene_list),
        "quarantined_nc_refused": quarantined_refused,
        "missing_img_rows": missing_img_rows,
        "atomic_counts_by_split": atomic_counts,
        "graph_counts": graph_counts,
        "base_origin_breakdown": dict(base_origin_breakdown),
    }
    (out_dir / "SYNTH_EDIT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    readme = _render_synth_edit_readme(
        atomic_counts=atomic_counts,
        atomic_shards=atomic_shards,
        graph_counts=graph_counts,
        total_atomic_rows=sum(atomic_counts.values()),
        total_directed_rows=len(clean_all_directed),
        total_scenes=len(scene_list),
        quarantined_refused=quarantined_refused,
        base_origin_breakdown=dict(base_origin_breakdown),
        prep_sha=prep_sha,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    if not dry_run and not skip_metadata:
        # Include any already-published splits not in active_splits so README & manifest reflect the full repo!
        if only_splits:
            all_remote = list(api.list_repo_files(target_repo, repo_type="dataset"))
            for sp in ATOMIC_SPLITS:
                if sp in atomic_counts:
                    continue
                rem_pqs = sorted(f for f in all_remote if f.startswith(f"data/{sp}/") and f.endswith(".parquet"))
                if rem_pqs:
                    atomic_counts[sp] = len(atomic_by_split.get(sp, []))
                    atomic_shards[sp] = rem_pqs
            manifest["total_atomic_rows"] = sum(atomic_counts.values())
            manifest["atomic_counts_by_split"] = atomic_counts
            (out_dir / "SYNTH_EDIT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            readme = _render_synth_edit_readme(
                atomic_counts=atomic_counts,
                atomic_shards=atomic_shards,
                graph_counts=graph_counts,
                total_atomic_rows=sum(atomic_counts.values()),
                total_directed_rows=len(clean_all_directed),
                total_scenes=len(scene_list),
                quarantined_refused=quarantined_refused,
                base_origin_breakdown=dict(base_origin_breakdown),
                prep_sha=prep_sha,
            )
            (out_dir / "README.md").write_text(readme, encoding="utf-8")

        meta_ops = [
            CommitOperationAdd(path_in_repo="graph/all_directed_pairs.parquet", path_or_fileobj=str(graph_dir / "all_directed_pairs.parquet")),
            CommitOperationAdd(path_in_repo="graph/cross_facet_camera.parquet", path_or_fileobj=str(graph_dir / "cross_facet_camera.parquet")),
            CommitOperationAdd(path_in_repo="graph/cross_facet_general.parquet", path_or_fileobj=str(graph_dir / "cross_facet_general.parquet")),
            CommitOperationAdd(path_in_repo="graph/scenes.parquet", path_or_fileobj=str(graph_dir / "scenes.parquet")),
            CommitOperationAdd(path_in_repo="MASKING_GUIDE.json", path_or_fileobj=str(out_dir / "MASKING_GUIDE.json")),
            CommitOperationAdd(path_in_repo="SYNTH_EDIT_MANIFEST.json", path_or_fileobj=str(out_dir / "SYNTH_EDIT_MANIFEST.json")),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(out_dir / "README.md")),
        ]
        ci = api.create_commit(
            repo_id=target_repo,
            repo_type="dataset",
            operations=meta_ops,
            commit_message=(
                f"Publish SynthEdit graph, MASKING_GUIDE, manifest, and dataset card "
                f"({sum(atomic_counts.values()):,} atomic pairs / {len(clean_all_directed):,} directed pairs)"
            ),
        )
        print(f"[SynthEdit] Finalized metadata & README -> {ci.commit_url}")

    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Grandfather & publish AbstractPhil/synth-edit.")
    ap.add_argument("--prep-repo", default=PREP_REPO)
    ap.add_argument("--target-repo", default=TARGET_REPO)
    ap.add_argument("--work-dir", default="/tmp/synth_edit_staging")
    ap.add_argument("--only-splits", nargs="*", default=None)
    ap.add_argument("--max-shard-mb", type=int, default=240)
    ap.add_argument("--max-rows-per-split", type=int, default=0, help="Non-zero for smoke tests.")
    ap.add_argument("--synthetic-bases-only", action="store_true")
    ap.add_argument("--skip-metadata", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-upload", action="store_true")
    args = ap.parse_args()

    manifest = publish_synth_edit(
        prep_repo=args.prep_repo,
        target_repo=args.target_repo,
        local_work_dir=Path(args.work_dir),
        only_splits=args.only_splits,
        max_shard_mb=args.max_shard_mb,
        max_rows_per_split=args.max_rows_per_split,
        synthetic_bases_only=args.synthetic_bases_only,
        skip_metadata=args.skip_metadata,
        dry_run=args.dry_run,
        force_upload=args.force_upload,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
