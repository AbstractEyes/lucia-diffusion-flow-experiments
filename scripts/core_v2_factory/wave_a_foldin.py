#!/usr/bin/env python3
"""Wave A — Instant $0 Fold-In Builder & Volume Packer (+8,711 Already-Captioned Pure Commercial-Clean Rows).

Pools folded cleanly into Core v2 (`extractions/commercial_highres_v2/` & `/workspace/datasets/commercial_highres_v2/`):
  1. `wave7_apache_unseen_bases_v2` (`2,211` rows: `2,109` train / `102` val)
       Source: `AbstractPhil/qwen-image-edit-extractions-prep :: compound/wave7_new_apache_pretrain_bases.parquet`
       Licenses: `apache_2_0` (443), `mit` (728), `cc0_cdla` (1,040). Already Lucia 9B v1.2 captioned!
  2. `wave7_style9_apache_v2` (`3,500` train rows — balanced across style9 sources, zero val-family overlap)
       Source: `AbstractPhil/qwen-image-edit-extractions-prep :: compound/directed_pairs.parquet` (`tier == 'tier2_style9'`)
       Licenses: `apache_2_0`, `mit`, `cc0_cdla`. Already Lucia 9B v1.2 captioned!
  3. `cc0_museum_art_color_v2` (`3,000` train rows curated from `5,286` vibrant full-color CC0 museum candidates)
       Source: `AbstractPowered/lucia-9b-synth-scene-pretrain :: data/cc0_museum_art/train-0000.parquet`
       License: `cc0_cdla` (`CC0-1.0` — NGA, Met, Cleveland, AIC). Already Lucia 9B v1.2 captioned!
       Pixel-gated during packing to reject monochrome/sepia scans and museum frame borders.

Modes:
  - `build-manifests`: Runs locally in ~15s ($0). Builds canonical `rows.jsonl` files matching `corpus.py`
    (`wordings.prompt`, `wordings.caption`, `wordings.tags`, `text`, `license_tier`, `split`, `image_spec_json`)
    and optionally uploads Wave A manifests + `wave7_*` `rows.jsonl` to `AbstractPhil/qwen-thinking-images`.
  - `pack-volume`: Runs on RunPod CPU pod ($0.12/hr) with `/workspace` mounted. Downloads WebP/IIIF images,
    pixel-gates `cc0_museum_art_color_v2` to exact `3,000` vibrant non-bordered paintings, mirrors SHA-256
    verified `q=94` WebP zstd Parquets + final `rows.jsonl` to `/workspace/datasets/commercial_highres_v2/<ds>/`,
    and uploads `CHV2_cc0_museum_art_color_v2/rows.jsonl` to HF.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

PURE_TIERS = frozenset({"apache_2_0", "mit", "cc0_cdla", "bsd_3_clause"})
EXTRACTION_REPO = "AbstractPhil/qwen-thinking-images"
EDIT_PREP_REPO = "AbstractPhil/qwen-image-edit-extractions-prep"
PRETRAIN_REPO = "AbstractPowered/lucia-9b-synth-scene-pretrain"
V2_HF_PREFIX = "extractions/commercial_highres_v2"

_SAFETY_BLOCK_RE = re.compile(
    r"\b(child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"kindergarten|newborn|youth|minor|minors|adolescent|loli|shota|"
    r"nude|naked|lingerie|bikini|underwear|bra|panties|nsfw|erotic|topless|genitals|cherub|putti)\b",
    re.IGNORECASE,
)

_MUSEUM_BLOCK_RE = re.compile(
    r"\b(engraving|etching|monochrome|black[- ]and[- ]white|grayscale|greyscale|sepia|"
    r"charcoal|graphite|pencil sketch|ink drawing|pen and ink|floor plan|elevation|"
    r"diagram|blueprint|photograph|daguerreotype|albumen|woodcut|lithograph|intaglio|"
    r"mezzotint|aquatint|drypoint|silver gelatin|document|manuscript|text page|calligraphy|"
    r"coin|medal|seal|fragment|sherd|pottery shard|nude|naked|child|infant|baby|cherub|putti)\b",
    re.IGNORECASE,
)

_MUSEUM_COLOR_OK_RE = re.compile(
    r"\b(oil painting|watercolor|gouache|tempera|pastel|acrylic|color woodblock|ukiyo-e|"
    r"botanical|landscape|seascape|still life|flowers|garden|birds|butterfly|vibrant|vivid|"
    r"richly colored|crimson|cobalt|emerald|golden|turquoise|ochre|vermilion|ultramarine|painted)\b",
    re.IGNORECASE,
)

_LICENSE_NAME_MAP = {
    "apache_2_0": "Apache-2.0",
    "mit": "MIT",
    "cc0_cdla": "CC0-1.0 / CDLA-Permissive-2.0",
    "bsd_3_clause": "BSD-3-Clause",
}


def _hf_token() -> str:
    for k in ("HF_WRITE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    return ""


def _clean_line(s: Any) -> str:
    return " ".join(str(s or "").split()).strip()


def _parse_scenedoc_to_canonical_row(
    *,
    sample_id: str,
    dataset: str,
    source: str,
    source_id: str,
    split: str,
    license_tier: str,
    license_str: str,
    scenedoc: str,
    prompt_fallback: str,
    caption_fallback: str,
    wd_tags: str,
    width: int,
    height: int,
    image_spec: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    from geofractal.model.unified_flow_dit.lucia_scene import parse_lucia_document

    tier = str(license_tier or "").strip()
    if tier not in PURE_TIERS:
        raise ValueError(f"Non-pure license_tier {tier!r} blocked on {sample_id}")
    raw_doc = str(scenedoc or "").strip()
    if not raw_doc:
        return None
    parsed = parse_lucia_document(raw_doc)
    w_map = dict(parsed.wordings or {})
    prompt_txt = _clean_line(w_map.get("prompt") or prompt_fallback or parsed.caption or caption_fallback)
    caption_txt = _clean_line(w_map.get("caption") or caption_fallback or parsed.caption or prompt_txt)
    tags_txt = _clean_line(w_map.get("tags") or wd_tags)
    if not prompt_txt and not caption_txt:
        return None
    if _SAFETY_BLOCK_RE.search(f"{prompt_txt} {caption_txt}") is not None:
        return None
    wordings = {
        **w_map,
        "prompt": prompt_txt or caption_txt,
        "caption": caption_txt or prompt_txt,
    }
    if tags_txt:
        wordings["tags"] = tags_txt
    row: Dict[str, Any] = {
        "sample_id": str(sample_id),
        "dataset": str(dataset),
        "source": str(source),
        "source_id": str(source_id),
        "split": "val" if str(split).lower() == "val" else "train",
        "license_tier": tier,
        "license": str(license_str or _LICENSE_NAME_MAP.get(tier, tier)),
        "depth": "medium",
        "text": raw_doc,
        "thoughts": [{"kind": th.step, "text": th.text} for th in (parsed.thoughts or [])],
        "wordings": wordings,
        "questions": [],
        "scores": {"full_ok": bool(parsed.is_well_formed), "n_sections": len(parsed.sections())},
        "rejected": None,
        "pass1_qwen_text": caption_txt or prompt_txt,
        "wd_tags": tags_txt,
        "image": {"width": int(width or 0), "height": int(height or 0)},
        "image_spec": image_spec,
    }
    if extra:
        row.update(extra)
    return row


def passes_vibrant_museum_color_pixel_gate(im: Image.Image) -> bool:
    """Reject grayscale/sepia scans, dark-muddy canvases, and white/black museum frame borders."""
    w, h = im.size
    if min(w, h) < 640:
        return False
    ar = max(w, h) / max(1.0, float(min(w, h)))
    if ar > 2.2:
        return False
    arr = np.asarray(im.resize((64, 64), Image.BILINEAR).convert("RGB"), dtype=np.float32)
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    chroma = cmax - cmin
    if float(chroma.mean()) < 16.0 or float(np.percentile(chroma, 90)) < 38.0:
        return False
    sat = chroma / np.maximum(cmax, 1.0)
    if float(sat.mean()) < 0.14:
        return False
    # Reject very dark muddy canvases
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if float(luma.mean()) < 48.0:
        return False
    # Reject sepia monochrome
    rg = arr[:, :, 0] - arr[:, :, 1]
    gb = arr[:, :, 1] - arr[:, :, 2]
    if float((rg >= 0).mean()) > 0.95 and float((gb >= 0).mean()) > 0.95 and float(np.std(rg - gb)) < 10.0:
        return False
    # Reject uniform white/cream/black museum frame/mat borders across edges
    border = np.concatenate(
        [arr[:3, :, :].reshape(-1, 3), arr[-3:, :, :].reshape(-1, 3), arr[:, :3, :].reshape(-1, 3), arr[:, -3:, :].reshape(-1, 3)],
        axis=0,
    )
    white_border = float((border > 235.0).all(axis=1).mean())
    black_border = float((border < 18.0).all(axis=1).mean())
    if white_border > 0.45 or black_border > 0.55:
        return False
    return True


def build_wave_a_manifests(
    out_dir: Path,
    *,
    style9_cap: int = 3500,
    museum_target: int = 3000,
    seed: int = 20261221,
    upload_hf: bool = False,
) -> Dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _hf_token()
    rng = random.Random(seed)
    summary: Dict[str, Any] = {"seed": seed, "datasets": {}}

    # 1. wave7_apache_unseen_bases_v2 (2,211 rows already Lucia 9B v1.2 captioned)
    p_w7b = hf_hub_download(EDIT_PREP_REPO, "compound/wave7_new_apache_pretrain_bases.parquet", repo_type="dataset", token=tok or None)
    t_w7b = pq.read_table(p_w7b)
    w7b_rows: List[Dict[str, Any]] = []
    seen_sids: set[str] = set()
    for i in range(t_w7b.num_rows):
        orig_sid = str(t_w7b["sample_id"][i].as_py() or "")
        orig_ds = str(t_w7b["dataset"][i].as_py() or "wave7_unseen")
        sfid_b = str(t_w7b["scene_family_id"][i].as_py() or "")
        if any(k in f"{orig_sid} {orig_ds} {sfid_b}".lower() for k in ("omniedit", "flickr2k", "cosxl")):
            continue
        sid = f"w7base_v2__{orig_sid}"
        if sid in seen_sids:
            continue
        tier = str(t_w7b["license_tier"][i].as_py() or "")
        if tier not in PURE_TIERS:
            continue
        srepo = str(t_w7b["source_repo"][i].as_py() or EDIT_PREP_REPO)
        rpath = str(t_w7b["base_image_repo_path"][i].as_py() or "")
        if not rpath:
            continue
        row = _parse_scenedoc_to_canonical_row(
            sample_id=sid,
            dataset="wave7_apache_unseen_bases_v2",
            source=orig_ds,
            source_id=orig_sid,
            split=str(t_w7b["split"][i].as_py() or "train"),
            license_tier=tier,
            license_str=str(t_w7b["license"][i].as_py() or ""),
            scenedoc=str(t_w7b["lucia_scenedoc"][i].as_py() or ""),
            prompt_fallback=str(t_w7b["prompt"][i].as_py() or ""),
            caption_fallback=str(t_w7b["prompt"][i].as_py() or ""),
            wd_tags=str(t_w7b["wd_tags"][i].as_py() or ""),
            width=int(t_w7b["width"][i].as_py() or 1024),
            height=int(t_w7b["height"][i].as_py() or 1024),
            image_spec={"kind": "hf_file", "repo": srepo, "path": rpath},
            extra={"scene_family_id": sfid_b},
        )
        if row is not None:
            seen_sids.add(sid)
            w7b_rows.append(row)

    w7b_p = out_dir / "wave7_apache_unseen_bases_v2" / "rows.jsonl"
    w7b_p.parent.mkdir(parents=True, exist_ok=True)
    with w7b_p.open("w", encoding="utf-8") as fh:
        for r in w7b_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["datasets"]["wave7_apache_unseen_bases_v2"] = {
        "rows": len(w7b_rows),
        "train": sum(1 for r in w7b_rows if r["split"] == "train"),
        "val": sum(1 for r in w7b_rows if r["split"] == "val"),
        "by_tier": dict(collections.Counter(r["license_tier"] for r in w7b_rows)),
    }
    print(f"[WAVE A.1] wave7_apache_unseen_bases_v2: {len(w7b_rows):,} rows -> {w7b_p}", flush=True)

    # 2. wave7_style9_apache_v2 (up to 3,500 train-only balanced across styles, zero val-family overlap)
    p_dp = hf_hub_download(EDIT_PREP_REPO, "compound/directed_pairs.parquet", repo_type="dataset", token=tok or None)
    t_dp = pq.read_table(
        p_dp,
        columns=[
            "pair_id", "scene_family_id", "split", "direction", "op_type", "tier",
            "dst_image_repo_path", "dst_scenedoc", "plain_english_primary",
            "booru_tags_str", "instruction", "source_tag", "license_tier", "source_repo",
        ],
    )
    # Collect ALL val scene_family_ids so ZERO val families can ever leak into train style renders!
    val_families = {
        str(sf)
        for sf, sp in zip(t_dp["scene_family_id"].to_pylist(), t_dp["split"].to_pylist())
        if str(sp).lower() == "val" and sf
    }
    by_style_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_dst_paths: set[str] = set()
    cols = {c: t_dp[c].to_pylist() for c in t_dp.schema.names}
    for i in range(t_dp.num_rows):
        if cols["direction"][i] != "forward":
            continue
        if str(cols["split"][i] or "").lower() != "train":
            continue
        tr = str(cols["tier"][i] or "")
        op = str(cols["op_type"][i] or "")
        if tr != "tier2_style9" and op != "style_spectrum":
            continue
        lt = str(cols["license_tier"][i] or "")
        if lt not in PURE_TIERS:
            continue
        sfid = str(cols["scene_family_id"][i] or "")
        if sfid in val_families:
            continue
        dpath = str(cols["dst_image_repo_path"][i] or "")
        stag = str(cols["source_tag"][i] or "")
        if any(k in f"{sfid} {dpath} {stag}".lower() for k in ("omniedit", "flickr2k", "cosxl")):
            continue
        if not dpath or dpath in seen_dst_paths:
            continue
        seen_dst_paths.add(dpath)
        srepo = str(cols["source_repo"][i] or EDIT_PREP_REPO)
        pid = str(cols["pair_id"][i] or f"s9_{i:06d}")
        sid = f"w7style9_v2__{hashlib.sha1(dpath.encode()).hexdigest()[:16]}"
        row = _parse_scenedoc_to_canonical_row(
            sample_id=sid,
            dataset="wave7_style9_apache_v2",
            source=f"{tr}:{op}",
            source_id=pid,
            split="train",
            license_tier=lt,
            license_str=_LICENSE_NAME_MAP.get(lt, lt),
            scenedoc=str(cols["dst_scenedoc"][i] or ""),
            prompt_fallback=str(cols["plain_english_primary"][i] or ""),
            caption_fallback=str(cols["plain_english_primary"][i] or ""),
            wd_tags=str(cols["booru_tags_str"][i] or ""),
            width=1024,
            height=1024,
            image_spec={"kind": "hf_file", "repo": srepo, "path": dpath},
            extra={"scene_family_id": sfid, "style_tier": tr, "style_op": op},
        )
        if row is not None:
            # Bucket by style keyword / tier so all 9 styles get balanced representation
            instr_lo = str(cols["instruction"][i] or "").lower()
            bkey = "other"
            for kw in ("claymation", "anime", "gouache", "papercut", "watercolor", "comic", "risograph", "oil", "voxel", "pixel", "charcoal", "woodblock"):
                if kw in instr_lo:
                    bkey = kw
                    break
            by_style_bucket[f"{tr}:{bkey}"].append(row)

    # Round-robin pick up to style9_cap prioritizing tier2_style9 first
    style9_rows: List[Dict[str, Any]] = []
    tier2_keys = sorted(k for k in by_style_bucket if k.startswith("tier2_style9:"))
    other_keys = sorted(k for k in by_style_bucket if not k.startswith("tier2_style9:"))
    for k in tier2_keys + other_keys:
        rng.shuffle(by_style_bucket[k])
    for key_group in (tier2_keys, other_keys):
        idx_map = {k: 0 for k in key_group}
        while len(style9_rows) < int(style9_cap):
            progressed = False
            for k in key_group:
                if len(style9_rows) >= int(style9_cap):
                    break
                arr = by_style_bucket[k]
                j = idx_map[k]
                if j < len(arr):
                    style9_rows.append(arr[j])
                    idx_map[k] = j + 1
                    progressed = True
            if not progressed:
                break

    s9_p = out_dir / "wave7_style9_apache_v2" / "rows.jsonl"
    s9_p.parent.mkdir(parents=True, exist_ok=True)
    with s9_p.open("w", encoding="utf-8") as fh:
        for r in style9_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["datasets"]["wave7_style9_apache_v2"] = {
        "rows": len(style9_rows),
        "train": len(style9_rows),
        "val": 0,
        "by_tier": dict(collections.Counter(r["license_tier"] for r in style9_rows)),
        "by_source": dict(collections.Counter(r["source"] for r in style9_rows)),
    }
    print(f"[WAVE A.2] wave7_style9_apache_v2: {len(style9_rows):,} rows -> {s9_p}", flush=True)

    # 3. cc0_museum_art_color_v2 candidates (pre-filtered vibrant color paintings -> pixel-gated to 3,000 during packing!)
    p_mus = hf_hub_download(PRETRAIN_REPO, "data/cc0_museum_art/train-0000.parquet", repo_type="dataset", token=tok or None)
    t_mus = pq.read_table(
        p_mus,
        columns=["sample_id", "dataset", "source_id", "license_tier", "license", "prompt", "caption", "lucia_scenedoc", "image_spec_json"],
    )
    mus_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    mcols = {c: t_mus[c].to_pylist() for c in t_mus.schema.names}
    for i in range(t_mus.num_rows):
        lt = str(mcols["license_tier"][i] or "cc0_cdla")
        if lt not in PURE_TIERS:
            continue
        pr = str(mcols["prompt"][i] or "")
        cap = str(mcols["caption"][i] or "")
        sd = str(mcols["lucia_scenedoc"][i] or "")
        spec_s = str(mcols["image_spec_json"][i] or "")
        txt = f"{pr} {cap} {sd}"
        if _MUSEUM_BLOCK_RE.search(txt) or not _MUSEUM_COLOR_OK_RE.search(txt):
            continue
        if "http" not in spec_s:
            continue
        try:
            spec = json.loads(spec_s)
        except Exception:
            continue
        urls = spec.get("urls") or ([spec["url"]] if spec.get("url") else [])
        if not urls:
            continue
        orig_sid = str(mcols["sample_id"][i] or f"mus_{i:06d}")
        src_ds = str(mcols["dataset"][i] or "museum")
        row = _parse_scenedoc_to_canonical_row(
            sample_id=f"cc0mus_v2__{orig_sid}",
            dataset="cc0_museum_art_color_v2",
            source=src_ds,
            source_id=str(mcols["source_id"][i] or orig_sid),
            split="train",
            license_tier="cc0_cdla",
            license_str="CC0-1.0",
            scenedoc=sd,
            prompt_fallback=pr,
            caption_fallback=cap,
            wd_tags="",
            width=1024,
            height=1024,
            image_spec={"kind": "url", "urls": list(urls)},
        )
        if row is not None:
            mus_by_src[src_ds].append(row)

    # Interleave across museums (NGA, Met, Cleveland, AIC) so 3,000 target is maximally diverse
    mus_cands: List[Dict[str, Any]] = []
    mkeys = sorted(mus_by_src.keys())
    for k in mkeys:
        rng.shuffle(mus_by_src[k])
    idx_m = {k: 0 for k in mkeys}
    while True:
        progressed = False
        for k in mkeys:
            if idx_m[k] < len(mus_by_src[k]):
                mus_cands.append(mus_by_src[k][idx_m[k]])
                idx_m[k] += 1
                progressed = True
        if not progressed:
            break

    mus_p = out_dir / "cc0_museum_art_color_v2" / "candidates.jsonl"
    mus_p.parent.mkdir(parents=True, exist_ok=True)
    with mus_p.open("w", encoding="utf-8") as fh:
        for r in mus_cands:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["datasets"]["cc0_museum_art_color_v2"] = {
        "candidates": len(mus_cands),
        "target_after_pixel_gate": int(museum_target),
        "by_museum": {k: len(v) for k, v in mus_by_src.items()},
    }
    print(f"[WAVE A.3] cc0_museum_art_color_v2: {len(mus_cands):,} vibrant candidates (target={museum_target:,}) -> {mus_p}", flush=True)

    man_p = out_dir / "wave_a_manifest.json"
    man_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if upload_hf:
        if not tok:
            raise RuntimeError("HF_WRITE_TOKEN / HF_TOKEN required for --upload-hf")
        api = HfApi(token=tok)
        from huggingface_hub import CommitOperationAdd

        ops = [
            CommitOperationAdd(
                path_in_repo=f"{V2_HF_PREFIX}/CHV2_wave7_apache_unseen_bases_v2/rows.jsonl",
                path_or_fileobj=str(w7b_p),
            ),
            CommitOperationAdd(
                path_in_repo=f"{V2_HF_PREFIX}/CHV2_wave7_style9_apache_v2/rows.jsonl",
                path_or_fileobj=str(s9_p),
            ),
            CommitOperationAdd(
                path_in_repo=f"{V2_HF_PREFIX}/CHV2_cc0_museum_art_color_v2/candidates.jsonl",
                path_or_fileobj=str(mus_p),
            ),
            CommitOperationAdd(
                path_in_repo=f"{V2_HF_PREFIX}/wave_a_manifest.json",
                path_or_fileobj=str(man_p),
            ),
        ]
        api.create_commit(
            repo_id=EXTRACTION_REPO,
            repo_type="dataset",
            operations=ops,
            commit_message=(
                f"Core v2 Wave A zero-cost fold-in: {len(w7b_rows)} unseen bases + "
                f"{len(style9_rows)} style9 renders + {len(mus_cands)} CC0 museum color candidates"
            ),
        )
        print(f"[HF UPLOADED] Wave A manifests & rows.jsonl -> {EXTRACTION_REPO}::{V2_HF_PREFIX}/", flush=True)

    return summary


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
    assert remote_p.stat().st_size == lsz, f"Size mismatch on {remote_p}"
    assert _sha256_file(remote_p) == lsha, f"SHA-256 mismatch on {remote_p}"
    return lsz, lsha


def _encode_webp(im: Image.Image, *, max_side: int = 1344, quality: int = 94) -> Tuple[bytes, int, int]:
    im = im.convert("RGB")
    w, h = im.size
    if max_side and max(w, h) > max_side:
        sc = float(max_side) / float(max(w, h))
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=int(quality), method=4)
    return buf.getvalue(), im.size[0], im.size[1]


def _fetch_hf_image(repo: str, path: str, tok: str) -> Optional[Image.Image]:
    from huggingface_hub import hf_hub_download

    try:
        lp = hf_hub_download(repo, path, repo_type="dataset", token=tok or None)
        with Image.open(lp) as im:
            im.load()
            return im.convert("RGB")
    except Exception:
        return None


def _fetch_url_image(urls: Sequence[str], timeout: int = 15) -> Optional[Image.Image]:
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "AbstractPowered-CoreV2-Packer/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                return im.convert("RGB")
        except Exception:
            continue
    return None


def pack_wave_a_to_volume(
    volume_v2_dir: Path,
    *,
    tmp_dir: Path = Path("/tmp/core_v2_wave_a"),
    museum_target: int = 3000,
    max_side: int = 1344,
    webp_q: int = 94,
    rows_per_shard: int = 2000,
    workers: int = 16,
    upload_hf: bool = True,
) -> Dict[str, Any]:
    """Pack all 3 Wave A pools onto `/workspace/datasets/commercial_highres_v2/<ds>/` with SHA-256 verification."""
    from huggingface_hub import HfApi, hf_hub_download

    tok = _hf_token()
    volume_v2_dir = Path(volume_v2_dir)
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}

    def _pack_pool(
        ds: str,
        remote_jsonl: str,
        *,
        is_museum: bool = False,
        target_cap: Optional[int] = None,
    ) -> Dict[str, Any]:
        dst_dir = volume_v2_dir / ds
        done_p = dst_dir / "_DONE.json"
        if done_p.is_file():
            prev = json.loads(done_p.read_text(encoding="utf-8"))
            print(f"[WAVE A SKIP] {ds} already packed ({prev.get('rows', 0):,} rows)", flush=True)
            return prev

        t0 = time.time()
        lp_jsonl = Path(hf_hub_download(EXTRACTION_REPO, remote_jsonl, repo_type="dataset", token=tok or None))
        cand_rows = [json.loads(ln) for ln in lp_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

        buf: List[Dict[str, Any]] = []
        kept_rows: List[Dict[str, Any]] = []
        shards: List[Dict[str, Any]] = []
        shard_idx = 0
        failed = 0
        pixel_rejected = 0

        def _flush() -> None:
            nonlocal shard_idx
            if not buf:
                return
            name = f"shard_{shard_idx:04d}.parquet"
            loc_p = tmp_dir / f"{ds}_{name}"
            rem_p = dst_dir / name
            pq.write_table(pa.Table.from_pylist(buf), loc_p, compression="zstd")
            sz, sha = _mirror_verified(loc_p, rem_p)
            loc_p.unlink(missing_ok=True)
            shards.append({"file": name, "rows": len(buf), "size_bytes": sz, "sha256": sha})
            print(f"  [{ds}] mirrored {name}: {len(buf):,} rows | {sz/(1024**2):.1f} MiB", flush=True)
            buf.clear()
            shard_idx += 1

        def _fetch_one(r: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Image.Image]]:
            spec = r.get("image_spec") or {}
            if spec.get("kind") == "hf_file":
                im = _fetch_hf_image(spec["repo"], spec["path"], tok)
            else:
                im = _fetch_url_image(spec.get("urls") or [])
            return r, im

        batch_sz = max(32, workers * 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for s0 in range(0, len(cand_rows), batch_sz):
                if target_cap is not None and len(kept_rows) >= target_cap:
                    break
                chunk = cand_rows[s0 : s0 + batch_sz]
                for r, im in ex.map(_fetch_one, chunk):
                    if target_cap is not None and len(kept_rows) >= target_cap:
                        break
                    if im is None:
                        failed += 1
                        continue
                    if is_museum and not passes_vibrant_museum_color_pixel_gate(im):
                        pixel_rejected += 1
                        continue
                    wb, w, h = _encode_webp(im, max_side=max_side, quality=webp_q)
                    r["image"] = {"width": w, "height": h}
                    kept_rows.append(r)
                    buf.append({
                        "sample_id": r["sample_id"],
                        "dataset": ds,
                        "source": r["source"],
                        "source_id": r["source_id"],
                        "split": r["split"],
                        "license_tier": r["license_tier"],
                        "license": r["license"],
                        "width": w,
                        "height": h,
                        "image_webp": wb,
                    })
                    if len(buf) >= rows_per_shard:
                        _flush()
        _flush()

        # Mirror verified rows.jsonl sidecar onto volume
        loc_rows = tmp_dir / f"{ds}_rows.jsonl"
        with loc_rows.open("w", encoding="utf-8") as fh:
            for r in kept_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        _mirror_verified(loc_rows, dst_dir / "rows.jsonl")

        if is_museum and upload_hf and tok:
            api = HfApi(token=tok)
            api.upload_file(
                path_or_fileobj=str(loc_rows),
                path_in_repo=f"{V2_HF_PREFIX}/CHV2_{ds}/rows.jsonl",
                repo_id=EXTRACTION_REPO,
                repo_type="dataset",
                commit_message=f"Core v2 Wave A pixel-gated CC0 museum color art: {len(kept_rows):,} rows",
            )
        loc_rows.unlink(missing_ok=True)

        tot_b = sum(s["size_bytes"] for s in shards)
        rec = {
            "dataset": ds,
            "rows": len(kept_rows),
            "failed_fetch": failed,
            "pixel_rejected": pixel_rejected,
            "shards": shards,
            "total_gib": round(tot_b / (1024 ** 3), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        loc_done = tmp_dir / f"{ds}_DONE.json"
        loc_done.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        _mirror_verified(loc_done, done_p)
        loc_done.unlink(missing_ok=True)
        print(f"[WAVE A PACKED] {ds}: {len(kept_rows):,} rows | {rec['total_gib']:.3f} GiB | failed={failed} pix_rej={pixel_rejected}", flush=True)
        return rec

    report["wave7_apache_unseen_bases_v2"] = _pack_pool(
        "wave7_apache_unseen_bases_v2",
        f"{V2_HF_PREFIX}/CHV2_wave7_apache_unseen_bases_v2/rows.jsonl",
    )
    report["wave7_style9_apache_v2"] = _pack_pool(
        "wave7_style9_apache_v2",
        f"{V2_HF_PREFIX}/CHV2_wave7_style9_apache_v2/rows.jsonl",
    )
    report["cc0_museum_art_color_v2"] = _pack_pool(
        "cc0_museum_art_color_v2",
        f"{V2_HF_PREFIX}/CHV2_cc0_museum_art_color_v2/candidates.jsonl",
        is_museum=True,
        target_cap=int(museum_target),
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bm = sub.add_parser("build-manifests", help="Build Wave A canonical rows.jsonl + museum candidates")
    p_bm.add_argument("--out-dir", default="/tmp/core_v2_wave_a_manifests")
    p_bm.add_argument("--style9-cap", type=int, default=3500)
    p_bm.add_argument("--museum-target", type=int, default=3000)
    p_bm.add_argument("--seed", type=int, default=20261221)
    p_bm.add_argument("--upload-hf", action="store_true")

    p_pk = sub.add_parser("pack-volume", help="Pack Wave A WebP shards onto RunPod Global Volume")
    p_pk.add_argument("--volume-v2-dir", default="/workspace/datasets/commercial_highres_v2")
    p_pk.add_argument("--tmp-dir", default="/tmp/core_v2_wave_a_pack")
    p_pk.add_argument("--museum-target", type=int, default=3000)
    p_pk.add_argument("--max-side", type=int, default=1344)
    p_pk.add_argument("--webp-q", type=int, default=94)
    p_pk.add_argument("--workers", type=int, default=16)
    p_pk.add_argument("--no-upload-hf", action="store_true")

    args = ap.parse_args()
    if args.cmd == "build-manifests":
        res = build_wave_a_manifests(
            Path(args.out_dir),
            style9_cap=args.style9_cap,
            museum_target=args.museum_target,
            seed=args.seed,
            upload_hf=args.upload_hf,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.cmd == "pack-volume":
        res = pack_wave_a_to_volume(
            Path(args.volume_v2_dir),
            tmp_dir=Path(args.tmp_dir),
            museum_target=args.museum_target,
            max_side=args.max_side,
            webp_q=args.webp_q,
            workers=args.workers,
            upload_hf=(not args.no_upload_hf),
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
