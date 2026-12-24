#!/usr/bin/env python3
"""Zero-Pixel Columnar Prompt Sweep, MiniLM-L6-v2 Geometric Audit & Token Load Balancer.

Sweeps all text & metadata columns across `AbstractPhil/lucia-diffusion-train-set` (17 splits, 614 shards)
and `AbstractPhil/synth-image` (15 splits, 108 shards) via parallel HTTP Range Parquet projection
(zero WebP image bytes downloaded), then computes:
  1. Lexical & token-budget inventory (top content words, bigrams, trigrams, WD14 tags, Zipf/Gini, token buckets).
  2. Top semantic associations (PPMI word pairs, Medium<->Subject/Lighting entanglement, sparse cross-product gaps).
  3. Structured conditioning systems (6 SceneDoc facets + 7 visual/conditioning systems, real vs synth shares).
  4. Full-corpus `sentence-transformers/all-MiniLM-L6-v2` (384-d unit-hypersphere) geometric analysis via ONNX Runtime:
     - Global SVD isotropy, effective rank, hubness, and 32x32 split-centroid cosine similarity matrix.
     - 128-attractor spherical K-Means discovering densest "gravity wells" and sparsest high-value geometric islands.
     - Exact global nearest-neighbor similarity & cross-split semantic redundancy audit.
  5. Production Dual-Axis Token & Geometric Load Balancer (`sample_weights.parquet`, `load_balancer_config.json`,
     `load_balancer_report.json`, and reusable `minilm_l6_embeddings_fp16.npy`).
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
import math
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Constants, Stopwords & Structured System Taxonomy
# ---------------------------------------------------------------------------

DEFAULT_REPOS: Tuple[str, ...] = (
    "AbstractPhil/lucia-diffusion-train-set",
    "AbstractPhil/synth-image",
)

MINILM_REPO = "sentence-transformers/all-MiniLM-L6-v2"

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "will", "would", "could", "should", "may", "might", "can", "it", "its", "this",
    "that", "these", "those", "there", "their", "they", "them", "he", "him", "his", "she", "her",
    "hers", "we", "our", "you", "your", "into", "onto", "over", "under", "above", "below", "near",
    "around", "through", "between", "across", "along", "behind", "beside", "against", "within",
    "without", "out", "up", "down", "off", "all", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "also", "one", "two", "three", "four", "five", "single", "several", "many", "small", "large",
    "slightly", "gently", "softly", "visible", "shown", "framed", "scene", "image", "photo",
    "photograph", "picture", "view", "shot", "frame", "left", "right", "center", "middle", "top",
    "bottom", "front", "back", "side", "edge", "area", "part", "section", "lower", "upper",
    "background", "foreground", "midground", "sits", "stands", "rests", "hangs", "lies", "occupies",
    "fills", "rises", "extends", "runs", "faces", "holds", "wears", "wearing", "standing", "sitting",
    "resting", "placed", "positioned", "set", "seen", "looking", "toward", "towards", "away", "while",
    "where", "which", "who", "whose", "what", "when", "then", "here", "about", "like", "made",
    "using", "used", "with", "see", "hold", "place", "light", "feel", "check", "none", "true", "false",
})

WORD_RE = re.compile(r"[a-z][a-z0-9'-]{1,28}")
NON_LATIN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u0370-\u03ff]")
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
SCENEDOC_FACETS = ("see", "hold", "place", "light", "feel", "check")

# Ordered system matchers (each sample can activate multiple systems across axes)
MEDIUM_SYSTEMS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("claymation_miniature", re.compile(r"\b(claymation|stop[- ]motion|plasticine|miniature|diorama|felt|plush|papercut|voxel|toy figurine)\b", re.I)),
    ("anime_2d", re.compile(r"\b(anime|manga|cel[- ]shad\w*|booru|chibi|waifu|visual novel|2d animation)\b", re.I)),
    ("cartoon_illustration", re.compile(r"\b(cartoon|comic book|ligne[- ]claire|storybook|gouache|watercolor|woodblock|vector art|illustration|illustrated|painterly|sketch)\b", re.I)),
    ("3d_cgi_pbr", re.compile(r"\b(3d render|cgi|blender|octanerender|pbr|isometric|cutaway|procedural 3d|objaverse|infinigen|studio render)\b", re.I)),
    ("bw_lineart", re.compile(r"\b(lineart|line art|black[- ]and[- ]white ink|monochrome sketch|pen and ink|engraving|coloring page)\b", re.I)),
    ("museum_fine_art", re.compile(r"\b(oil painting|canvas painting|museum|fresco|baroque|impressionist|renaissance|sculpture|marble statue|bronze statue)\b", re.I)),
    ("typography_graphic", re.compile(r"\b(poster|typography|glyph card|book cover|magazine cover|signboard|neon sign|street sign|banner|menu board|billboard|label|plaque)\b", re.I)),
    ("real_photography", re.compile(r"\b(photograph|photo|dslr|35mm|50mm|85mm|candid|documentary|editorial|portrait photo|street photo|macro photo|wildlife)\b", re.I)),
)

SUBJECT_SYSTEMS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("human_hands_action", re.compile(r"\b(hand|hands|fingers|holding|gripping|crafting|cooking|playing|typing|writing|pouring|cutting|juggling|climbing|skateboard\w*|surfing|skiing|tennis|running|jumping|dancing)\b", re.I)),
    ("human_portrait", re.compile(r"\b(man|woman|person|people|portrait|face|smiling|crowd|couple|performer|musician|chef|athlete|model|bride|groom|dancer)\b", re.I)),
    ("animals_wildlife", re.compile(r"\b(dog|cat|bird|horse|giraffe|zebra|elephant|bear|deer|fox|owl|butterfly|bee|spider|insect|fish|penguin|koala|otter|wildlife|animal|kitten|puppy|squirrel|duck|swan)\b", re.I)),
    ("architecture_interiors", re.compile(r"\b(building|architecture|facade|street|alley|bridge|tower|church|cathedral|temple|house|cottage|cabin|interior|room|kitchen|bedroom|living room|library|cafe|shop|storefront|staircase|archway|courtyard)\b", re.I)),
    ("vehicles_transit", re.compile(r"\b(car|truck|bus|train|locomotive|tram|bicycle|motorcycle|scooter|boat|ship|sailboat|airplane|jet|helicopter|ferry|van|camper|station|harbor|highway)\b", re.I)),
    ("food_tabletop", re.compile(r"\b(food|plate|bowl|mug|cup|coffee|tea|bread|cake|pizza|fruit|lemon|tomato|vegetable|salad|dish|meal|tabletop|kitchen table|restaurant|bakery|market stall)\b", re.I)),
    ("nature_landscape_flora", re.compile(r"\b(mountain|forest|tree|trees|river|lake|ocean|sea|beach|coast|cliff|desert|canyon|valley|waterfall|flower|blossom|leaf|leaves|grass|mushroom|moss|cactus|garden|park|sky|clouds|snow)\b", re.I)),
    ("objects_products", re.compile(r"\b(watch|clock|book|books|lamp|lantern|vase|bottle|chair|bench|table|desk|camera|computer|monitor|knife|pen|compass|box|bag|umbrella|mirror|sculpture|statue|instrument|violin|guitar)\b", re.I)),
)

LIGHTING_SYSTEMS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("night_lowlight_neon", re.compile(r"\b(night|twilight|dusk|blue hour|moonlight|candlelit|lantern|neon|streetlamp|dark sky|dimly lit|low[- ]light|evening)\b", re.I)),
    ("golden_hour_warm", re.compile(r"\b(golden hour|sunset|sunrise|warm sunlight|amber|late afternoon|sunbeams|warm glow|dawn)\b", re.I)),
    ("overcast_rain_fog", re.compile(r"\b(overcast|rain|rainy|wet|mist|misty|fog|foggy|cloudy|storm|snow|snowy|winter|diffused)\b", re.I)),
    ("studio_controlled", re.compile(r"\b(studio lighting|softbox|white background|seamless backdrop|clean studio|product photo|directional key light|tabletop macro)\b", re.I)),
    ("natural_daylight", re.compile(r"\b(daylight|sunlight|sunny|bright|natural light|afternoon|morning light|window light|clear sky)\b", re.I)),
)

CAMERA_SYSTEMS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("close_up_macro", re.compile(r"\b(close[- ]up|macro|extreme close|tight shot|detail shot|shallow depth of field|bokeh)\b", re.I)),
    ("wide_establishing", re.compile(r"\b(wide[- ]angle|wide shot|panoramic|establishing|landscape view|sweeping|aerial|bird'?s[- ]eye|overhead|top[- ]down)\b", re.I)),
    ("low_high_angle", re.compile(r"\b(low[- ]angle|worm'?s[- ]eye|looking up|high[- ]angle|looking down|dutch angle|tilted|three[- ]quarter|isometric|profile)\b", re.I)),
    ("medium_eye_level", re.compile(r"\b(eye[- ]level|medium shot|waist[- ]up|full[- ]body|centered|straight[- ]on|frontal)\b", re.I)),
)

REAL_SPLIT_HINT = frozenset({
    "megalith_cc0_v3", "pd12m_wikimedia_modern_cc0", "pd12m_inaturalist_cc0",
    "pxhere_cc0_v3", "pxhere_cc0_v2", "pd12m_modern_w2", "pd12m_highres",
})

THREED_ART_SPLITS = frozenset({
    "arb_objaverse_cc0_v2", "infinigen_3d_v2_clean", "cc0_museum_art_color_v2", "bw_lineart_apache_v2",
})

# Token length bucket boundaries (for DDP microbatch padding efficiency)
TOKEN_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("tok_0_32", 0, 32),
    ("tok_33_64", 33, 64),
    ("tok_65_128", 65, 128),
    ("tok_129_192", 129, 192),
    ("tok_193_256", 193, 256),
    ("tok_257_plus", 257, 10**9),
)


# ---------------------------------------------------------------------------
# Zero-Pixel HTTP Range Parquet Reader
# ---------------------------------------------------------------------------

def _hf_token() -> str:
    for k in ("HF_WRITE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    for p in ("/home/antigravity/.cache/huggingface/token", "/root/.cache/huggingface/token"):
        if os.path.isfile(p):
            return Path(p).read_text(encoding="utf-8").strip()
    return ""


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range file for zero-pixel PyArrow Parquet column projection."""

    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 30):
        self._headers = dict(headers or {})
        self._timeout = timeout
        req = urllib.request.Request(url, headers=self._headers, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self._size = int(resp.headers["Content-Length"])
            self._final_url = resp.geturl()
        self._pos = 0
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self._pos = max(0, min(self._size, self._pos))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:
        n = len(b)
        if self._pos >= self._size or n == 0:
            return 0
        end = min(self._size - 1, self._pos + n - 1)
        req = urllib.request.Request(self._final_url, headers={"Range": f"bytes={self._pos}-{end}"})
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = resp.read()
        k = len(data)
        b[:k] = data
        self._pos += k
        self.bytes_read += k
        return k


_SCENEDOC_FACET_SET = frozenset(SCENEDOC_FACETS)
HAS_3D_RE = re.compile(
    r"\b(depth of field|perspective|vanishing point|contact shadow|reflection|refraction|foreground|midground)\b",
    re.I,
)


def _extract_scenedoc_facets(sd: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not sd:
        return out
    cur_k: Optional[str] = None
    buf: List[str] = []
    for raw_ln in sd.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        head, sep, tail = ln.partition(":")
        hk = head.strip().lower() if sep else ""
        if sep and hk in _SCENEDOC_FACET_SET:
            if cur_k is not None:
                out[cur_k] = " ".join(buf).strip()
            cur_k = hk
            t = tail.strip()
            buf = [t] if t else []
        elif cur_k is not None:
            buf.append(ln)
    if cur_k is not None:
        out[cur_k] = " ".join(buf).strip()
    return out


def _primary_prompt_from_row(row: Dict[str, Any], repo: str) -> Tuple[str, str, str, str]:
    """Return `(primary_prompt, caption_text, scenedoc_text, wd_tags_text)` cleanly across both schemas."""
    sd = str(row.get("scenedoc") or "").strip()
    wd = str(row.get("wd_tags") or "").strip()
    if repo.endswith("synth-image"):
        sp = str(row.get("simple_prompt") or "").strip()
        gp = str(row.get("generation_prompt") or "").strip()
        primary = sp or gp
        cap = gp or sp
    else:
        pr = str(row.get("prompt") or "").strip()
        ca = str(row.get("caption") or "").strip()
        primary = pr or ca
        cap = ca or pr
    if not primary and sd:
        facets = _extract_scenedoc_facets(sd)
        primary = facets.get("see") or sd[:320]
    if not cap:
        cap = primary
    return primary, cap, sd, wd


def _read_one_hf_shard_text_only(
    repo: str,
    rel_path: str,
    tok: str,
    retries: int = 4,
) -> Tuple[List[Dict[str, Any]], int]:
    """Read ONLY text/metadata columns of one remote HF Parquet shard via HTTP Range requests."""
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo, rel_path, repo_type="dataset")
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            rf = HTTPRangeFile(url, headers=headers, timeout=45)
            br = io.BufferedReader(rf, buffer_size=256 * 1024)
            pf = pq.ParquetFile(br)
            avail = {f.name for f in pf.schema_arrow}
            want = [
                c for c in (
                    "sample_id", "split_name", "domain_group", "split_group", "split_partition",
                    "source", "origin_dataset", "license_tier", "prompt", "caption",
                    "simple_prompt", "generation_prompt", "scenedoc", "wd_tags",
                    "width", "height", "aspect_bucket", "gap_bucket", "prompt_type",
                )
                if c in avail
            ]
            tbl = pf.read(columns=want)
            raw_rows = tbl.to_pylist()
            split_fallback = rel_path.split("/")[1] if "/" in rel_path else "default"
            norm_rows: List[Dict[str, Any]] = []
            for r in raw_rows:
                primary, cap, sd, wd = _primary_prompt_from_row(r, repo)
                sp_name = str(r.get("split_name") or split_fallback)
                dom_grp = str(r.get("domain_group") or r.get("split_group") or "")
                norm_rows.append({
                    "repo": repo,
                    "split_name": sp_name,
                    "domain_group": dom_grp,
                    "sample_id": str(r.get("sample_id") or ""),
                    "source": str(r.get("source") or r.get("origin_dataset") or sp_name),
                    "license_tier": str(r.get("license_tier") or ""),
                    "aspect_bucket": str(r.get("aspect_bucket") or ""),
                    "width": int(r.get("width") or 0),
                    "height": int(r.get("height") or 0),
                    "prompt": primary,
                    "caption": cap,
                    "scenedoc": sd,
                    "wd_tags": wd,
                })
            return norm_rows, rf.bytes_read
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed range-reading {repo}/{rel_path} after {retries} tries: {last_err}")


def sweep_hf_columnar_prompts(
    repos: Sequence[str],
    *,
    cache_parquet: Path,
    workers: int = 24,
    max_shards_per_split: int = 0,
) -> pa.Table:
    """Sweep all text columns across all splits of `repos` using zero-pixel HTTP Range projection."""
    if cache_parquet.is_file() and cache_parquet.stat().st_size > 1000:
        print(f"[SWEEP] Loading cached columnar text table from {cache_parquet}...", flush=True)
        return pq.read_table(cache_parquet)

    from huggingface_hub import HfApi

    t0 = time.time()
    tok = _hf_token()
    api = HfApi(token=tok)
    jobs: List[Tuple[str, str]] = []
    for repo in repos:
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
        by_sp: Dict[str, List[str]] = collections.defaultdict(list)
        for f in files:
            sp = f.split("/")[1] if "/" in f else "root"
            by_sp[sp].append(f)
        for sp, fl in sorted(by_sp.items()):
            take = fl[:max_shards_per_split] if max_shards_per_split > 0 else fl
            for f in take:
                jobs.append((repo, f))

    print(f"[SWEEP] Zero-pixel HTTP Range sweep across {len(jobs)} shards ({len(repos)} repos, workers={workers})...", flush=True)
    all_rows: List[Dict[str, Any]] = []
    total_bytes = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(workers)) as ex:
        futs = {ex.submit(_read_one_hf_shard_text_only, repo, rel, tok): (repo, rel) for repo, rel in jobs}
        for fut in concurrent.futures.as_completed(futs):
            rows, nbytes = fut.result()
            all_rows.extend(rows)
            total_bytes += nbytes
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(
                    f"  [SWEEP] {done}/{len(jobs)} shards | rows={len(all_rows):,} | "
                    f"net={total_bytes / 1e6:.1f} MB | {time.time() - t0:.1f}s",
                    flush=True,
                )

    # Deterministic order for reproducible clustering & sample_weights alignment
    all_rows.sort(key=lambda r: (r["repo"], r["split_name"], r["sample_id"]))
    tbl = pa.Table.from_pylist(all_rows)
    cache_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_parquet.with_suffix(".tmp.parquet")
    pq.write_table(tbl, tmp_p, compression="zstd", compression_level=3)
    os.replace(tmp_p, cache_parquet)
    print(
        f"[SWEEP] Saved {tbl.num_rows:,} text rows ({cache_parquet.stat().st_size / 1e6:.1f} MB zstd) "
        f"downloading only {total_bytes / 1e6:.1f} MB across {len(jobs)} shards in {time.time() - t0:.1f}s!",
        flush=True,
    )
    return tbl


# ---------------------------------------------------------------------------
# Statistics Helpers (Gini, Entropy, Token Buckets)
# ---------------------------------------------------------------------------

def gini_coefficient(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    x = x[x >= 0]
    if x.size == 0 or x.sum() <= 0:
        return 0.0
    xs = np.sort(x)
    n = xs.size
    cum = np.cumsum(xs)
    return float((n + 1.0 - 2.0 * np.sum(cum) / cum[-1]) / n)


def normalized_entropy(counts: np.ndarray) -> Tuple[float, float]:
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0]
    if c.size <= 1:
        return 0.0, float(c.size)
    p = c / c.sum()
    h = float(-np.sum(p * np.log(p)))
    return float(h / math.log(c.size)), float(math.exp(h))


def _token_bucket_name(n_toks: int) -> str:
    for name, lo, hi in TOKEN_BUCKETS:
        if lo <= n_toks <= hi:
            return name
    return TOKEN_BUCKETS[-1][0]


def _classify_row_systems(
    prompt: str,
    caption: str,
    scenedoc: str,
    wd_tags: str,
    split_name: str,
    domain_group: str,
) -> Dict[str, Any]:
    """Extract structured systems & facet inventory for a single corpus row."""
    facets = _extract_scenedoc_facets(scenedoc)
    joined = f"{prompt} {caption} {facets.get('see', '')} {facets.get('hold', '')} {facets.get('light', '')} {facets.get('feel', '')}"
    joined_all = f"{joined} {wd_tags} {facets.get('check', '')}"

    # Medium / visual style (use explicit split prior where unambiguous, plus lexical matches)
    media: List[str] = []
    if split_name in ("wave_c_z_anime_distill8", "wave_c_z_anime_clear"):
        media.append("anime_2d")
    elif split_name in ("wave_c_z_cartoon_saturday", "v11_anime_storybook"):
        media.append("cartoon_illustration")
    elif split_name in ("infinigen_3d_v2_clean", "arb_objaverse_cc0_v2", "apply_texture_qwen"):
        media.append("3d_cgi_pbr")
    elif split_name == "cc0_museum_art_color_v2":
        media.append("museum_fine_art")
    elif split_name == "bw_lineart_apache_v2":
        media.append("bw_lineart")
    elif split_name in ("wave_d_z_text_scenes", "wave_d_synth_glyph_cards"):
        media.append("typography_graphic")
    elif split_name in REAL_SPLIT_HINT:
        media.append("real_photography")

    for name, pat in MEDIUM_SYSTEMS:
        if name not in media and pat.search(joined):
            media.append(name)
    if not media:
        media.append("real_photography" if "real" in domain_group.lower() else "other_unclassified")

    subjects = [name for name, pat in SUBJECT_SYSTEMS if pat.search(joined)]
    if not subjects:
        subjects = ["other_subject"]

    lighting = [name for name, pat in LIGHTING_SYSTEMS if pat.search(joined)]
    if not lighting:
        lighting = ["unspecified_lighting"]

    cameras = [name for name, pat in CAMERA_SYSTEMS if pat.search(joined)]
    if not cameras:
        cameras = ["unspecified_camera"]

    # OCR / multilingual text system
    has_ocr_tag = ("visible_text_ocr" in wd_tags) or ("ocr:" in facets.get("check", "").lower()) or (split_name in ("wave_d_z_text_scenes", "wave_d_synth_glyph_cards"))
    has_nonlatin = ("has_non_latin_text" in wd_tags) or bool(NON_LATIN_RE.search(joined_all))
    has_cjk = ("script:chinese_cjk" in wd_tags) or ("script:japanese_kana" in wd_tags) or bool(CJK_RE.search(joined_all))
    if has_cjk:
        text_sys = "ocr_cjk_multilingual"
    elif has_nonlatin:
        text_sys = "ocr_other_nonlatin"
    elif split_name in ("wave_d_z_text_scenes", "wave_d_synth_glyph_cards"):
        text_sys = "typography_rendered_wave_d"
    elif has_ocr_tag or "text" in wd_tags or "sign" in joined.lower():
        text_sys = "ocr_english_latin_signage"
    else:
        text_sys = "text_free_scene"

    # 3D / depth grounding system
    has_3d = (
        split_name in ("infinigen_3d_v2_clean", "arb_objaverse_cc0_v2", "apply_texture_qwen")
        or "3d_cgi_pbr" in media
        or "claymation_miniature" in media
        or bool(HAS_3D_RE.search(joined))
    )

    is_real_photo = split_name in REAL_SPLIT_HINT
    is_3d_art = split_name in THREED_ART_SPLITS

    return {
        "facets_present": [k for k in SCENEDOC_FACETS if facets.get(k)],
        "media": media,
        "primary_medium": media[0],
        "subjects": subjects,
        "primary_subject": subjects[0],
        "lighting": lighting,
        "primary_lighting": lighting[0],
        "cameras": cameras,
        "primary_camera": cameras[0],
        "text_system": text_sys,
        "has_3d_cues": has_3d,
        "is_real_photo": is_real_photo,
        "is_3d_art": is_3d_art,
    }


def analyze_lexical_associations_and_systems(
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[List[str]]]:
    """Full-corpus lexical, association (PPMI), and structured system audit across all rows."""
    t0 = time.time()
    n = len(rows)
    word_df: collections.Counter[str] = collections.Counter()
    word_tf: collections.Counter[str] = collections.Counter()
    word_split_counts: Dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    bigram_df: collections.Counter[Tuple[str, str]] = collections.Counter()
    trigram_df: collections.Counter[Tuple[str, str, str]] = collections.Counter()
    tag_df: collections.Counter[str] = collections.Counter()
    split_counts: collections.Counter[str] = collections.Counter()
    aspect_counts: collections.Counter[str] = collections.Counter()
    token_bucket_counts: collections.Counter[str] = collections.Counter()

    facet_counts: collections.Counter[str] = collections.Counter()
    medium_counts: collections.Counter[str] = collections.Counter()
    subject_counts: collections.Counter[str] = collections.Counter()
    lighting_counts: collections.Counter[str] = collections.Counter()
    camera_counts: collections.Counter[str] = collections.Counter()
    text_sys_counts: collections.Counter[str] = collections.Counter()
    medium_real_counts: collections.Counter[str] = collections.Counter()
    subject_real_counts: collections.Counter[str] = collections.Counter()
    med_subj_cooc: collections.Counter[Tuple[str, str]] = collections.Counter()
    med_light_cooc: collections.Counter[Tuple[str, str]] = collections.Counter()

    prompt_tok_lens = np.zeros(n, dtype=np.int32)
    scenedoc_tok_lens = np.zeros(n, dtype=np.int32)
    split_tok_sums: collections.Counter[str] = collections.Counter()

    row_meta: List[Dict[str, Any]] = []
    row_content_words: List[List[str]] = []

    for i, r in enumerate(rows):
        pr = r["prompt"]
        ca = r["caption"]
        sd = r["scenedoc"]
        wd = r["wd_tags"]
        sp = r["split_name"]
        dg = r["domain_group"]

        split_counts[sp] += 1
        aspect_counts[r["aspect_bucket"] or "unknown"] += 1

        # Token length estimate (Qwen3.5 subword ~ 1.28x whitespace words)
        pr_ws = len(pr.split())
        sd_ws = len(sd.split())
        pr_tok = int(round(pr_ws * 1.28))
        sd_tok = int(round(sd_ws * 1.28))
        prompt_tok_lens[i] = pr_tok
        scenedoc_tok_lens[i] = sd_tok
        split_tok_sums[sp] += max(pr_tok, sd_tok)
        tb = _token_bucket_name(max(pr_tok, sd_tok))
        token_bucket_counts[tb] += 1

        # Content words from primary prompt + caption (avoid repeating identical strings)
        text_for_lex = pr if (pr == ca or not ca) else f"{pr} {ca}"
        raw_words = WORD_RE.findall(text_for_lex.lower())
        cwords = [w for w in raw_words if w not in STOPWORDS and len(w) >= 3]
        uniq_cwords = list(dict.fromkeys(cwords))
        row_content_words.append(uniq_cwords[:24])

        for w in cwords:
            word_tf[w] += 1
        for w in uniq_cwords:
            word_df[w] += 1
            if len(word_split_counts[w]) < 40:
                word_split_counts[w][sp] += 1

        # Bigrams & trigrams on consecutive content words
        if len(cwords) >= 2:
            seen_bg: set[Tuple[str, str]] = set()
            for a, b in zip(cwords, cwords[1:]):
                if a != b:
                    bg = (a, b)
                    if bg not in seen_bg:
                        seen_bg.add(bg)
                        bigram_df[bg] += 1
        if len(cwords) >= 3:
            seen_tg: set[Tuple[str, str, str]] = set()
            for a, b, c in zip(cwords, cwords[1:], cwords[2:]):
                if a != b and b != c:
                    tg = (a, b, c)
                    if tg not in seen_tg:
                        seen_tg.add(tg)
                        trigram_df[tg] += 1

        # WD14 tags
        if wd:
            for t in wd.split(","):
                ts = t.strip().lower()
                if ts:
                    tag_df[ts] += 1

        sys_info = _classify_row_systems(pr, ca, sd, wd, sp, dg)
        for fk in sys_info["facets_present"]:
            facet_counts[fk] += 1
        for m in sys_info["media"]:
            medium_counts[m] += 1
            if sys_info["is_real_photo"]:
                medium_real_counts[m] += 1
        for s in sys_info["subjects"]:
            subject_counts[s] += 1
            if sys_info["is_real_photo"]:
                subject_real_counts[s] += 1
        for l_sys in sys_info["lighting"]:
            lighting_counts[l_sys] += 1
        for c_sys in sys_info["cameras"]:
            camera_counts[c_sys] += 1
        text_sys_counts[sys_info["text_system"]] += 1

        pm = sys_info["primary_medium"]
        ps = sys_info["primary_subject"]
        pl = sys_info["primary_lighting"]
        med_subj_cooc[(pm, ps)] += 1
        med_light_cooc[(pm, pl)] += 1

        row_meta.append({
            "prompt_tokens": pr_tok,
            "scenedoc_tokens": sd_tok,
            "token_bucket": tb,
            **sys_info,
        })

    # Pass 2: High-support word-pair PPMI associations across top-600 vocabulary
    top_vocab = [w for w, _ in word_df.most_common(600)]
    vocab_set = set(top_vocab)
    pair_cooc: collections.Counter[Tuple[str, str]] = collections.Counter()
    for uwords in row_content_words:
        kept = sorted(w for w in uwords if w in vocab_set)[:14]
        m_len = len(kept)
        for idx_a in range(m_len):
            wa = kept[idx_a]
            for idx_b in range(idx_a + 1, m_len):
                pair_cooc[(wa, kept[idx_b])] += 1

    min_cooc = max(25, int(n * 0.0006))  # ~250 on 417k corpus, scales down automatically for unit tests
    pmi_pairs: List[Dict[str, Any]] = []
    for (wa, wb), cab in pair_cooc.items():
        if cab < min_cooc:
            continue
        p_ab = cab / n
        p_a = word_df[wa] / n
        p_b = word_df[wb] / n
        pmi = math.log2(max(1e-12, p_ab / (p_a * p_b)))
        lift = p_ab / (p_a * p_b)
        if pmi > 1.2:
            pmi_pairs.append({
                "pair": f"{wa} + {wb}",
                "word_a": wa,
                "word_b": wb,
                "cooc": int(cab),
                "pmi_bits": round(pmi, 3),
                "lift": round(lift, 2),
                "score": round(pmi * math.log10(cab + 1), 3),
            })
    pmi_pairs.sort(key=lambda d: (-d["pmi_bits"], -d["cooc"]))
    top_pmi_by_strength = pmi_pairs[:40]
    top_pmi_by_impact = sorted(pmi_pairs, key=lambda d: (-d["score"], -d["cooc"]))[:40]

    # Medium <-> Subject entanglement & missing cells
    med_totals = collections.Counter()
    subj_totals = collections.Counter()
    for (pm, ps), cnt in med_subj_cooc.items():
        med_totals[pm] += cnt
        subj_totals[ps] += cnt

    entanglements: List[Dict[str, Any]] = []
    missing_cross: List[Dict[str, Any]] = []
    for pm, mc in med_totals.items():
        if mc < max(20, int(n * 0.002)):
            continue
        for ps, sc in subj_totals.items():
            if sc < max(20, int(n * 0.005)) or ps == "other_subject":
                continue
            obs = med_subj_cooc.get((pm, ps), 0)
            exp = (mc * sc) / max(1, n)
            ratio = obs / max(1e-6, exp)
            entry = {
                "medium": pm,
                "subject": ps,
                "observed": int(obs),
                "expected_independent": round(exp, 1),
                "lift": round(ratio, 2),
            }
            if obs >= max(10, int(n * 0.0005)) and ratio >= 1.5:
                entanglements.append(entry)
            elif exp >= max(5.0, n * 0.0005) and ratio <= 0.35:
                missing_cross.append(entry)
    entanglements.sort(key=lambda d: (-d["lift"], -d["observed"]))
    missing_cross.sort(key=lambda d: (d["lift"], -d["expected_independent"]))

    # Top content words with split-dominance diagnostics
    top_words_out: List[Dict[str, Any]] = []
    for w, df in word_df.most_common(60):
        sc_map = word_split_counts[w]
        dom_sp, dom_cnt = sc_map.most_common(1)[0] if sc_map else ("", 0)
        h_norm, eff_splits = normalized_entropy(np.array(list(sc_map.values()), dtype=np.float64))
        top_words_out.append({
            "word": w,
            "doc_freq": int(df),
            "doc_pct": round(100.0 * df / max(1, n), 2),
            "term_freq": int(word_tf[w]),
            "dominant_split": dom_sp,
            "dominant_split_share": round(dom_cnt / max(1, df), 3),
            "effective_splits": round(eff_splits, 2),
            "split_entropy_norm": round(h_norm, 3),
        })

    # Zipf / Gini over top-5000 content words
    df_arr = np.array([c for _, c in word_df.most_common(5000)], dtype=np.float64)
    w_gini = gini_coefficient(df_arr)
    w_hnorm, w_neff = normalized_entropy(df_arr)
    # Zipf slope via log-log regression on ranks 10..min(2000, len)
    zipf_slope = 0.0
    if df_arr.size >= 30:
        hi = min(2000, df_arr.size)
        ranks = np.arange(10, hi, dtype=np.float64)
        ys = np.log(df_arr[9 : hi - 1] + 1e-9)
        xs = np.log(ranks)
        zipf_slope = float(-np.polyfit(xs, ys, 1)[0])

    def _sys_table(cnts: collections.Counter[str], real_cnts: Optional[collections.Counter[str]] = None) -> List[Dict[str, Any]]:
        out = []
        for k, v in cnts.most_common():
            rec = {"system": k, "count": int(v), "pct_of_corpus": round(100.0 * v / max(1, n), 2)}
            if real_cnts is not None:
                rec["real_photo_pct"] = round(100.0 * real_cnts.get(k, 0) / max(1, v), 1)
            out.append(rec)
        return out

    summary = {
        "total_rows": int(n),
        "elapsed_s": round(time.time() - t0, 1),
        "unique_content_words": int(len(word_df)),
        "unique_wd_tags": int(len(tag_df)),
        "vocab_gini_top5k": round(w_gini, 4),
        "vocab_entropy_norm_top5k": round(w_hnorm, 4),
        "vocab_effective_size_top5k": round(w_neff, 1),
        "zipf_alpha": round(zipf_slope, 3),
        "token_budget": {
            "prompt_tokens_p10_p50_p90_p99": [int(x) for x in np.percentile(prompt_tok_lens, [10, 50, 90, 99])] if n else [],
            "scenedoc_tokens_p10_p50_p90_p99": [int(x) for x in np.percentile(scenedoc_tok_lens, [10, 50, 90, 99])] if n else [],
            "total_estimated_tokens": int(np.maximum(prompt_tok_lens, scenedoc_tok_lens).sum()),
            "token_buckets": {k: int(token_bucket_counts.get(k, 0)) for k, _, _ in TOKEN_BUCKETS},
            "mean_tokens_by_split": {sp: round(split_tok_sums[sp] / max(1, cnt), 1) for sp, cnt in split_counts.most_common()},
        },
        "top_words": top_words_out,
        "top_bigrams": [{"bigram": f"{a} {b}", "doc_freq": int(c), "doc_pct": round(100.0 * c / max(1, n), 2)} for (a, b), c in bigram_df.most_common(40)],
        "top_trigrams": [{"trigram": f"{a} {b} {c}", "doc_freq": int(cnt), "doc_pct": round(100.0 * cnt / max(1, n), 2)} for (a, b, c), cnt in trigram_df.most_common(25)],
        "top_wd_tags": [{"tag": t, "doc_freq": int(c), "doc_pct": round(100.0 * c / max(1, n), 2)} for t, c in tag_df.most_common(50)],
        "top_associations_by_impact": top_pmi_by_impact[:35],
        "top_associations_by_pmi": top_pmi_by_strength[:35],
        "medium_subject_entanglements": entanglements[:30],
        "missing_medium_subject_cells": missing_cross[:25],
        "systems": {
            "scenedoc_facets": {fk: {"count": int(facet_counts[fk]), "pct": round(100.0 * facet_counts[fk] / max(1, n), 2)} for fk in SCENEDOC_FACETS},
            "medium_style": _sys_table(medium_counts, medium_real_counts),
            "subject_archetype": _sys_table(subject_counts, subject_real_counts),
            "lighting_optics": _sys_table(lighting_counts),
            "camera_framing": _sys_table(camera_counts),
            "text_ocr_script": _sys_table(text_sys_counts),
            "aspect_buckets": _sys_table(aspect_counts),
            "splits": [{"split": sp, "count": int(c), "pct": round(100.0 * c / max(1, n), 2)} for sp, c in split_counts.most_common()],
        },
    }
    return summary, row_meta, row_content_words


# ---------------------------------------------------------------------------
# Fast CPU ONNX MiniLM-L6-v2 Embedder
# ---------------------------------------------------------------------------

def _pick_minilm_onnx_filename() -> str:
    """Select the fastest hardware-supported ONNX artifact from sentence-transformers/all-MiniLM-L6-v2."""
    cpuinfo = ""
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        pass
    if "avx512_vnni" in cpuinfo:
        return "onnx/model_qint8_avx512_vnni.onnx"
    if "avx512f" in cpuinfo:
        return "onnx/model_qint8_avx512.onnx"
    if "avx2" in cpuinfo:
        return "onnx/model_quint8_avx2.onnx"
    return "onnx/model_O3.onnx"


def embed_prompts_minilm_onnx(
    texts: Sequence[str],
    *,
    cache_npy: Path,
    max_length: int = 96,
    batch_size: int = 256,
    onnx_file: Optional[str] = None,
    num_sessions: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Encode all prompts into L2-normalized 384-d `all-MiniLM-L6-v2` embeddings using multi-session ONNX Runtime."""
    n = len(texts)
    if cache_npy.is_file():
        arr = np.load(cache_npy)
        if arr.shape == (n, 384):
            print(f"[MINILM] Loaded cached embeddings {arr.shape} ({arr.dtype}) from {cache_npy}", flush=True)
            return arr.astype(np.float32), {"cached": True, "onnx_file": "cached", "shape": list(arr.shape)}

    import tokenizers as _tok_mod
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    t0 = time.time()
    chosen_onnx = onnx_file or _pick_minilm_onnx_filename()
    tok_path = hf_hub_download(MINILM_REPO, "tokenizer.json")
    try:
        model_path = hf_hub_download(MINILM_REPO, chosen_onnx)
    except Exception:
        chosen_onnx = "onnx/model_O3.onnx"
        model_path = hf_hub_download(MINILM_REPO, chosen_onnx)

    # Use cgroup-aware affinity count (os.cpu_count() reports 192 host threads inside an 8-vCPU container!)
    try:
        cpu_cnt = len(os.sched_getaffinity(0))
    except Exception:
        cpu_cnt = os.cpu_count() or 4
    cpu_cnt = max(1, min(int(cpu_cnt), 32))
    n_sess = int(num_sessions) if num_sessions else max(1, min(4, cpu_cnt // 4 if cpu_cnt >= 8 else max(1, cpu_cnt // 2)))
    intra = max(1, cpu_cnt // n_sess)

    print(
        f"[MINILM] Encoding {n:,} prompts with {MINILM_REPO}::{chosen_onnx} | "
        f"vcpus={cpu_cnt} sessions={n_sess} intra_threads={intra} bs={batch_size} max_len={max_length}",
        flush=True,
    )

    # Sort indices by character length so every batch has near-zero padding waste!
    order = np.argsort(np.fromiter((len(s) for s in texts), dtype=np.int32, count=n))
    chunks: List[np.ndarray] = [order[i : i + batch_size] for i in range(0, n, batch_size)]

    sessions: List[ort.InferenceSession] = []
    compiled_tokenizers: List[Any] = []
    for _ in range(n_sess):
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        tk = Tokenizer.from_file(tok_path)
        if hasattr(tk, "enable_truncation"):
            tk.enable_truncation(max_length=max_length)
            tk.enable_padding(pad_id=0, pad_token="[PAD]")
            compiled_tk = tk
        else:
            # tokenizers >= 1.0.0 API
            tk.truncation = _tok_mod.Truncation(max_length=max_length)
            tk.padding = _tok_mod.Padding(pad_id=0, pad_token="[PAD]", length=None)
            compiled_tk = tk.compile()
        sessions.append(sess)
        compiled_tokenizers.append(compiled_tk)

    input_names = {inp.name for inp in sessions[0].get_inputs()}
    need_tti = "token_type_ids" in input_names

    # Split chunks across worker threads (each owns its dedicated ORT session + tokenizer)
    emb_fp16 = np.empty((n, 384), dtype=np.float16)
    done_rows = [0] * n_sess

    def _worker(wid: int) -> None:
        sess = sessions[wid]
        tk = compiled_tokenizers[wid]
        my_chunks = chunks[wid::n_sess]
        for ci, idxs in enumerate(my_chunks):
            batch_txt = [texts[int(j)] or "empty" for j in idxs]
            encs = tk.encode_batch(batch_txt)
            input_ids = np.asarray([e.ids for e in encs], dtype=np.int64)
            attn_mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
            feed = {"input_ids": input_ids, "attention_mask": attn_mask}
            if need_tti:
                feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
            hidden = sess.run(None, feed)[0]  # [B, L, 384]
            mask_f = attn_mask[:, :, None].astype(np.float32)
            pooled = (hidden * mask_f).sum(axis=1) / np.maximum(mask_f.sum(axis=1), 1e-9)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.maximum(norms, 1e-12)
            emb_fp16[idxs] = pooled.astype(np.float16)
            done_rows[wid] += len(idxs)
            if wid == 0 and ((ci + 1) % 25 == 0 or ci + 1 == len(my_chunks)):
                tot_done = sum(done_rows)
                el = max(0.01, time.time() - t0)
                print(
                    f"  [MINILM] {tot_done:,}/{n:,} ({100.0 * tot_done / max(1, n):.1f}%) | "
                    f"{tot_done / el:.0f} prompts/s | elapsed={el:.1f}s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_sess) as ex:
        futs = [ex.submit(_worker, wid) for wid in range(n_sess)]
        for f in futs:
            f.result()

    cache_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = cache_npy.with_suffix(".tmp.npy")
    np.save(tmp_npy, emb_fp16)
    os.replace(tmp_npy, cache_npy)
    elapsed = time.time() - t0
    meta = {
        "cached": False,
        "model": MINILM_REPO,
        "onnx_file": chosen_onnx,
        "shape": [n, 384],
        "elapsed_s": round(elapsed, 1),
        "prompts_per_sec": round(n / max(0.01, elapsed), 1),
        "max_length": max_length,
    }
    print(f"[MINILM] Finished {n:,} x 384 embeddings in {elapsed:.1f}s ({meta['prompts_per_sec']:.0f} prompts/s)", flush=True)
    return emb_fp16.astype(np.float32), meta


# ---------------------------------------------------------------------------
# MiniLM-L6-v2 Geometric Similarity & Hypersphere Topology Audit
# ---------------------------------------------------------------------------

def _fit_spherical_kmeans(
    emb: np.ndarray,
    k: int,
    *,
    n_iter: int = 30,
    seed: int = 20261223,
    chunk_size: int = 32768,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy BLAS Spherical K-Means maximizing cosine similarity on S^{d-1}."""
    n, d = emb.shape
    rng = np.random.default_rng(seed)
    k = max(1, min(int(k), n))

    # Cosine k-means++ initialization on a deterministic subsample (up to 40k rows for speed)
    sub_n = min(n, max(k * 50, 30000))
    sub = emb[rng.choice(n, size=sub_n, replace=False)] if sub_n < n else emb
    centroids = np.empty((k, d), dtype=np.float32)
    centroids[0] = sub[int(rng.integers(0, sub.shape[0]))]
    min_dist = np.maximum(0.0, 1.0 - (sub @ centroids[0])).astype(np.float64)
    for ci in range(1, k):
        probs = min_dist * min_dist
        s = float(probs.sum())
        if s <= 1e-12:
            pick = int(rng.integers(0, sub.shape[0]))
        else:
            pick = int(rng.choice(sub.shape[0], p=probs / s))
        centroids[ci] = sub[pick]
        d_new = np.maximum(0.0, 1.0 - (sub @ centroids[ci])).astype(np.float64)
        min_dist = np.minimum(min_dist, d_new)

    labels = np.zeros(n, dtype=np.int32)
    for it in range(n_iter):
        new_sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        changed = 0
        ct = centroids.T
        for s0 in range(0, n, chunk_size):
            e0 = min(n, s0 + chunk_size)
            blk = emb[s0:e0]
            best = np.argmax(blk @ ct, axis=1).astype(np.int32)
            if it > 0:
                changed += int(np.count_nonzero(best != labels[s0:e0]))
            labels[s0:e0] = best
            np.add.at(new_sums, best, blk)
            counts += np.bincount(best, minlength=k)
        # Re-seed any empty cluster to a random corpus point
        empty = np.where(counts == 0)[0]
        for ec in empty:
            new_sums[ec] = emb[int(rng.integers(0, n))]
            counts[ec] = 1
        cnorms = np.linalg.norm(new_sums, axis=1, keepdims=True)
        centroids = (new_sums / np.maximum(cnorms, 1e-12)).astype(np.float32)
        if it >= 5 and changed < max(1, int(0.0005 * n)):
            break
    return labels, centroids


def analyze_minilm_geometry(
    emb: np.ndarray,
    rows: List[Dict[str, Any]],
    row_meta: List[Dict[str, Any]],
    row_content_words: List[List[str]],
    *,
    n_clusters: int = 128,
    knn_query_sample: int = 20000,
    seed: int = 20261223,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Compute global isotropy, 32x32 split similarity, spherical K-means attractors, and global k-NN redundancy."""
    t0 = time.time()
    n, d = emb.shape
    rng = np.random.default_rng(seed)

    # Ensure exact unit L2 norm in float32
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)

    # 1. Global isotropy, mean pairwise cosine, and SVD effective rank on S^{383}
    mean_vec = emb.mean(axis=0, dtype=np.float64)
    mean_pairwise_cos = float(np.dot(mean_vec, mean_vec))  # Exact identity: E[x^T y] = ||E[x]||^2!
    # Covariance eigenvalues via (emb_centered^T emb_centered) / n -> exact 384x384 eigendecomposition in <0.2s!
    cov = (emb.T @ emb).astype(np.float64) / max(1, n) - np.outer(mean_vec, mean_vec)
    eigvals = np.maximum(0.0, np.linalg.eigvalsh(cov)[::-1])
    eig_sum = max(1e-12, float(eigvals.sum()))
    p_eig = eigvals / eig_sum
    p_pos = p_eig[p_eig > 1e-12]
    eff_rank = float(math.exp(-np.sum(p_pos * np.log(p_pos))))
    var_explained = {
        "top1_pct": round(100.0 * float(p_eig[:1].sum()), 2),
        "top5_pct": round(100.0 * float(p_eig[:5].sum()), 2),
        "top10_pct": round(100.0 * float(p_eig[:10].sum()), 2),
        "top32_pct": round(100.0 * float(p_eig[:32].sum()), 2),
        "top64_pct": round(100.0 * float(p_eig[:64].sum()), 2),
    }

    # 2. Split-to-split geometric centroid similarity matrix
    split_indices: Dict[str, List[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        split_indices[r["split_name"]].append(i)

    split_names = sorted(split_indices.keys())
    split_centroids = np.zeros((len(split_names), d), dtype=np.float32)
    split_dispersion: Dict[str, Dict[str, Any]] = {}
    for si, sp in enumerate(split_names):
        idxs = np.asarray(split_indices[sp], dtype=np.int64)
        sub = emb[idxs]
        c_raw = sub.mean(axis=0, dtype=np.float64)
        intra_mean_cos = float(np.dot(c_raw, c_raw))  # Exact mean intra-split pairwise cosine!
        c_unit = (c_raw / max(1e-12, np.linalg.norm(c_raw))).astype(np.float32)
        split_centroids[si] = c_unit
        cos_to_c = sub @ c_unit
        split_dispersion[sp] = {
            "count": int(idxs.size),
            "mean_intra_pairwise_cos": round(intra_mean_cos, 4),
            "mean_cos_to_centroid": round(float(cos_to_c.mean()), 4),
            "p90_cos_to_centroid": round(float(np.percentile(cos_to_c, 90)), 4),
        }

    sim_mat = split_centroids @ split_centroids.T
    split_pairs: List[Dict[str, Any]] = []
    for a in range(len(split_names)):
        for b in range(a + 1, len(split_names)):
            split_pairs.append({
                "split_a": split_names[a],
                "split_b": split_names[b],
                "centroid_cos": round(float(sim_mat[a, b]), 4),
            })
    split_pairs.sort(key=lambda x: -x["centroid_cos"])
    top_closest_splits = split_pairs[:25]
    top_distinct_splits = sorted(split_pairs, key=lambda x: x["centroid_cos"])[:20]

    # Most geometrically unique splits (lowest average cosine to all other splits)
    split_uniqueness: List[Dict[str, Any]] = []
    for a, sp in enumerate(split_names):
        others = [float(sim_mat[a, b]) for b in range(len(split_names)) if b != a]
        nearest_b = max((b for b in range(len(split_names)) if b != a), key=lambda b: float(sim_mat[a, b])) if len(split_names) > 1 else a
        split_uniqueness.append({
            "split": sp,
            "count": int(len(split_indices[sp])),
            "mean_cos_to_other_splits": round(float(np.mean(others)) if others else 0.0, 4),
            "nearest_split": split_names[nearest_b],
            "nearest_split_cos": round(float(sim_mat[a, nearest_b]), 4),
            "intra_pairwise_cos": split_dispersion[sp]["mean_intra_pairwise_cos"],
        })
    split_uniqueness.sort(key=lambda x: x["mean_cos_to_other_splits"])

    # 3. Exact Spherical K-Means (128 semantic-geometric attractors on S^{383})
    k_eff = min(int(n_clusters), max(2, n // 10))
    print(f"[GEOM] Fitting exact {k_eff}-cluster spherical K-Means on {n:,} x {d} embeddings...", flush=True)
    cluster_ids, centroids = _fit_spherical_kmeans(emb, k_eff, n_iter=30, seed=seed)

    # Exact cosine of every prompt to its assigned spherical centroid
    cos_to_centroid = np.sum(emb * centroids[cluster_ids], axis=1).astype(np.float32)
    c_sizes = np.bincount(cluster_ids, minlength=k_eff)

    # Characterize every cluster (size, density, top words, real/synth mix, top splits, exemplar)
    cl_words: List[collections.Counter[str]] = [collections.Counter() for _ in range(k_eff)]
    cl_splits: List[collections.Counter[str]] = [collections.Counter() for _ in range(k_eff)]
    cl_real = np.zeros(k_eff, dtype=np.int64)
    cl_best_idx = np.full(k_eff, -1, dtype=np.int64)
    cl_best_cos = np.full(k_eff, -2.0, dtype=np.float32)
    cl_cos_sum = np.zeros(k_eff, dtype=np.float64)

    for i in range(n):
        c = int(cluster_ids[i])
        cs = float(cos_to_centroid[i])
        cl_cos_sum[c] += cs
        cl_splits[c][rows[i]["split_name"]] += 1
        if row_meta[i]["is_real_photo"]:
            cl_real[c] += 1
        if cs > cl_best_cos[c]:
            cl_best_cos[c] = cs
            cl_best_idx[c] = i
        for w in row_content_words[i][:8]:
            cl_words[c][w] += 1

    # Global word DF for cluster TF-IDF labeling
    global_w = collections.Counter()
    for cw in cl_words:
        global_w.update(cw)

    cluster_summaries: List[Dict[str, Any]] = []
    for c in range(k_eff):
        sz = int(c_sizes[c])
        if sz == 0:
            continue
        mean_c = float(cl_cos_sum[c] / sz)
        # TF-IDF top label terms distinguishing this geometric cluster
        scored_terms = []
        for w, wc in cl_words[c].most_common(60):
            tf_c = wc / sz
            idf = math.log((n + 1.0) / (global_w[w] + 1.0)) + 1.0
            scored_terms.append((tf_c * idf, w))
        scored_terms.sort(reverse=True)
        top_terms = [w for _, w in scored_terms[:8]]
        ex_i = int(cl_best_idx[c])
        ex_pr = rows[ex_i]["prompt"][:160] if ex_i >= 0 else ""
        top_sps = [(sp, round(100.0 * cnt / sz, 1)) for sp, cnt in cl_splits[c].most_common(3)]
        cluster_summaries.append({
            "cluster_id": c,
            "size": sz,
            "pct_of_corpus": round(100.0 * sz / max(1, n), 2),
            "mean_cos_to_centroid": round(mean_c, 4),
            "density_score": round((sz / max(1.0, n / k_eff)) * math.exp(3.0 * (mean_c - 0.65)), 3),
            "real_photo_pct": round(100.0 * float(cl_real[c]) / sz, 1),
            "top_terms": top_terms,
            "top_splits": top_sps,
            "exemplar": ex_pr,
        })

    cluster_summaries.sort(key=lambda d: -d["size"])
    cl_gini = gini_coefficient(c_sizes)
    cl_hnorm, cl_neff = normalized_entropy(c_sizes)

    # 4. Exact global nearest-neighbor similarity audit (sampled queries vs ALL N rows via chunked BLAS SGEMM!)
    q_n = min(int(knn_query_sample), n)
    q_idxs = rng.choice(n, size=q_n, replace=False)
    print(f"[GEOM] Running exact global k-NN audit ({q_n:,} queries x {n:,} corpus via BLAS SGEMM)...", flush=True)
    q_emb = emb[q_idxs]
    top1_cos = np.full(q_n, -2.0, dtype=np.float32)
    top1_idx = np.full(q_n, -1, dtype=np.int64)
    top10_mean = np.zeros(q_n, dtype=np.float32)
    cross_top1_cos = np.full(q_n, -2.0, dtype=np.float32)
    cross_top1_idx = np.full(q_n, -1, dtype=np.int64)

    q_splits = [rows[int(i)]["split_name"] for i in q_idxs]
    all_splits_arr = np.array([r["split_name"] for r in rows])

    # Process queries in 1024-row blocks to keep peak RAM < 1.8 GB
    q_blk = 1024
    for qs in range(0, q_n, q_blk):
        qe = min(q_n, qs + q_blk)
        sims = q_emb[qs:qe] @ emb.T  # [B, N] float32 (~1.7 GB max for 1024 x 417k)
        # Mask exact self-match
        for bi in range(qe - qs):
            sims[bi, int(q_idxs[qs + bi])] = -2.0
        # Top-16 per query using argpartition (O(N), super fast!)
        k_part = min(16, max(1, n - 1))
        part_idx = np.argpartition(sims, -k_part, axis=1)[:, -k_part:]
        part_vals = np.take_along_axis(sims, part_idx, axis=1)
        order_p = np.argsort(-part_vals, axis=1)
        sorted_vals = np.take_along_axis(part_vals, order_p, axis=1)
        sorted_idx = np.take_along_axis(part_idx, order_p, axis=1)

        top1_cos[qs:qe] = sorted_vals[:, 0]
        top1_idx[qs:qe] = sorted_idx[:, 0]
        top10_mean[qs:qe] = sorted_vals[:, : min(10, k_part)].mean(axis=1)

        # Best cross-split neighbor among top-16
        for bi in range(qe - qs):
            qsp = q_splits[qs + bi]
            for r_i in range(k_part):
                ni = int(sorted_idx[bi, r_i])
                if all_splits_arr[ni] != qsp:
                    cross_top1_cos[qs + bi] = sorted_vals[bi, r_i]
                    cross_top1_idx[qs + bi] = ni
                    break
        del sims
        gc.collect()

    # Estimate per-sample local density across ALL N rows from cluster size + cosine to centroid
    mean_sz = max(1.0, float(n) / max(1, k_eff))
    global_mean_cos = float(cos_to_centroid.mean())
    local_density = (
        (c_sizes[cluster_ids].astype(np.float32) / mean_sz)
        * np.exp(3.0 * np.clip(cos_to_centroid - global_mean_cos, -0.35, 0.35))
    ).astype(np.float32)

    # Top cross-split & intra-split highest-similarity non-identical pairs
    cross_pairs: List[Dict[str, Any]] = []
    seen_pair_keys: set[Tuple[int, int]] = set()
    for qi in np.argsort(-cross_top1_cos)[:250]:
        ci_val = float(cross_top1_cos[qi])
        ni = int(cross_top1_idx[qi])
        if ni < 0 or ci_val < 0.70:
            continue
        oi = int(q_idxs[qi])
        pk = (min(oi, ni), max(oi, ni))
        if pk in seen_pair_keys:
            continue
        seen_pair_keys.add(pk)
        cross_pairs.append({
            "cos": round(ci_val, 4),
            "split_a": rows[oi]["split_name"],
            "split_b": rows[ni]["split_name"],
            "prompt_a": rows[oi]["prompt"][:130],
            "prompt_b": rows[ni]["prompt"][:130],
        })
        if len(cross_pairs) >= 25:
            break

    intra_pairs: List[Dict[str, Any]] = []
    seen_intra: set[Tuple[int, int]] = set()
    for qi in np.argsort(-top1_cos)[:300]:
        ci_val = float(top1_cos[qi])
        ni = int(top1_idx[qi])
        if ni < 0 or ci_val < 0.75:
            continue
        oi = int(q_idxs[qi])
        if rows[oi]["split_name"] != rows[ni]["split_name"]:
            continue
        pk = (min(oi, ni), max(oi, ni))
        if pk in seen_intra:
            continue
        seen_intra.add(pk)
        intra_pairs.append({
            "cos": round(ci_val, 4),
            "split": rows[oi]["split_name"],
            "prompt_a": rows[oi]["prompt"][:130],
            "prompt_b": rows[ni]["prompt"][:130],
        })
        if len(intra_pairs) >= 25:
            break

    # Per-split near-duplicate rate (cos@1 >= 0.92 and >= 0.95)
    sp_nn_tot: collections.Counter[str] = collections.Counter()
    sp_nn_92: collections.Counter[str] = collections.Counter()
    sp_nn_95: collections.Counter[str] = collections.Counter()
    sp_nn_sum: collections.Counter[str] = collections.Counter()
    for qi in range(q_n):
        sp = q_splits[qi]
        v = float(top1_cos[qi])
        sp_nn_tot[sp] += 1
        sp_nn_sum[sp] += v
        if v >= 0.92:
            sp_nn_92[sp] += 1
        if v >= 0.95:
            sp_nn_95[sp] += 1

    split_redundancy = sorted(
        [
            {
                "split": sp,
                "sampled": int(cnt),
                "mean_nn1_cos": round(sp_nn_sum[sp] / max(1, cnt), 4),
                "pct_nn1_ge_092": round(100.0 * sp_nn_92[sp] / max(1, cnt), 2),
                "pct_nn1_ge_095": round(100.0 * sp_nn_95[sp] / max(1, cnt), 2),
            }
            for sp, cnt in sp_nn_tot.items()
        ],
        key=lambda d: -d["pct_nn1_ge_092"],
    )

    geom_summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "global_isotropy": {
            "mean_pairwise_cos": round(mean_pairwise_cos, 4),
            "effective_rank_of_384": round(eff_rank, 2),
            "variance_explained": var_explained,
            "mean_cos_to_cluster_centroid": round(global_mean_cos, 4),
        },
        "cluster_distribution": {
            "n_clusters": int(k_eff),
            "cluster_size_gini": round(cl_gini, 4),
            "cluster_entropy_norm": round(cl_hnorm, 4),
            "effective_clusters": round(cl_neff, 1),
            "largest_cluster_pct": round(100.0 * float(c_sizes.max()) / max(1, n), 2),
            "smallest_cluster_pct": round(100.0 * float(c_sizes[c_sizes > 0].min()) / max(1, n), 3),
        },
        "top_25_densest_attractors": cluster_summaries[:25],
        "top_15_sparsest_islands": sorted(cluster_summaries, key=lambda d: d["size"])[:15],
        "top_25_closest_split_pairs": top_closest_splits,
        "top_20_most_distinct_split_pairs": top_distinct_splits,
        "most_unique_splits": split_uniqueness[:15],
        "split_dispersion": split_dispersion,
        "global_knn_redundancy": {
            "queries_evaluated": int(q_n),
            "nn1_percentiles_p25_p50_p75_p90_p95_p99": [round(float(x), 4) for x in np.percentile(top1_cos, [25, 50, 75, 90, 95, 99])],
            "nn10_mean_median": round(float(np.median(top10_mean)), 4),
            "pct_ge_098_near_exact": round(100.0 * float(np.mean(top1_cos >= 0.98)), 2),
            "pct_ge_095_near_dup": round(100.0 * float(np.mean(top1_cos >= 0.95)), 2),
            "pct_ge_090_tight_paraphrase": round(100.0 * float(np.mean(top1_cos >= 0.90)), 2),
            "pct_ge_085_close_neighbor": round(100.0 * float(np.mean(top1_cos >= 0.85)), 2),
            "by_split": split_redundancy,
            "top_25_cross_split_geometric_bridges": cross_pairs,
            "top_25_intra_split_near_duplicates": intra_pairs,
        },
    }
    return geom_summary, cluster_ids, cos_to_centroid, local_density


# ---------------------------------------------------------------------------
# Dual-Axis Token & Geometric Load Balancer
# ---------------------------------------------------------------------------

def build_token_and_geometric_load_balancer(
    rows: List[Dict[str, Any]],
    row_meta: List[Dict[str, Any]],
    row_content_words: List[List[str]],
    cluster_ids: np.ndarray,
    local_density: np.ndarray,
    *,
    alpha_geo: float = 0.50,
    beta_tok: float = 0.35,
    weight_clip: Tuple[float, float] = (0.25, 4.0),
    target_real_photo_share: float = 0.56,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute per-sample dual-axis (MiniLM geometric density + inverse-DF token + scarce-system) sampling weights."""
    n = len(rows)
    w_df: collections.Counter[str] = collections.Counter()
    for uw in row_content_words:
        for w in uw:
            w_df[w] += 1

    # 1. Geometric density balancing weight: down-weight gravity wells, lift sparse islands
    ld_safe = np.maximum(local_density.astype(np.float64), 0.05)
    w_geo = np.power(ld_safe, -float(alpha_geo))
    w_geo /= max(1e-9, float(w_geo.mean()))

    # 2. Token IDF balancing weight: geometric mean of IDF(w)^beta across content tokens in row
    #    (damps ultra-frequent boilerplate words while preventing singleton typos from exploding)
    w_tok = np.ones(n, dtype=np.float64)
    med_df = max(5.0, float(np.median(list(w_df.values()))) if w_df else 5.0)
    for i, uw in enumerate(row_content_words):
        if not uw:
            w_tok[i] = 0.85
            continue
        # Clamp individual DF at [25, N] so typos never get huge weight
        idfs = [math.log((n + 10.0) / (max(25, w_df[w]) + 10.0)) for w in uw[:16]]
        mean_idf = sum(idfs) / len(idfs)
        ref_idf = math.log((n + 10.0) / (max(25.0, med_df) + 10.0))
        w_tok[i] = math.pow(max(0.25, mean_idf / max(0.5, ref_idf)), float(beta_tok))
    w_tok /= max(1e-9, float(w_tok.mean()))

    # 3. Gentle scarce-system floor boost (protect high-leverage capabilities from being drowned by 244k real photos)
    w_sys = np.ones(n, dtype=np.float64)
    is_real_mask = np.zeros(n, dtype=bool)
    for i, rm in enumerate(row_meta):
        is_real_mask[i] = bool(rm["is_real_photo"])
        mult = 1.0
        if rm["text_system"] in ("ocr_cjk_multilingual", "ocr_other_nonlatin"):
            mult *= 1.35
        elif rm["text_system"] == "typography_rendered_wave_d":
            mult *= 1.30
        if "claymation_miniature" in rm["media"] or "3d_cgi_pbr" in rm["media"]:
            mult *= 1.25
        if "anime_2d" in rm["media"] or "cartoon_illustration" in rm["media"]:
            mult *= 1.15
        if "human_hands_action" in rm["subjects"]:
            mult *= 1.15
        if "night_lowlight_neon" in rm["lighting"]:
            mult *= 1.10
        w_sys[i] = mult

    raw_w = w_geo * w_tok * w_sys
    w_bal = np.clip(raw_w, float(weight_clip[0]), float(weight_clip[1]))

    # 4. Calibrate global real-photography share gently toward target_real_photo_share (e.g. 56%)
    if is_real_mask.any() and (~is_real_mask).any():
        real_sum = float(w_bal[is_real_mask].sum())
        nonreal_sum = float(w_bal[~is_real_mask].sum())
        cur_real = real_sum / max(1e-9, real_sum + nonreal_sum)
        if 0.05 < cur_real < 0.95:
            scale_real = (target_real_photo_share / cur_real)
            scale_non = ((1.0 - target_real_photo_share) / (1.0 - cur_real))
            w_bal[is_real_mask] *= scale_real
            w_bal[~is_real_mask] *= scale_non
            w_bal = np.clip(w_bal, float(weight_clip[0]), float(weight_clip[1]))

    w_bal /= max(1e-9, float(w_bal.mean()))

    # 5. Before vs After Diagnostics
    neff = float((w_bal.sum() ** 2) / max(1e-9, float(np.sum(w_bal ** 2))))
    neff_ratio = neff / max(1, n)

    k_eff = int(cluster_ids.max()) + 1 if n else 1
    cl_unbal = np.bincount(cluster_ids, minlength=k_eff).astype(np.float64)
    cl_bal = np.bincount(cluster_ids, weights=w_bal, minlength=k_eff).astype(np.float64)

    # Top-20 word share before vs after
    top20_words = [w for w, _ in w_df.most_common(20)]
    top20_set = set(top20_words)
    w_unbal_top20 = collections.Counter()
    w_bal_top20 = collections.Counter()
    for i, uw in enumerate(row_content_words):
        wi = float(w_bal[i])
        for w in uw:
            if w in top20_set:
                w_unbal_top20[w] += 1.0
                w_bal_top20[w] += wi

    # Split weights before vs after
    sp_unbal: collections.Counter[str] = collections.Counter()
    sp_bal: collections.Counter[str] = collections.Counter()
    med_unbal: collections.Counter[str] = collections.Counter()
    med_bal: collections.Counter[str] = collections.Counter()
    text_unbal: collections.Counter[str] = collections.Counter()
    text_bal: collections.Counter[str] = collections.Counter()
    subj_unbal: collections.Counter[str] = collections.Counter()
    subj_bal: collections.Counter[str] = collections.Counter()

    for i, r in enumerate(rows):
        wi = float(w_bal[i])
        sp = r["split_name"]
        rm = row_meta[i]
        sp_unbal[sp] += 1.0
        sp_bal[sp] += wi
        med_unbal[rm["primary_medium"]] += 1.0
        med_bal[rm["primary_medium"]] += wi
        text_unbal[rm["text_system"]] += 1.0
        text_bal[rm["text_system"]] += wi
        subj_unbal[rm["primary_subject"]] += 1.0
        subj_bal[rm["primary_subject"]] += wi

    def _compare_dist(u: collections.Counter[str], b: collections.Counter[str]) -> List[Dict[str, Any]]:
        u_tot = max(1e-9, sum(u.values()))
        b_tot = max(1e-9, sum(b.values()))
        out = []
        for k, uv in u.most_common():
            bv = b.get(k, 0.0)
            up = 100.0 * uv / u_tot
            bp = 100.0 * bv / b_tot
            out.append({
                "name": k,
                "unbalanced_pct": round(up, 2),
                "balanced_pct": round(bp, 2),
                "mean_weight": round(bv / max(1e-9, uv), 3),
                "delta_pct": round(bp - up, 2),
            })
        return out

    real_unbal_pct = round(100.0 * float(is_real_mask.mean()), 2)
    real_bal_pct = round(100.0 * float(w_bal[is_real_mask].sum() / max(1e-9, w_bal.sum())), 2)

    balancer_report = {
        "hyperparameters": {
            "alpha_geo": alpha_geo,
            "beta_tok": beta_tok,
            "weight_clip": list(weight_clip),
            "target_real_photo_share": target_real_photo_share,
        },
        "effective_sample_size": {
            "raw_n": int(n),
            "effective_n": round(neff, 1),
            "retention_pct": round(100.0 * neff_ratio, 2),
            "weight_percentiles_p05_p25_p50_p75_p95": [round(float(x), 3) for x in np.percentile(w_bal, [5, 25, 50, 75, 95])],
        },
        "before_vs_after": {
            "real_photo_pct": {"before": real_unbal_pct, "after": real_bal_pct},
            "cluster_gini": {"before": round(gini_coefficient(cl_unbal), 4), "after": round(gini_coefficient(cl_bal), 4)},
            "cluster_entropy_norm": {
                "before": round(normalized_entropy(cl_unbal)[0], 4),
                "after": round(normalized_entropy(cl_bal)[0], 4),
            },
            "effective_clusters": {
                "before": round(normalized_entropy(cl_unbal)[1], 1),
                "after": round(normalized_entropy(cl_bal)[1], 1),
            },
            "by_split": _compare_dist(sp_unbal, sp_bal),
            "by_primary_medium": _compare_dist(med_unbal, med_bal),
            "by_primary_subject": _compare_dist(subj_unbal, subj_bal),
            "by_text_ocr_system": _compare_dist(text_unbal, text_bal),
            "top20_word_compression": [
                {
                    "word": w,
                    "before_pct": round(100.0 * w_unbal_top20[w] / max(1, n), 2),
                    "after_pct": round(100.0 * w_bal_top20[w] / max(1e-9, float(w_bal.sum())), 2),
                }
                for w in top20_words
            ],
        },
    }
    arrays = {
        "weight_balanced": w_bal.astype(np.float32),
        "weight_geo": w_geo.astype(np.float32),
        "weight_tok": w_tok.astype(np.float32),
        "weight_sys": w_sys.astype(np.float32),
    }
    return balancer_report, arrays


# ---------------------------------------------------------------------------
# End-to-End Pipeline Entrypoint
# ---------------------------------------------------------------------------

def run_pipeline(
    *,
    repos: Sequence[str],
    out_dir: Path,
    sweep_workers: int = 24,
    max_shards_per_split: int = 0,
    minilm_batch_size: int = 256,
    minilm_max_length: int = 96,
    minilm_onnx_file: Optional[str] = None,
    n_clusters: int = 128,
    knn_query_sample: int = 20000,
    alpha_geo: float = 0.50,
    beta_tok: float = 0.35,
    target_real_photo_share: float = 0.56,
) -> Dict[str, Any]:
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_pq = out_dir / "corpus_text_columns.parquet"
    cache_emb = out_dir / "minilm_l6_embeddings_fp16.npy"

    # 1. Zero-pixel columnar sweep
    tbl = sweep_hf_columnar_prompts(
        repos,
        cache_parquet=cache_pq,
        workers=sweep_workers,
        max_shards_per_split=max_shards_per_split,
    )
    rows = tbl.to_pylist()
    del tbl
    gc.collect()

    # 2. Lexical, association & system audit
    print(f"[LEX] Running lexical, PPMI association & structured system audit on {len(rows):,} rows...", flush=True)
    lex_report, row_meta, row_cwords = analyze_lexical_associations_and_systems(rows)
    print(
        f"[LEX] Done in {lex_report['elapsed_s']}s | unique_words={lex_report['unique_content_words']:,} | "
        f"gini={lex_report['vocab_gini_top5k']} | zipf={lex_report['zipf_alpha']}",
        flush=True,
    )

    # 3. MiniLM-L6-v2 embeddings (use prompt + concise medium/subject hint when prompt is very short)
    embed_texts = [
        (r["prompt"] if len(r["prompt"]) >= 25 else (r["caption"] or r["scenedoc"][:280] or r["prompt"]))
        for r in rows
    ]
    emb, minilm_meta = embed_prompts_minilm_onnx(
        embed_texts,
        cache_npy=cache_emb,
        max_length=minilm_max_length,
        batch_size=minilm_batch_size,
        onnx_file=minilm_onnx_file,
    )
    # Write cryptographic provenance sidecar binding the embedding NPY to exact ordered IDs & texts
    prov_path = cache_emb.with_suffix(".provenance.json")
    if cache_emb.is_file() and (not minilm_meta.get("cached", False) or not prov_path.is_file()):
        h_file = hashlib.sha256()
        with cache_emb.open("rb") as _fh:
            while True:
                _b = _fh.read(8 * 1024 * 1024)
                if not _b:
                    break
                h_file.update(_b)
        h_ids = hashlib.sha256()
        h_txts = hashlib.sha256()
        for r, txt in zip(rows, embed_texts):
            h_ids.update(str(r["sample_id"]).encode("utf-8"))
            h_ids.update(b"\n")
            tb = str(txt).encode("utf-8")
            h_txts.update(len(tb).to_bytes(8, "little"))
            h_txts.update(tb)
        prov_payload = {
            "schema_version": 1,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "producer": "columnar_prompt_load_balancer",
            "embedding_npy_name": cache_emb.name,
            "embedding_npy_sha256": h_file.hexdigest(),
            "shape": [int(emb.shape[0]), int(emb.shape[1])],
            "dtype": "float16",
            "n_rows": len(rows),
            "ordered_sample_ids_sha256": h_ids.hexdigest(),
            "ordered_embed_texts_sha256": h_txts.hexdigest(),
            "minilm_meta": minilm_meta,
        }
        prov_path.write_text(json.dumps(prov_payload, indent=2), encoding="utf-8")
    del embed_texts
    gc.collect()

    # 4. Geometric similarity & hypersphere topology audit
    geom_report, cluster_ids, cos_to_centroid, local_density = analyze_minilm_geometry(
        emb,
        rows,
        row_meta,
        row_cwords,
        n_clusters=n_clusters,
        knn_query_sample=knn_query_sample,
    )
    del emb
    gc.collect()

    # 5. Dual-axis token + geometric load balancer
    bal_report, weight_arrays = build_token_and_geometric_load_balancer(
        rows,
        row_meta,
        row_cwords,
        cluster_ids,
        local_density,
        alpha_geo=alpha_geo,
        beta_tok=beta_tok,
        target_real_photo_share=target_real_photo_share,
    )

    # 6. Write production sample_weights.parquet for trainer consumption
    weights_tbl = pa.table({
        "repo": pa.array([r["repo"] for r in rows], type=pa.string()),
        "split_name": pa.array([r["split_name"] for r in rows], type=pa.string()),
        "sample_id": pa.array([r["sample_id"] for r in rows], type=pa.string()),
        "aspect_bucket": pa.array([r["aspect_bucket"] for r in rows], type=pa.string()),
        "primary_medium": pa.array([rm["primary_medium"] for rm in row_meta], type=pa.string()),
        "primary_subject": pa.array([rm["primary_subject"] for rm in row_meta], type=pa.string()),
        "text_system": pa.array([rm["text_system"] for rm in row_meta], type=pa.string()),
        "token_bucket": pa.array([rm["token_bucket"] for rm in row_meta], type=pa.string()),
        "prompt_tokens": pa.array([rm["prompt_tokens"] for rm in row_meta], type=pa.int32()),
        "scenedoc_tokens": pa.array([rm["scenedoc_tokens"] for rm in row_meta], type=pa.int32()),
        "cluster_id": pa.array(cluster_ids, type=pa.int32()),
        "cos_to_centroid": pa.array(cos_to_centroid, type=pa.float32()),
        "local_density": pa.array(local_density, type=pa.float32()),
        "weight_balanced": pa.array(weight_arrays["weight_balanced"], type=pa.float32()),
        "weight_geo": pa.array(weight_arrays["weight_geo"], type=pa.float32()),
        "weight_tok": pa.array(weight_arrays["weight_tok"], type=pa.float32()),
        "weight_sys": pa.array(weight_arrays["weight_sys"], type=pa.float32()),
    })
    weights_pq = out_dir / "sample_weights.parquet"
    tmp_w = weights_pq.with_suffix(".tmp.parquet")
    pq.write_table(weights_tbl, tmp_w, compression="zstd", compression_level=3)
    os.replace(tmp_w, weights_pq)

    # 7. Save compact trainer-ready config + full analytical JSON report
    full_report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repos": list(repos),
        "total_rows": len(rows),
        "total_elapsed_s": round(time.time() - t_all, 1),
        "minilm": minilm_meta,
        "lexical_and_systems": lex_report,
        "minilm_geometry": geom_report,
        "load_balancer": bal_report,
        "artifacts": {
            "corpus_text_columns_parquet": str(cache_pq),
            "minilm_embeddings_fp16_npy": str(cache_emb),
            "sample_weights_parquet": str(weights_pq),
        },
    }
    report_p = out_dir / "load_balancer_report.json"
    report_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Recommended trainer split-weight dict (exact sum = 1.0)
    rec_split_weights = {
        d["name"]: round(d["balanced_pct"] / 100.0, 5)
        for d in bal_report["before_vs_after"]["by_split"]
    }
    cfg = {
        "generated_at_utc": full_report["generated_at_utc"],
        "total_rows": len(rows),
        "sample_weights_parquet": str(weights_pq),
        "recommended_split_weights": rec_split_weights,
        "token_buckets": lex_report["token_budget"]["token_buckets"],
        "hyperparameters": bal_report["hyperparameters"],
        "effective_sample_size": bal_report["effective_sample_size"],
    }
    (out_dir / "load_balancer_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(
        f"[DONE] Columnar sweep + MiniLM-L6-v2 geometry + Token Load Balancer complete in "
        f"{full_report['total_elapsed_s']}s -> {report_p}",
        flush=True,
    )
    return full_report


def main() -> None:
    ap = argparse.ArgumentParser(description="Columnar prompt sweep + MiniLM-L6-v2 geometric audit + token load balancer")
    ap.add_argument("--repos", nargs="+", default=list(DEFAULT_REPOS))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/datasets/core_v2_balancer"))
    ap.add_argument("--sweep-workers", type=int, default=24)
    ap.add_argument("--max-shards-per-split", type=int, default=0)
    ap.add_argument("--minilm-batch-size", type=int, default=256)
    ap.add_argument("--minilm-max-length", type=int, default=96)
    ap.add_argument("--minilm-onnx-file", type=str, default=None)
    ap.add_argument("--n-clusters", type=int, default=128)
    ap.add_argument("--knn-query-sample", type=int, default=20000)
    ap.add_argument("--alpha-geo", type=float, default=0.50)
    ap.add_argument("--beta-tok", type=float, default=0.35)
    ap.add_argument("--target-real-photo-share", type=float, default=0.56)
    args = ap.parse_args()

    run_pipeline(
        repos=args.repos,
        out_dir=args.out_dir,
        sweep_workers=args.sweep_workers,
        max_shards_per_split=args.max_shards_per_split,
        minilm_batch_size=args.minilm_batch_size,
        minilm_max_length=args.minilm_max_length,
        minilm_onnx_file=args.minilm_onnx_file,
        n_clusters=args.n_clusters,
        knn_query_sample=args.knn_query_sample,
        alpha_geo=args.alpha_geo,
        beta_tok=args.beta_tok,
        target_real_photo_share=args.target_real_photo_share,
    )


if __name__ == "__main__":
    main()
