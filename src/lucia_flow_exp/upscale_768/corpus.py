"""Native-resolution 512/768 multi-aspect corpus staging, 8-GPU parallel caching & mmap loader.

Enforces three strict data-integrity laws:
  1. Native-Resolution Law: ONLY images with `min(orig_w, orig_h) >= 640` AND `orig_w * orig_h >= 500,000`
     enter `768px` multi-aspect buckets (`768x768`, `896x640`, `640x896`, `960x576`, `576x960`).
     Native `512px` sources (`MS-COCO 2017`, `FFHQ Age-23+`) stay strictly in `512px` multi-aspect
     buckets (`512x512`, `640x448`, `448x640`) — ZERO bicubic upscaling blur ever enters `768px`!
  2. Strict Age-23+ & Zero-Leak Split Isolation:
     - `FFHQ` uses strictly Age-23+ verified `MD12_ffhq_*` (`split == "train"`, `age_classifier_pass == True`,
       `age_classifier_score >= 23.0`, clean text safety) and NEVER reads `extra_json` or `celeb_name_raw`.
     - Official `MD12_docci_val` (`4,011`), `MD12_mega_liminal` val (`103`), and `COCO val2017` (`4,749`)
       are strictly excluded from training and reserved for zero-leak evaluation.
  3. Zero-Copy Multi-Rank I/O:
     - All 8 GPUs cache disjoint shards in parallel (`FLUX.2 VAE fp32` + `Depth-Anything-V2` + `Lucia 2B v1.2`)
       into pure-tensor `.pt` files opened with `torch.load(..., mmap=True, weights_only=True)` so OS page
       cache shares read-only physical pages across all 8 DDP ranks with near-zero RAM duplication!
"""

from __future__ import annotations

import collections
import gc
import io
import json
import math
import os
import random
import re
import shutil
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from PIL import Image, ImageOps

from ..imprint_3d.blob_undertone import extract_undertone_from_real_image
from ..imprint_3d.primitive_blob_fitter import (
    fit_primitive_blobs_from_masks_and_depth,
    rasterize_coco_segmentation_aspect,
)
from ..imprint_3d.scene3d import ID_FIRST_BLOB

# --------------------------------------------------------------------------- Multi-Aspect Bucket Registry

@dataclass(frozen=True)
class BucketSpec:
    name: str
    width: int   # pixel width (divisible by 16)
    height: int  # pixel height (divisible by 16)
    tier: str    # "768" | "512"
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


BUCKETS_768: Tuple[BucketSpec, ...] = (
    BucketSpec("768x768", 768, 768, "768", 3.1),
    BucketSpec("896x640", 896, 640, "768", 3.1),
    BucketSpec("640x896", 640, 896, "768", 3.1),
    BucketSpec("960x576", 960, 576, "768", 3.1),
    BucketSpec("576x960", 576, 960, "768", 3.1),
)

BUCKETS_512: Tuple[BucketSpec, ...] = (
    BucketSpec("512x512", 512, 512, "512", 2.5),
    BucketSpec("640x448", 640, 448, "512", 2.5),
    BucketSpec("448x640", 448, 640, "512", 2.5),
)

ALL_BUCKETS: Dict[str, BucketSpec] = {b.name: b for b in (*BUCKETS_768, *BUCKETS_512)}

SOURCE_TO_INT: Dict[str, int] = {
    "docci": 0,
    "mega_liminal": 1,
    "big_liminal": 2,
    "aic": 3,
    "coco": 4,
    "ffhq": 5,
}
INT_TO_SOURCE: Dict[int, str] = {v: k for k, v in SOURCE_TO_INT.items()}

NATIVE_768_MIN_SIDE = 640
NATIVE_768_MIN_AREA = 500_000
MAX_CLUSTERS = 6
MAX_SEQ_LEN = 128

_MINOR_OR_NSFW_RE = re.compile(
    r"\b(child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"classroom|playground|kindergarten|newborn|youth|minor|minors|adolescent|"
    r"loli|shota|nude|naked|lingerie|bikini|underwear|bra|panties|nsfw|erotic|topless)\b",
    re.IGNORECASE,
)


def assign_bucket(orig_w: int, orig_h: int, tier: str) -> Optional[BucketSpec]:
    """Assign closest aspect-ratio bucket, enforcing Native-Resolution Law on tier='768'."""
    if orig_w <= 0 or orig_h <= 0:
        return None
    if tier == "768":
        if min(orig_w, orig_h) < NATIVE_768_MIN_SIDE or (orig_w * orig_h) < NATIVE_768_MIN_AREA:
            return None
        pool = BUCKETS_768
    elif tier == "512":
        pool = BUCKETS_512
    else:
        raise ValueError(f"Unknown tier: {tier!r}")
    ar = float(orig_w) / float(orig_h)
    return min(pool, key=lambda b: abs(math.log(ar / b.aspect)))


# --------------------------------------------------------------------------- Natural-Language COCO Span Matcher

COCO_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "person": ("woman", "man", "person", "people", "player", "rider", "skier", "surfer", "skateboarder", "cyclist", "pedestrian", "chef", "worker", "athlete", "figure"),
    "bicycle": ("bicycle", "bike", "cycle"),
    "car": ("car", "sedan", "suv", "automobile", "vehicle", "taxi", "cab"),
    "motorcycle": ("motorcycle", "motorbike", "scooter", "chopper"),
    "airplane": ("airplane", "plane", "jet", "aircraft", "airliner"),
    "bus": ("bus", "coach", "double-decker"),
    "train": ("train", "locomotive", "subway", "tram"),
    "truck": ("truck", "pickup", "lorry", "van", "semi"),
    "boat": ("boat", "ship", "yacht", "sailboat", "kayak", "canoe", "ferry"),
    "traffic light": ("traffic light", "stoplight", "signal"),
    "fire hydrant": ("fire hydrant", "hydrant"),
    "stop sign": ("stop sign",),
    "parking meter": ("parking meter", "meter"),
    "bench": ("bench", "park bench"),
    "bird": ("bird", "pigeon", "seagull", "duck", "owl", "eagle", "sparrow", "parrot", "crow", "swan", "goose"),
    "cat": ("cat", "kitten", "tabby", "feline"),
    "dog": ("dog", "puppy", "hound", "retriever", "terrier", "poodle", "bulldog", "beagle", "shepherd", "canine"),
    "horse": ("horse", "pony", "stallion", "mare", "colt"),
    "sheep": ("sheep", "lamb", "ram", "ewe"),
    "cow": ("cow", "cattle", "bull", "calf", "ox"),
    "elephant": ("elephant",),
    "bear": ("bear", "grizzly", "polar bear"),
    "zebra": ("zebra",),
    "giraffe": ("giraffe",),
    "backpack": ("backpack", "rucksack", "knapsack"),
    "umbrella": ("umbrella", "parasol"),
    "handbag": ("handbag", "purse", "bag", "tote"),
    "tie": ("necktie", "tie", "bow tie"),
    "suitcase": ("suitcase", "luggage", "baggage"),
    "frisbee": ("frisbee", "disc"),
    "skis": ("skis", "ski"),
    "snowboard": ("snowboard",),
    "sports ball": ("ball", "soccer ball", "baseball", "tennis ball", "basketball", "football", "volleyball"),
    "kite": ("kite",),
    "baseball bat": ("baseball bat", "bat"),
    "baseball glove": ("baseball glove", "mitt", "glove"),
    "skateboard": ("skateboard", "board"),
    "surfboard": ("surfboard", "board"),
    "tennis racket": ("tennis racket", "racket", "racquet"),
    "bottle": ("bottle", "flask", "jug"),
    "wine glass": ("wine glass", "goblet", "glass"),
    "cup": ("cup", "mug", "teacup"),
    "fork": ("fork",),
    "knife": ("knife",),
    "spoon": ("spoon",),
    "bowl": ("bowl",),
    "banana": ("banana", "bananas"),
    "apple": ("apple", "apples"),
    "sandwich": ("sandwich", "burger", "hamburger", "sub", "toast"),
    "orange": ("orange", "oranges", "tangerine"),
    "broccoli": ("broccoli",),
    "carrot": ("carrot", "carrots"),
    "hot dog": ("hot dog", "hotdog"),
    "pizza": ("pizza", "pie", "slice"),
    "donut": ("donut", "doughnut", "donuts"),
    "cake": ("cake", "cupcake", "pastry", "dessert"),
    "chair": ("chair", "armchair", "stool", "seat"),
    "couch": ("couch", "sofa", "loveseat", "sectional"),
    "potted plant": ("potted plant", "plant", "fern", "houseplant", "foliage"),
    "bed": ("bed", "mattress", "bunk"),
    "dining table": ("dining table", "table", "desk", "counter"),
    "toilet": ("toilet",),
    "tv": ("television", "tv", "monitor", "screen"),
    "laptop": ("laptop", "notebook", "computer"),
    "mouse": ("computer mouse", "mouse"),
    "remote": ("remote control", "remote"),
    "keyboard": ("keyboard",),
    "cell phone": ("cell phone", "smartphone", "phone", "mobile"),
    "microwave": ("microwave",),
    "oven": ("oven", "stove", "range"),
    "toaster": ("toaster",),
    "sink": ("sink", "basin"),
    "refrigerator": ("refrigerator", "fridge"),
    "book": ("book", "books", "novel", "magazine"),
    "clock": ("clock", "watch"),
    "vase": ("vase", "urn", "pitcher"),
    "scissors": ("scissors",),
    "teddy bear": ("teddy bear", "teddy", "plush bear", "stuffed bear"),
    "hair drier": ("hair dryer", "hair drier", "blow dryer"),
    "toothbrush": ("toothbrush",),
}


def match_natural_coco_spans(
    prompt: str,
    blob_labels: Sequence[Tuple[int, str]],
) -> List[Tuple[int, int, int]]:
    """Match COCO blob labels `(cluster_id, category_name)` to exact character spans inside natural Lucia `prompt:`.

    Expands matches to include up to 2 preceding adjective words (e.g. `glossy red apple` or `orange upholstered chair`)
    while preventing overlapping character ranges between distinct clusters!
    """
    if not prompt or not blob_labels:
        return []
    low = prompt.lower()
    used_ranges: List[Tuple[int, int]] = []
    spans: List[Tuple[int, int, int]] = []

    def _overlaps(a0: int, a1: int) -> bool:
        return any(a1 > u0 and a0 < u1 for u0, u1 in used_ranges)

    for cid, cat in blob_labels[:MAX_CLUSTERS]:
        cat_l = cat.strip().lower()
        terms = COCO_SYNONYMS.get(cat_l, (cat_l,))
        found: Optional[Tuple[int, int]] = None
        for term in terms:
            # Match singular or simple plural word-boundary
            pat = rf"\b{re.escape(term)}s?\b"
            for m in re.finditer(pat, low):
                s0, s1 = m.start(), m.end()
                if not _overlaps(s0, s1):
                    # Expand left by up to 2 short descriptor words inside the same clause (stop at punctuation)
                    prefix = prompt[:s0]
                    clause_start = max(prefix.rfind(","), prefix.rfind("."), prefix.rfind(";"), prefix.rfind(":")) + 1
                    seg_pre = prefix[clause_start:]
                    words = list(re.finditer(r"[A-Za-z0-9'-]+", seg_pre))
                    if words:
                        take = words[-2:] if len(words) >= 2 else words[-1:]
                        # Skip leading articles/prepositions that add no descriptor value
                        while take and take[0].group(0).lower() in ("in", "on", "at", "by", "of", "to", "with", "and", "or", "near", "beside", "under", "behind", "from"):
                            take = take[1:]
                        if take:
                            cand0 = clause_start + take[0].start()
                            if not _overlaps(cand0, s1):
                                s0 = cand0
                    found = (s0, s1)
                    break
            if found is not None:
                break
        if found is not None:
            used_ranges.append(found)
            spans.append((int(cid), int(found[0]), int(found[1])))
    return spans


def build_structured_blob_prompt(
    blob_labels: Sequence[Tuple[int, str]],
    *,
    optics_text: str,
    caption_text: Optional[str] = None,
    shuffle_order: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[str, List[Tuple[int, int, int]]]:
    """V2 anti-cheat structured span prompt (zero left/right spatial leaks, 50% order permutation)."""
    items = list(blob_labels[:MAX_CLUSTERS])
    if shuffle_order and len(items) > 1:
        (rng or random).shuffle(items)

    parts: List[str] = []
    spans: List[Tuple[int, int, int]] = []
    cursor = 0
    if items:
        prefix = "Scene subjects: "
        parts.append(prefix)
        cursor += len(prefix)
        for idx, (cid, label) in enumerate(items):
            if idx > 0:
                sep = ", "
                parts.append(sep)
                cursor += len(sep)
            low_l = label.lower()
            if low_l.startswith(("a ", "an ", "the ")):
                seg = label
            else:
                art = "an" if (low_l and low_l[0] in "aeiou") else "a"
                seg = f"{art} {label}"
            c0, c1 = cursor, cursor + len(seg)
            parts.append(seg)
            spans.append((int(cid), c0, c1))
            cursor = c1
        tail = f". Lighting: {optics_text}."
        parts.append(tail)
        cursor += len(tail)
    else:
        head = f"Lighting: {optics_text}."
        parts.append(head)
        cursor += len(head)
    if caption_text and caption_text.strip():
        parts.append(f" {caption_text.strip()}")
    return "".join(parts), spans


def _describe_photo_optics(pil: Image.Image) -> str:
    arr = np.asarray(pil.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    luma = float(0.299 * arr[..., 0].mean() + 0.587 * arr[..., 1].mean() + 0.114 * arr[..., 2].mean())
    warmth = float(arr[..., 0].mean() - arr[..., 2].mean())
    contrast = float(arr.std())
    l_tag = "bright sunlit" if luma > 0.58 else ("dim low-key" if luma < 0.34 else "balanced natural")
    w_tag = "warm golden" if warmth > 0.06 else ("cool blue-tinted" if warmth < -0.04 else "neutral")
    c_tag = "crisp high-contrast" if contrast > 0.26 else "soft diffuse"
    return f"{l_tag} {w_tag} daylight, {c_tag} photographic lighting"


# --------------------------------------------------------------------------- Stage 1: Unified Multi-Res Staging

def _download_if_missing(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[STAGE] Downloading {url} -> {dst} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "lucia-upscale-768/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    tmp.replace(dst)
    print(f"[STAGE] Downloaded {dst.name} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
    return dst


def _pick_prompt_and_caption(row: Dict[str, Any]) -> Tuple[str, str]:
    w = row.get("wordings")
    if isinstance(w, str):
        try:
            w = json.loads(w)
        except Exception:
            w = {}
    if not isinstance(w, dict):
        w = {}
    p = str(w.get("prompt") or row.get("prompt") or "").strip()
    c = str(w.get("caption") or row.get("caption") or "").strip()
    if not p:
        p = c
    if not c:
        c = p
    return p, c


def stage_multi_res_corpus(
    raw_root: Path,
    cache_root: Path,
    *,
    workspace_datasets: Path = Path("/workspace/datasets"),
    max_coco_train: int = 30000,
    max_ffhq_train: int = 14000,
    n_docci_eval: int = 24,
    n_coco_eval: int = 16,
    seed: int = 202612,
    hf_token: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Download/stage all crisp native 768px & 512px Lucia 9B v1.2 datasets on Rank 0.

    Returns `(train_manifest_jsonl, eval_manifest_json)`.
    """
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    t0 = time.monotonic()
    raw_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    train_manifest = cache_root / "manifest.jsonl"
    eval_manifest = cache_root / "eval_manifest.json"
    if train_manifest.is_file() and eval_manifest.is_file():
        n_existing = sum(1 for _ in open(train_manifest, "r", encoding="utf-8"))
        if n_existing > 1000:
            print(f"[STAGE] Reusing existing manifest ({n_existing:,} rows) at {train_manifest}", flush=True)
            return train_manifest, eval_manifest

    api = HfApi(token=hf_token)
    qti_repo = "AbstractPhil/qwen-thinking-images"
    ft1_repo = "AbstractPhil/diffusion-pretrain-set-ft1"
    qti_files = api.list_repo_files(qti_repo, repo_type="dataset")
    rng = random.Random(seed)

    records: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = collections.Counter()
    bucket_counts: Dict[str, int] = collections.Counter()

    # Load train_candidates.parquet + manifest_v1.5.jsonl ONCE for DOCCI-train, Big-Liminal, AIC
    tc_path = hf_hub_download(qti_repo, "rows/lucia_v1_2/train_candidates.parquet", repo_type="dataset", token=hf_token)
    tc_tbl = pq.read_table(tc_path, columns=["sample_id", "source", "wordings"]).to_pylist()
    tc_by_sid = {str(r["sample_id"]): r for r in tc_tbl}

    m15_path = hf_hub_download(qti_repo, "manifest_v1.5.jsonl", repo_type="dataset", token=hf_token)
    m15_by_sid: Dict[str, Dict[str, Any]] = {}
    with open(m15_path, "r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("sample_id"):
                m15_by_sid[str(r["sample_id"])] = r

    # -------------------------------------------------------------------------
    # [A] GOOGLE DOCCI (Native DSLR/phone >= 1024px -> 768px Multi-Aspect!)
    # -------------------------------------------------------------------------
    print("\n=== [STAGE A] GOOGLE DOCCI (768px Native Multi-Aspect) ===", flush=True)
    docci_dir = raw_root / "docci"
    docci_imgs_dir = docci_dir / "images"
    if not docci_imgs_dir.is_dir() or len(list(docci_imgs_dir.glob("*.jpg"))) < 10000:
        docci_tar = _download_if_missing("https://storage.googleapis.com/docci/data/docci_images.tar.gz", docci_dir / "docci_images.tar.gz")
        print(f"[STAGE A] Extracting {docci_tar.name} ...", flush=True)
        with tarfile.open(docci_tar, "r:gz") as tf:
            tf.extractall(docci_dir)
        # Free the compressed tar once extracted
        try:
            docci_tar.unlink()
        except OSError:
            pass

    seen_docci_ids: set[str] = set()
    # A1: MD12_docci_train (7,392 Dual-Pass Lucia 9B v1.2 rows)
    docci_tr_chunks = sorted(
        f for f in qti_files
        if f.startswith("extractions/multi_domain_dual_v1_2/MD12_docci_train/chunks/chunk_") and f.endswith(".jsonl")
    )
    for rel in docci_tr_chunks:
        lp = hf_hub_download(qti_repo, rel, repo_type="dataset", token=hf_token)
        with open(lp, "r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("rejected") or r.get("split") != "train":
                    continue
                sid = str(r.get("source_id") or "")
                if not sid.startswith("train_") or sid in seen_docci_ids:
                    continue
                img_p = docci_imgs_dir / f"{sid}.jpg"
                if not img_p.is_file():
                    continue
                prompt, caption = _pick_prompt_and_caption(r)
                if not prompt:
                    continue
                with Image.open(img_p) as im:
                    ow, oh = im.size
                b = assign_bucket(ow, oh, "768")
                if b is None:
                    continue
                seen_docci_ids.add(sid)
                records.append({
                    "id": f"docci_{sid}",
                    "source": "docci",
                    "tier": "768",
                    "bucket": b.name,
                    "img_path": str(img_p),
                    "orig_w": ow,
                    "orig_h": oh,
                    "prompt": prompt,
                    "caption": caption,
                })
                source_counts["docci"] += 1
                bucket_counts[b.name] += 1

    # A2: Extra official train_ DOCCI rows from train_candidates.parquet (strictly excluding test/qual!)
    for sid_qti, tr in tc_by_sid.items():
        if tr.get("source") != "docci":
            continue
        mr = m15_by_sid.get(sid_qti)
        if not mr:
            continue
        docci_id = str(mr.get("source_id") or "")
        if not docci_id.startswith("train_") or docci_id in seen_docci_ids:
            continue
        img_p = docci_imgs_dir / f"{docci_id}.jpg"
        if not img_p.is_file():
            continue
        prompt, caption = _pick_prompt_and_caption(tr)
        if not prompt:
            continue
        with Image.open(img_p) as im:
            ow, oh = im.size
        b = assign_bucket(ow, oh, "768")
        if b is None:
            continue
        seen_docci_ids.add(docci_id)
        records.append({
            "id": f"docci_{docci_id}",
            "source": "docci",
            "tier": "768",
            "bucket": b.name,
            "img_path": str(img_p),
            "orig_w": ow,
            "orig_h": oh,
            "prompt": prompt,
            "caption": caption,
        })
        source_counts["docci"] += 1
        bucket_counts[b.name] += 1

    # A3: Held-out ZERO-LEAK DOCCI Eval set from MD12_docci_val (strictly disjoint from seen_docci_ids!)
    docci_eval_pool: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    docci_val_chunks = sorted(
        f for f in qti_files
        if f.startswith("extractions/multi_domain_dual_v1_2/MD12_docci_val/chunks/chunk_") and f.endswith(".jsonl")
    )
    for rel in docci_val_chunks:
        lp = hf_hub_download(qti_repo, rel, repo_type="dataset", token=hf_token)
        with open(lp, "r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("rejected"):
                    continue
                sid = str(r.get("source_id") or "")
                if sid in seen_docci_ids or sid.startswith("train_"):
                    continue
                img_p = docci_imgs_dir / f"{sid}.jpg"
                if not img_p.is_file():
                    continue
                prompt, caption = _pick_prompt_and_caption(r)
                if not prompt or _MINOR_OR_NSFW_RE.search(prompt) or _MINOR_OR_NSFW_RE.search(caption):
                    continue
                with Image.open(img_p) as im:
                    ow, oh = im.size
                b = assign_bucket(ow, oh, "768")
                if b is None:
                    continue
                docci_eval_pool[b.name].append({
                    "id": f"docci_val_{sid}",
                    "source": "docci_val",
                    "bucket": b.name,
                    "img_path": str(img_p),
                    "orig_w": ow,
                    "orig_h": oh,
                    "prompt": prompt,
                    "caption": caption,
                })
    # Pick balanced multi-aspect DOCCI val items across square, landscape, portrait!
    docci_eval_items: List[Dict[str, Any]] = []
    for bname in ("768x768", "896x640", "640x896", "960x576", "576x960"):
        pool_b = docci_eval_pool.get(bname, [])
        rng.shuffle(pool_b)
        take = max(2, n_docci_eval // 5)
        docci_eval_items.extend(pool_b[:take])
    docci_eval_items = docci_eval_items[:n_docci_eval]
    print(f"[STAGE A] DOCCI train={source_counts['docci']:,} | held-out val eval={len(docci_eval_items)}", flush=True)

    # -------------------------------------------------------------------------
    # [B] MEGA-LIMINAL (Native 1024-3840px -> 768px Multi-Aspect, train ONLY!)
    # -------------------------------------------------------------------------
    print("\n=== [STAGE B] MEGA-LIMINAL (768px Native Multi-Aspect) ===", flush=True)
    ml_dir = raw_root / "mega_liminal"
    ws_ml = workspace_datasets / "mega_liminal"
    if not ml_dir.is_dir():
        if ws_ml.is_dir() and (ws_ml / "data").is_dir():
            print(f"[STAGE B] Staging {ws_ml} -> {ml_dir} (sequential copy)...", flush=True)
            shutil.copytree(ws_ml, ml_dir, dirs_exist_ok=True)
        else:
            print("[STAGE B] Downloading AbstractPhil/mega-liminal from HF...", flush=True)
            snapshot_download("AbstractPhil/mega-liminal", repo_type="dataset", local_dir=str(ml_dir), token=hf_token)

    ml_chunks = sorted(
        f for f in qti_files
        if f.startswith("extractions/multi_domain_dual_v1_2/MD12_mega_liminal/chunks/chunk_") and f.endswith(".jsonl")
    )
    for rel in ml_chunks:
        lp = hf_hub_download(qti_repo, rel, repo_type="dataset", token=hf_token)
        with open(lp, "r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("rejected") or r.get("split") != "train":
                    continue
                img_spec = r.get("image") or {}
                rel_p = str(img_spec.get("path") or "")
                img_p = ml_dir / rel_p
                if not img_p.is_file():
                    continue
                prompt, caption = _pick_prompt_and_caption(r)
                if not prompt:
                    continue
                try:
                    with Image.open(img_p) as im:
                        ow, oh = im.size
                except Exception:
                    continue
                b = assign_bucket(ow, oh, "768")
                if b is None:
                    continue
                records.append({
                    "id": str(r.get("sample_id")),
                    "source": "mega_liminal",
                    "tier": "768",
                    "bucket": b.name,
                    "img_path": str(img_p),
                    "orig_w": ow,
                    "orig_h": oh,
                    "prompt": prompt,
                    "caption": caption,
                })
                source_counts["mega_liminal"] += 1
                bucket_counts[b.name] += 1
    print(f"[STAGE B] Mega-Liminal train={source_counts['mega_liminal']:,}", flush=True)

    # -------------------------------------------------------------------------
    # [C] BIG-LIMINAL (ft1 single shard, native >= 640 & >= 0.5 MP -> 768px!)
    # -------------------------------------------------------------------------
    print("\n=== [STAGE C] BIG-LIMINAL (768px Native Multi-Aspect) ===", flush=True)
    bl_dir = raw_root / "big_liminal"
    bl_dir.mkdir(parents=True, exist_ok=True)
    bl_prompts: Dict[str, Tuple[str, str]] = {}
    for sid_qti, tr in tc_by_sid.items():
        if tr.get("source") != "big_liminal":
            continue
        mr = m15_by_sid.get(sid_qti)
        if not mr:
            continue
        fid = str(mr.get("source_id") or "")
        p, c = _pick_prompt_and_caption(tr)
        if fid and p:
            bl_prompts[fid] = (p, c)

    bl_pq = hf_hub_download(ft1_repo, "data/big_liminal/big_liminal_0000.parquet", repo_type="dataset", token=hf_token)
    bl_tbl = pq.read_table(bl_pq, columns=["id", "source_id", "image", "image_width", "image_height"]).to_pylist()
    for row in bl_tbl:
        fid = str(row.get("source_id") or "")
        alt = str(row.get("id") or "")
        pc = bl_prompts.get(fid) or bl_prompts.get(alt)
        if not pc:
            continue
        ow, oh = int(row.get("image_width") or 0), int(row.get("image_height") or 0)
        b = assign_bucket(ow, oh, "768")
        if b is None:
            continue
        img_obj = row.get("image")
        raw_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else img_obj
        if not raw_bytes:
            continue
        out_p = bl_dir / f"{alt.replace('/', '_')}.jpg"
        if not out_p.is_file():
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.convert("RGB").save(out_p, quality=95)
        records.append({
            "id": f"bl_{fid}",
            "source": "big_liminal",
            "tier": "768",
            "bucket": b.name,
            "img_path": str(out_p),
            "orig_w": ow,
            "orig_h": oh,
            "prompt": pc[0],
            "caption": pc[1],
        })
        source_counts["big_liminal"] += 1
        bucket_counts[b.name] += 1
    del bl_tbl
    print(f"[STAGE C] Big-Liminal train={source_counts['big_liminal']:,}", flush=True)

    # -------------------------------------------------------------------------
    # [D] ART INSTITUTE OF CHICAGO (pictures/aic_v1.zip, native >= 640 -> 768px!)
    # -------------------------------------------------------------------------
    print("\n=== [STAGE D] ART INSTITUTE OF CHICAGO (768px Native Multi-Aspect) ===", flush=True)
    aic_dir = raw_root / "aic"
    aic_dir.mkdir(parents=True, exist_ok=True)
    aic_zip = hf_hub_download(qti_repo, "pictures/aic_v1.zip", repo_type="dataset", token=hf_token)
    with zipfile.ZipFile(aic_zip, "r") as zf:
        for nm in zf.namelist():
            if not nm.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            sid = Path(nm).stem
            tr = tc_by_sid.get(sid)
            if not tr or tr.get("source") != "aic":
                continue
            p, c = _pick_prompt_and_caption(tr)
            if not p:
                continue
            out_p = aic_dir / Path(nm).name
            if not out_p.is_file():
                out_p.write_bytes(zf.read(nm))
            try:
                with Image.open(out_p) as im:
                    ow, oh = im.size
            except Exception:
                continue
            b = assign_bucket(ow, oh, "768")
            if b is None:
                continue
            records.append({
                "id": f"aic_{sid}",
                "source": "aic",
                "tier": "768",
                "bucket": b.name,
                "img_path": str(out_p),
                "orig_w": ow,
                "orig_h": oh,
                "prompt": p,
                "caption": c,
            })
            source_counts["aic"] += 1
            bucket_counts[b.name] += 1
    print(f"[STAGE D] AIC train={source_counts['aic']:,}", flush=True)

    # -------------------------------------------------------------------------
    # [E] MS-COCO 2017 ZERO-HALLUCINATION DUAL-PASS (512px Multi-Aspect + Polygons!)
    # -------------------------------------------------------------------------
    print("\n=== [STAGE E] MS-COCO 2017 DUAL-PASS LUCIA v1.2 (512px Multi-Aspect + Polygons) ===", flush=True)
    coco_dir = raw_root / "coco2017"
    coco_dir.mkdir(parents=True, exist_ok=True)
    ws_coco = workspace_datasets / "coco2017"
    for zname, check_sub, url in (
        ("annotations_trainval2017.zip", "annotations/instances_train2017.json", "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"),
        ("val2017.zip", "val2017", "http://images.cocodataset.org/zips/val2017.zip"),
        ("train2017.zip", "train2017", "http://images.cocodataset.org/zips/train2017.zip"),
    ):
        target_chk = coco_dir / check_sub
        if target_chk.exists() and (target_chk.is_file() or len(list(target_chk.glob("*.jpg"))) > 1000):
            continue
        local_z = coco_dir / zname
        if not local_z.is_file():
            if (ws_coco / zname).is_file():
                print(f"[STAGE E] Sequential copy {ws_coco / zname} -> {local_z} ...", flush=True)
                shutil.copyfile(ws_coco / zname, local_z)
            else:
                _download_if_missing(url, local_z)
        print(f"[STAGE E] Extracting {local_z.name} ...", flush=True)
        with zipfile.ZipFile(local_z, "r") as zf:
            zf.extractall(coco_dir)
        try:
            local_z.unlink()
        except OSError:
            pass

    # Load COCO train2017 & val2017 instance annotations for exact polygon blob fitting
    inst_tr_raw = json.loads((coco_dir / "annotations" / "instances_train2017.json").read_text(encoding="utf-8"))
    cats_map = {int(c["id"]): str(c["name"]) for c in inst_tr_raw["categories"]}
    imgs_tr_meta = {int(im["id"]): (int(im["width"]), int(im["height"]), str(im["file_name"])) for im in inst_tr_raw["images"]}
    anns_by_img_tr: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for a in inst_tr_raw["annotations"]:
        if int(a.get("iscrowd", 0)) == 0 and a.get("segmentation"):
            anns_by_img_tr[int(a["image_id"])].append({
                "cat": cats_map.get(int(a["category_id"]), "object"),
                "area": float(a.get("area", 0.0)),
                "seg": a["segmentation"],
            })
    del inst_tr_raw

    # Load zero-hallucination Dual-Pass Lucia 9B v1.2 COCO train2017 rows
    coco_tr_pq = hf_hub_download(qti_repo, "rows/coco_gap_lucia_v1_2/train2017_rows.parquet", repo_type="dataset", token=hf_token)
    ct = pq.read_table(
        coco_tr_pq,
        columns=["image_id", "schema_ok", "t2i_vocab_clean", "coco_hallucination_rate", "prompt", "caption", "color_count_prompt"],
    ).to_pylist()
    multi_obj_pool, single_obj_pool = [], []
    for r in ct:
        if not r.get("schema_ok") or not r.get("t2i_vocab_clean"):
            continue
        hr = r.get("coco_hallucination_rate")
        if hr is not None and float(hr) > 0.0:
            continue
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("caption") or p).strip()
        if not p:
            continue
        iid = int(r["image_id"])
        meta = imgs_tr_meta.get(iid)
        if not meta:
            continue
        ow, oh, fn = meta
        img_p = coco_dir / "train2017" / fn
        if not img_p.is_file():
            continue
        b = assign_bucket(ow, oh, "512")
        if b is None:
            continue
        anns = sorted(anns_by_img_tr.get(iid, []), key=lambda x: x["area"], reverse=True)[:8]
        # Distinct category count >= 2 makes strongest causal 2-blob object-swap training!
        distinct_cats = len({a["cat"] for a in anns})
        entry = {
            "id": f"coco_{iid:012d}",
            "source": "coco",
            "tier": "512",
            "bucket": b.name,
            "img_path": str(img_p),
            "orig_w": ow,
            "orig_h": oh,
            "prompt": p,
            "caption": c,
            "coco_image_id": iid,
            "n_distinct_cats": distinct_cats,
        }
        if distinct_cats >= 2:
            multi_obj_pool.append(entry)
        else:
            single_obj_pool.append(entry)

    rng.shuffle(multi_obj_pool)
    rng.shuffle(single_obj_pool)
    # 80% multi-object + 20% single-object up to max_coco_train (all ZERO-hallucination!)
    n_multi = min(len(multi_obj_pool), int(round(max_coco_train * 0.80)))
    n_single = min(len(single_obj_pool), max_coco_train - n_multi)
    selected_coco = multi_obj_pool[:n_multi] + single_obj_pool[:n_single]
    for e in selected_coco:
        records.append(e)
        source_counts["coco"] += 1
        bucket_counts[e["bucket"]] += 1

    # Save compact COCO polygon lookup for selected training IDs (used cleanly by all 8 cache ranks!)
    sel_coco_iids = {e["coco_image_id"] for e in selected_coco}
    coco_anns_compact = {str(iid): sorted(anns_by_img_tr.get(iid, []), key=lambda x: x["area"], reverse=True)[:8] for iid in sel_coco_iids}
    (cache_root / "coco_train_anns.json").write_text(json.dumps(coco_anns_compact), encoding="utf-8")
    del ct, anns_by_img_tr, coco_anns_compact

    # Build held-out COCO val2017 eval manifest (zero-hallucination multi-object)
    inst_ev_raw = json.loads((coco_dir / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    imgs_ev_meta = {int(im["id"]): (int(im["width"]), int(im["height"]), str(im["file_name"])) for im in inst_ev_raw["images"]}
    anns_by_img_ev: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for a in inst_ev_raw["annotations"]:
        if int(a.get("iscrowd", 0)) == 0 and a.get("segmentation"):
            anns_by_img_ev[int(a["image_id"])].append({
                "cat": cats_map.get(int(a["category_id"]), "object"),
                "area": float(a.get("area", 0.0)),
                "seg": a["segmentation"],
            })
    del inst_ev_raw
    coco_ev_pq = hf_hub_download(qti_repo, "rows/coco_gap_lucia_v1_2/val2017_rows.parquet", repo_type="dataset", token=hf_token)
    cev = pq.read_table(coco_ev_pq, columns=["image_id", "schema_ok", "t2i_vocab_clean", "coco_hallucination_rate", "prompt", "caption"]).to_pylist()
    coco_eval_items: List[Dict[str, Any]] = []
    for r in cev:
        if not r.get("schema_ok") or not r.get("t2i_vocab_clean"):
            continue
        hr = r.get("coco_hallucination_rate")
        if hr is not None and float(hr) > 0.0:
            continue
        iid = int(r["image_id"])
        meta = imgs_ev_meta.get(iid)
        anns = sorted(anns_by_img_ev.get(iid, []), key=lambda x: x["area"], reverse=True)[:8]
        if not meta or len({a["cat"] for a in anns}) < 2:
            continue
        ow, oh, fn = meta
        img_p = coco_dir / "val2017" / fn
        if not img_p.is_file():
            continue
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("caption") or p).strip()
        if not p or _MINOR_OR_NSFW_RE.search(p) or _MINOR_OR_NSFW_RE.search(c):
            continue
        coco_eval_items.append({
            "id": f"coco_val_{iid:012d}",
            "coco_image_id": iid,
            "img_path": str(img_p),
            "orig_w": ow,
            "orig_h": oh,
            "prompt": p,
            "caption": c,
            "anns": anns,
        })
    rng.shuffle(coco_eval_items)
    coco_eval_items = coco_eval_items[:n_coco_eval]
    print(f"[STAGE E] COCO train={source_counts['coco']:,} (multi-obj={n_multi:,}) | val eval={len(coco_eval_items)}", flush=True)

    # -------------------------------------------------------------------------
    # [F] FFHQ AGE-23+ VERIFIED DUAL-PASS (STRICTLY 512x512 BUCKET, NEVER 768!)
    # -------------------------------------------------------------------------
    print("\n=== [STAGE F] FFHQ AGE-23+ DUAL-PASS LUCIA v1.2 (STRICTLY 512x512 BUCKET) ===", flush=True)
    ffhq_dir = raw_root / "ffhq"
    ffhq_dir.mkdir(parents=True, exist_ok=True)
    # Map parquet_path -> {ft1_id: (prompt, caption, sample_id)} ONLY for verified Age-23+ train rows!
    ffhq_wanted_by_shard: Dict[str, Dict[str, Tuple[str, str, str]]] = collections.defaultdict(dict)
    ffhq_chunks = sorted(
        f for f in qti_files
        if re.match(r"extractions/multi_domain_dual_v1_2/MD12_ffhq_\d+/chunks/chunk_\d+\.jsonl$", f)
    )
    n_ffhq_cand = 0
    for rel in ffhq_chunks:
        lp = hf_hub_download(qti_repo, rel, repo_type="dataset", token=hf_token)
        with open(lp, "r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("rejected") or r.get("split") != "train":
                    continue
                meta = r.get("metadata") or {}
                # Belt-and-suspenders Age-23+ & SFW enforcement!
                if meta.get("age_classifier_pass") is not True:
                    continue
                age_s = float(meta.get("age_classifier_score") or 0.0)
                if not math.isfinite(age_s) or age_s < 23.0:
                    continue
                p, c = _pick_prompt_and_caption(r)
                if not p or _MINOR_OR_NSFW_RE.search(p) or _MINOR_OR_NSFW_RE.search(c):
                    continue
                img_spec = r.get("image") or {}
                pq_rel = str(img_spec.get("path") or "")
                ft1_id = str(meta.get("ft1_id") or "")
                if not pq_rel or not ft1_id:
                    continue
                if n_ffhq_cand >= max_ffhq_train:
                    continue
                ffhq_wanted_by_shard[pq_rel][ft1_id] = (p, c, str(r.get("sample_id")))
                n_ffhq_cand += 1

    # Stream ONLY safe columns (`id`, `image`) from ft1 FFHQ shards — NEVER reads `extra_json`!
    for pq_rel, wanted in sorted(ffhq_wanted_by_shard.items()):
        pq_local = hf_hub_download(ft1_repo, pq_rel, repo_type="dataset", token=hf_token)
        tbl = pq.read_table(pq_local, columns=["id", "image"]).to_pylist()
        for row in tbl:
            fid = str(row.get("id") or "")
            hit = wanted.get(fid)
            if not hit:
                continue
            img_obj = row.get("image")
            raw_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else img_obj
            if not raw_bytes:
                continue
            out_p = ffhq_dir / f"{fid.replace('/', '_')}.jpg"
            if not out_p.is_file():
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(out_p, quality=95)
            records.append({
                "id": hit[2],
                "source": "ffhq",
                "tier": "512",
                "bucket": "512x512",
                "img_path": str(out_p),
                "orig_w": 512,
                "orig_h": 512,
                "prompt": hit[0],
                "caption": hit[1],
            })
            source_counts["ffhq"] += 1
            bucket_counts["512x512"] += 1
        del tbl
        # Remove cached HF parquet copy if huge? Leave HF cache intact if space permits.
    print(f"[STAGE F] FFHQ Age-23+ train (512x512)={source_counts['ffhq']:,}", flush=True)

    # Write deterministic manifest JSONL & eval manifest JSON
    with open(train_manifest, "w", encoding="utf-8") as out:
        for rec in records:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    eval_payload = {
        "docci_val": docci_eval_items,
        "coco_val": coco_eval_items,
        "train_source_counts": dict(source_counts),
        "train_bucket_counts": dict(bucket_counts),
        "total_train": len(records),
    }
    eval_manifest.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[STAGE COMPLETE in {time.monotonic() - t0:.1f}s] total_train={len(records):,} | "
        f"sources={dict(source_counts)} | buckets={dict(sorted(bucket_counts.items()))}",
        flush=True,
    )
    return train_manifest, eval_manifest


def stage_eval_manifest_only(
    raw_root: Path,
    cache_root: Path,
    *,
    workspace_datasets: Path = Path("/workspace/datasets"),
    n_docci_eval: int = 24,
    n_coco_eval: int = 16,
    seed: int = 202612,
    hf_token: Optional[str] = None,
) -> Path:
    """Fast (~35s) eval-only stager downloading ONLY held-out DOCCI val + COCO val2017 (zero train images!)."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    cache_root.mkdir(parents=True, exist_ok=True)
    eval_manifest = cache_root / "eval_manifest.json"
    if eval_manifest.is_file():
        return eval_manifest

    t0 = time.monotonic()
    rng = random.Random(seed)
    api = HfApi(token=hf_token)
    qti_repo = "AbstractPhil/qwen-thinking-images"
    qti_files = set(api.list_repo_files(qti_repo, repo_type="dataset"))

    # 1. DOCCI val only (extract only needed val jpgs or docci tar)
    docci_dir = raw_root / "docci"
    docci_imgs_dir = docci_dir / "images"
    if not docci_imgs_dir.is_dir() or len(list(docci_imgs_dir.glob("*.jpg"))) < 1000:
        docci_tar = _download_if_missing("https://storage.googleapis.com/docci/data/docci_images.tar.gz", docci_dir / "docci_images.tar.gz")
        print(f"[EVAL-STAGE] Extracting {docci_tar.name} ...", flush=True)
        with tarfile.open(docci_tar, "r:gz") as tf:
            tf.extractall(docci_dir)
        if docci_tar.is_file():
            docci_tar.unlink()

    docci_eval_pool: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    docci_val_chunks = sorted(
        f for f in qti_files
        if f.startswith("extractions/multi_domain_dual_v1_2/MD12_docci_val/chunks/chunk_") and f.endswith(".jsonl")
    )
    for rel in docci_val_chunks:
        lp = hf_hub_download(qti_repo, rel, repo_type="dataset", token=hf_token)
        with open(lp, "r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("rejected"):
                    continue
                sid = str(r.get("sample_id") or "")
                if sid.startswith("train_"):
                    continue
                img_p = docci_imgs_dir / f"{sid}.jpg"
                if not img_p.is_file():
                    continue
                prompt, caption = _pick_prompt_and_caption(r)
                if not prompt or _MINOR_OR_NSFW_RE.search(prompt) or _MINOR_OR_NSFW_RE.search(caption):
                    continue
                with Image.open(img_p) as im:
                    ow, oh = im.size
                b = assign_bucket(ow, oh, "768")
                if b is None:
                    continue
                docci_eval_pool[b.name].append({
                    "id": f"docci_val_{sid}",
                    "source": "docci_val",
                    "bucket": b.name,
                    "img_path": str(img_p),
                    "orig_w": ow,
                    "orig_h": oh,
                    "prompt": prompt,
                    "caption": caption,
                })
    docci_eval_items: List[Dict[str, Any]] = []
    for bname in ("896x640", "640x896", "768x768", "960x576", "576x960"):
        pool_b = docci_eval_pool.get(bname, [])
        rng.shuffle(pool_b)
        take = max(2, n_docci_eval // 5)
        docci_eval_items.extend(pool_b[:take])
    docci_eval_items = docci_eval_items[:n_docci_eval]

    # 2. COCO val2017 only (annotations + val2017.zip — skips 18 GB train2017.zip!)
    coco_dir = raw_root / "coco2017"
    coco_dir.mkdir(parents=True, exist_ok=True)
    ws_coco = workspace_datasets / "coco2017"
    for zname, check_sub, url in (
        ("annotations_trainval2017.zip", "annotations/instances_val2017.json", "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"),
        ("val2017.zip", "val2017", "http://images.cocodataset.org/zips/val2017.zip"),
    ):
        target_chk = coco_dir / check_sub
        if target_chk.exists():
            continue
        local_z = coco_dir / zname
        if not local_z.is_file():
            if (ws_coco / zname).is_file():
                shutil.copyfile(ws_coco / zname, local_z)
            else:
                _download_if_missing(url, local_z)
        print(f"[EVAL-STAGE] Extracting {local_z.name} ...", flush=True)
        with zipfile.ZipFile(local_z, "r") as zf:
            zf.extractall(coco_dir)
        if local_z.is_file():
            local_z.unlink()

    inst_ev_raw = json.loads((coco_dir / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    cats_map = {int(c["id"]): str(c["name"]) for c in inst_ev_raw["categories"]}
    imgs_ev_meta = {int(im["id"]): (int(im["width"]), int(im["height"]), str(im["file_name"])) for im in inst_ev_raw["images"]}
    anns_by_img_ev: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for a in inst_ev_raw["annotations"]:
        if int(a.get("iscrowd", 0)) == 0 and a.get("segmentation"):
            anns_by_img_ev[int(a["image_id"])].append({
                "cat": cats_map.get(int(a["category_id"]), "object"),
                "area": float(a.get("area", 0.0)),
                "seg": a["segmentation"],
            })
    del inst_ev_raw

    coco_ev_pq = hf_hub_download(qti_repo, "rows/coco_gap_lucia_v1_2/val2017_rows.parquet", repo_type="dataset", token=hf_token)
    cev = pq.read_table(coco_ev_pq, columns=["image_id", "schema_ok", "t2i_vocab_clean", "coco_hallucination_rate", "prompt", "caption"]).to_pylist()
    coco_eval_items: List[Dict[str, Any]] = []
    for r in cev:
        if not r.get("schema_ok") or not r.get("t2i_vocab_clean"):
            continue
        hr = r.get("coco_hallucination_rate")
        if hr is not None and float(hr) > 0.0:
            continue
        iid = int(r["image_id"])
        meta = imgs_ev_meta.get(iid)
        anns = sorted(anns_by_img_ev.get(iid, []), key=lambda x: x["area"], reverse=True)[:8]
        if not meta or len({a["cat"] for a in anns}) < 2:
            continue
        ow, oh, fn = meta
        img_p = coco_dir / "val2017" / fn
        if not img_p.is_file():
            continue
        p = str(r.get("prompt") or "").strip()
        c = str(r.get("caption") or p).strip()
        if not p or _MINOR_OR_NSFW_RE.search(p) or _MINOR_OR_NSFW_RE.search(c):
            continue
        coco_eval_items.append({
            "id": f"coco_val_{iid:012d}",
            "coco_image_id": iid,
            "img_path": str(img_p),
            "orig_w": ow,
            "orig_h": oh,
            "prompt": p,
            "caption": c,
            "anns": anns,
        })
    rng.shuffle(coco_eval_items)
    coco_eval_items = coco_eval_items[:n_coco_eval]

    eval_payload = {
        "docci_val": docci_eval_items,
        "coco_val": coco_eval_items,
        "train_source_counts": {"docci": 8939, "mega_liminal": 814, "big_liminal": 824, "aic": 1100, "coco": 30000, "ffhq": 14000},
        "train_bucket_counts": {
            "448x640": 6813, "512x512": 16014, "576x960": 222, "640x448": 21173,
            "640x896": 3747, "768x768": 756, "896x640": 6861, "960x576": 91,
        },
        "total_train": 55677,
    }
    eval_manifest.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EVAL-STAGE COMPLETE in {time.monotonic()-t0:.1f}s] docci_val={len(docci_eval_items)} | coco_val={len(coco_eval_items)}", flush=True)
    return eval_manifest


# --------------------------------------------------------------------------- Stage 2: 8-GPU Parallel Pre-Caching

def _expand_32_to_128(v: torch.Tensor) -> torch.Tensor:
    v = v.detach().float().reshape(-1)
    if v.numel() == 128:
        return v
    if v.numel() == 32:
        return v.view(32, 1).expand(32, 4).reshape(128)
    raise ValueError(f"Expected 32 or 128 latent stats, got {v.numel()}")


def _norm_lat(z: torch.Tensor, mean_128: torch.Tensor, std_128: torch.Tensor) -> torch.Tensor:
    m32 = mean_128.view(32, 4)[:, 0].to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    s32 = std_128.view(32, 4)[:, 0].clamp_min(1e-5).to(device=z.device, dtype=z.dtype).view(1, 32, 1, 1)
    return (z - m32) / s32


@torch.no_grad()
def cache_corpus_ddp(
    cache_root: Path,
    mean_128: torch.Tensor,
    std_128: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    vae_batch_768: int = 16,
    vae_batch_512: int = 32,
    depth_batch: int = 32,
    text_batch: int = 64,
    seed: int = 202612,
) -> Path:
    """8-GPU parallel sharded pre-caching into zero-copy mmap-ready pure-tensor bucket shards.

    Each rank processes `1/world_size` of every bucket via 3 clean sequential GPU passes:
      1. FLUX.2 VAE (`fp32`) -> normalized `[32, H_l, W_l]` fp32 latents
      2. Depth-Anything-V2-Small -> `u_l0 [16, H_l, W_l]` fp16 + fitted `u_l2 [16, H_l, W_l]` fp16
         + `cm_l2 [gh, gw]` uint8 + COCO `blob_labels` & optics text
      3. Lucia 2B v1.2 penultimate hidden states (`bf16`, ragged non-pad tokens) + exact subword `owner_id`
         for BOTH natural Lucia `prompt:` (with natural COCO noun-phrase span matching!) AND V2 anti-cheat
         structured swap prompts on COCO!
    """
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import (
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForDepthEstimation,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    shards_dir = cache_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    done_marker = shards_dir / f"DONE_r{rank}.json"
    if done_marker.is_file():
        print(f"[CACHE r{rank}] Already cached ({done_marker}); skipping!", flush=True)
        if dist.is_initialized():
            dist.barrier()
        return shards_dir

    t0 = time.monotonic()
    manifest_rows = [json.loads(line) for line in open(cache_root / "manifest.jsonl", "r", encoding="utf-8") if line.strip()]
    coco_anns_path = cache_root / "coco_train_anns.json"
    coco_anns: Dict[str, List[Dict[str, Any]]] = json.loads(coco_anns_path.read_text(encoding="utf-8")) if coco_anns_path.is_file() else {}

    # Group by bucket, then take rank's deterministic interleaved slice!
    by_bucket_all: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in manifest_rows:
        by_bucket_all[r["bucket"]].append(r)
    my_buckets: Dict[str, List[Dict[str, Any]]] = {}
    total_mine = 0
    for bname in sorted(by_bucket_all.keys()):
        sub = by_bucket_all[bname][rank::world_size]
        if sub:
            my_buckets[bname] = sub
            total_mine += len(sub)
    print(f"[CACHE r{rank}] Assigned {total_mine:,} items across {len(my_buckets)} buckets", flush=True)

    # Pre-check which buckets on this rank still need caching
    pending_buckets = [bname for bname in my_buckets if not (shards_dir / bname / f"part_r{rank}.pt").is_file()]
    if not pending_buckets:
        done_marker.write_text(json.dumps({"rank": rank, "total": total_mine}), encoding="utf-8")
        if dist.is_initialized():
            dist.barrier()
        return shards_dir

    # Helper to load & center-fit a batch of PILs to bucket (W, H) using high-quality LANCZOS
    def _load_fit_pils(items: Sequence[Dict[str, Any]], W: int, H: int) -> List[Image.Image]:
        pils: List[Image.Image] = []
        for it in items:
            with Image.open(it["img_path"]) as im:
                rgb = im.convert("RGB")
                if rgb.size != (W, H):
                    rgb = ImageOps.fit(rgb, (W, H), method=Image.LANCZOS)
                pils.append(rgb)
        return pils

    # Pre-fetch all 3 teacher models ONCE on rank 0 so ranks 1..7 load cleanly from local NVMe cache!
    if rank == 0:
        print("[CACHE r0] Pre-fetching FLUX.2 VAE, Depth-Anything-V2, and Lucia 2B v1.2 into HF cache...", flush=True)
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

    # -------------------------------------------------------------------------
    # PASS 1: FLUX.2 VAE (fp32) -> save temporary per-bucket latents to NVMe
    # -------------------------------------------------------------------------
    tmp_dir = cache_root / f"tmp_r{rank}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    vae.requires_grad_(False)
    for bname in pending_buckets:
        lat_tmp = tmp_dir / f"{bname}_lat.pt"
        if lat_tmp.is_file():
            continue
        spec = ALL_BUCKETS[bname]
        items = my_buckets[bname]
        bs = vae_batch_768 if spec.tier == "768" else vae_batch_512
        lats = torch.empty((len(items), 32, spec.lat_h, spec.lat_w), dtype=torch.float32)
        t_b = time.monotonic()
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            pils = _load_fit_pils(chunk, spec.width, spec.height)
            arr = np.stack([np.asarray(im, dtype=np.float32) / 127.5 - 1.0 for im in pils], axis=0)
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
            z = _norm_lat(vae.encode(x).latent_dist.mean, mean_128, std_128)
            lats[i : i + len(chunk)].copy_(z.cpu())
        torch.save(lats, lat_tmp)
        del lats
        if rank == 0:
            print(f"[CACHE r0 PASS1 VAE] {bname}: {len(items):,} latents in {time.monotonic()-t_b:.1f}s", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PASS 2: Depth-Anything-V2-Small -> u_l0 + fitted u_l2/cm_l2 + prompt specs
    # -------------------------------------------------------------------------
    da_id = "depth-anything/Depth-Anything-V2-Small-hf"
    da_proc = AutoImageProcessor.from_pretrained(da_id)
    da_mod = AutoModelForDepthEstimation.from_pretrained(da_id).to(device).eval()
    da_mod.requires_grad_(False)
    rng_fit = random.Random(seed + rank * 7919)

    for bname in pending_buckets:
        geo_tmp = tmp_dir / f"{bname}_geo.pt"
        meta_tmp = tmp_dir / f"{bname}_prompts.json"
        if geo_tmp.is_file() and meta_tmp.is_file():
            continue
        spec = ALL_BUCKETS[bname]
        items = my_buckets[bname]
        N = len(items)
        u_l0_arr = torch.empty((N, 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
        u_l2_arr = torch.empty((N, 16, spec.lat_h, spec.lat_w), dtype=torch.float16)
        cm_l2_arr = torch.empty((N, spec.gh, spec.gw), dtype=torch.uint8)
        prompt_specs: List[Dict[str, Any]] = []

        t_b = time.monotonic()
        for i in range(0, N, depth_batch):
            chunk = items[i : i + depth_batch]
            pils = _load_fit_pils(chunk, spec.width, spec.height)
            inp = da_proc(images=pils, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = da_mod(**inp).predicted_depth
            d_r = torch.nn.functional.interpolate(
                pred.float().unsqueeze(1), size=(spec.lat_h, spec.lat_w), mode="bilinear", align_corners=False
            )[:, 0]  # [B, lat_h, lat_w]
            # Per-image robust [2%, 98%] normalization to [0, 1]
            flat = d_r.reshape(d_r.shape[0], -1)
            lo = torch.quantile(flat, 0.02, dim=1, keepdim=True).unsqueeze(-1)
            hi = torch.quantile(flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
            d_norm = ((d_r - lo) / (hi - lo).clamp_min(1e-4)).clamp(0.0, 1.0)

            for bi, it in enumerate(chunk):
                g_idx = i + bi
                d_i = d_norm[bi]
                bu0 = extract_undertone_from_real_image(d_i, out_h=spec.lat_h, out_w=spec.lat_w, patch_size=2)
                u_l0_arr[g_idx].copy_(bu0.undertone.to(dtype=torch.float16, device="cpu"))

                blob_labels: List[Tuple[int, str]] = []
                if it["source"] == "coco":
                    anns = coco_anns.get(str(it["coco_image_id"]), [])
                    masks_i, cats_i = [], []
                    for a in anns:
                        m = rasterize_coco_segmentation_aspect(
                            a["seg"], it["orig_h"], it["orig_w"], spec.height, spec.width, spec.lat_h, spec.lat_w
                        )
                        if m is not None and float(m.mean()) >= 0.012:
                            masks_i.append(m)
                            cats_i.append(a["cat"])
                    bu2, fitted = fit_primitive_blobs_from_masks_and_depth(
                        d_i.cpu(), masks_i if masks_i else None,
                        out_h=spec.lat_h, out_w=spec.lat_w, patch_size=2,
                        max_instances=MAX_CLUSTERS, shape_policy="random", seed=seed + rank * 100000 + g_idx,
                    )
                    if masks_i:
                        oid_to_pr = {ID_FIRST_BLOB + (pr.rank_id - 1): pr for pr in fitted}
                        for cl in bu2.surviving_clusters:
                            pr = oid_to_pr.get(int(cl.source_object_id))
                            if pr is not None and 0 <= pr.source_idx < len(cats_i):
                                blob_labels.append((int(cl.rank_id), cats_i[pr.source_idx]))
                else:
                    bu2, _ = fit_primitive_blobs_from_masks_and_depth(
                        d_i.cpu(), None,
                        out_h=spec.lat_h, out_w=spec.lat_w, patch_size=2,
                        max_instances=MAX_CLUSTERS, shape_policy="random", seed=seed + rank * 100000 + g_idx,
                    )

                u_l2_arr[g_idx].copy_(bu2.undertone.to(dtype=torch.float16, device="cpu"))
                cm_l2_arr[g_idx].copy_(bu2.token_cluster_map.clamp(0, MAX_CLUSTERS).to(dtype=torch.uint8, device="cpu"))

                # Build natural Lucia prompt (+ natural noun-phrase COCO spans) and optional structured COCO swap prompt!
                # 80% Lucia `prompt:` (color-rich), 20% Lucia `caption:` (fluent sentence diversity)
                nat_txt = it["prompt"] if (rng_fit.random() < 0.80 or not it.get("caption")) else it["caption"]
                nat_spans = match_natural_coco_spans(nat_txt, blob_labels) if blob_labels else []

                struct_txt = ""
                struct_spans: List[Tuple[int, int, int]] = []
                if it["source"] == "coco" and blob_labels:
                    opt_txt = _describe_photo_optics(pils[bi])
                    shuf = rng_fit.random() < 0.50
                    cap_opt = None if (rng_fit.random() < 0.45) else it["prompt"]
                    struct_txt, struct_spans = build_structured_blob_prompt(
                        blob_labels, optics_text=opt_txt, caption_text=cap_opt, shuffle_order=shuf, rng=rng_fit
                    )

                prompt_specs.append({
                    "source": it["source"],
                    "nat_txt": nat_txt,
                    "nat_spans": nat_spans,
                    "struct_txt": struct_txt,
                    "struct_spans": struct_spans,
                })

        torch.save({"u_l0": u_l0_arr, "u_l2": u_l2_arr, "cm_l2": cm_l2_arr}, geo_tmp)
        meta_tmp.write_text(json.dumps(prompt_specs, ensure_ascii=False), encoding="utf-8")
        del u_l0_arr, u_l2_arr, cm_l2_arr
        if rank == 0:
            print(f"[CACHE r0 PASS2 3D-GEO] {bname}: {N:,} undertones+primitives in {time.monotonic()-t_b:.1f}s", flush=True)
    del da_mod, da_proc
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PASS 3: Lucia 2B v1.2 penultimate hidden states + subword owner_id -> Final mmap shards!
    # -------------------------------------------------------------------------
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

    def _encode_ragged(texts_and_spans: Sequence[Tuple[str, List[Tuple[int, int, int]]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode variable-length prompts into compact ragged `(cond_flat [T, 2048] bf16, owner_flat [T] u8, offsets [N+1] i64)`."""
        c_chunks: List[torch.Tensor] = []
        o_chunks: List[torch.Tensor] = []
        offsets = [0]
        total_tok = 0
        for st in range(0, len(texts_and_spans), text_batch):
            sub = texts_and_spans[st : st + text_batch]
            txts = [t if (t and t.strip()) else " " for t, _ in sub]
            enc = tok(
                txts,
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LEN,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            offs_map = enc["offset_mapping"]
            empty = am.sum(dim=1) == 0
            if bool(empty.any()):
                am[empty, 0] = 1
            with torch.autocast("cuda", enabled=False):
                out = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True)
                h = out.hidden_states[-2].to(torch.bfloat16)
            h_cpu = h.cpu()
            am_cpu = am.bool().cpu()

            for bi, (_, spans) in enumerate(sub):
                v_len = max(1, int(am_cpu[bi].sum().item()))
                h_row = h_cpu[bi, :v_len].contiguous()
                own_row = torch.zeros((v_len,), dtype=torch.uint8)
                if spans:
                    off_b = offs_map[bi].tolist()
                    for ti in range(v_len):
                        s0, s1 = off_b[ti]
                        if s1 <= s0:
                            continue
                        for cid, c0, c1 in spans:
                            if s1 > c0 and s0 < c1:
                                own_row[ti] = int(cid)
                                break
                c_chunks.append(h_row)
                o_chunks.append(own_row)
                total_tok += v_len
                offsets.append(total_tok)
        if not c_chunks:
            return torch.empty((0, 2048), dtype=torch.bfloat16), torch.empty((0,), dtype=torch.uint8), torch.zeros((1,), dtype=torch.int64)
        return torch.cat(c_chunks, dim=0), torch.cat(o_chunks, dim=0), torch.tensor(offsets, dtype=torch.int64)

    # Save shared uncond embedding ONCE on rank 0
    if rank == 0 and not (shards_dir / "uncond.pt").is_file():
        enc_u = tok([" "], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids_u = enc_u["input_ids"].to(device)
        am_u = enc_u["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            hu = lm(input_ids=ids_u, attention_mask=am_u, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        mu = am_u.bool()
        hu = (hu * mu.unsqueeze(-1).to(hu.dtype)).cpu()
        torch.save({"uncond_emb": hu, "uncond_mask": mu.cpu()}, shards_dir / "uncond.pt")

    for bname in pending_buckets:
        t_b = time.monotonic()
        prompt_specs = json.loads((tmp_dir / f"{bname}_prompts.json").read_text(encoding="utf-8"))
        nat_list = [(ps["nat_txt"], ps["nat_spans"]) for ps in prompt_specs]
        nat_c, nat_o, nat_off = _encode_ragged(nat_list)

        # Encode structured COCO prompts ONLY for rows that have one (saves memory/time!)
        has_struct = torch.tensor([1 if ps["struct_txt"] else 0 for ps in prompt_specs], dtype=torch.uint8)
        struct_row_map = torch.full((len(prompt_specs),), -1, dtype=torch.int64)
        struct_list: List[Tuple[str, List[Tuple[int, int, int]]]] = []
        for idx, ps in enumerate(prompt_specs):
            if ps["struct_txt"]:
                struct_row_map[idx] = len(struct_list)
                struct_list.append((ps["struct_txt"], ps["struct_spans"]))
        str_c, str_o, str_off = _encode_ragged(struct_list)

        lats = torch.load(tmp_dir / f"{bname}_lat.pt", map_location="cpu", weights_only=True)
        geo = torch.load(tmp_dir / f"{bname}_geo.pt", map_location="cpu", weights_only=True)
        src_ids = torch.tensor([SOURCE_TO_INT[ps["source"]] for ps in prompt_specs], dtype=torch.int32)

        bdir = shards_dir / bname
        bdir.mkdir(parents=True, exist_ok=True)
        final_p = bdir / f"part_r{rank}.pt"
        torch.save({
            "latents": lats,
            "u_l0": geo["u_l0"],
            "u_l2": geo["u_l2"],
            "cm_l2": geo["cm_l2"],
            "nat_cond": nat_c,
            "nat_owner": nat_o,
            "nat_offsets": nat_off,
            "struct_cond": str_c,
            "struct_owner": str_o,
            "struct_offsets": str_off,
            "struct_row_map": struct_row_map,
            "has_struct": has_struct,
            "source_id": src_ids,
        }, final_p)

        # Clean up temporary files immediately to keep NVMe lean
        for fp in (tmp_dir / f"{bname}_lat.pt", tmp_dir / f"{bname}_geo.pt", tmp_dir / f"{bname}_prompts.json"):
            try:
                fp.unlink()
            except OSError:
                pass
        del lats, geo, nat_c, nat_o, str_c, str_o
        if rank == 0:
            print(f"[CACHE r0 PASS3 TEXT+SAVE] {bname}: {len(prompt_specs):,} rows finalized in {time.monotonic()-t_b:.1f}s", flush=True)

    del lm, base_m, inner, tok
    gc.collect()
    torch.cuda.empty_cache()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    done_marker.write_text(json.dumps({"rank": rank, "total": total_mine, "wall_sec": round(time.monotonic() - t0, 1)}), encoding="utf-8")
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        print(f"[CACHE ALL 8 RANKS DONE in {time.monotonic() - t0:.1f}s] shards at {shards_dir}", flush=True)
    return shards_dir


# --------------------------------------------------------------------------- Stage 3: Zero-Copy Mmap Bucket Store

class MmapBucketStore:
    """Zero-copy `mmap=True` multi-shard bucket loader with balanced domain/tier sampling!

    Every rank opens ALL shards of every bucket with `mmap=True` (OS shares physical pages across
    all 8 ranks with minimal RAM footprint!), enabling synchronized bucket-per-step scheduling where
    all 8 ranks train on the exact same `(bucket, tier)` shape while drawing disjoint samples!
    """

    def __init__(self, shards_dir: Path) -> None:
        self.shards_dir = Path(shards_dir)
        u = torch.load(self.shards_dir / "uncond.pt", map_location="cpu", weights_only=True)
        self.uncond_emb: torch.Tensor = u["uncond_emb"]     # [1, L, 2048] bf16
        self.uncond_mask: torch.Tensor = u["uncond_mask"]   # [1, L] bool

        # bucket -> list of mmap dicts
        self.buckets: Dict[str, List[Dict[str, torch.Tensor]]] = {}
        # (bucket, source_name) -> list of (shard_idx, local_idx)
        self.index_by_bucket_source: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
        self.bucket_totals: Dict[str, int] = {}

        for bname in sorted(ALL_BUCKETS.keys()):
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
        *,
        use_struct_prob: float = 0.50,
    ) -> Dict[str, Any]:
        """Gather a homogeneous `(bucket_name, source_name)` micro-batch directly from mmap pages."""
        pool = self.index_by_bucket_source[(bucket_name, source_name)]
        shards = self.buckets[bucket_name]
        spec = ALL_BUCKETS[bucket_name]

        chosen = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
        lats = torch.stack([shards[si]["latents"][li] for si, li in chosen], dim=0)
        u_l0 = torch.stack([shards[si]["u_l0"][li] for si, li in chosen], dim=0).float()
        u_l2 = torch.stack([shards[si]["u_l2"][li] for si, li in chosen], dim=0).float()
        cm_l2 = torch.stack([shards[si]["cm_l2"][li] for si, li in chosen], dim=0).long()

        # Reconstruct padded [B, L_max, 2048] + cmask + tok_owner from compact ragged arrays
        c_rows, o_rows = [], []
        max_l = 1
        for si, li in chosen:
            sh = shards[si]
            smap = int(sh["struct_row_map"][li].item())
            if smap >= 0 and rng.random() < use_struct_prob:
                a0 = int(sh["struct_offsets"][smap].item())
                a1 = int(sh["struct_offsets"][smap + 1].item())
                cr = sh["struct_cond"][a0:a1]
                orw = sh["struct_owner"][a0:a1]
            else:
                a0 = int(sh["nat_offsets"][li].item())
                a1 = int(sh["nat_offsets"][li + 1].item())
                cr = sh["nat_cond"][a0:a1]
                orw = sh["nat_owner"][a0:a1]
            c_rows.append(cr)
            o_rows.append(orw)
            if cr.shape[0] > max_l:
                max_l = int(cr.shape[0])

        # Round max_l up to multiple of 8 (clean TensorCore alignment, minimal pad waste!)
        pad_l = min(MAX_SEQ_LEN, ((max_l + 7) // 8) * 8)
        cond = torch.zeros((batch_size, pad_l, 2048), dtype=torch.bfloat16)
        cmask = torch.zeros((batch_size, pad_l), dtype=torch.bool)
        owner = torch.zeros((batch_size, pad_l), dtype=torch.long)
        for bi, (cr, orw) in enumerate(zip(c_rows, o_rows)):
            L_i = min(pad_l, int(cr.shape[0]))
            cond[bi, :L_i].copy_(cr[:L_i])
            cmask[bi, :L_i] = True
            owner[bi, :L_i].copy_(orw[:L_i].long())

        return {
            "spec": spec,
            "latents": lats,
            "u_l0": u_l0,
            "u_l2": u_l2,
            "cm_l2": cm_l2,
            "cond": cond,
            "cmask": cmask,
            "owner": owner,
        }
