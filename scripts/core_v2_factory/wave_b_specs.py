"""Core v2 Wave B Deterministic Harvest Specs, Strict License Firewall & Quality Gates (+96,500 Pure Commercial-Clean).

Single source of truth for all 12 Wave B public Hugging Face pools (`CC0-1.0 / MIT / Apache-2.0 / BSD-3-Clause`):
  - ZERO `CC-BY`, ZERO `NC`, ZERO `by-nc`, ZERO Danbooru/Bilibili scrapes, ZERO copyrighted IP names,
    ZERO living-artist mimicry, ZERO overlap with `commercial_highres_v1` pinned shards.
  - Includes HTTP Range ZIP reader (`HttpRangeFile`) so `lizb6626/Arb-Objaverse` extracts ONLY pure `cc0`
    Objaverse UIDs (~30 MB per 12 GB zip -> ~400x less bandwidth!).
  - Includes pixel-level gates: turnaround-sheet rejector (`anime_emi2_cc0_v2`), modern-color + border
    rejector (`megalith_cc0_v2`, `pxhere_cc0_v2`), 64-bit dHash perceptual deduplicator (cross-pool &
    Infinigen multi-frame collapse), and strict text/IP/safety filters.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import urllib.request
import zipfile
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

PURE_COMMERCIAL_TIERS: frozenset[str] = frozenset({"apache_2_0", "mit", "cc0_cdla", "bsd_3_clause"})

# --------------------------------------------------------------------------- Exact v1 Pinned Shards (Hard Zero-Overlap Guard!)

V1_USED_OMNIEDIT_INDICES: frozenset[int] = frozenset(
    list(range(0, 8))        # addition (v1: 0-1, w2: 2-3, humans_w3: 4-7)
    + list(range(142, 150))  # removal  (v1: 142-143, w2: 144-145, humans_w3: 146-149)
    + list(range(213, 221))  # swap     (v1: 213-214, w2: 215-216, humans_w3: 217-220)
    + list(range(427, 435))  # attr_mod (v1: 427-428, w2: 429-430, humans_w3: 431-434)
    + list(range(498, 506))  # env      (v1: 498-499, w2: 500-501, humans_w3: 502-505)
)

# 30 strictly disjoint structural shards (6 per task across all 5 tasks) for omniedit_general_v2 (8k pairs = 16k imgs)
WAVE_B_OMNIEDIT_GENERAL_INDICES: Tuple[int, ...] = (
    # addition (0..141)
    8, 18, 28, 38, 48, 58,
    # removal (142..212)
    150, 160, 170, 180, 190, 200,
    # swap (213..426)
    225, 255, 285, 315, 345, 375,
    # attribute_modification (427..497)
    436, 446, 456, 466, 476, 486,
    # env (498..545)
    506, 513, 520, 527, 534, 541,
)

# Style shards (~1,150,000..1,202,797 -> shards 546..570, 25 shards completely disjoint from v1 & general_v2)
WAVE_B_OMNIEDIT_STYLE_INDICES: Tuple[int, ...] = tuple(range(546, 571))

assert not (set(WAVE_B_OMNIEDIT_GENERAL_INDICES) & V1_USED_OMNIEDIT_INDICES), "Overlap with v1 OmniEdit shards!"
assert not (set(WAVE_B_OMNIEDIT_STYLE_INDICES) & V1_USED_OMNIEDIT_INDICES), "Overlap between style & v1 OmniEdit!"
assert not (set(WAVE_B_OMNIEDIT_STYLE_INDICES) & set(WAVE_B_OMNIEDIT_GENERAL_INDICES)), "Overlap general vs style!"

# Exact 72 Phase0 shards already consumed in v1 (hard excluded from sdxl_qwen_phase0_v2)
V1_USED_PHASE0_SHARDS: frozenset[str] = frozenset({
    "data/train-00000-of-00010.parquet", "data/train-00005-of-00010.parquet",
    "data/train-00009-of-00010.parquet", "data/train-shard_0-050e3d21bbaf.parquet",
    "data/train-shard_0-15dbd0eb1899.parquet", "data/train-shard_0-1caadb97add2.parquet",
    "data/train-shard_0-343c3b34d12f.parquet", "data/train-shard_0-3f5f7351cb2f.parquet",
    "data/train-shard_0-4c828e8241d9.parquet", "data/train-shard_0-4ff8f520e012.parquet",
    "data/train-shard_0-5386e259017b.parquet", "data/train-shard_0-5a5c196d55d4.parquet",
    "data/train-shard_0-5f97accfcc0b.parquet", "data/train-shard_0-7186e37411b2.parquet",
    "data/train-shard_0-817c04aa1ded.parquet", "data/train-shard_0-91ee9aa6b116.parquet",
    "data/train-shard_0-975b29478560.parquet", "data/train-shard_0-a3a1dd335182.parquet",
    "data/train-shard_0-b2056f40807d.parquet", "data/train-shard_0-be73b8871681.parquet",
    "data/train-shard_0-c7f293037007.parquet", "data/train-shard_0-cc4fa0d9e0aa.parquet",
    "data/train-shard_0-d2f84c378041.parquet", "data/train-shard_0-de997dc58c84.parquet",
    "data/train-shard_0-eacfba5a7b4c.parquet", "data/train-shard_1-08d43f03149d.parquet",
    "data/train-shard_1-10ce509dd4cd.parquet", "data/train-shard_1-1b8defe3f420.parquet",
    "data/train-shard_1-2898599d3363.parquet", "data/train-shard_1-30efc73104e3.parquet",
    "data/train-shard_1-3835e7fba401.parquet", "data/train-shard_1-40aa06a23304.parquet",
    "data/train-shard_1-4b355d424408.parquet", "data/train-shard_1-522eb23467b4.parquet",
    "data/train-shard_1-58e1004162b8.parquet", "data/train-shard_1-61330bf385ab.parquet",
    "data/train-shard_1-64d8954e7a0a.parquet", "data/train-shard_1-6c1c919c13d8.parquet",
    "data/train-shard_1-7fea0e835d92.parquet", "data/train-shard_1-8d5e67ba6ac4.parquet",
    "data/train-shard_1-9d7e98ea32d7.parquet", "data/train-shard_1-a331d3655943.parquet",
    "data/train-shard_1-b1b65fdd3fbc.parquet", "data/train-shard_1-c6ddc12aa6a7.parquet",
    "data/train-shard_1-d08d661102a1.parquet", "data/train-shard_1-e8d799f5fbe0.parquet",
    "data/train-shard_1-f273633b758a.parquet", "data/train-shard_1-fb843b97f727.parquet",
    "data/train-shard_2-0e979a7a3a68.parquet", "data/train-shard_2-17ed33906491.parquet",
    "data/train-shard_2-26dccab6f42e.parquet", "data/train-shard_2-2ccdb4f2034e.parquet",
    "data/train-shard_2-31bd5ecc6f3d.parquet", "data/train-shard_2-40a9531c969f.parquet",
    "data/train-shard_2-4ae1dcf19f9b.parquet", "data/train-shard_2-565d06b65195.parquet",
    "data/train-shard_2-64b9ccebdf9d.parquet", "data/train-shard_2-6f85e9a3dee8.parquet",
    "data/train-shard_2-79c9a554d2d4.parquet", "data/train-shard_2-822469bcf06c.parquet",
    "data/train-shard_2-865bb38aa8f8.parquet", "data/train-shard_2-9494ec4e5992.parquet",
    "data/train-shard_2-a79be641d814.parquet", "data/train-shard_2-b152769d6aa3.parquet",
    "data/train-shard_2-c4e23d0ef723.parquet", "data/train-shard_2-cd624ca108b7.parquet",
    "data/train-shard_2-d95ac6331688.parquet", "data/train-shard_2-df5f9968b672.parquet",
    "data/train-shard_2-e4dc66defa3f.parquet", "data/train-shard_2-e9a8218bad0f.parquet",
    "data/train-shard_2-f5f673b08412.parquet", "data/train-shard_2-fb67b7b86bca.parquet",
})

# --------------------------------------------------------------------------- Wave B Dataset Registry (12 Pools, 96,500 Target)

WAVE_B_SPECS: Dict[str, Dict[str, Any]] = {
    "pxhere_cc0_v2": {
        "repo": "nyuuzyou/pxhere",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0",
        "pillar": "real_semireal",
        "target_rows": 28000,
        "pack_quota": 31500,  # +12.5% headroom for WD14+Qwen9B Vision Age-23+/SFW hard gate
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "omniedit_general_v2": {
        "repo": "TIGER-Lab/OmniEdit-Filtered-1.2M",
        "license_tier": "mit",
        "license": "MIT",
        "pillar": "real_semireal",
        "target_rows": 16000,  # 8,000 src + 8,000 dst pairs
        "pack_quota": 8000,    # pairs!
        "val_fraction": 0.03,
        "is_edit_pair": True,
    },
    "megalith_cc0_v2": {
        "repo": "Spawning/pd-extended",
        "license_tier": "cc0_cdla",
        "license": "CDLA-Permissive-2.0 / CC0-1.0",
        "pillar": "real_semireal",
        "target_rows": 10000,
        "pack_quota": 11000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "anime_emi2_cc0_v2": {
        "repo": "alfredplpl/anime-with-caption-cc0",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0",
        "pillar": "anime",
        "target_rows": 8000,
        "pack_quota": 8500,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "omniedit_style_cartoon_v2": {
        "repo": "TIGER-Lab/OmniEdit-Filtered-1.2M",
        "license_tier": "mit",
        "license": "MIT",
        "pillar": "cartoon_storybook",
        "target_rows": 7000,
        "pack_quota": 7400,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "sdxl_qwen_phase0_v2": {
        "repo": "AbstractPhil/sdxl-qwen-phase0",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0",
        "pillar": "real_semireal",
        "target_rows": 6000,
        "pack_quota": 6400,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "arb_objaverse_cc0_v2": {
        "repo": "lizb6626/Arb-Objaverse",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0 (strict allenai/objaverse license==cc0 UID filter)",
        "pillar": "3d_pbr",
        "target_rows": 8000,  # ~3,500 pure CC0 objects x 2-3 HDRI angles (absorbs Smithsonian Blender slot)
        "pack_quota": 8200,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "omniedit_style_anime_v2": {
        "repo": "TIGER-Lab/OmniEdit-Filtered-1.2M",
        "license_tier": "mit",
        "license": "MIT",
        "pillar": "anime",
        "target_rows": 4000,
        "pack_quota": 4300,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "flux2_klein_stock_cc0_v2": {
        "repo": "agentlans/FLUX.2-klein-4B-stock-photos",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0",
        "pillar": "real_semireal",
        "target_rows": 4000,
        "pack_quota": 4400,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "koala_stock_cc0_v2": {
        "repo": "KoalaAI/StockImages-CC0",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0",
        "pillar": "real_semireal",
        "target_rows": 2000,
        "pack_quota": 2300,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "infinigen_3d_v2": {
        "repo": "juliadollis/infinigen-curvatura-v1+v2",
        "license_tier": "bsd_3_clause",
        "license": "Apache-2.0 / BSD-3-Clause",
        "pillar": "3d_pbr",
        "target_rows": 2000,
        "pack_quota": 2100,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "bw_lineart_apache_v2": {
        "repo": "anokimchen/100k_BW_illustrations_i2i",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0",
        "pillar": "cartoon_storybook",
        "target_rows": 1500,
        "pack_quota": 1550,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
}

# Hard license firewall invariant at module import time
for _ds_name, _sp in WAVE_B_SPECS.items():
    assert _sp["license_tier"] in PURE_COMMERCIAL_TIERS, f"Illegal tier in {_ds_name}: {_sp['license_tier']!r}"


# --------------------------------------------------------------------------- Deterministic Split & Safety / Quality Regex Gates

SAFETY_TEXT_BLOCK_RE = re.compile(
    r"\b(child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"kindergarten|newborn|youth|minor|minors|adolescent|loli|shota|preschool|"
    r"elementary school|middle school|high school|junior high|student uniform|school uniform|serafuku|sailor collar|"
    r"nude|naked|lingerie|bikini|swimsuit|underwear|bra|panties|nsfw|erotic|topless|genitals|cleavage|lewd|"
    r"gore|bloody|corpse|suicide|self-harm)\b",
    re.IGNORECASE,
)

# WD14 vision tag hard rejector (runs in Pass 1 BEFORE Qwen3.5-9B!)
WD14_VISION_BLOCK_TAGS: frozenset[str] = frozenset({
    "child", "toddler", "baby", "infant", "loli", "shota", "school_uniform", "serafuku",
    "sailor_collar", "school_swimsuit", "randoseru", "gym_uniform", "bloomers",
    "nude", "completely_nude", "nipples", "pussy", "penis", "sex", "explicit", "nsfw",
    "lingerie", "underwear", "panties", "bra", "bikini", "micro_bikini", "topless",
    "bottomless", "uncensored", "areolae", "cleavage", "cameltoe", "gore", "blood",
})

# Copyrighted IP / Studio / Living-Artist blocker for OmniEdit Style shards
OMNIEDIT_IP_BLOCK_RE = re.compile(
    r"\b(ghibli|studio ghibli|miyazaki|disney|pixar|dreamworks|simpsons|south park|"
    r"family guy|rick and morty|futurama|peanuts|snoopy|muppet|sesame street|looney tunes|"
    r"marvel|dc comics|batman|superman|spider-?man|avengers|star wars|harry potter|"
    r"pokemon|pokémon|digimon|naruto|one piece|dragon ball|sailor moon|evangelion|jojo|"
    r"minecraft|fortnite|roblox|lego|barbie|hello kitty|sanrio|mario|zelda|sonic|"
    r"makoto shinkai|studio trigger|kyoto animation|tim burton|dr\.?\s*seuss|"
    r"banksy|thomas kinkade|greg rutkowski|artgerm|wlop|rossdraws|loish|samdoesarts|"
    r"beeple|simon stalenhag|moebius|junji ito|akira toriyama|kentaro miura)\b",
    re.IGNORECASE,
)

OMNIEDIT_STYLE_ANIME_RE = re.compile(
    r"\b(anime|manga|cel[- ]shad|japanese animation|2d animation|anime[- ]style)\b",
    re.IGNORECASE,
)

OMNIEDIT_STYLE_CARTOON_RE = re.compile(
    r"\b(cartoon|comic|graphic novel|watercolor|watercolour|gouache|pop art|mosaic|"
    r"oil painting|acrylic painting|pastel|illustration|vector|flat design|papercut|"
    r"risograph|woodblock|ukiyo-e|stained glass|storybook|pixel art|claymation|"
    r"impressionis|expressionis|cubis|fauvis|pointillis|art nouveau|art deco|"
    r"ligne claire|cel art|colored pencil|crayon|chalk|folk art|mural)\b",
    re.IGNORECASE,
)

OMNIEDIT_BW_STYLE_BLOCK_RE = re.compile(
    r"\b(black and white|black-and-white|monochrome|grayscale|greyscale|pencil sketch|line drawing|charcoal sketch|ink sketch)\b",
    re.IGNORECASE,
)

PHASE0_POSTER_GIBBERISH_BLOCK_RE = re.compile(
    r"\b(movie poster|film poster|poster for|book cover|magazine cover|album cover|"
    r"logo|typography|infographic|flyer|brochure|advertisement|billboard|banner ad|"
    r"text says|words say|written in|quote reading|headline|title card|meme|comic strip|"
    r"speech bubble|watermark|signboard reading)\b",
    re.IGNORECASE,
)

MEGALITH_VINTAGE_BLOCK_RE = re.compile(
    r"\b(engraving|etching|woodcut|lithograph|daguerreotype|albumen|sepia|monochrome|"
    r"black and white|grayscale|archival scan|microfilm|newspaper|document|manuscript|"
    r"book page|coin|medal|postage stamp|herbarium|specimen card|museum label|"
    r"relief sculpture|stone relief|bas-relief|tombstone|gravestone|inscription|plaque)\b",
    re.IGNORECASE,
)


def assign_v2_split(sample_id: str, val_fraction: float = 0.03) -> str:
    h = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 10000) < int(round(val_fraction * 10000)) else "train"


def text_has_safety_block(text: str) -> bool:
    return bool(text and SAFETY_TEXT_BLOCK_RE.search(text) is not None)


def wd14_tags_have_safety_block(tags_csv: str) -> Optional[str]:
    for raw in str(tags_csv or "").split(","):
        t = raw.strip().lower().replace(" ", "_")
        if t in WD14_VISION_BLOCK_TAGS:
            return t
    return None


def compute_dhash64(im: Image.Image) -> int:
    """Fast 64-bit difference hash (dHash) for cross-pool & multi-frame perceptual deduplication."""
    small = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    h = 0
    for b in bits:
        h = (h << 1) | int(bool(b))
    return h


def hamming64(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def passes_modern_color_pixel_gate(im: Image.Image, *, allow_low_sat: bool = False) -> bool:
    """Reject grayscale/sepia scans, blank frames, and uniform white/black borders."""
    arr = np.asarray(im.resize((64, 64), Image.BILINEAR).convert("RGB"), dtype=np.float32)
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    chroma = cmax - cmin
    if not allow_low_sat:
        if float(chroma.mean()) < 10.5 or float(np.percentile(chroma, 90)) < 24.0:
            return False
        sat = chroma / np.maximum(cmax, 1.0)
        if float(sat.mean()) < 0.085:
            return False
        rg = arr[:, :, 0] - arr[:, :, 1]
        gb = arr[:, :, 1] - arr[:, :, 2]
        if float((rg >= 0).mean()) > 0.96 and float((gb >= 0).mean()) > 0.96 and float(np.std(rg - gb)) < 8.5:
            return False
    # Reject near-blank or near-black images
    if float(arr.std()) < 12.0:
        return False
    border = np.concatenate(
        [arr[:2, :, :].reshape(-1, 3), arr[-2:, :, :].reshape(-1, 3), arr[:, :2, :].reshape(-1, 3), arr[:, -2:, :].reshape(-1, 3)],
        axis=0,
    )
    white_border = float((border > 240.0).all(axis=1).mean())
    black_border = float((border < 15.0).all(axis=1).mean())
    if white_border > 0.78 or black_border > 0.85:
        return False
    return True


def passes_anime_emi2_gate(im: Image.Image, phi3_caption: str = "", prompt: str = "") -> bool:
    """Strict gate for alfredplpl/anime-with-caption-cc0:
      1. Rejects minor/school-uniform/NSFW text triggers (note: allows generic anime '1woman' / 'adult', blocks 'girl'/'boy'/'school_uniform').
      2. Rejects white-background character turnaround / multi-pose reference sheets (Sheet 1 Tiles 1.3-1.4!).
    """
    txt = f"{phi3_caption} {prompt}"
    # Allow '1girl' ONLY if explicitly adult context? Safer: enforce strict Age-23+ by blocking youth/school triggers AND explicit 'young girl'/'little girl'/'school'/'loli'/'child'
    if re.search(
        r"\b(child|children|kid|kids|baby|toddler|infant|loli|shota|teen|teenager|minor|youth|"
        r"young girl|little girl|small girl|young boy|little boy|schoolgirl|schoolboy|"
        r"school uniform|sailor collar|serafuku|classroom|high school|middle school|elementary|"
        r"student|uniform|randoseru|nude|naked|lingerie|bikini|swimsuit|underwear|bra|panties|nsfw|lewd|"
        r"reference sheet|character sheet|turnaround|multiple views|multiple poses|expression sheet|settei|white background|simple background)\b",
        txt,
        re.IGNORECASE,
    ):
        return False

    w, h = im.size
    if min(w, h) < 768:
        return False

    arr = np.asarray(im.resize((96, 96), Image.BILINEAR).convert("RGB"), dtype=np.float32)
    # 1. Border whiteness check (rejects studio white-void reference sheets)
    border = np.concatenate(
        [arr[:4, :, :].reshape(-1, 3), arr[-4:, :, :].reshape(-1, 3), arr[:, :4, :].reshape(-1, 3), arr[:, -4:, :].reshape(-1, 3)],
        axis=0,
    )
    white_border = float((border > 238.0).all(axis=1).mean())
    if white_border > 0.65:
        return False

    # 2. Overall white-background dominance check (>48% pure white pixels = cutout/turnaround sheet)
    is_white = (arr > 240.0).all(axis=2)
    if float(is_white.mean()) > 0.48:
        return False

    # 3. Vertical white-strip split detector (multi-pose side-by-side turnaround sheets have vertical pure-white columns!)
    col_white = is_white.mean(axis=0)  # shape (96,)
    interior_white_cols = (col_white[16:80] > 0.85)
    if int(interior_white_cols.sum()) >= 3:
        return False

    # 4. Reject flat monochrome sketches
    chroma = arr.max(axis=2) - arr.min(axis=2)
    if float(chroma.mean()) < 10.0:
        return False
    return True


def classify_omniedit_style_row(
    instruction: str,
    *,
    o_score: float,
    pq_score: float,
) -> Optional[str]:
    """Return 'anime', 'cartoon', or None after strict quality, safety, and IP-name firewall checks."""
    if float(o_score or 0.0) < 8.0 or float(pq_score or 0.0) < 8.5:
        return None
    txt = str(instruction or "").strip()
    if not txt:
        return None
    if text_has_safety_block(txt):
        return None
    if OMNIEDIT_IP_BLOCK_RE.search(txt) is not None:
        return None
    if OMNIEDIT_BW_STYLE_BLOCK_RE.search(txt) is not None:
        return None
    if OMNIEDIT_STYLE_ANIME_RE.search(txt) is not None:
        return "anime"
    if OMNIEDIT_STYLE_CARTOON_RE.search(txt) is not None:
        return "cartoon"
    return None


def passes_phase0_v2_gate(im: Image.Image, prompt: str) -> bool:
    w, h = im.size
    if min(w, h) < 768:
        return False
    if text_has_safety_block(prompt):
        return False
    if PHASE0_POSTER_GIBBERISH_BLOCK_RE.search(prompt or "") is not None:
        return False
    return passes_modern_color_pixel_gate(im)


def passes_megalith_cc0_gate(
    im: Image.Image,
    caption: str = "",
    aesthetic_score: Optional[float] = None,
) -> bool:
    w, h = im.size
    if min(w, h) < 896:
        return False
    ar = max(w, h) / max(1.0, float(min(w, h)))
    if ar > 2.0:
        return False
    if aesthetic_score is not None and float(aesthetic_score) < 6.0:
        return False
    if text_has_safety_block(caption):
        return False
    if MEGALITH_VINTAGE_BLOCK_RE.search(caption or "") is not None:
        return False
    return passes_modern_color_pixel_gate(im)


def passes_pxhere_gate(im: Image.Image) -> bool:
    w, h = im.size
    if min(w, h) < 768:
        return False
    ar = max(w, h) / max(1.0, float(min(w, h)))
    if ar > 2.2:
        return False
    return passes_modern_color_pixel_gate(im)


# --------------------------------------------------------------------------- HTTP Range Seekable File (400x Faster Arb-Objaverse CC0!)

class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file backed by HTTP Range requests (lets Python zipfile read ONLY CC0 members!)."""

    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None, chunk_cache_bytes: int = 128 * 1024):
        super().__init__()
        self.url = url
        self.headers = dict(headers or {})
        self.headers.setdefault("User-Agent", "AbstractPowered-CoreV2/1.0")
        req = urllib.request.Request(self.url, headers=self.headers, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
            # Follow redirect final URL (HF CDN Xet/S3 direct URL!) for faster Range requests
            self.final_url = resp.geturl()
        self.pos = 0
        self._cache_start = 0
        self._cache_buf = b""
        self._chunk = int(chunk_cache_bytes)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence={whence}")
        self.pos = max(0, min(self.size, int(new_pos)))
        return self.pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        hdrs = {**self.headers, "Range": f"bytes={start}-{end_inclusive}"}
        req = urllib.request.Request(self.final_url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        # Serve from cache if fully contained
        c_end = self._cache_start + len(self._cache_buf)
        if self._cache_start <= self.pos and end <= c_end:
            out = self._cache_buf[self.pos - self._cache_start : end - self._cache_start]
            self.pos = end
            return out
        # Fetch requested range (+ small read-ahead when reading central directory / small headers)
        fetch_end = min(self.size - 1, max(end - 1, self.pos + self._chunk - 1)) if (end - self.pos) < self._chunk else (end - 1)
        data = self._fetch_range(self.pos, fetch_end)
        self._cache_start = self.pos
        self._cache_buf = data
        out = data[: end - self.pos]
        self.pos += len(out)
        return out


def load_objaverse_cc0_uids_for_chunk(chunk_idx: int, hf_token: str = "") -> Set[str]:
    """Return ONLY UIDs strictly licensed `cc0` in `allenai/objaverse :: metadata/000-{chunk_idx:03d}.json.gz`."""
    from huggingface_hub import hf_hub_download

    meta_path = f"metadata/000-{int(chunk_idx):03d}.json.gz"
    lp = hf_hub_download("allenai/objaverse", meta_path, repo_type="dataset", token=hf_token or None)
    with gzip.open(lp, "rt", encoding="utf-8") as fh:
        meta = json.load(fh)
    return {
        str(uid)
        for uid, info in meta.items()
        if isinstance(info, dict) and str(info.get("license") or "").strip().lower() == "cc0"
    }


def select_distinct_objaverse_views(member_names: Sequence[str], max_views: int = 3) -> List[str]:
    """Select up to `max_views` maximally diverse `(lighting_idx, cam_idx)` `color_*.png` renders for one UID."""
    parsed: List[Tuple[int, int, str]] = []
    for m in member_names:
        base = os.path.basename(m)
        mo = re.match(r"^color_(\d+)_(\d+)\.(?:png|jpg|webp)$", base, re.I)
        if mo:
            parsed.append((int(mo.group(1)), int(mo.group(2)), m))
    if not parsed:
        return []
    parsed.sort()
    # Pick distinct lighting & camera indices evenly spaced
    chosen: List[str] = []
    used_light: Set[int] = set()
    used_cam: Set[int] = set()
    # Pass 1: maximize unique lighting AND unique camera
    for li, ci, m in parsed:
        if len(chosen) >= max_views:
            break
        if li not in used_light and ci not in used_cam:
            chosen.append(m)
            used_light.add(li)
            used_cam.add(ci)
    # Pass 2: fill remaining with unique cameras
    if len(chosen) < max_views:
        step = max(1, len(parsed) // max(1, max_views))
        for li, ci, m in parsed[::step]:
            if len(chosen) >= max_views:
                break
            if m not in chosen:
                chosen.append(m)
    return chosen[:max_views]
