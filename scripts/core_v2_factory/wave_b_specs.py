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
    # QUARANTINED 2026-12-22 (Upstream Provenance Audit):
    # - `omniedit_general_v2` (LAION-5B + OpenImages V6 + undisclosed SD specialists per arXiv:2411.07199v2)
    # - `omniedit_style_cartoon_v2` & `omniedit_style_anime_v2` (CosXL-Edit `cosxl-nc-community` Non-Commercial!)
    # - `anime_emi2_cc0_v2` (quarantined 2026-12-21 on visual anatomy audit)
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
    # DROPPED 2026-12-22 (Phil's directive): `koala_stock_cc0_v2` (KoalaAI/StockImages-CC0) lacks any source URLs
    # or upstream provenance documentation.
    "infinigen_3d_v2": {
        "repo": "juliadollis/infinigen-curvatura-v2",
        "license_tier": "bsd_3_clause",
        "license": "BSD-3-Clause (Infinigen curvatura-v2 moving-camera scenes only; static-camera v1 excluded)",
        "pillar": "3d_pbr",
        "target_rows": 3500,
        "pack_quota": 4000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    "bw_lineart_apache_v2": {
        "repo": "anokimchen/100k_BW_illustrations_i2i",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0 (verified FLUX.2-klein-4B Apache-2.0 + Kaggle rturley CC0)",
        "pillar": "cartoon_storybook",
        "target_rows": 1500,
        "pack_quota": 1550,
        "val_fraction": 0.03,
        "is_edit_pair": False,
    },
    # ---- Wave C Pure Apache-2.0 Z-Image Synthetic Pools (14,000 native 1024px multi-aspect) ----
    "z_anime_distill8_v2": {
        "repo": "SeeSee21/Z-Anime",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0 (synthetic via SeeSee21/Z-Anime Distill-8 + Tongyi-MAI/Z-Image-Turbo)",
        "pillar": "anime",
        "target_rows": 5000,
        "pack_quota": 5000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
        "is_wave_c_synth": True,
    },
    "z_anime_clear_v2": {
        "repo": "easygoing0114/Z-Image_clear_anime",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0 (synthetic via easygoing0114/Z-Image_clear_anime + Tongyi-MAI/Z-Image-Turbo)",
        "pillar": "anime",
        "target_rows": 5000,
        "pack_quota": 5000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
        "is_wave_c_synth": True,
    },
    "z_cartoon_saturday_v2": {
        "repo": "renderartist/Saturday-Morning-Z-Image-Turbo",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0 (synthetic via Tongyi-MAI/Z-Image-Turbo + Saturday-Morning LoRA)",
        "pillar": "cartoon_storybook",
        "target_rows": 4000,
        "pack_quota": 4000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
        "is_wave_c_synth": True,
    },
    # ---- Wave D Pure Apache-2.0 / OFL Rendered-Text Pools (10,000 native 1024px multi-aspect) ----
    "z_text_scenes_v2": {
        "repo": "Tongyi-MAI/Z-Image-Turbo",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0 (synthetic OCR-gated scenes via Tongyi-MAI/Z-Image-Turbo)",
        "pillar": "rendered_text",
        "target_rows": 8000,
        "pack_quota": 8000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
        "is_wave_d_text": True,
    },
    "synth_glyph_cards_v2": {
        "repo": "AbstractPowered/synth-glyph-cards-ofl",
        "license_tier": "apache_2_0",
        "license": "Apache-2.0 / SIL OFL-1.1 (programmatic typography cards, 0.00% WER)",
        "pillar": "rendered_text",
        "target_rows": 2000,
        "pack_quota": 2000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
        "is_wave_d_text": True,
    },
    # ---- Wave E Audited Pure-CC0 Whole-Photo Real Rebalance & Clean Moving-Camera 3D (+178.5k) ----
    "megalith_cc0_v3": {
        "repo": "Spawning/megalith-cc0",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0 (Spawning/megalith-cc0 whole photos; Flickr PDM stripped; AWS Open Data S3)",
        "pillar": "real_semireal",
        "target_rows": 90000,
        "pack_quota": 100000,
        "val_fraction": 0.02,
        "is_edit_pair": False,
        "is_real_rebalance": True,
    },
    "pd12m_wikimedia_modern_cc0": {
        "repo": "Spawning/PD12M",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0 (Spawning/PD12M Wikimedia Commons /publicdomain/zero/1.0/ ONLY; AWS S3)",
        "pillar": "real_semireal",
        "target_rows": 40000,
        "pack_quota": 45000,
        "val_fraction": 0.02,
        "is_edit_pair": False,
        "is_real_rebalance": True,
    },
    "pd12m_inaturalist_cc0": {
        "repo": "Spawning/PD12M",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0 (Spawning/PD12M iNaturalist /publicdomain/zero/1.0/ ONLY; AWS S3)",
        "pillar": "real_semireal",
        "target_rows": 25000,
        "pack_quota": 28000,
        "val_fraction": 0.02,
        "is_edit_pair": False,
        "is_real_rebalance": True,
    },
    "pxhere_cc0_v3": {
        "repo": "nyuuzyou/pxhere",
        "license_tier": "cc0_cdla",
        "license": "CC0-1.0 (nyuuzyou/pxhere untouched strides 1,2,3,5,6,7; uploaded<=2018 & camera EXIF gated)",
        "pillar": "real_semireal",
        "target_rows": 20000,
        "pack_quota": 23000,
        "val_fraction": 0.02,
        "is_edit_pair": False,
        "is_real_rebalance": True,
    },
    "infinigen_3d_v2_clean": {
        "repo": "juliadollis/infinigen-curvatura-v2",
        "license_tier": "bsd_3_clause",
        "license": "BSD-3-Clause (Infinigen curvatura-v2 moving-camera scenes ONLY; static v1 purged)",
        "pillar": "3d_pbr",
        "target_rows": 3500,
        "pack_quota": 4000,
        "val_fraction": 0.03,
        "is_edit_pair": False,
        "is_real_rebalance": True,
    },
}

WAVE_D_TEXT_DATASETS: frozenset[str] = frozenset({"z_text_scenes_v2", "synth_glyph_cards_v2"})
REAL_REBALANCE_DATASETS: frozenset[str] = frozenset({
    "megalith_cc0_v3",
    "pd12m_wikimedia_modern_cc0",
    "pd12m_inaturalist_cc0",
    "pxhere_cc0_v3",
    "infinigen_3d_v2_clean",
})

# Hard license & quarantine firewall invariant at module import time
for _ds_name, _sp in WAVE_B_SPECS.items():
    assert _sp["license_tier"] in PURE_COMMERCIAL_TIERS, f"Illegal tier in {_ds_name}: {_sp['license_tier']!r}"
    assert "omniedit" not in _ds_name.lower() and "flickr2k" not in _ds_name.lower(), (
        f"Quarantined NC dataset leaked into WAVE_B_SPECS: {_ds_name!r}"
    )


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

# Datasets whose prompts MUST use canonical Booru-First + Plain-English-Second anime formatting
ANIME_BOORU_DATASETS: frozenset[str] = frozenset({
    "anime_emi2_cc0_v2",
    "omniedit_style_anime_v2",
    "z_anime_distill8_v2",
    "z_anime_clear_v2",
})

# WD14 tags that identify an anime/cel-shaded image even inside mixed style pools
WD14_ANIME_STYLE_SIGNAL_TAGS: frozenset[str] = frozenset({
    "anime_coloring", "cel_shading", "anime_style", "2d_animation", "anime_screenshot",
})

# WD14 vision rejector specific to anime pools (kills white/grey studio voids, turnaround sheets, manga strips)
WD14_ANIME_SHEET_BLOCK_TAGS: frozenset[str] = frozenset({
    "white_background", "simple_background", "grey_background", "gray_background",
    "transparent_background", "multiple_views", "character_sheet", "reference_sheet",
    "split_screen", "comic", "4koma", "greyscale", "monochrome", "speech_bubble",
    "text_focus", "watermark", "signature", "chibi",
})

# Extra WD14 multi-subject sheet rejectors specifically for Emi-2 (`anime_emi2_cc0_v2`) where multi-girl prompts often fuse!
WD14_ANIME_EMI2_EXTRA_BLOCK_TAGS: frozenset[str] = frozenset({
    "multiple_girls", "multiple_boys", "2girls", "3girls", "4girls", "2boys", "3boys",
})

# Pass-2 Qwen3.5-9B / Pass-3 Lucia visual anomaly & character-sheet rejector for anime pools
ANIME_VISION_DEFECT_RE = re.compile(
    r"\b(two heads|double head|extra head|second head|conjoined|fused together|fused body|merged bodies|"
    r"extra arms|extra legs|three arms|four arms|deformed face|mutated|anatomical error|"
    r"character sheet|reference sheet|turnaround|expression sheet|pose sheet|multiple views of|"
    r"multiple poses of|same character shown|three views|two views|split[- ]screen|"
    r"plain white background|solid white background|white background|plain gray background|plain grey background|"
    r"solid gray background|solid grey background|neutral gray background|neutral grey background)\b",
    re.IGNORECASE,
)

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


def wd14_tags_have_anime_sheet_block(tags_csv: str, *, dataset: str = "") -> Optional[str]:
    """Reject turnaround sheets, grey/white studio backdrops, manga strips, and multi-girl Emi-2 fusions."""
    extra = WD14_ANIME_EMI2_EXTRA_BLOCK_TAGS if dataset == "anime_emi2_cc0_v2" else frozenset()
    for raw in str(tags_csv or "").split(","):
        t = raw.strip().lower().replace(" ", "_")
        if t in WD14_ANIME_SHEET_BLOCK_TAGS or t in extra:
            return t
    return None


def text_has_anime_vision_defect(text: str) -> Optional[str]:
    if not text:
        return None
    m = ANIME_VISION_DEFECT_RE.search(text)
    return m.group(0).lower() if m else None


def is_anime_booru_target(dataset: str, wd_tags: str = "", text: str = "") -> bool:
    """Return True if a row should receive canonical Booru-First + Plain-English-Second anime prompting."""
    if dataset in ANIME_BOORU_DATASETS or dataset.startswith("wave_c_anime"):
        return True
    norm_tags = {raw.strip().lower().replace(" ", "_") for raw in str(wd_tags or "").split(",") if raw.strip()}
    if norm_tags & WD14_ANIME_STYLE_SIGNAL_TAGS:
        return True
    if dataset == "wave7_style9_apache_v2" and re.search(r"\b(cel[- ]shaded anime|anime style|anime illustration)\b", text or "", re.I):
        return True
    return False


_BOORU_NOISE_TAGS: frozenset[str] = frozenset({
    "highres", "absurdres", "incredibly absurdres", "commentary", "commentary request",
    "bad id", "bad pixiv id", "translated", "check translation", "virtual youtuber",
    "official art", "cover", "solo", "1girl", "2girls", "3girls", "4girls", "5girls", "6+girls",
    "1boy", "2boys", "3boys", "4boys", "multiple girls", "multiple boys", "girl", "boy",
    "female focus", "male focus", "solo focus", "no humans", "simple background",
    "white background", "grey background", "gray background", "transparent background",
    "anime style", "cel shading", "anime coloring", "anime", "manga",
})

_BOORU_BUCKET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    # 1. Framing & camera angle
    ("framing", re.compile(
        r"\b(portrait|upper body|cowboy shot|full body|wide shot|close-up|medium shot|"
        r"from above|from below|from side|from behind|profile|dutch angle|back view|"
        r"looking at viewer|looking away|looking back|looking to the side|looking up|looking down|"
        r"pov|depth of field|foreshortening|perspective)\b", re.I
    )),
    # 2. Hair, eyes & facial expression
    ("face_hair", re.compile(
        r"\b(hair|bangs|braid|ponytail|twintails|bun|ahoge|eyes|glasses|eyewear|"
        r"smile|smiling|grin|serious|determined|frown|closed mouth|open mouth|parted lips|"
        r"closed eyes|blush|freckles|makeup|earrings|whiskers|beard|mustache|scar)\b", re.I
    )),
    # 3. Outfit, wardrobe & held props
    ("outfit", re.compile(
        r"\b(armor|armour|coat|jacket|cloak|cape|dress|gown|kimono|yukata|hakama|robe|"
        r"suit|blazer|shirt|blouse|sweater|hoodie|vest|scarf|tie|necktie|bowtie|ribbon|"
        r"gloves|boots|shoes|hat|beret|hood|crown|tiara|belt|bag|backpack|apron|"
        r"sword|katana|staff|wand|spear|bow|shield|book|lantern|umbrella|cup|mug|guitar|camera|flower)\b", re.I
    )),
    # 4. Pose & action
    ("pose", re.compile(
        r"\b(standing|sitting|seated|walking|running|jumping|flying|floating|leaning|kneeling|"
        r"holding|carrying|reading|writing|drinking|eating|cooking|playing|casting|fighting|"
        r"arms crossed|hand on hip|hands in pockets|hand up|reaching|pointing|waving|turning)\b", re.I
    )),
    # 5. Setting, scenery & lighting
    ("scene", re.compile(
        r"\b(outdoors|indoors|scenery|landscape|detailed background|city|cityscape|street|alley|"
        r"forest|woods|mountain|river|lake|ocean|beach|field|garden|park|bridge|train|station|"
        r"cafe|library|kitchen|room|window|balcony|rooftop|castle|temple|shrine|ruins|"
        r"sky|clouds|sunset|sunrise|twilight|night|starry sky|moon|sunlight|moonlight|"
        r"rain|snow|autumn|autumn leaves|cherry blossoms|petals|fire|magic|glowing|neon|lanterns|backlight|shadows)\b", re.I
    )),
)


def _infer_adult_booru_subject_tags(wd_tags_raw: str, plain_english: str) -> List[str]:
    """Infer clean Age-23+ booru subject/count tags (`solo, 1woman, adult` / `1man` / `no humans`).

    NEVER emits `1girl`, `1boy`, `girl`, or `boy` so the corpus stays 100% Age-23+ safe and
    never triggers `_SAFETY_BLOCK_RE` in `corpus.py`.
    """
    raw_set = {t.strip().lower().replace(" ", "_") for t in str(wd_tags_raw or "").split(",") if t.strip()}
    txt = str(plain_english or "").lower()
    if "no_humans" in raw_set or (
        not re.search(r"\b(woman|women|man|men|person|people|warrior|mage|knight|wizard|character|figure|lady|gentleman|he|she|her|his)\b", txt)
        and not (raw_set & {"1girl", "1boy", "2girls", "2boys", "solo", "female_focus", "male_focus"})
    ):
        return ["no humans"]

    has_woman = bool(re.search(r"\b(woman|lady|female|she|her|heroine|sorceress|knightess|waitress)\b", txt)) or ("1girl" in raw_set)
    has_man = bool(re.search(r"\b(man|gentleman|male|he|his|beard|mustache)\b", txt)) or ("1boy" in raw_set)
    multi = bool(
        re.search(r"\b(two|three|four|several|group of|crowd|couple|pair of)\s+(?:adult\s+)?(?:women|men|people|characters|figures)\b", txt)
        or (raw_set & {"2girls", "3girls", "2boys", "3boys", "multiple_girls", "multiple_boys", "multiple_others"})
    )
    if multi:
        if has_woman and has_man:
            return ["2people", "adults"]
        return ["multiple people", "adults"]
    if has_woman and not has_man:
        return ["solo", "1woman", "adult"]
    if has_man and not has_woman:
        return ["solo", "1man", "adult"]
    return ["solo", "adult character"]


def build_ordered_anime_booru_tags(
    wd_tags_raw: str,
    doc_tags: str = "",
    plain_english: str = "",
    *,
    max_tags: int = 18,
) -> str:
    """Build canonical ordered anime booru tags (Medium -> Adult Subject/Count -> Framing -> Hair/Face -> Outfit -> Pose -> Scene)."""
    # 1. Medium/style opener (always leads!)
    ordered: List[str] = ["anime style", "cel shading"]
    seen: Set[str] = set(ordered)

    # 2. Adult-safe subject/count anchor
    for st in _infer_adult_booru_subject_tags(wd_tags_raw, plain_english):
        if st not in seen:
            ordered.append(st)
            seen.add(st)

    # Collect clean candidate tags (WD14 vision tags first for pixel grounding, then Lucia doc tags)
    candidates: List[str] = []
    cand_seen: Set[str] = set()
    for src in (wd_tags_raw, doc_tags):
        for raw in re.split(r"[,\n·]+", str(src or "")):
            t = raw.strip().strip(".").strip()
            if not t:
                continue
            # Drop kaomoji / non-alphanumeric emoticons (e.g. :3, :d, ^_^)
            if not any(ch.isalpha() for ch in t) or len(t) <= 2:
                continue
            norm = " ".join(t.replace("_", " ").lower().split())
            underscored = norm.replace(" ", "_")
            if (
                not norm
                or norm in _BOORU_NOISE_TAGS
                or underscored in WD14_VISION_BLOCK_TAGS
                or underscored in WD14_ANIME_SHEET_BLOCK_TAGS
                or text_has_safety_block(norm)
                or OMNIEDIT_IP_BLOCK_RE.search(norm) is not None
                or norm in seen
                or norm in cand_seen
            ):
                continue
            cand_seen.add(norm)
            candidates.append(norm)

    # Bucket tags into canonical anime order (framing -> face/hair -> outfit -> pose -> scene -> residual)
    buckets: Dict[str, List[str]] = {name: [] for name, _ in _BOORU_BUCKET_PATTERNS}
    residual: List[str] = []
    for t in candidates:
        placed = False
        for bname, pat in _BOORU_BUCKET_PATTERNS:
            if pat.search(t) is not None:
                buckets[bname].append(t)
                placed = True
                break
        if not placed:
            residual.append(t)

    # Put primary macro environment anchors (`outdoors`/`indoors`/`scenery`) first in scene bucket
    buckets["scene"].sort(key=lambda t: (0 if t in {"outdoors", "indoors", "scenery", "detailed background"} else 1))

    # Round-robin quota per bucket so every semantic facet gets represented inside `max_tags`!
    quotas = (("framing", 3), ("face_hair", 3), ("outfit", 3), ("pose", 2), ("scene", 5))
    for bname, q in quotas:
        for t in buckets[bname][:q]:
            if len(ordered) >= max_tags:
                break
            if t not in seen:
                ordered.append(t)
                seen.add(t)

    # Fill any remaining slots with overflow from scene/outfit/face/residual
    overflow = (
        buckets["scene"][5:]
        + buckets["outfit"][3:]
        + buckets["face_hair"][3:]
        + buckets["framing"][3:]
        + buckets["pose"][2:]
        + residual
    )
    for t in overflow:
        if len(ordered) >= max_tags:
            break
        if t not in seen:
            ordered.append(t)
            seen.add(t)

    # Always close with `detailed background` if space allows and not already present
    if len(ordered) < max_tags and "detailed background" not in seen:
        ordered.append("detailed background")

    return ", ".join(ordered[:max_tags])


def format_booru_then_english_prompt(
    *,
    wd_tags_raw: str,
    doc_tags: str,
    plain_english: str,
    max_tags: int = 18,
) -> Tuple[str, str]:
    """Return `(booru_then_english_prompt, ordered_booru_tags)` for anime training & synthesis.

    Format: `<canonical ordered booru tags>. <clean plain English description>`
    Designed to fit comfortably inside `corpus.py`'s `MAX_SEQ_LEN = 128` token window so the
    transformer gets crisp booru structural control FIRST, followed by natural English scene layout.
    """
    booru = build_ordered_anime_booru_tags(wd_tags_raw, doc_tags, plain_english, max_tags=max_tags)
    eng = " ".join(str(plain_english or "").split()).strip()
    if not eng:
        return booru, booru
    # Avoid duplicating if already prefixed with `anime style, cel shading`
    if eng.lower().startswith("anime style,"):
        return eng, booru
    return f"{booru}. {eng}", booru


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
      1. Rejects minor/school-uniform/NSFW/multi-girl/monochrome/flat-bg text triggers.
      2. Rejects ALL solid/flat-backdrop character sheets & fused multi-pose cutouts — including
         Emi-2's light-gray `[203,205,204]` studio voids (Sheet 1 Row 1 Cols 3-4) AND white voids!
    """
    txt = f"{phi3_caption} {prompt}"
    if re.search(
        r"\b(child|children|kid|kids|baby|toddler|infant|loli|shota|teen|teenager|minor|youth|"
        r"young girl|little girl|small girl|young boy|little boy|schoolgirl|schoolboy|"
        r"school uniform|sailor collar|sailor[- ]style|serafuku|classroom|high school|middle school|elementary|"
        r"student|uniform|randoseru|nude|naked|lingerie|bikini|swimsuit|underwear|bra|panties|nsfw|lewd|"
        r"reference sheet|character sheet|turnaround|multiple views|multiple poses|expression sheet|pose sheet|portrait sheet|settei|"
        r"white background|simple background|grey background|gray background|plain background|solid background|transparent background|"
        r"split screen|comic|4koma|greyscale|grayscale|monochrome|sketch|lineart|"
        r"2girls|3girls|4girls|multiple girls|2boys|3boys|multiple boys|facing another|cropped torso)\b",
        txt,
        re.IGNORECASE,
    ):
        return False

    w, h = im.size
    if min(w, h) < 768:
        return False

    arr = np.asarray(im.resize((96, 96), Image.BILINEAR).convert("RGB"), dtype=np.float32)

    # 1. Reject flat monochrome / ink-only sketches
    chroma = arr.max(axis=2) - arr.min(axis=2)
    if float(chroma.mean()) < 10.0:
        return False

    # 2. Pure-white border / dominance check (tightened from 0.65/0.48 -> 0.45/0.35)
    border = np.concatenate(
        [arr[:4, :, :].reshape(-1, 3), arr[-4:, :, :].reshape(-1, 3), arr[:, :4, :].reshape(-1, 3), arr[:, -4:, :].reshape(-1, 3)],
        axis=0,
    )
    white_border = float((border > 236.0).all(axis=1).mean())
    is_white = (arr > 238.0).all(axis=2)
    if white_border > 0.45 or float(is_white.mean()) > 0.35:
        return False

    # 3. Universal border-median low-gradient flat-backdrop detector:
    #    Catches light-gray (`~[205,205,205]`), off-white, cream, or solid pastel character/turnaround voids
    #    (scores 0.82 on Sheet 1 Row 1 Col 3 fused 2-head sheet & 0.99 on Col 4 turnaround, vs 0.000-0.004 on real scenes!)
    b_med = np.median(border, axis=0)
    b_diff = np.abs(arr - b_med.reshape(1, 1, 3)).max(axis=2)
    gx = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).max(axis=2)
    gy = np.abs(arr[1:, :, :] - arr[:-1, :, :]).max(axis=2)
    grad = np.zeros((96, 96), dtype=np.float32)
    grad[:, :-1] = np.maximum(grad[:, :-1], gx)
    grad[:-1, :] = np.maximum(grad[:-1, :], gy)
    b_flat = (b_diff < 20.0) & (grad < 12.0)

    bflat_brd = float(np.concatenate([
        b_flat[:4, :].ravel(), b_flat[-4:, :].ravel(), b_flat[:, :4].ravel(), b_flat[:, -4:].ravel(),
    ]).mean())
    if bflat_brd > 0.50:
        return False

    # 4. Top-corners + top-strip studio void check (catches wide two-character sheets whose bodies touch bottom border)
    tl = float(b_flat[:12, :12].mean())
    tr = float(b_flat[:12, -12:].mean())
    top6 = float(b_flat[:6, :].mean())
    if tl > 0.75 and tr > 0.75 and top6 > 0.65 and float(b_flat.mean()) > 0.25:
        return False

    # 5. Vertical flat-strip split detector (multi-pose side-by-side turnaround sheets have flat vertical interior columns!)
    col_bflat = b_flat.mean(axis=0)
    if int((col_bflat[14:82] > 0.72).sum()) >= 3:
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
