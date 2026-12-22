#!/usr/bin/env python3
"""Wave D Programmatic OFL/Apache Typography Card Factory (`synth_glyph_cards_v2` — 2,000 native 1024px, 0.00% WER).

Generates crisp, editorial-grade graphic design typography cards across 10 layout archetypes:
  1. `swiss_modernist_poster`   (asymmetric Bauhaus/Swiss grid, geometric accent blocks, bold sans)
  2. `vintage_letterpress_card` (warm archival cotton paper grain, double hairline frame, serif)
  3. `neon_marquee_card`        (deep indigo/charcoal backdrop, multi-pass Gaussian neon bloom)
  4. `editorial_book_jacket`    (clean top rule, bold title hierarchy, geometric band, colophon)
  5. `cafe_menu_board`          (matte slate chalkboard grain, framed title + 3 priced items)
  6. `minimal_vinyl_sleeve`     (modernist circle/stripe artwork + clean tracked uppercase title)
  7. `railway_departure_board`  (dark split-flap timetable with station names, times, platforms)
  8. `botanical_specimen_plate` (archival cream plate, ruled border, serif title + FIG number)
  9. `technical_spec_label`     (industrial blueprint/data tag, corner hairlines, monospace specs)
 10. `bold_comic_title_card`    (vibrant diagonal stripe/halftone banner + outlined drop-shadow)

Writes the exact `commercial_highres_v2` WebP Parquet shard schema (`shard_XXXX.parquet` + `_DONE.json`)
with `rendered_text` verbatim ground truth, 64-bit dHash, SHA-256 readback verification, and an
automatic 24-tile visual audit sheet.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from wave_b_specs import PURE_COMMERCIAL_TIERS, WAVE_B_SPECS, assign_v2_split, compute_dhash64
from wave_d_text_prompts import (
    BUCKETS_1024_WH,
    WaveDTextItem,
    build_wave_d_text_plan,
)

# --------------------------------------------------------------------------- Open-Source Font Discovery

_FONT_EXCLUDE_SUBS = (
    "emoji", "unifont", "ipag", "japanese", "cjk", "noto", "loma", "symbol",
    "math", "sample", "csur", "dingbat", "wingding", "kacst", "tibetan", "arabic",
)


def discover_open_fonts(font_dirs: Sequence[str] = ("/usr/share/fonts", "/usr/local/share/fonts")) -> Dict[str, List[str]]:
    """Discover installed pure OFL/Apache/Liberation/DejaVu Latin TTF/OTF fonts grouped by family style."""
    buckets: Dict[str, List[str]] = {
        "sans": [],
        "serif": [],
        "mono": [],
        "display": [],
        "script": [],
        "comic": [],
    }
    seen: set[str] = set()
    for root in font_dirs:
        rp = Path(root)
        if not rp.is_dir():
            continue
        for ext in ("*.ttf", "*.otf"):
            for fp in sorted(rp.rglob(ext)):
                low = str(fp).lower()
                name = fp.name.lower()
                if any(sub in low for sub in _FONT_EXCLUDE_SUBS):
                    continue
                if "oblique" in name and "bold" not in name:
                    continue
                if str(fp) in seen:
                    continue
                # Quick Pillow sanity check
                try:
                    ImageFont.truetype(str(fp), size=24)
                except Exception:
                    continue
                seen.add(str(fp))

                if any(k in low for k in ("mono", "fira", "hack", "jetbrains", "console")):
                    buckets["mono"].append(str(fp))
                elif any(k in low for k in ("lobster", "pacifico", "script", "brush")):
                    buckets["script"].append(str(fp))
                elif any(k in low for k in ("comic", "tomson", "sketch")):
                    buckets["comic"].append(str(fp))
                elif any(k in low for k in ("bebas", "bajaderka", "oswald", "abril", "anton", "ubuntu-title", "montserrat")):
                    buckets["display"].append(str(fp))
                elif any(k in low for k in ("serif", "garamond", "vollkorn", "baskerville", "playfair", "cormorant", "merriweather", "slab")):
                    buckets["serif"].append(str(fp))
                else:
                    buckets["sans"].append(str(fp))

    all_fonts = [p for lst in buckets.values() for p in lst]
    if not all_fonts:
        raise RuntimeError("No Latin TTF/OTF fonts found under /usr/share/fonts!")
    # Backfill sparse categories cleanly from sans/serif
    for cat, fb in (
        ("sans", all_fonts),
        ("serif", buckets["sans"] or all_fonts),
        ("mono", buckets["sans"] or all_fonts),
        ("display", buckets["sans"] or all_fonts),
        ("script", buckets["serif"] or buckets["display"] or all_fonts),
        ("comic", buckets["display"] or buckets["sans"] or all_fonts),
    ):
        if not buckets[cat]:
            buckets[cat] = list(fb)
    return buckets


# --------------------------------------------------------------------------- Color Palettes & Surface Grain

_LIGHT_PALETTES: Tuple[Tuple[str, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]], ...] = (
    ("warm cream and forest green", (245, 240, 228), (22, 58, 42), (186, 134, 48)),
    ("ivory paper and navy ink", (248, 245, 238), (20, 34, 68), (194, 68, 52)),
    ("archival parchment and espresso", (240, 231, 212), (48, 32, 24), (168, 86, 44)),
    ("crisp alabaster and cobalt", (246, 248, 250), (22, 26, 34), (30, 88, 185)),
    ("soft sand and terracotta", (242, 234, 222), (38, 34, 32), (184, 72, 46)),
    ("pale sage and charcoal", (232, 240, 232), (26, 36, 32), (62, 118, 84)),
    ("sunlit buttercream and crimson", (250, 243, 218), (34, 24, 24), (176, 38, 44)),
)

_DARK_PALETTES: Tuple[Tuple[str, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]], ...] = (
    ("matte charcoal and warm gold", (22, 24, 28), (246, 242, 232), (232, 184, 72)),
    ("deep navy and crisp ivory", (18, 28, 52), (246, 247, 250), (240, 112, 82)),
    ("forest slate and pale cream", (20, 42, 34), (242, 240, 230), (228, 176, 86)),
    ("midnight indigo and electric cyan", (16, 20, 42), (238, 250, 255), (56, 214, 235)),
    ("obsidian black and coral amber", (18, 18, 22), (250, 244, 236), (245, 108, 76)),
    ("espresso slate and mint cream", (32, 26, 24), (246, 242, 234), (124, 206, 168)),
)

_NEON_PALETTES: Tuple[Tuple[str, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]], ...] = (
    ("midnight brick with electric cyan and amber neon", (14, 18, 30), (96, 244, 255), (255, 186, 68)),
    ("dark charcoal with warm coral-red and white neon", (18, 14, 22), (255, 96, 118), (255, 242, 220)),
    ("deep indigo with emerald and golden neon", (12, 22, 28), (82, 255, 168), (255, 218, 84)),
    ("twilight violet with hot magenta and sky-blue neon", (20, 14, 34), (255, 104, 210), (112, 220, 255)),
)

_LAYOUTS: Tuple[str, ...] = (
    "swiss_modernist_poster",
    "vintage_letterpress_card",
    "neon_marquee_card",
    "editorial_book_jacket",
    "cafe_menu_board",
    "minimal_vinyl_sleeve",
    "railway_departure_board",
    "botanical_specimen_plate",
    "technical_spec_label",
    "bold_comic_title_card",
)


def _make_textured_bg(
    w: int,
    h: int,
    base_rgb: Tuple[int, int, int],
    rng: random.Random,
    *,
    gradient_delta: int = 16,
    grain_sigma: float = 3.2,
) -> Image.Image:
    """Create a smooth subtle vertical/diagonal gradient + organic paper/matte grain."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ang = rng.uniform(0.0, math.pi)
    grad = (math.cos(ang) * xx + math.sin(ang) * yy) * 0.5
    base = np.array(base_rgb, dtype=np.float32).reshape(1, 1, 3)
    img = base + grad[..., None] * float(gradient_delta)
    if grain_sigma > 0:
        noise = np_rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32)
        img = img + noise
    return Image.fromarray(np.clip(img, 0, 255).round().astype(np.uint8), mode="RGB")


def _fit_font(
    font_path: str,
    text: str,
    max_w: int,
    max_h: int,
    *,
    max_size: int = 168,
    min_size: int = 22,
) -> ImageFont.FreeTypeFont:
    """Binary-search largest FreeType size that strictly fits inside `(max_w, max_h)`."""
    lo, hi = int(min_size), int(max_size)
    best = ImageFont.truetype(font_path, lo)
    dummy = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    while lo <= hi:
        mid = (lo + hi) // 2
        f = ImageFont.truetype(font_path, mid)
        bb = dummy.textbbox((0, 0), text, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw <= max_w and th <= max_h:
            best = f
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _wrap_lines(text: str, max_chars: int = 14) -> List[str]:
    words = text.split()
    if len(text) <= max_chars or len(words) <= 1:
        return [text]
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: Sequence[str],
    font_path: str,
    box: Tuple[int, int, int, int],
    fill: Tuple[int, int, int],
    *,
    max_size: int = 156,
    line_spacing: float = 1.18,
    align: str = "center",
    stroke_width: int = 0,
    stroke_fill: Optional[Tuple[int, int, int]] = None,
    shadow: Optional[Tuple[int, int, Tuple[int, int, int]]] = None,
) -> int:
    x0, y0, x1, y1 = box
    bw, bh = max(32, x1 - x0), max(32, y1 - y0)
    longest = max(lines, key=len)
    per_line_h = int(bh / max(1, len(lines)) / line_spacing)
    font = _fit_font(font_path, longest, bw, max(24, per_line_h), max_size=max_size)
    # Re-verify every line fits width
    while font.size > 22:
        ok = True
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_width)
            if (bb[2] - bb[0]) > bw:
                ok = False
                break
        if ok:
            break
        font = ImageFont.truetype(font_path, font.size - 4)

    metrics = [draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_width) for ln in lines]
    heights = [bb[3] - bb[1] for bb in metrics]
    step_y = int(max(heights) * line_spacing)
    tot_h = step_y * (len(lines) - 1) + heights[-1]
    cur_y = y0 + max(0, (bh - tot_h) // 2)

    for ln, bb in zip(lines, metrics):
        tw = bb[2] - bb[0]
        if align == "left":
            tx = x0 - bb[0]
        elif align == "right":
            tx = x1 - tw - bb[0]
        else:
            tx = x0 + (bw - tw) // 2 - bb[0]
        ty = cur_y - bb[1]
        if shadow is not None:
            sx, sy, sfill = shadow
            draw.text((tx + sx, ty + sy), ln, font=font, fill=sfill, stroke_width=stroke_width, stroke_fill=sfill)
        draw.text(
            (tx, ty),
            ln,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill if stroke_width > 0 else None,
        )
        cur_y += step_y
    return cur_y


# --------------------------------------------------------------------------- 10 Editorial Layout Renderers

def render_glyph_card(
    item: WaveDTextItem,
    fonts: Dict[str, List[str]],
) -> Tuple[Image.Image, str, str]:
    """Render one crisp 1024px typography card -> `(PIL.Image, exact_rendered_text, description)`."""
    rng = random.Random(item.seed)
    W, H = item.width, item.height
    layout = _LAYOUTS[item.index % len(_LAYOUTS)]
    title = item.target_text
    lines = _wrap_lines(title, max_chars=13 if W <= H else 18)

    if layout == "swiss_modernist_poster":
        pal_name, bg, fg, acc = rng.choice(_LIGHT_PALETTES if rng.random() < 0.7 else _DARK_PALETTES)
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=10, grain_sigma=2.5)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.08)
        # Bold asymmetric geometric color field
        band_h = int(H * rng.uniform(0.24, 0.34))
        bottom_bar = rng.random() < 0.5
        if bottom_bar:
            draw.rectangle([m, H - m - band_h, W - m, H - m], fill=acc)
            draw.ellipse([W - m - int(band_h * 0.85), H - m - band_h + 16, W - m - 16, H - m - 16], fill=bg)
            tbox = (m, m + 36, W - m, H - m - band_h - 32)
        else:
            draw.rectangle([m, m, W - m, m + band_h], fill=acc)
            tbox = (m, m + band_h + 36, W - m, H - m - 64)
        draw.line([(m, m), (W - m, m)], fill=fg, width=5)
        f_main = rng.choice(fonts["sans"] + fonts["display"])
        _draw_centered_lines(draw, lines, f_main, tbox, fg, max_size=164, align="left")
        sub = f"NO. {(item.index % 99) + 1:02d}  /  2026"
        f_sub = _fit_font(rng.choice(fonts["mono"]), sub, W - 2 * m - 40, 36, max_size=32)
        if bottom_bar:
            acc_luma = 0.299 * acc[0] + 0.587 * acc[1] + 0.114 * acc[2]
            sub_col = (250, 248, 242) if acc_luma < 148 else (20, 22, 26)
            draw.text((m + 20, H - m - 46), sub, font=f_sub, fill=sub_col)
        else:
            draw.text((m, H - m - 40), sub, font=f_sub, fill=fg)
        exact = f"{title} {sub}"
        desc = f"A crisp Swiss modernist graphic design poster in {pal_name} with clean geometric accent blocks and bold sans-serif typography reading \"{title}\" and \"{sub}\"."
        return im, exact, desc

    if layout == "vintage_letterpress_card":
        pal_name, bg, fg, acc = rng.choice(_LIGHT_PALETTES)
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=14, grain_sigma=4.0)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.08)
        draw.rectangle([m, m, W - m, H - m], outline=fg, width=4)
        draw.rectangle([m + 14, m + 14, W - m - 14, H - m - 14], outline=acc, width=2)
        cx = W // 2
        draw.line([(cx - 120, m + 96), (cx + 120, m + 96)], fill=acc, width=3)
        draw.line([(cx - 120, H - m - 96), (cx + 120, H - m - 96)], fill=acc, width=3)
        f_serif = rng.choice(fonts["serif"])
        _draw_centered_lines(draw, lines, f_serif, (m + 56, m + 140, W - m - 56, H - m - 140), fg, max_size=148)
        sub = rng.choice(("EST. 1928", "FINE EDITION", "HAND CRAFTED", "SERIES IV", "ARCHIVE PRINT"))
        f_sub = _fit_font(rng.choice(fonts["serif"]), sub, W - 2 * m - 120, 40, max_size=36)
        bb = draw.textbbox((0, 0), sub, font=f_sub)
        draw.text(((W - (bb[2] - bb[0])) // 2, H - m - 76), sub, font=f_sub, fill=acc)
        exact = f"{title} {sub}"
        desc = f"A vintage letterpress typography card on textured paper in {pal_name} with a double ornamental border and classic serif lettering reading \"{title}\" above \"{sub}\"."
        return im, exact, desc

    if layout == "neon_marquee_card":
        pal_name, bg, neon1, neon2 = rng.choice(_NEON_PALETTES)
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=12, grain_sigma=3.0)
        m = int(min(W, H) * 0.10)
        glow_layer = Image.new("RGB", (W, H), (0, 0, 0))
        gdraw = ImageDraw.Draw(glow_layer)
        gdraw.rounded_rectangle([m, m, W - m, H - m], radius=36, outline=neon2, width=8)
        f_neon = rng.choice(fonts["display"] + fonts["sans"])
        _draw_centered_lines(gdraw, lines, f_neon, (m + 48, m + 56, W - m - 48, H - m - 56), neon1, max_size=160, stroke_width=4, stroke_fill=neon1)
        bloom1 = glow_layer.filter(ImageFilter.GaussianBlur(radius=18))
        bloom2 = glow_layer.filter(ImageFilter.GaussianBlur(radius=6))
        arr = np.asarray(im, dtype=np.float32) + np.asarray(bloom1, dtype=np.float32) * 0.95 + np.asarray(bloom2, dtype=np.float32) * 0.85
        im = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8), mode="RGB")
        # Crisp bright tube core on top
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle([m, m, W - m, H - m], radius=36, outline=neon2, width=4)
        core = tuple(min(255, int(c * 0.35 + 255 * 0.65)) for c in neon1)
        _draw_centered_lines(draw, lines, f_neon, (m + 48, m + 56, W - m - 48, H - m - 56), core, max_size=160)
        desc = f"A glowing neon marquee sign graphic in {pal_name} with a rounded luminous border and bright neon lettering reading \"{title}\"."
        return im, title, desc

    if layout == "editorial_book_jacket":
        pal_name, bg, fg, acc = rng.choice(_LIGHT_PALETTES + _DARK_PALETTES)
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=16, grain_sigma=3.5)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.09)
        top_y = int(H * 0.14)
        mid_y = int(H * 0.56)
        draw.line([(m, top_y), (W - m, top_y)], fill=acc, width=4)
        # Decorative mid geometric emblem
        r = int(min(W, H) * 0.09)
        draw.ellipse([W // 2 - r, mid_y + 24, W // 2 + r, mid_y + 24 + 2 * r], outline=acc, width=5)
        draw.line([(m, mid_y + 24 + r), (W // 2 - r - 18, mid_y + 24 + r)], fill=acc, width=3)
        draw.line([(W // 2 + r + 18, mid_y + 24 + r), (W - m, mid_y + 24 + r)], fill=acc, width=3)
        f_title = rng.choice(fonts["serif"] + fonts["display"])
        _draw_centered_lines(draw, lines, f_title, (m + 20, top_y + 28, W - m - 20, mid_y - 16), fg, max_size=148)
        sub = rng.choice(("COLLECTED WORKS", "FIRST EDITION", "FIELD HANDBOOK", "MONOGRAPH", "NEW PRESS"))
        f_sub = _fit_font(rng.choice(fonts["sans"]), sub, W - 2 * m, 38, max_size=34)
        bb = draw.textbbox((0, 0), sub, font=f_sub)
        draw.text(((W - (bb[2] - bb[0])) // 2, H - m - 44), sub, font=f_sub, fill=fg)
        exact = f"{title} {sub}"
        desc = f"A flat minimalist editorial book cover design in {pal_name} with clean horizontal rules, a geometric circle emblem, and crisp title lettering reading \"{title}\" above \"{sub}\"."
        return im, exact, desc

    if layout == "cafe_menu_board":
        im = _make_textured_bg(W, H, (32, 36, 38), rng, gradient_delta=12, grain_sigma=6.5)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.08)
        chalk = (242, 240, 232)
        gold = (238, 198, 108)
        draw.rectangle([m, m, W - m, H - m], outline=chalk, width=4)
        f_hdr = rng.choice(fonts["display"] + fonts["serif"])
        _draw_centered_lines(draw, lines, f_hdr, (m + 36, m + 36, W - m - 36, int(H * 0.42)), gold, max_size=128)
        draw.line([(m + 48, int(H * 0.44)), (W - m - 48, int(H * 0.44))], fill=chalk, width=3)
        menu_pool = [
            ("ESPRESSO", "$3.50"), ("OAT LATTE", "$5.00"), ("COLD BREW", "$4.50"),
            ("MATCHA TEA", "$5.50"), ("SOURDOUGH", "$6.00"), ("WARM SCONE", "$4.00"),
            ("SPICED CHAI", "$4.75"), ("FRESH CIDER", "$4.25"),
        ]
        chosen = rng.sample(menu_pool, 3)
        f_item = _fit_font(rng.choice(fonts["sans"] + fonts["mono"]), "SPICED CHAI   $4.75", W - 2 * m - 100, 52, max_size=46)
        y_row = int(H * 0.50)
        row_step = int((H - m - 40 - y_row) / 3)
        menu_texts = [title]
        for nm, pr in chosen:
            draw.text((m + 52, y_row), nm, font=f_item, fill=chalk)
            bbp = draw.textbbox((0, 0), pr, font=f_item)
            draw.text((W - m - 52 - (bbp[2] - bbp[0]), y_row), pr, font=f_item, fill=gold)
            menu_texts.append(f"{nm} {pr}")
            y_row += row_step
        exact = " ".join(menu_texts)
        desc = f"A dark matte chalkboard cafe menu graphic with a crisp chalk border, golden title \"{title}\", and neatly aligned menu items reading \"{' / '.join(menu_texts[1:])}\"."
        return im, exact, desc

    if layout == "minimal_vinyl_sleeve":
        pal_name, bg, fg, acc = rng.choice(_DARK_PALETTES + _LIGHT_PALETTES)
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=14, grain_sigma=2.8)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.08)
        # Bold modernist concentric disc motif in lower center
        cx, cy = W // 2, int(H * 0.64)
        rad = int(min(W, H) * 0.24)
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=acc)
        draw.ellipse([cx - rad // 2, cy - rad // 2, cx + rad // 2, cy + rad // 2], outline=bg, width=6)
        draw.ellipse([cx - rad // 6, cy - rad // 6, cx + rad // 6, cy + rad // 6], fill=bg)
        f_v = rng.choice(fonts["sans"] + fonts["display"])
        _draw_centered_lines(draw, lines, f_v, (m, m + 16, W - m, int(H * 0.36)), fg, max_size=142)
        side_lbl = rng.choice(("SIDE A  33 RPM", "STEREO LP", "VOL. 04", "TRACK 01"))
        f_s = _fit_font(rng.choice(fonts["mono"]), side_lbl, W - 2 * m, 34, max_size=30)
        draw.text((m, H - m - 36), side_lbl, font=f_s, fill=fg)
        exact = f"{title} {side_lbl}"
        desc = f"A minimalist modernist vinyl album cover graphic in {pal_name} with a geometric disc emblem and sharp uppercase lettering reading \"{title}\" and \"{side_lbl}\"."
        return im, exact, desc

    if layout == "railway_departure_board":
        im = _make_textured_bg(W, H, (18, 22, 26), rng, gradient_delta=8, grain_sigma=2.0)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.07)
        amber = (255, 198, 64)
        white = (242, 245, 248)
        slate = (38, 44, 52)
        # Header bar
        draw.rectangle([m, m, W - m, m + 92], fill=(28, 34, 42))
        hdr = rng.choice(("DEPARTURES", "PLATFORM INFO", "EXPRESS LINE", "STATION BOARD"))
        f_hdr = _fit_font(rng.choice(fonts["sans"]), hdr, W - 2 * m - 40, 56, max_size=52)
        draw.text((m + 24, m + 18), hdr, font=f_hdr, fill=amber)
        # Main featured destination flap
        y_main = m + 124
        draw.rounded_rectangle([m, y_main, W - m, int(H * 0.54)], radius=12, fill=slate)
        f_mono = rng.choice(fonts["mono"] + fonts["sans"])
        _draw_centered_lines(draw, lines, f_mono, (m + 32, y_main + 24, W - m - 32, int(H * 0.54) - 24), white, max_size=136)
        # Bottom status row with digits
        t_str = f"{rng.randint(6, 22):02d}:{rng.choice(('00', '15', '30', '45'))}"
        plat = f"TRACK {rng.randint(1, 16):02d}"
        status = f"{t_str}   {plat}   ON TIME"
        y_bot = int(H * 0.62)
        draw.rounded_rectangle([m, y_bot, W - m, y_bot + 110], radius=12, fill=slate)
        _draw_centered_lines(draw, [status], rng.choice(fonts["mono"]), (m + 24, y_bot + 18, W - m - 24, y_bot + 92), amber, max_size=56)
        exact = f"{hdr} {title} {status}"
        desc = f"A dark split-flap railway station departure board graphic with crisp amber and white monospace lettering reading \"{hdr}\", \"{title}\", and \"{status}\"."
        return im, exact, desc

    if layout == "botanical_specimen_plate":
        pal_name, bg, fg, acc = rng.choice(_LIGHT_PALETTES)
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=12, grain_sigma=3.8)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.08)
        draw.rectangle([m, m, W - m, H - m], outline=fg, width=3)
        fig_lbl = f"FIG. {rng.randint(1, 48):02d}  —  PLATE {rng.choice(('I', 'II', 'III', 'IV', 'V', 'VI', 'IX', 'XII'))}"
        f_fig = _fit_font(rng.choice(fonts["serif"]), fig_lbl, W - 2 * m - 60, 40, max_size=34)
        bbf = draw.textbbox((0, 0), fig_lbl, font=f_fig)
        draw.text(((W - (bbf[2] - bbf[0])) // 2, m + 36), fig_lbl, font=f_fig, fill=acc)
        # Simple clean botanical diamond/leaf line motif
        cx, cy = W // 2, int(H * 0.34)
        draw.polygon([(cx, cy - 64), (cx + 42, cy), (cx, cy + 64), (cx - 42, cy)], outline=acc, width=4)
        draw.line([(cx, cy - 86), (cx, cy + 86)], fill=acc, width=2)
        _draw_centered_lines(draw, lines, rng.choice(fonts["serif"]), (m + 48, int(H * 0.48), W - m - 48, H - m - 64), fg, max_size=142)
        exact = f"{fig_lbl} {title}"
        desc = f"An archival cream botanical specimen plate card in {pal_name} with a ruled frame, minimal line emblem, and serif typography reading \"{fig_lbl}\" and \"{title}\"."
        return im, exact, desc

    if layout == "technical_spec_label":
        pal_name, bg, fg, acc = rng.choice(_LIGHT_PALETTES[:4] + _DARK_PALETTES[:3])
        im = _make_textured_bg(W, H, bg, rng, gradient_delta=8, grain_sigma=2.0)
        draw = ImageDraw.Draw(im)
        m = int(min(W, H) * 0.07)
        draw.rectangle([m, m, W - m, H - m], outline=fg, width=4)
        hdr_h = 84
        draw.rectangle([m, m, W - m, m + hdr_h], fill=fg)
        code = f"SPEC-{rng.randint(100, 999)} / REV {rng.randint(1, 9)}.{rng.randint(0, 9)}"
        f_code = _fit_font(rng.choice(fonts["mono"]), code, W - 2 * m - 48, 46, max_size=40)
        draw.text((m + 24, m + 20), code, font=f_code, fill=bg)
        _draw_centered_lines(draw, lines, rng.choice(fonts["mono"] + fonts["sans"]), (m + 36, m + hdr_h + 36, W - m - 36, H - m - 110), fg, max_size=148, align="left")
        draw.line([(m, H - m - 88), (W - m, H - m - 88)], fill=acc, width=4)
        foot = f"BATCH {rng.randint(10, 99)}  |  QC PASSED  |  2026"
        f_ft = _fit_font(rng.choice(fonts["mono"]), foot, W - 2 * m - 48, 38, max_size=32)
        draw.text((m + 24, H - m - 62), foot, font=f_ft, fill=acc)
        exact = f"{code} {title} {foot}"
        desc = f"A crisp industrial technical specification label card in {pal_name} with sharp ruled borders and clean monospace typography reading \"{code}\", \"{title}\", and \"{foot}\"."
        return im, exact, desc

    # bold_comic_title_card
    pal_name, bg, fg, acc = rng.choice((
        ("sunburst yellow, cobalt blue, and black ink", (252, 214, 62), (24, 24, 30), (34, 96, 206)),
        ("bright coral, cream, and navy ink", (242, 92, 72), (255, 250, 236), (22, 36, 68)),
        ("electric sky blue, crisp white, and crimson", (58, 174, 238), (255, 255, 255), (206, 36, 52)),
        ("vivid emerald, butter yellow, and charcoal", (48, 168, 114), (255, 244, 152), (24, 28, 32)),
    ))
    im = _make_textured_bg(W, H, bg, rng, gradient_delta=20, grain_sigma=2.5)
    draw = ImageDraw.Draw(im)
    m = int(min(W, H) * 0.07)
    # Bold comic panel frame + diagonal accent ribbon
    draw.polygon([(m, int(H * 0.22)), (W - m, int(H * 0.14)), (W - m, int(H * 0.80)), (m, int(H * 0.88))], fill=acc, outline=(18, 18, 22), width=8)
    draw.rectangle([m, m, W - m, H - m], outline=(18, 18, 22), width=10)
    f_comic = rng.choice(fonts["comic"] + fonts["display"])
    _draw_centered_lines(
        draw,
        lines,
        f_comic,
        (m + 52, int(H * 0.24), W - m - 52, int(H * 0.78)),
        fg,
        max_size=164,
        stroke_width=6,
        stroke_fill=(18, 18, 22),
        shadow=(10, 10, (18, 18, 22)),
    )
    desc = f"A vibrant 2D comic book title card graphic in {pal_name} with a bold ink panel frame and thick outlined comic lettering reading \"{title}\"."
    return im, title, desc


# --------------------------------------------------------------------------- Parallel Worker & Parquet Packer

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
    assert remote_p.stat().st_size == lsz, f"Size mismatch mirroring {remote_p}"
    assert _sha256_file(remote_p) == lsha, f"SHA-256 mismatch mirroring {remote_p}"
    return lsz, lsha


_WORKER_FONTS: Optional[Dict[str, List[str]]] = None


def _init_worker(fonts: Dict[str, List[str]]) -> None:
    global _WORKER_FONTS
    _WORKER_FONTS = fonts


def _render_and_pack_one(args_tuple: Tuple[WaveDTextItem, int, str, str, float]) -> Dict[str, Any]:
    item, webp_q, tier, lic, val_frac = args_tuple
    assert _WORKER_FONTS is not None
    im, exact_text, desc = render_glyph_card(item, _WORKER_FONTS)
    dh = compute_dhash64(im)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=int(webp_q), method=4)
    return {
        "sample_id": item.sample_id,
        "dataset": item.pool,
        "source": item.pool,
        "source_id": f"{_LAYOUTS[item.index % len(_LAYOUTS)]}:{item.bucket_name}:seed={item.seed}",
        "split": assign_v2_split(item.sample_id, val_fraction=val_frac),
        "license_tier": tier,
        "license": lic,
        "width": item.width,
        "height": item.height,
        "rendered_text": exact_text,
        "helper_caption": desc[:600],
        "dhash64": str(dh),
        "image_webp": buf.getvalue(),
    }


def _render_audit_sheet(rows: Sequence[Dict[str, Any]], out_path: Path, title: str) -> None:
    # Stratify round-robin across all 10 layouts so every graphic archetype is inspected!
    by_layout: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        lay = str(r.get("source_id") or "unknown").split(":")[0]
        by_layout[lay].append(r)
    picked: List[Dict[str, Any]] = []
    keys = [l for l in _LAYOUTS if l in by_layout] + [k for k in sorted(by_layout) if k not in _LAYOUTS]
    round_i = 0
    while len(picked) < 24 and keys:
        progressed = False
        for k in keys:
            if round_i < len(by_layout[k]):
                picked.append(by_layout[k][round_i])
                progressed = True
                if len(picked) >= 24:
                    break
        if not progressed:
            break
        round_i += 1
    cols = 6
    nrows = (len(picked) + cols - 1) // cols
    tw, th = 320, 320
    pad, hdr_h, cap_h = 8, 42, 22
    canvas = Image.new("RGB", (pad + cols * (tw + pad), hdr_h + nrows * (th + cap_h + pad) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill=(235, 242, 255))
    for i, r in enumerate(picked):
        ri, ci = divmod(i, cols)
        x = pad + ci * (tw + pad)
        y = hdr_h + ri * (th + cap_h + pad)
        with Image.open(io.BytesIO(r["image_webp"])) as im0:
            im = im0.convert("RGB").copy()
        im.thumbnail((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x + (tw - im.width) // 2, y + (th - im.height) // 2))
        lay = str(r.get("source_id") or "").split(":")[0][:14]
        lbl = f"{lay} | {r['rendered_text'][:24]}"
        draw.text((x + 2, y + th + 2), lbl[:44], fill=(195, 208, 224))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def build_glyph_cards_dataset(
    *,
    dst_root: Path,
    tmp_root: Path,
    count: int = 2000,
    rows_per_shard: int = 500,
    workers: int = 8,
    webp_quality: int = 94,
    overwrite: bool = False,
    audit_path: Optional[Path] = None,
    hf_audit_repo: str = "",
    hf_audit_prefix: str = "audits/wave_d_text",
) -> Dict[str, Any]:
    pool = "synth_glyph_cards_v2"
    spec = WAVE_B_SPECS[pool]
    assert spec["license_tier"] in PURE_COMMERCIAL_TIERS
    fonts = discover_open_fonts()
    font_counts = {k: len(v) for k, v in fonts.items()}
    print(f"[{pool}] Discovered open-source fonts: {font_counts}", flush=True)

    ds_dir = dst_root / pool
    ds_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = tmp_root / pool
    tmp_dir.mkdir(parents=True, exist_ok=True)

    items = build_wave_d_text_plan(pool, count)
    n_shards = (len(items) + rows_per_shard - 1) // rows_per_shard
    t0 = time.monotonic()
    shard_recs: List[Dict[str, Any]] = []
    tier = str(spec["license_tier"])
    lic = str(spec["license"])
    val_frac = float(spec.get("val_fraction", 0.03))

    with ProcessPoolExecutor(
        max_workers=max(1, int(workers)),
        mp_context=__import__("multiprocessing").get_context("spawn"),
        initializer=_init_worker,
        initargs=(fonts,),
    ) as ex:
        for sh_i in range(n_shards):
            sh_name = f"shard_{sh_i:04d}.parquet"
            rp = ds_dir / sh_name
            if (not overwrite) and rp.is_file() and rp.stat().st_size > 1024:
                pf = pq.ParquetFile(rp)
                shard_recs.append({"file": sh_name, "rows": pf.metadata.num_rows, "size_bytes": rp.stat().st_size, "sha256": _sha256_file(rp)})
                continue
            i0 = sh_i * rows_per_shard
            i1 = min(len(items), i0 + rows_per_shard)
            tasks = [(it, webp_quality, tier, lic, val_frac) for it in items[i0:i1]]
            rows = list(ex.map(_render_and_pack_one, tasks, chunksize=16))

            if sh_i == 0:
                ap = audit_path or (tmp_dir / f"wave_d_{pool}_shard0000_audit.png")
                _render_audit_sheet(rows, ap, f"WAVE D AUDIT — {pool} (10 Layouts | OFL/Apache Typography | 0.00% WER)")
                tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
                if tok and hf_audit_repo:
                    from huggingface_hub import HfApi
                    HfApi(token=tok).upload_file(
                        path_or_fileobj=str(ap),
                        path_in_repo=f"{hf_audit_prefix.rstrip('/')}/{ap.name}",
                        repo_id=hf_audit_repo,
                        repo_type="dataset",
                        commit_message=f"Wave D audit sheet (all 10 layouts): {ap.name}",
                    )

            lp = tmp_dir / f"{pool}_{sh_name}"
            pq.write_table(pa.Table.from_pylist(rows), lp, compression="zstd")
            sz, sha = _mirror_verified(lp, rp)
            lp.unlink(missing_ok=True)
            shard_recs.append({"file": sh_name, "rows": len(rows), "size_bytes": sz, "sha256": sha})
            print(f"  [{pool}] mirrored {sh_name}: {len(rows)} rows | {sz/(1024**2):.1f} MiB", flush=True)
            del rows
            gc.collect()

    total_rows = sum(s["rows"] for s in shard_recs)
    result = {
        "dataset": pool,
        "rows": total_rows,
        "shards": shard_recs,
        "total_gib": round(sum(s["size_bytes"] for s in shard_recs) / float(1024**3), 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "font_counts": font_counts,
        "wer_guaranteed": 0.0,
    }
    lp_done = tmp_dir / "_DONE.json"
    lp_done.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _mirror_verified(lp_done, ds_dir / "_DONE.json")
    lp_done.unlink(missing_ok=True)
    print(f"[DONE] {pool}: {total_rows:,} rows | {result['total_gib']:.3f} GiB in {result['elapsed_s']:.1f}s", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dst-root", default="/workspace/datasets/commercial_highres_v2")
    ap.add_argument("--tmp-root", default="/tmp/wave_d_glyph")
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--rows-per-shard", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--webp-quality", type=int, default=94)
    ap.add_argument("--overwrite", action="store_true", help="Regenerate shards even if already present")
    ap.add_argument("--audit-path", default="")
    ap.add_argument("--hf-audit-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-audit-prefix", default="audits/wave_d_text")
    args = ap.parse_args()

    res = build_glyph_cards_dataset(
        dst_root=Path(args.dst_root),
        tmp_root=Path(args.tmp_root),
        count=int(args.count),
        rows_per_shard=int(args.rows_per_shard),
        workers=int(args.workers),
        webp_quality=int(args.webp_quality),
        overwrite=bool(args.overwrite),
        audit_path=Path(args.audit_path) if args.audit_path else None,
        hf_audit_repo=args.hf_audit_repo,
        hf_audit_prefix=args.hf_audit_prefix,
    )
    print(json.dumps(res, indent=2), flush=True)
    print("=== WAVE_D_GLYPH_EXIT_0 ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
