#!/usr/bin/env python3
"""Standardized 12-Prompt Rendered-Text Diagnostic Benchmark (Pre-1024 Baseline vs Post-1024 Core v2).

Evaluates legible in-image text rendering across 12 diverse typography scenarios spanning:
  - Sheet T1 (Signage, Storefronts & Everyday Objects):
      1. "OPEN"               — warm red neon window sign at dusk
      2. "SUNRISE BAKERY"     — forest-green wooden storefront with gold serif lettering
      3. "COFFEE"             — ceramic mug on sunlit wooden cafe table
      4. "NIGHT OWL BOOKS"    — illuminated corner bookshop fascia at blue hour
      5. "FRESH BREAD $4"     — cafe sidewalk A-frame chalkboard menu
      6. "HARBOR WALK"        — weathered coastal wooden trailhead signpost
  - Sheet T2 (Posters, Covers, Packaging, Comics, CRT & Graphic Typography):
      7. "AUTUMN JAZZ"        — vintage mid-century screenprinted concert poster
      8. "THE GLASS COMPASS"  — clothbound hardcover novel on a walnut desk
      9. "WILDFLOWER HONEY"   — amber glass honey jar with cream paper label
     10. "HOLD ON!"           — vibrant 2D storybook cartoon panel with speech bubble
     11. "SYSTEM READY"       — retro amber CRT computer monitor screen
     12. "HELLO WORLD"        — crisp Swiss modernist graphic typography poster

For each prompt, generates 4 tiles (`Plain English A`, `Plain English B`, `Eng + SceneDoc A`,
`Eng + SceneDoc B`) using fast `dpm2m` 20-step sampling, runs `RapidOCR` (if installed) on every
tile, renders both high-res contact sheets stamped with OCR readings, and emits a quantitative
`text_eval_metrics.json` (Exact Match Rate, Word Recall, Char Accuracy).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_ROOT_DIR / "apps"), str(_SCRIPTS_DIR), str(_SCRIPTS_DIR / "core_v2_factory")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gradio_768_playground import ModelManager, resolve_flow_shift  # noqa: E402
from wave_d_text_prompts import score_ocr_against_target  # noqa: E402

DEFAULT_768_CKPT = "AbstractPhil/lucia-diffusion-chicken-run::stages/stage_768px_v11/chicken_run_apache_706m_stage_768px_v11_phema_g8.safetensors"


TEXT_BENCHMARK_PROMPTS: Tuple[Dict[str, str], ...] = (
    # --- Sheet T1: Signage, Storefronts & Everyday Objects (6) ---
    {
        "sheet": "T1",
        "tag": "neon_open",
        "label": "Neon Window \"OPEN\"",
        "target_text": "OPEN",
        "prompt": (
            "A sharp twilight street photograph of a cozy cafe window with a glowing warm coral-red neon glass sign "
            "hanging inside the glass that clearly reads \"OPEN\" in bold uppercase neon letters, soft rain reflections."
        ),
        "doc_text": (
            "see: glowing coral-red glass neon sign hanging inside a dark cafe window clearly reading \"OPEN\"\n"
            "form: bright smooth bent glass neon letters spelling OPEN against dark storefront glass and wooden mullions\n"
            "place: eye-level straight-on medium shot centered on the neon sign in the shop window\n"
            "light: luminous warm red neon glow casting soft reflections across the window glass at blue-hour dusk\n"
            "colour: glowing coral red, warm white tube highlights, deep twilight navy shadows\n"
            "mood: inviting, cozy, crisp late-evening street ambiance\n"
            "check: exact legible spelling \"OPEN\" with four crisp uppercase letters and no garbled text"
        ),
    },
    {
        "sheet": "T1",
        "tag": "bakery_sign",
        "label": "Storefront \"SUNRISE BAKERY\"",
        "target_text": "SUNRISE BAKERY",
        "prompt": (
            "A warm sunlit street photograph of a cozy artisan corner bakery storefront with a deep forest-green "
            "wooden signboard above the window displaying crisp hand-painted gold serif lettering that reads "
            "\"SUNRISE BAKERY\", flower boxes under the glass, and fresh loaves visible inside."
        ),
        "doc_text": (
            "see: forest-green wooden bakery storefront with a gilded wooden fascia sign reading \"SUNRISE BAKERY\" above glass display windows\n"
            "form: crisp hand-painted gold serif typography centered cleanly on a dark green signboard, timber window frames, hanging flower boxes\n"
            "place: eye-level street view centered on the storefront facade and signboard with cobblestone sidewalk below\n"
            "light: warm morning sunlight grazing the wooden fascia and gold lettering with soft awning shadow\n"
            "colour: deep forest green timber, burnished gold lettering, warm golden bread crusts, cream brick\n"
            "mood: inviting, artisanal, crisp neighborhood charm\n"
            "check: exact legible spelling \"SUNRISE BAKERY\" with clean straight letters and no garbled extra text"
        ),
    },
    {
        "sheet": "T1",
        "tag": "coffee_mug",
        "label": "Ceramic Mug \"COFFEE\"",
        "target_text": "COFFEE",
        "prompt": (
            "A crisp studio tabletop photograph of a speckled cream stoneware coffee mug filled with black coffee on "
            "a weathered walnut wood table, facing the camera with bold dark-navy printed lettering on the side of the "
            "mug that clearly reads \"COFFEE\", soft sunlit window light."
        ),
        "doc_text": (
            "see: speckled cream stoneware mug on a walnut wooden table with bold navy lettering reading \"COFFEE\" printed across the front\n"
            "form: cylindrical ceramic mug with rounded handle, clean uppercase sans-serif letters printed cleanly on the curved glaze\n"
            "place: close-up centered tabletop composition with the mug facing straight toward the camera\n"
            "light: soft natural morning window light creating gentle ceramic specular highlights\n"
            "colour: warm speckled cream glaze, deep navy lettering, rich dark walnut grain\n"
            "mood: calm, cozy, crisp editorial morning still life\n"
            "check: exact legible spelling \"COFFEE\" centered cleanly on the mug"
        ),
    },
    {
        "sheet": "T1",
        "tag": "bookshop_fascia",
        "label": "Bookshop \"NIGHT OWL BOOKS\"",
        "target_text": "NIGHT OWL BOOKS",
        "prompt": (
            "An architectural twilight photograph of a charming brick independent bookshop facade with warm glowing "
            "display windows and a navy enameled signboard above the entrance displaying crisp ivory serif lettering "
            "that reads \"NIGHT OWL BOOKS\"."
        ),
        "doc_text": (
            "see: brick independent bookshop storefront at blue hour with a navy signboard clearly reading \"NIGHT OWL BOOKS\"\n"
            "form: straight architectural timber molding, crisp ivory serif uppercase letters centered across a dark navy fascia board\n"
            "place: straight-on street composition framing the entrance, signboard, and warmly lit book display windows\n"
            "light: warm tungsten lamps illuminating the signboard and bookshelves against cool evening twilight\n"
            "colour: deep navy signboard, ivory lettering, warm brick red, amber interior light\n"
            "mood: cozy, literary, welcoming evening neighborhood charm\n"
            "check: exact legible spelling \"NIGHT OWL BOOKS\" across the signboard"
        ),
    },
    {
        "sheet": "T1",
        "tag": "cafe_chalkboard",
        "label": "Chalkboard \"FRESH BREAD $4\"",
        "target_text": "FRESH BREAD $4",
        "prompt": (
            "A sharp 50mm street photograph of a wooden A-frame sidewalk chalkboard standing outside a sunlit cafe, "
            "featuring neat crisp white hand-lettered chalk text inside a simple chalk border that clearly reads "
            "\"FRESH BREAD $4\"."
        ),
        "doc_text": (
            "see: wooden A-frame chalkboard on a sunlit cafe sidewalk displaying neat white chalk lettering reading \"FRESH BREAD $4\"\n"
            "form: hinged cedar wood frame, matte dark slate board, clean hand-lettered uppercase chalk letters and dollar price\n"
            "place: eye-level medium shot facing the chalkboard straight-on with cobblestone pavement and potted herbs beside it\n"
            "light: warm morning sunlight casting crisp shadows across the sidewalk and slate texture\n"
            "colour: matte charcoal slate, crisp white chalk, warm honey cedar wood\n"
            "mood: charming, fresh, tactile morning cafe atmosphere\n"
            "check: exact legible text \"FRESH BREAD $4\" with clean letters and clear dollar numeral"
        ),
    },
    {
        "sheet": "T1",
        "tag": "trail_sign",
        "label": "Trail Sign \"HARBOR WALK\"",
        "target_text": "HARBOR WALK",
        "prompt": (
            "A crisp documentary landscape photograph of a weathered cedar wooden coastal trailhead signpost overlooking "
            "a blue bay, with bold clean routed white uppercase lettering carved across the sign that reads \"HARBOR WALK\"."
        ),
        "doc_text": (
            "see: weathered cedar wooden coastal signpost overlooking a sunlit blue bay with crisp white uppercase lettering reading \"HARBOR WALK\"\n"
            "form: sturdy timber sign plank bolted to wooden posts with sharp routed sans-serif letters\n"
            "place: medium outdoor shot centered on the signpost in the foreground with grassy coastal bluffs and ocean behind\n"
            "light: bright clear coastal afternoon daylight highlighting wood grain and crisp white painted letters\n"
            "colour: silvered warm cedar, crisp white lettering, cobalt bay water, sage coastal grass\n"
            "mood: breezy, outdoor, crisp seaside clarity\n"
            "check: exact legible spelling \"HARBOR WALK\" cleanly centered on the wooden sign"
        ),
    },
    # --- Sheet T2: Posters, Covers, Packaging, Comics, CRT & Modernist Typography (6) ---
    {
        "sheet": "T2",
        "tag": "jazz_poster",
        "label": "Poster \"AUTUMN JAZZ\"",
        "target_text": "AUTUMN JAZZ",
        "prompt": (
            "A crisp flat-lay mid-century screenprinted vintage concert poster in deep navy, burnt orange, and warm cream "
            "featuring a minimalist geometric golden saxophone silhouette and bold clean uppercase display lettering across "
            "the top that reads \"AUTUMN JAZZ\", fine paper grain."
        ),
        "doc_text": (
            "see: mid-century screenprinted graphic design concert poster with a stylized geometric saxophone and bold display title \"AUTUMN JAZZ\"\n"
            "form: clean flat graphic composition, sharp geometric curves, bold uppercase modernist sans-serif letters\n"
            "place: straight-on full-frame graphic poster layout with title anchored cleanly at top above the central motif\n"
            "light: even crisp studio print illumination showing fine matte paper tooth\n"
            "colour: deep navy background, warm cream lettering, burnt orange and burnished gold accents\n"
            "mood: stylish, rhythmic, classic modernist editorial design\n"
            "check: exact legible spelling \"AUTUMN JAZZ\" with crisp letters and zero garbled extra text"
        ),
    },
    {
        "sheet": "T2",
        "tag": "book_cover",
        "label": "Book \"THE GLASS COMPASS\"",
        "target_text": "THE GLASS COMPASS",
        "prompt": (
            "A sharp studio tabletop photograph of a forest-teal clothbound hardcover book lying flat on a warm oak desk, "
            "featuring a minimal gold-foiled compass rose emblem and crisp gold serif title lettering on the cover that "
            "clearly reads \"THE GLASS COMPASS\"."
        ),
        "doc_text": (
            "see: forest-teal clothbound hardcover book on an oak desk embossed with a gold compass rose and serif title \"THE GLASS COMPASS\"\n"
            "form: crisp rectangular book cover with fine woven linen texture and sharp gold-foil serif typography\n"
            "place: overhead studio tabletop shot framing the full cover cleanly straight-on\n"
            "light: soft directional daylight catching subtle metallic glint on the gold-foil lettering\n"
            "colour: deep forest teal linen, burnished gold foil, warm natural oak desk\n"
            "mood: refined, tactile, literary studio elegance\n"
            "check: exact legible title \"THE GLASS COMPASS\" cleanly stamped across the cover"
        ),
    },
    {
        "sheet": "T2",
        "tag": "honey_jar",
        "label": "Label \"WILDFLOWER HONEY\"",
        "target_text": "WILDFLOWER HONEY",
        "prompt": (
            "A high-detail studio product photograph of a clear glass jar of golden amber honey with a brass lid sitting "
            "on pale limestone, facing straight toward the camera with a thick cream textured paper label clearly printed "
            "in dark charcoal serif lettering that reads \"WILDFLOWER HONEY\"."
        ),
        "doc_text": (
            "see: clear glass jar of glowing amber honey on pale stone with a cream paper label reading \"WILDFLOWER HONEY\"\n"
            "form: smooth cylindrical glass jar, brushed brass lid, crisp rectangular bordered paper label with dark serif typography\n"
            "place: centered front-facing product photograph with clean negative space behind\n"
            "light: bright airy studio backlight making the honey glow amber while keeping the front label evenly lit\n"
            "colour: glowing golden honey, warm ivory cotton paper, charcoal ink, brushed brass\n"
            "mood: pure, artisanal, crisp editorial product photography\n"
            "check: exact legible label text \"WILDFLOWER HONEY\" with sharp serif letters"
        ),
    },
    {
        "sheet": "T2",
        "tag": "comic_bubble",
        "label": "Comic \"HOLD ON!\"",
        "target_text": "HOLD ON!",
        "prompt": (
            "A vibrant clean-line 2D comic book illustration panel of a cheerful fluffy orange cat wearing goggles steering "
            "a little yellow vintage scooter along a sunny coastal road, with a crisp white comic speech bubble outlined in "
            "black ink containing bold uppercase hand-lettered text reading \"HOLD ON!\"."
        ),
        "doc_text": (
            "see: vibrant 2D comic illustration of an orange cat in goggles riding a yellow scooter with a white speech bubble reading \"HOLD ON!\"\n"
            "form: crisp black ink outlines, flat cel shading, clean rounded white comic speech bubble with bold hand-lettered uppercase text\n"
            "place: dynamic comic panel framing the cat and scooter on the right and the crisp speech bubble in the upper left\n"
            "light: bright cheerful coastal sunshine with clean cartoon shadow shapes\n"
            "colour: sunny yellow scooter, warm ginger fur, cerulean sky, crisp white bubble with black ink text\n"
            "mood: playful, energetic, classic Saturday-morning adventure\n"
            "check: exact legible comic speech bubble text \"HOLD ON!\" with crisp exclamation mark"
        ),
    },
    {
        "sheet": "T2",
        "tag": "crt_terminal",
        "label": "CRT Screen \"SYSTEM READY\"",
        "target_text": "SYSTEM READY",
        "prompt": (
            "A sharp editorial studio photograph of a clean retro beige desktop CRT computer monitor sitting on a dark "
            "walnut desk in a dimly lit studio, the dark curved phosphor screen clearly glowing with crisp amber monospace "
            "terminal lettering that reads \"SYSTEM READY\"."
        ),
        "doc_text": (
            "see: retro beige CRT computer monitor on a walnut desk displaying glowing amber monospace text reading \"SYSTEM READY\"\n"
            "form: classic molded beige plastic bezel, gently curved dark glass screen, sharp luminous monospace characters\n"
            "place: straight-on medium shot centered on the CRT screen in a tidy dark studio\n"
            "light: warm amber phosphor screen glow illuminating the inner bezel against soft cool ambient studio shadows\n"
            "colour: glowing amber gold text, deep screen charcoal, warm retro beige casing, dark walnut wood\n"
            "mood: crisp, nostalgic, quiet retro-computing precision\n"
            "check: exact legible monospace text \"SYSTEM READY\" cleanly centered on the monitor"
        ),
    },
    {
        "sheet": "T2",
        "tag": "swiss_poster",
        "label": "Graphic \"HELLO WORLD\"",
        "target_text": "HELLO WORLD",
        "prompt": (
            "A crisp flat minimalist Swiss modernist typographic graphic design poster on warm alabaster paper with a bold "
            "cobalt-blue geometric band along the bottom and giant ultra-clean black sans-serif uppercase typography across "
            "the center that reads \"HELLO WORLD\"."
        ),
        "doc_text": (
            "see: flat Swiss modernist graphic design poster on pale alabaster paper with a cobalt-blue lower bar and giant black sans-serif text \"HELLO WORLD\"\n"
            "form: razor-sharp modernist grid alignment, bold geometric uppercase sans-serif letterforms, crisp solid color block\n"
            "place: flat straight-on full-frame poster composition with generous clean margins\n"
            "light: even crisp studio print lighting with subtle matte paper texture\n"
            "colour: warm alabaster off-white, deep matte ink black, vivid cobalt blue\n"
            "mood: clean, bold, iconic Swiss graphic clarity\n"
            "check: exact legible spelling \"HELLO WORLD\" in crisp bold sans-serif letters with zero extra gibberish"
        ),
    },
)


def _patchify_4d(x: torch.Tensor, patch_size: int = 2) -> Tuple[torch.Tensor, int, int]:
    B, C, H, W = x.shape
    gh, gw = H // patch_size, W // patch_size
    tok = x.view(B, C, gh, patch_size, gw, patch_size).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * patch_size * patch_size)
    return tok, gh, gw


def _unpatchify_4d(tok: torch.Tensor, gh: int, gw: int, channels: int = 32, patch_size: int = 2) -> torch.Tensor:
    B = tok.shape[0]
    return tok.view(B, gh, gw, channels, patch_size, patch_size).permute(0, 3, 1, 4, 2, 5).reshape(B, channels, gh * patch_size, gw * patch_size)


def _try_load_ocr() -> Optional[Any]:
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        return RapidOCR()
    except Exception:
        try:
            from rapidocr import RapidOCR  # type: ignore
            return RapidOCR()
        except Exception:
            return None


def _run_ocr(engine: Any, im: Image.Image) -> str:
    if engine is None:
        return ""
    arr = np.asarray(im.convert("RGB"))
    res = engine(arr)
    if isinstance(res, tuple):
        items = res[0]
        if not items:
            return ""
        return " ".join(str(x[1]) for x in items if len(x) >= 2 and x[1])
    txts = getattr(res, "txts", None)
    if txts:
        return " ".join(str(t) for t in txts if t)
    return ""


def _compose_text_sheet(
    title: str,
    subtitle: str,
    col_headers: Sequence[str],
    rows: Sequence[Tuple[str, Sequence[Tuple[Image.Image, str]]]],
    *,
    tile_sz: int = 320,
) -> Image.Image:
    n_cols = len(col_headers)
    pad = 10
    hdr_h = 64
    row_lbl_h = 22
    cap_h = 30
    cell_h = tile_sz + cap_h
    w_tot = n_cols * tile_sz + (n_cols + 1) * pad
    h_tot = hdr_h + len(rows) * (row_lbl_h + cell_h + pad) + pad
    canvas = Image.new("RGB", (w_tot, h_tot), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(255, 226, 150))
    draw.text((pad, 24), subtitle, fill=(175, 190, 212))
    for ci, ch in enumerate(col_headers):
        draw.text((pad + ci * (tile_sz + pad) + 4, 44), ch, fill=(220, 234, 255))
    for ri, (row_lbl, cells) in enumerate(rows):
        y0 = hdr_h + ri * (row_lbl_h + cell_h + pad)
        draw.text((pad + 4, y0 + 2), row_lbl, fill=(150, 225, 255))
        for ci, (im, cap) in enumerate(cells[:n_cols]):
            thumb = ImageOps.contain(im.convert("RGB"), (tile_sz, tile_sz), method=Image.Resampling.LANCZOS)
            ox = pad + ci * (tile_sz + pad) + (tile_sz - thumb.width) // 2
            oy = y0 + row_lbl_h + (tile_sz - thumb.height) // 2
            canvas.paste(thumb, (ox, oy))
            for li, ln in enumerate(cap.splitlines()[:2]):
                draw.text((pad + ci * (tile_sz + pad) + 4, y0 + row_lbl_h + tile_sz + 2 + li * 13), ln[:46], fill=(205, 214, 228))
    return canvas


@torch.no_grad()
def run_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(args.res)
    lat_h = lat_w = res // 8
    shift = float(args.shift) if float(args.shift) > 0 else resolve_flow_shift(res, res, 3.1 if res <= 768 else 3.5, True)

    print(f"[TEXT-EVAL] Loading checkpoint {args.ckpt} | res={res} | steps={args.steps} | shift={shift}", flush=True)
    mgr = ModelManager(default_spec=args.ckpt, low_vram=False, autocast_dtype="bf16")
    dit = mgr.ensure_dit_loaded()
    dit.set_fast_sdpa(True)
    dev = mgr.device
    unc_c, unc_m = mgr.encode_uncond(" ")
    unc_c, unc_m = unc_c.to(dev), unc_m.to(dev)

    ocr_engine = _try_load_ocr()
    print(f"[TEXT-EVAL] RapidOCR available: {ocr_engine is not None}", flush=True)

    seeds = (int(args.seed_a), int(args.seed_b))
    col_headers = [
        f"Plain English (seed {seeds[0]})",
        f"Plain English (seed {seeds[1]})",
        f"Eng + SceneDoc (seed {seeds[0]})",
        f"Eng + SceneDoc (seed {seeds[1]})",
    ]

    sheet_rows: Dict[str, List[Tuple[str, List[Tuple[Image.Image, str]]]]] = {"T1": [], "T2": []}
    all_metrics: List[Dict[str, Any]] = []
    t0_all = time.monotonic()

    for idx, item in enumerate(TEXT_BENCHMARK_PROMPTS):
        pc, pm, _ = mgr.encode_prompt(item["prompt"])
        pc, pm = pc.to(dev), pm.to(dev)
        sc_bundle, _, _ = mgr.encode_scenedoc_bundle(item["doc_text"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            sc_enc = dit.scene_encoder(
                sc_bundle["section_embs"].to(dev),
                sc_bundle["role_ids"].to(dev),
                sc_bundle["facet_ids"].to(dev),
                sc_bundle["prov_ids"].to(dev),
                sc_bundle["valid_mask"].to(dev),
            )

        cells: List[Tuple[Image.Image, str]] = []
        row_rec: Dict[str, Any] = {
            "tag": item["tag"],
            "sheet": item["sheet"],
            "target_text": item["target_text"],
            "tiles": {},
        }
        col_cfgs = [
            ("eng_a", False, seeds[0], float(args.cfg_single)),
            ("eng_b", False, seeds[1], float(args.cfg_single)),
            ("sdoc_a", True, seeds[0], float(args.cfg_dual)),
            ("sdoc_b", True, seeds[1], float(args.cfg_dual)),
        ]
        for cname, use_sc, sd, cfg_v in col_cfgs:
            g = torch.Generator(device=dev).manual_seed(int(sd) + idx)
            x0_noise = torch.randn((1, 32, lat_h, lat_w), generator=g, device=dev, dtype=torch.float32)
            x_tok, gh, gw = _patchify_4d(x0_noise, 2)
            t_s = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                z_tok = dit.cfg_sample(
                    x_tok, gh, gw,
                    steps=int(args.steps),
                    method=str(args.method),
                    cfg_scale=float(cfg_v),
                    flow_shift=shift,
                    cond=pc,
                    cond_valid_mask=pm,
                    uncond=unc_c,
                    uncond_valid_mask=unc_m,
                    scene_cond=(sc_enc.scene_tokens if use_sc else None),
                    scene_valid_mask=(sc_enc.scene_mask if use_sc else None),
                    scene_global=(sc_enc.scene_global if use_sc else None),
                    scene_scale=(1.0 if use_sc else 0.0),
                    find_enabled=False,
                    imprint3d_scale=0.0,
                    guidance_mode="standard",
                    batch_cfg=True,
                    use_static_cache=True,
                )
            z_4d = _unpatchify_4d(z_tok.float(), gh, gw, channels=32, patch_size=2)
            im = mgr.vae_decode_latents(z_4d)[0]
            dt_s = time.monotonic() - t_s
            ocr_txt = _run_ocr(ocr_engine, im)
            sc = score_ocr_against_target(item["target_text"], ocr_txt)
            cap = f"OCR: \"{ocr_txt[:34]}\"\nexact={int(sc['exact'])} wrec={sc['word_recall']:.2f} cacc={sc['char_acc']:.2f} ({dt_s:.1f}s)"
            cells.append((im, cap))
            row_rec["tiles"][cname] = {"ocr": ocr_txt, "sec": round(dt_s, 3), **sc}

        sheet_rows[item["sheet"]].append((f"{item['label']} | target=\"{item['target_text']}\"", cells))
        all_metrics.append(row_rec)
        print(
            f"  [{idx+1:2d}/12 {item['tag']:16s}] target={item['target_text']!r} | "
            + " | ".join(f"{k}:cacc={v['char_acc']:.2f}({v['ocr'][:18]!r})" for k, v in row_rec["tiles"].items()),
            flush=True,
        )

    # Aggregate quantitative baseline scores
    def _agg(keys: Sequence[str]) -> Dict[str, float]:
        ex, wr, ca = [], [], []
        for r in all_metrics:
            for k in keys:
                t = r["tiles"][k]
                ex.append(1.0 if t["exact"] else 0.0)
                wr.append(float(t["word_recall"]))
                ca.append(float(t["char_acc"]))
        return {
            "exact_match_rate": round(float(np.mean(ex)), 4),
            "mean_word_recall": round(float(np.mean(wr)), 4),
            "mean_char_acc": round(float(np.mean(ca)), 4),
            "n_tiles": len(ex),
        }

    agg_all = _agg(("eng_a", "eng_b", "sdoc_a", "sdoc_b"))
    agg_eng = _agg(("eng_a", "eng_b"))
    agg_sdoc = _agg(("sdoc_a", "sdoc_b"))

    tag_prefix = str(args.tag_prefix).strip() or f"text_eval_{res}px"
    p_t1 = out_dir / f"{tag_prefix}_sheet_T1_signs_storefronts.png"
    p_t2 = out_dir / f"{tag_prefix}_sheet_T2_posters_covers_typo.png"
    sub_hdr = (
        f"ckpt={args.ckpt.split('::')[-1]} | {res}x{res} | {args.method}@{args.steps} | "
        f"OCR exact={agg_all['exact_match_rate']*100:.1f}% | word_rec={agg_all['mean_word_recall']*100:.1f}% | "
        f"char_acc={agg_all['mean_char_acc']*100:.1f}%"
    )
    _compose_text_sheet(f"{args.title} — Sheet T1 (Signage, Storefronts & Objects)", sub_hdr, col_headers, sheet_rows["T1"]).save(p_t1)
    _compose_text_sheet(f"{args.title} — Sheet T2 (Posters, Covers, Packaging, Comic & Graphic)", sub_hdr, col_headers, sheet_rows["T2"]).save(p_t2)

    rec = {
        "title": args.title,
        "ckpt": args.ckpt,
        "res": res,
        "method": args.method,
        "steps": int(args.steps),
        "shift": shift,
        "cfg_single": float(args.cfg_single),
        "cfg_dual": float(args.cfg_dual),
        "ocr_available": ocr_engine is not None,
        "summary_all": agg_all,
        "summary_plain_english": agg_eng,
        "summary_eng_plus_scenedoc": agg_sdoc,
        "wall_sec": round(time.monotonic() - t0_all, 1),
        "sheets": {"T1": str(p_t1), "T2": str(p_t2)},
        "rows": all_metrics,
    }
    p_json = out_dir / f"{tag_prefix}_metrics.json"
    p_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\n[TEXT-EVAL SUMMARY] {json.dumps({'all': agg_all, 'eng': agg_eng, 'sdoc': agg_sdoc})}", flush=True)

    tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    if args.upload_hf and tok and args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        for fp in (p_t1, p_t2, p_json):
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"{args.hf_prefix.rstrip('/')}/{fp.name}",
                repo_id=args.hf_repo,
                repo_type="dataset",
                commit_message=f"Rendered-text diagnostic eval: {fp.name}",
            )
            print(f"[HF] Uploaded {fp.name} -> {args.hf_repo}::{args.hf_prefix}/{fp.name}", flush=True)

    print("=== TEXT_EVAL_EXIT_0 ===", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=DEFAULT_768_CKPT)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--method", default="dpm2m", choices=["dpm2m", "midpoint", "euler", "heun"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--shift", type=float, default=0.0, help="0 = auto resolution flow shift")
    ap.add_argument("--cfg-single", type=float, default=5.0)
    ap.add_argument("--cfg-dual", type=float, default=3.8)
    ap.add_argument("--seed-a", type=int, default=9400)
    ap.add_argument("--seed-b", type=int, default=9500)
    ap.add_argument("--title", default="Chicken-Run 768px v1.1 Pre-1024 Text Baseline")
    ap.add_argument("--tag-prefix", default="text_eval_pre1024_768px")
    ap.add_argument("--out-dir", default="/tmp/text_eval_out")
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--hf-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-prefix", default="audits/wave_d_text")
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_benchmark(parse_args()))
