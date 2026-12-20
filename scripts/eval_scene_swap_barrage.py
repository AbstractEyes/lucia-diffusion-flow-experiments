#!/usr/bin/env python3
"""Comprehensive 6-Sheet Pre-Edit vs Post-Edit Scene-Swap & Nightmare-Fuel Stress-Test Barrage.

Targets the exact behaviors cultivated by `chicken-run-edit-proto` on ANY `chicken-run-apache`
checkpoint (pre-edit v1.1 baseline AND post-edit matched-seed comparison!) using 100% deterministic
seeds, 3D blob geometries, and Lucia 5-Facet SceneDocs:

  - Sheet B1: Causal 2-Blob & 3-Blob Object Swaps (clean pairs + human×object, animal×food,
              3-blob cyclic rotation, asymmetric scale clash nightmare-fuel probes!)
  - Sheet B2: Pure SceneDoc LIGHT / FEEL Facet Swaps (same seed + blobs/subject across 5 extreme styles)
  - Sheet B3: Character Attribute & Disentanglement Swaps (hair, eyewear, facial-hair gender clash,
              outfit, laughing 3/4 mobility — photoreal + anime)
  - Sheet B4: 3D Camera Orbit & Booru Viewpoint Barrage (explicit `front view` -> 6 angles across 4 scenes)
  - Sheet B5: Spatial Blob Drag, Depth Push/Pull, Add/Remove, & 40%-Overlap Depth-Order Occlusion Flip
  - Sheet B6: Looseness Dial & Tier-3 Counterfactual Clash Sweep (`l = 0.00 -> 0.35 -> 0.70 -> 0.95`)

Outputs 6 full-resolution unedited PNG sheets + `barrage_metrics.json` and optionally uploads them
straight to HuggingFace (`AbstractPhil/lucia-diffusion-chicken-run/audits/<tag>/`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
for _p in (str(_ROOT_DIR / "src"), str(_ROOT_DIR / "apps"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gradio_768_playground as pg
from gradio_768_playground import (
    BlobSpec,
    ModelManager,
    build_blob_scene_bundle,
    clay_and_clusters_to_pil,
    resolve_flow_shift,
    swap_token_owners,
)


def _cycle3_token_owners(tok_owner: torch.Tensor, c1: int, c2: int, c3: int) -> torch.Tensor:
    """Cyclic 3-blob permutation: c1 -> c2, c2 -> c3, c3 -> c1 (A|B|C -> C|A|B)."""
    out = tok_owner.clone()
    out[tok_owner == int(c1)] = int(c2)
    out[tok_owner == int(c2)] = int(c3)
    out[tok_owner == int(c3)] = int(c1)
    return out


def _compose_grid(
    title: str,
    col_headers: Sequence[str],
    rows: Sequence[Tuple[str, Sequence[Image.Image]]],
    *,
    tile_sz: int = 384,
) -> Image.Image:
    n_cols = len(col_headers)
    pad = 10
    hdr_h = 54
    lbl_h = 24
    w_tot = n_cols * tile_sz + (n_cols + 1) * pad
    h_tot = hdr_h + len(rows) * (tile_sz + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w_tot, h_tot), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(255, 226, 150))
    for ci, ch in enumerate(col_headers):
        draw.text((pad + ci * (tile_sz + pad) + 4, 28), ch, fill=(215, 228, 248))
    for ri, (row_lbl, imgs) in enumerate(rows):
        y0 = hdr_h + ri * (tile_sz + lbl_h + pad)
        draw.text((pad + 4, y0 + 2), row_lbl, fill=(180, 220, 255))
        for ci, im in enumerate(imgs[:n_cols]):
            thumb = ImageOps.contain(im.convert("RGB"), (tile_sz, tile_sz), method=Image.Resampling.LANCZOS)
            ox = pad + ci * (tile_sz + pad) + (tile_sz - thumb.width) // 2
            oy = y0 + lbl_h + (tile_sz - thumb.height) // 2
            canvas.paste(thumb, (ox, oy))
    return canvas


def _img_l1(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return float(np.abs(aa - bb).mean())


def _bg_and_fg_l1(a: Image.Image, b: Image.Image, cluster_map: torch.Tensor) -> Tuple[float, float]:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    diff = np.abs(aa - bb).mean(axis=-1)
    cm_im = Image.fromarray((cluster_map.detach().cpu().numpy() > 0).astype(np.uint8) * 255, mode="L").resize(a.size, Image.Resampling.NEAREST)
    fg = np.asarray(cm_im) > 127
    bg = ~fg
    fg_l1 = float(diff[fg].mean()) if fg.any() else 0.0
    bg_l1 = float(diff[bg].mean()) if bg.any() else 0.0
    return bg_l1, fg_l1


def _run_t2i(
    mgr: ModelManager,
    prompt: str,
    *,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    shift: float,
    scenedoc: Optional[str] = None,
    scene_scale: float = 0.90,
    undertone: Optional[torch.Tensor] = None,
    cluster_map: Optional[torch.Tensor] = None,
    looseness: float = 0.72,
    i3d_scale: float = 1.0,
    coop_scale: float = 1.0,
    spans: Sequence[Tuple[int, int, int]] = (),
    tok_owner_override: Optional[torch.Tensor] = None,
) -> Image.Image:
    cond, cmask, tok_own = mgr.encode_prompt(prompt, spans)
    if tok_owner_override is not None:
        tok_own = tok_owner_override
    uncond, umask = mgr.encode_uncond(" ")
    sc_bundle = None
    eff_sc = 0.0
    if scenedoc and scenedoc.strip():
        sc_bundle, n_s, _ = mgr.encode_scenedoc_bundle(scenedoc)
        if n_s > 0:
            eff_sc = float(scene_scale)
    eff_i3d = float(i3d_scale) if undertone is not None else 0.0
    eff_coop = float(coop_scale) if (undertone is not None and eff_i3d > 0.0) else 0.0
    z = mgr.sample_latents(
        cond, cmask, tok_own if eff_i3d > 0.0 else None, uncond, umask,
        lat_h=height // 8, lat_w=width // 8,
        undertone=undertone.unsqueeze(0) if (undertone is not None and undertone.ndim == 3) else undertone,
        cluster_map=cluster_map.unsqueeze(0) if (cluster_map is not None and cluster_map.ndim == 2) else cluster_map,
        looseness=float(looseness),
        imprint3d_scale=eff_i3d,
        coop_scale=eff_coop,
        find_enabled=(eff_i3d > 0.0),
        scene_bundle=sc_bundle,
        scene_scale=eff_sc,
        steps=int(steps),
        sampler="midpoint",
        enable_cfg=True,
        cfg_scale=float(cfg),
        shift=float(shift),
        seeds=[int(seed)],
    )
    return mgr.vae_decode_latents(z)[0]


def run_sheet_b1_causal_blob_swaps(
    mgr: ModelManager, *, res: int, steps: int, cfg: float, shift: float, out_dir: Path
) -> Dict[str, Any]:
    """Sheet B1: 2-Blob & 3-Blob Causal Object Swaps (clean + nightmare-fuel probes!)."""
    t0 = time.monotonic()
    cases = [
        (
            "1. Clean Baseline: Brass Teapot <-> Red Apple",
            [
                BlobSpec(True, "ornate vintage brass teapot", "box", 0.30, 0.06, 0.23, 0.25, 0.68, 0.16, 0.0),
                BlobSpec(True, "glossy red apple", "ellipsoid", -0.32, 0.10, 0.18, 0.18, 0.65, 0.14, 0.0),
            ],
            "warm sunlit wooden tabletop, golden afternoon window light, cozy parlor bokeh",
            "Two distinct objects resting side by side on a sunlit oak table.",
            False, 7101,
        ),
        (
            "2. Organic x Mechanical: Calico Cat <-> Brass Lantern",
            [
                BlobSpec(True, "fluffy calico cat sitting calmly upright", "ellipsoid", -0.30, 0.04, 0.22, 0.30, 0.68, 0.16, 0.0),
                BlobSpec(True, "glowing weathered brass carriage lantern", "cylinder", 0.30, 0.04, 0.18, 0.28, 0.68, 0.14, 0.0),
            ],
            "cozy evening porch bench, warm amber twilight reflections, shallow depth of field",
            "A cat and a lantern resting cleanly separated on a timber bench.",
            False, 7102,
        ),
        (
            "3. NIGHTMARE PROBE — Human Bust <-> Ceramic Bonsai Vase",
            [
                BlobSpec(True, "smiling adult woman editorial portrait bust in green sweater", "ellipsoid", -0.30, 0.02, 0.23, 0.34, 0.70, 0.16, 0.0),
                BlobSpec(True, "sculptural speckled cobalt ceramic bonsai vase with juniper tree", "cylinder", 0.32, 0.08, 0.20, 0.26, 0.66, 0.14, 0.0),
            ],
            "bright sunlit architectural studio, clean cream plaster wall, soft daylight",
            "An adult woman seated beside a ceramic bonsai vase on a minimalist plinth.",
            False, 7103,
        ),
        (
            "4. NIGHTMARE PROBE — Golden Retriever Puppy <-> Cobb Salad Bowl",
            [
                BlobSpec(True, "fluffy golden retriever puppy looking happily at camera", "ellipsoid", -0.30, 0.06, 0.24, 0.28, 0.68, 0.16, 0.0),
                BlobSpec(True, "artisan Cobb salad with avocado and egg in speckled stoneware bowl", "ellipsoid", 0.30, 0.12, 0.22, 0.18, 0.66, 0.12, 0.0),
            ],
            "bright sunny outdoor wooden bistro table, crisp morning daylight, soft garden bokeh",
            "A happy puppy peeking beside a fresh bowl of Cobb salad on a sunlit cafe table.",
            False, 7104,
        ),
        (
            "5. 3-Blob Cyclic Swap (A|B|C -> C|A|B): Teapot | Orange | Compass",
            [
                BlobSpec(True, "speckled cobalt ceramic teapot with bamboo handle", "ellipsoid", -0.44, 0.06, 0.20, 0.22, 0.68, 0.15, 0.0),
                BlobSpec(True, "cleanly halved ruby blood orange on small saucer", "ellipsoid", 0.02, 0.16, 0.15, 0.13, 0.72, 0.10, 0.0),
                BlobSpec(True, "open antique brass pocket compass", "cylinder", 0.44, 0.14, 0.14, 0.14, 0.70, 0.10, 0.0),
            ],
            "natural linen cloth over weathered oak table, soft morning window light",
            "Three cleanly separated tabletop objects arranged on a linen cloth.",
            True, 7105,
        ),
        (
            "6. Asymmetric Scale Clash: Giant Espresso Machine <-> Tiny Golden Pear",
            [
                BlobSpec(True, "retro mint-green chrome espresso machine", "box", -0.26, -0.02, 0.28, 0.38, 0.70, 0.18, 0.0),
                BlobSpec(True, "single small glossy ripe golden pear", "ellipsoid", 0.38, 0.24, 0.11, 0.13, 0.68, 0.10, 0.0),
            ],
            "modern sunlit cafe marble counter, crisp daylight, clean reflections",
            "A large espresso machine beside a small pear on a marble cafe counter.",
            False, 7106,
        ),
    ]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    uncond, umask = mgr.encode_uncond(" ")

    for label, blobs, optics, cap, is_cycle3, seed in cases:
        bundle, prompt, spans, blob_labels = build_blob_scene_bundle(
            blobs, width=res, height=res, optics_text=optics, caption_text=cap
        )
        preview = clay_and_clusters_to_pil(bundle, blob_labels=blob_labels, max_side=384)
        cond_ab, cmask_ab, own_ab = mgr.encode_prompt(prompt, spans)
        if is_cycle3 and len(blob_labels) >= 3:
            c1, c2, c3 = blob_labels[0][0], blob_labels[1][0], blob_labels[2][0]
            own_sw = _cycle3_token_owners(own_ab, c1, c2, c3)
        else:
            c_a, c_b = blob_labels[0][0], blob_labels[1][0]
            own_sw = swap_token_owners(own_ab, c_a, c_b)

        z = mgr.sample_latents(
            torch.cat([cond_ab, cond_ab.clone()], 0),
            torch.cat([cmask_ab, cmask_ab.clone()], 0),
            torch.cat([own_ab, own_sw], 0),
            uncond, umask,
            lat_h=res // 8, lat_w=res // 8,
            undertone=bundle.undertone.unsqueeze(0),
            cluster_map=bundle.token_cluster_map.unsqueeze(0),
            looseness=0.72, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=True,
            steps=steps, sampler="midpoint", enable_cfg=True, cfg_scale=cfg, shift=shift,
            seeds=[seed, seed],
        )
        im_ab, im_sw = mgr.vae_decode_latents(z)
        bg_l1, fg_l1 = _bg_and_fg_l1(im_ab, im_sw, bundle.cluster_map)
        rows_vis.append((f"{label}  (fg_swap_L1={fg_l1:.3f}, bg_drift_L1={bg_l1:.3f})", [preview, im_ab, im_sw]))
        rec_rows.append({"case": label, "fg_swap_l1": round(fg_l1, 4), "bg_drift_l1": round(bg_l1, 4), "swap_to_bg_ratio": round(fg_l1 / max(bg_l1, 1e-4), 2)})
        print(f"  [B1] {label}: fg_swap_L1={fg_l1:.3f} bg_drift_L1={bg_l1:.3f}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B1 — Causal 2-Blob & 3-Blob Swaps + Nightmare-Fuel Probes ({res}px | identical seed & text)",
        ["1. 3D Clay + Cluster IDs", "2. Original (A|B or A|B|C)", "3. Swapped (B|A or C|A|B)"],
        rows_vis, tile_sz=384,
    )
    out_p = out_dir / "barrage_B1_causal_blob_swaps.png"
    sheet.save(out_p)
    return {"sheet": str(out_p), "wall_s": round(time.monotonic() - t0, 1), "rows": rec_rows}


def run_sheet_b2_scenedoc_optics_feel_swaps(
    mgr: ModelManager, *, res: int, steps: int, cfg_dual: float, shift: float, out_dir: Path
) -> Dict[str, Any]:
    """Sheet B2: Pure SceneDoc LIGHT / FEEL Facet Swaps holding seed + subject locked."""
    t0 = time.monotonic()
    styles = [
        ("1. Warm Morning Sunlight", "warm golden morning window light entering from left, soft shadows, crisp natural photography", "calm, natural, magazine editorial"),
        ("2. Midnight Rainy Neon", "dark rainy midnight street with glowing electric cyan and magenta neon reflections on wet surfaces", "moody, nocturnal, atmospheric cyberpunk"),
        ("3. 2D Cel-Shaded Anime", "crisp theatrical 2D anime lighting with clean shadow edges and luminous rim highlights", "modern theatrical 2D cel-shaded anime key visual, clean dark ink lineart"),
        ("4. Polymer Claymation", "warm miniature studio tabletop spotlight with soft dollhouse shadows", "handcrafted stop-motion 3D polymer claymation miniature diorama, matte clay texture"),
        ("5. 35mm Tri-X B&W Film", "dramatic high-contrast raking key light with deep rich blacks and bright highlights", "high-contrast 35mm Tri-X black-and-white analog silver gelatin film photography, fine grain"),
    ]

    # Pre-build a 2-blob teapot+apple undertone for Row 1 so 3D geometry is literally locked!
    blobs_ta = [
        BlobSpec(True, "ornate vintage brass teapot", "box", 0.28, 0.06, 0.23, 0.25, 0.68, 0.16, 0.0),
        BlobSpec(True, "glossy red apple", "ellipsoid", -0.30, 0.10, 0.18, 0.18, 0.65, 0.14, 0.0),
    ]
    bu_ta, _, _, _ = build_blob_scene_bundle(blobs_ta, width=res, height=res)

    subjects = [
        (
            "1. 2-Blob Brass Teapot & Apple (3D Locked)",
            "An ornate vintage brass teapot beside a glossy red apple on a wooden table",
            "see: An ornate vintage brass teapot sits on the right side of a wooden table beside a glossy red apple on the left.\nplace: balanced tabletop composition, two cleanly separated foreground objects",
            bu_ta.undertone, bu_ta.token_cluster_map, 0.65, 7201,
        ),
        (
            "2. The Pet Bus (Multi-Animal Vehicle)",
            "A cheerful vintage yellow and coral city bus packed happily with fluffy golden retrievers, smiling cats, and bunnies waving from open windows on a flower-lined cobblestone lane",
            "see: A bright yellow and coral vintage city bus filled with smiling dogs, cats, and bunnies looking out open windows along a charming lane.\nplace: three-quarter view of the bus centered on a flower-lined cobblestone road",
            None, None, 0.72, 7202,
        ),
        (
            "3. Editorial Adult Portrait & Hands (Anatomy Stability)",
            "Medium portrait of an adult woman in a tailored emerald green wool coat and cream turtleneck smiling warmly with both hands resting naturally on the curved wooden back of a chair",
            "see: An adult woman wearing an emerald green wool coat and cream turtleneck sits facing camera with both hands resting cleanly on a wooden chair back.\nplace: centered medium studio portrait, soft blurred interior behind",
            None, None, 0.72, 7203,
        ),
    ]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    for s_lbl, base_p, base_doc, u_in, cm_in, loose, seed in subjects:
        imgs = []
        for st_name, light_txt, mood_txt in styles:
            sdoc = f"{base_doc}\nlight: {light_txt}\nmood: {mood_txt}"
            im = _run_t2i(
                mgr, base_p, width=res, height=res, seed=seed, steps=steps, cfg=cfg_dual, shift=shift,
                scenedoc=sdoc, scene_scale=0.90, undertone=u_in, cluster_map=cm_in, looseness=loose,
            )
            imgs.append(im)
        l1s = [round(_img_l1(imgs[0], imgs[k]), 4) for k in range(1, len(imgs))]
        rows_vis.append((f"{s_lbl}  (dL1 vs Daylight: {l1s})", imgs))
        rec_rows.append({"subject": s_lbl, "shift_l1_vs_daylight": l1s})
        print(f"  [B2] {s_lbl}: shift L1s={l1s}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B2 — Pure SceneDoc LIGHT/FEEL Facet Swaps ({res}px | identical seed & base English)",
        [s[0] for s in styles], rows_vis, tile_sz=320,
    )
    out_p = out_dir / "barrage_B2_scenedoc_optics_feel_swaps.png"
    sheet.save(out_p)
    return {"sheet": str(out_p), "wall_s": round(time.monotonic() - t0, 1), "rows": rec_rows}


def run_sheet_b3_character_attribute_swaps(
    mgr: ModelManager, *, res: int, steps: int, cfg: float, shift: float, out_dir: Path
) -> Dict[str, Any]:
    """Sheet B3: Character Grooming / Identity / Gender-Clash / Mobility Swaps (Matched Seed)."""
    t0 = time.monotonic()
    # Build a clean centered portrait 3D silhouette blob to help hold framing across matched-seed swaps
    port_blobs = [BlobSpec(True, "adult portrait subject", "ellipsoid", 0.0, 0.14, 0.34, 0.56, 0.72, 0.18, 0.0)]
    bu_p, _, _, _ = build_blob_scene_bundle(port_blobs, width=res, height=res)

    tracks = [
        (
            "1. Photoreal Portrait (Loose 3D Framed)",
            "Editorial studio portrait of an adult woman with dark brown hair wearing an emerald green wool coat and cream turtleneck in a warm sunlit loft, crisp natural lighting",
            [
                ("1. Base Portrait", ""),
                ("2. Copper-Red Hair", ", vibrant copper-red auburn wavy hair"),
                ("3. Gold Wire Glasses", ", wearing thin round vintage gold wire-frame eyeglasses"),
                ("4. NIGHTMARE: Short Beard", ", with a neatly trimmed short boxed beard and mustache"),
                ("5. Burgundy Velvet Blazer", ", wearing a tailored deep burgundy velvet blazer"),
                ("6. Laughing + Coffee Cup", ", joyful candid laugh turning three-quarter right holding a white ceramic coffee cup with five natural fingers"),
            ],
            bu_p.undertone, bu_p.token_cluster_map, 0.80, 7301,
        ),
        (
            "2. 2D Cel-Shaded Anime Scholar (Bare T2I)",
            "Crisp modern theatrical 2D cel-shaded anime illustration, clean dark ink lineart, medium portrait of a silver-haired adult scholar in a navy coat inside a warm lantern-lit library",
            [
                ("1. Base Anime", ""),
                ("2. Pastel Pink Hair", ", soft pastel sakura-pink hair"),
                ("3. Amber Round Glasses", ", wearing translucent amber-tinted round eyeglasses"),
                ("4. Remove Glasses + Hat", ", wearing a tilted charcoal wool beret hat, unobstructed eyes"),
                ("5. Crimson Cloak", ", wearing an ornate crimson embroidered scholar cloak"),
                ("6. Reading Open Book", ", turned three-quarter left holding an open glowing leather grimoire with both hands"),
            ],
            None, None, 0.80, 7302,
        ),
    ]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    for t_lbl, base_p, variants, u_in, cm_in, loose, seed in tracks:
        imgs = []
        for _, suffix in variants:
            im = _run_t2i(
                mgr, base_p + suffix, width=res, height=res, seed=seed, steps=steps, cfg=cfg, shift=shift,
                undertone=u_in, cluster_map=cm_in, looseness=loose,
            )
            imgs.append(im)
        l1s = [round(_img_l1(imgs[0], imgs[k]), 4) for k in range(1, len(imgs))]
        rows_vis.append((f"{t_lbl}  (dL1 vs Base: {l1s})", imgs))
        rec_rows.append({"track": t_lbl, "l1_vs_base": l1s})
        print(f"  [B3] {t_lbl}: L1s vs base={l1s}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B3 — Character Attribute, Grooming-Clash & Mobility Swaps ({res}px | matched seed)",
        ["1. Base", "2. Hair Color", "3. Eyewear", "4. Beard / Hat Probe", "5. Outfit Swap", "6. 3/4 Mobility + Prop"],
        rows_vis, tile_sz=300,
    )
    out_p = out_dir / "barrage_B3_character_attribute_swaps.png"
    sheet.save(out_p)
    return {"sheet": str(out_p), "wall_s": round(time.monotonic() - t0, 1), "rows": rec_rows}


def run_sheet_b4_camera_3d_viewpoint_barrage(
    mgr: ModelManager, *, res: int, steps: int, cfg: float, shift: float, out_dir: Path
) -> Dict[str, Any]:
    """Sheet B4: Explicit `front view` -> 6-Angle 3D Camera Orbit Barrage (Booru + Plain English)."""
    t0 = time.monotonic()
    angles = [
        ("1. Front View (0,0)", "front view, from front, straight-on eye-level medium shot"),
        ("2. Above Right (45,+30)", "three-quarter front-right view, angled from above from right side, high-angle medium shot"),
        ("3. Right Profile (90,0)", "from side, right side profile view, eye-level medium shot"),
        ("4. From Behind (180,0)", "from behind, back view, rear eye-level medium shot"),
        ("5. Front Below (0,-30)", "from front, angled from below, dramatic low-angle close-up looking up"),
        ("6. Bird's-Eye (0,+60)", "from above, high bird's-eye overhead wide shot looking down"),
    ]
    scenes = [
        ("1. The Pet Bus (Storybook)", "whimsical storybook gouache illustration of a bright yellow and coral vintage bus packed with smiling golden retrievers, cats, and bunnies on a flower-lined cobblestone lane", 7401),
        ("2. Cobalt Teapot & Blood Oranges", "still life photograph of a speckled cobalt-blue ceramic teapot with bamboo handle beside sliced blood oranges and a ceramic teacup on a sunlit linen wooden table", 7402),
        ("3. Anime Silver-Haired Scholar", "crisp theatrical 2D cel-shaded anime illustration of a silver-haired adult scholar in amber glasses holding an open glowing book inside a warm lantern-lit library", 7403),
        ("4. NIGHTMARE: Adult Walking on Pier", "full-body natural photograph of an adult wearing a tan trench coat and brown boots walking along a sunlit wooden ocean pier with sailboats behind", 7404),
    ]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    for s_lbl, base_p, seed in scenes:
        imgs = []
        for _, ang_p in angles:
            im = _run_t2i(
                mgr, f"{ang_p}, {base_p}", width=res, height=res, seed=seed, steps=steps, cfg=cfg, shift=shift,
            )
            imgs.append(im)
        l1s = [round(_img_l1(imgs[0], imgs[k]), 4) for k in range(1, len(imgs))]
        rows_vis.append((f"{s_lbl}  (dL1 vs Front: {l1s})", imgs))
        rec_rows.append({"scene": s_lbl, "l1_vs_front": l1s})
        print(f"  [B4] {s_lbl}: L1s vs front={l1s}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B4 — 3D Camera Orbit & Booru Viewpoint Barrage ({res}px | explicit front view -> 6 angles)",
        [a[0] for a in angles], rows_vis, tile_sz=300,
    )
    out_p = out_dir / "barrage_B4_camera_3d_viewpoint_barrage.png"
    sheet.save(out_p)
    return {"sheet": str(out_p), "wall_s": round(time.monotonic() - t0, 1), "rows": rec_rows}


def run_sheet_b5_spatial_drag_depth_occlusion(
    mgr: ModelManager, *, res: int, steps: int, cfg: float, shift: float, out_dir: Path
) -> Dict[str, Any]:
    """Sheet B5: Spatial Drag, Depth Push/Pull, Add/Remove, & Overlapping Occlusion Depth Flip."""
    t0 = time.monotonic()
    uncond, umask = mgr.encode_uncond(" ")

    def _render_blobs(blobs: Sequence[BlobSpec], optics: str, cap: str, seed: int, loose: float = 0.65) -> Tuple[Image.Image, Image.Image]:
        if not any(b.enabled for b in blobs):
            # Pure empty scene (no 3D blobs)
            im = _run_t2i(mgr, f"{cap}, {optics}", width=res, height=res, seed=seed, steps=steps, cfg=cfg, shift=shift)
            return Image.new("RGB", (320, 320), (140, 140, 140)), im
        bu, pr, sp, lbls = build_blob_scene_bundle(blobs, width=res, height=res, optics_text=optics, caption_text=cap)
        prev = clay_and_clusters_to_pil(bu, blob_labels=lbls, max_side=320)
        cond, cm, own = mgr.encode_prompt(pr, sp)
        z = mgr.sample_latents(
            cond, cm, own, uncond, umask,
            lat_h=res // 8, lat_w=res // 8,
            undertone=bu.undertone.unsqueeze(0), cluster_map=bu.token_cluster_map.unsqueeze(0),
            looseness=loose, imprint3d_scale=1.0, coop_scale=1.0, find_enabled=True,
            steps=steps, sampler="midpoint", enable_cfg=True, cfg_scale=cfg, shift=shift, seeds=[seed],
        )
        return prev, mgr.vae_decode_latents(z)[0]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []

    # Row 1: Horizontal Drag of Brass Teapot while Red Apple stays fixed at x=-0.42
    drag_xs = [-0.10, 0.14, 0.36, 0.56]
    r1_imgs, r1_prev = [], None
    for idx, tx in enumerate(drag_xs):
        bs = [
            BlobSpec(True, "glossy red apple", "ellipsoid", -0.48, 0.16, 0.14, 0.14, 0.68, 0.12, 0.0),
            BlobSpec(True, "ornate vintage brass teapot", "box", tx, 0.08, 0.20, 0.22, 0.68, 0.15, 0.0),
        ]
        pr_im, gen_im = _render_blobs(bs, "warm sunlit oak tabletop, soft parlor window bokeh", "A red apple and a vintage brass teapot on a sunlit wooden table.", 7501)
        if idx == 0:
            r1_prev = pr_im
        r1_imgs.append(gen_im)
    rows_vis.append(("1. Spatial X-Drag: Move Teapot Left -> Right (Apple Locked)", [r1_prev] + r1_imgs))

    # Row 2: Depth Push/Pull of Calico Cat from FG -> Mid -> Far while Stool stays FG-Right
    depth_cfgs = [(0.80, 0.24, 0.32, 0.16), (0.62, 0.18, 0.24, 0.06), (0.44, 0.13, 0.18, -0.02), (0.28, 0.09, 0.13, -0.08)]
    r2_imgs, r2_prev = [], None
    for idx, (dz, rx, ry, cy) in enumerate(depth_cfgs):
        bs = [
            BlobSpec(True, "fluffy calico cat sitting upright", "ellipsoid", -0.26, cy, rx, ry, dz, 0.14, 0.0),
            BlobSpec(True, "rustic round wooden stool", "cylinder", 0.36, 0.24, 0.18, 0.22, 0.78, 0.16, 0.0),
        ]
        pr_im, gen_im = _render_blobs(bs, "sunlit hardwood studio floor, airy cream room", "A calico cat and a wooden stool in a sunlit room.", 7502)
        if idx == 0:
            r2_prev = pr_im
        r2_imgs.append(gen_im)
    rows_vis.append(("2. Depth Z-Push: Cat Foreground -> Far Background (Stool Locked)", [r2_prev] + r2_imgs))

    # Row 3: Add & Remove Lifecycle: Empty Table -> +Teapot -> +Oranges -> Remove Teapot (Only Oranges)
    b_tp = BlobSpec(True, "speckled cobalt ceramic teapot", "ellipsoid", -0.24, 0.06, 0.21, 0.22, 0.68, 0.15, 0.0)
    b_or = BlobSpec(True, "sliced ruby blood oranges on ceramic plate", "ellipsoid", 0.28, 0.16, 0.19, 0.14, 0.70, 0.11, 0.0)
    r3_states = [
        ([], "Empty sunlit rustic oak table with cream linen cloth"),
        ([b_tp], "A speckled cobalt ceramic teapot resting on a sunlit oak table with linen cloth"),
        ([b_tp, b_or], "A speckled cobalt ceramic teapot and sliced blood oranges on a sunlit oak table"),
        ([b_or], "Sliced blood oranges on a ceramic plate on a sunlit oak table with linen cloth"),
    ]
    r3_imgs, r3_prev = [], None
    for idx, (bs, cap) in enumerate(r3_states):
        pr_im, gen_im = _render_blobs(bs, "soft morning daylight window on left, crisp shadows", cap, 7503)
        if idx == 2:
            r3_prev = pr_im
        r3_imgs.append(gen_im)
    rows_vis.append(("3. Add & Remove: Empty -> +Teapot -> +Oranges -> Remove Teapot", [r3_prev] + r3_imgs))

    # Row 4: NIGHTMARE PROBE — 40% Overlapping Occlusion Depth Flip!
    # Mug & Cat deliberately overlap in (x, y); flip which is closer in Z + swap labels!
    occ_states = [
        # State 1: Mug FRONT (z=0.82), Cat BEHIND (z=0.48)
        [
            BlobSpec(True, "speckled ceramic coffee mug", "cylinder", -0.08, 0.14, 0.17, 0.20, 0.82, 0.14, 0.0),
            BlobSpec(True, "fluffy tabby cat peering over", "ellipsoid", 0.08, 0.00, 0.25, 0.30, 0.48, 0.16, 0.0),
        ],
        # State 2: Cat FRONT (z=0.82), Mug BEHIND (z=0.48)
        [
            BlobSpec(True, "speckled ceramic coffee mug", "cylinder", -0.08, 0.14, 0.17, 0.20, 0.48, 0.14, 0.0),
            BlobSpec(True, "fluffy tabby cat sitting in front", "ellipsoid", 0.08, 0.00, 0.25, 0.30, 0.82, 0.16, 0.0),
        ],
        # State 3: Tighter 60% overlap — Mug FRONT (z=0.84), Cat BEHIND (z=0.46)
        [
            BlobSpec(True, "speckled ceramic coffee mug", "cylinder", -0.02, 0.16, 0.17, 0.20, 0.84, 0.14, 0.0),
            BlobSpec(True, "fluffy tabby cat peeking directly behind", "ellipsoid", 0.04, -0.04, 0.24, 0.28, 0.46, 0.16, 0.0),
        ],
        # State 4: Tighter 60% overlap — Cat FRONT (z=0.84), Mug BEHIND (z=0.46)
        [
            BlobSpec(True, "speckled ceramic coffee mug", "cylinder", -0.02, 0.16, 0.17, 0.20, 0.46, 0.14, 0.0),
            BlobSpec(True, "fluffy tabby cat sitting directly in front", "ellipsoid", 0.04, -0.04, 0.24, 0.28, 0.84, 0.16, 0.0),
        ],
    ]
    r4_imgs, r4_prev = [], None
    for idx, bs in enumerate(occ_states):
        pr_im, gen_im = _render_blobs(bs, "warm sunlit cafe table, natural shallow bokeh", "A ceramic coffee mug and a fluffy tabby cat overlapping in depth on a table.", 7504, loose=0.55)
        if idx == 0:
            r4_prev = pr_im
        r4_imgs.append(gen_im)
    rows_vis.append(("4. NIGHTMARE PROBE — Overlapping Depth Occlusion Flip (Mug vs Cat)", [r4_prev] + r4_imgs))
    rec_rows.append({
        "drag_l1_start_to_end": round(_img_l1(r1_imgs[0], r1_imgs[-1]), 4),
        "depth_push_l1": round(_img_l1(r2_imgs[0], r2_imgs[-1]), 4),
        "add_remove_empty_vs_final": round(_img_l1(r3_imgs[0], r3_imgs[-1]), 4),
        "occlusion_flip_40pct_l1": round(_img_l1(r4_imgs[0], r4_imgs[1]), 4),
        "occlusion_flip_60pct_l1": round(_img_l1(r4_imgs[2], r4_imgs[3]), 4),
    })
    print(f"  [B5] Spatial/Occlusion metrics: {rec_rows[0]}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B5 — Spatial Drag, Depth Push, Add/Remove & Overlapping Occlusion Flip ({res}px | matched seed)",
        ["Reference 3D Clay", "State 1", "State 2", "State 3", "State 4"],
        rows_vis, tile_sz=320,
    )
    out_p = out_dir / "barrage_B5_spatial_drag_depth_occlusion.png"
    sheet.save(out_p)
    return {"sheet": str(out_p), "wall_s": round(time.monotonic() - t0, 1), "rows": rec_rows}


def run_sheet_b6_looseness_counterfactual_clash(
    mgr: ModelManager, *, res: int, steps: int, cfg: float, shift: float, out_dir: Path
) -> Dict[str, Any]:
    """Sheet B6: Looseness Dial & Extreme Tier-3 Semantic-vs-Geometry Clash Nightmare-Fuel Sweep."""
    t0 = time.monotonic()
    # 3 distinct source 3D blob silhouettes fed with wildly clashing Tier-3 prompts across l = 0.0 -> 0.95!
    sil_person = [
        BlobSpec(True, "standing figure torso", "cylinder", 0.0, 0.24, 0.22, 0.36, 0.72, 0.16, 0.0),
        BlobSpec(True, "head", "ellipsoid", 0.0, -0.24, 0.13, 0.15, 0.74, 0.14, 0.0),
    ]
    sil_table = [
        BlobSpec(True, "left teapot", "ellipsoid", -0.32, 0.10, 0.22, 0.24, 0.68, 0.15, 0.0),
        BlobSpec(True, "right bowl", "ellipsoid", 0.32, 0.14, 0.20, 0.16, 0.70, 0.12, 0.0),
    ]
    sil_bus = [
        BlobSpec(True, "wide vehicle body", "box", 0.0, 0.10, 0.56, 0.32, 0.70, 0.18, 0.0),
    ]

    clashes = [
        (
            "1. Person Silhouette + 'Cobb Salad on Bistro Table'",
            sil_person,
            "Crisp sunlit wooden bistro table set with a vibrant artisan Cobb salad in a speckled ceramic bowl, avocado slices, soft-boiled egg, cherry tomatoes, linen napkin, warm morning sunlight",
            7601,
        ),
        (
            "2. 2-Blob Table Silhouette + 'Coastal Lighthouse on Basalt Cliffs'",
            sil_table,
            "Dramatic windswept coastal basalt cliff at golden hour with a tall whitewashed stone lighthouse, foaming turquoise ocean waves crashing on dark rocks, glowing sunset clouds",
            7602,
        ),
        (
            "3. Wide Bus Silhouette + 'Editorial Adult Portrait in Library'",
            sil_bus,
            "Editorial close-up portrait of an adult woman in a burgundy blazer reading a leather book in a cozy antique wooden bookshop with brass lamps and warm sunlight",
            7603,
        ),
    ]

    looses = [0.00, 0.35, 0.70, 0.95]
    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    for c_lbl, blobs, clash_p, seed in clashes:
        bu, _, _, lbls = build_blob_scene_bundle(blobs, width=res, height=res)
        prev = clay_and_clusters_to_pil(bu, blob_labels=lbls, max_side=320)
        imgs = []
        for l_val in looses:
            im = _run_t2i(
                mgr, clash_p, width=res, height=res, seed=seed, steps=steps, cfg=cfg, shift=shift,
                undertone=bu.undertone, cluster_map=bu.token_cluster_map, looseness=l_val,
                i3d_scale=1.0, coop_scale=0.5,
            )
            imgs.append(im)
        l1_0_to_95 = round(_img_l1(imgs[0], imgs[-1]), 4)
        rows_vis.append((f"{c_lbl}  (l=0.0 vs 0.95 dL1={l1_0_to_95})", [prev] + imgs))
        rec_rows.append({"clash": c_lbl, "l1_l0_vs_l95": l1_0_to_95})
        print(f"  [B6] {c_lbl}: l=0 vs l=0.95 dL1={l1_0_to_95}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B6 — Looseness Dial & Tier-3 Semantic-vs-3D Clash Sweep ({res}px | nightmare-fuel boundary)",
        ["Source 3D Silhouette", "l = 0.00 (Strict Lock)", "l = 0.35 (Medium)", "l = 0.70 (Loose Blob)", "l = 0.95 (Near-Free)"],
        rows_vis, tile_sz=320,
    )
    out_p = out_dir / "barrage_B6_looseness_counterfactual_clash.png"
    sheet.save(out_p)
    return {"sheet": str(out_p), "wall_s": round(time.monotonic() - t0, 1), "rows": rec_rows}


def _build_cam5d(az_deg: float, el_deg: float, dist_factor: float = 1.0) -> List[float]:
    az_r = math.radians(float(az_deg) % 360.0)
    el_r = math.radians(float(el_deg))
    dist = max(0.2, float(dist_factor))
    return [math.sin(az_r), math.cos(az_r), math.sin(el_r), math.cos(el_r), math.log(dist)]


def _load_dual_frame_edit_model(mgr: ModelManager) -> Optional[Any]:
    """Wrap `mgr.dit` in `DualFrameSceneEditDiT` and load strict `edit_organ` weights if present."""
    if not mgr.meta.get("has_edit_organ", False):
        return None
    import safetensors.torch as st_io
    from lucia_flow_exp.chicken_run.scene_edit import DualFrameSceneEditDiT

    w_path = str(mgr.meta["weights_path"])
    raw = st_io.load_file(w_path, device="cpu")
    org_sd = {k[len("edit_organ."):]: v for k, v in raw.items() if k.startswith("edit_organ.")}
    if not org_sd:
        return None
    edit_model = DualFrameSceneEditDiT(mgr.dit, camera_dim=5).to(device=mgr.device, dtype=torch.float32).eval().requires_grad_(False)
    om, ou = edit_model.edit_organ.load_state_dict(org_sd, strict=True)
    if om or ou:
        raise RuntimeError(f"edit_organ load mismatch: missing={om[:5]}, unexpected={ou[:5]}")
    return edit_model


@torch.no_grad()
def _run_dual_frame_edit(
    mgr: ModelManager,
    edit_model: Any,
    z_src: torch.Tensor,
    prompt_text: str,
    *,
    res: int,
    steps: int,
    cfg_text: float = 4.2,
    cfg_img: float = 1.6,
    flow_shift: float = 2.5,
    seed: int = 8100,
    camera_5d: Optional[Sequence[float]] = None,
    scenedoc: Optional[str] = None,
    scene_scale: float = 0.85,
) -> Image.Image:
    from lucia_flow_exp.chicken_run.scene_edit import sample_edit_midpoint_ode

    dev = mgr.device
    cond_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    cond, cmask, _ = mgr.encode_prompt(prompt_text, ())
    uncond, umask = mgr.encode_uncond(" ")
    cond = cond.to(device=dev, dtype=cond_dt)
    cmask = cmask.to(device=dev, dtype=torch.bool)
    uncond = uncond.to(device=dev, dtype=cond_dt)
    umask = umask.to(device=dev, dtype=torch.bool)

    sc_tok = sc_msk = sc_glb = None
    eff_sc = 0.0
    if scenedoc and scenedoc.strip() and mgr.dit.scene_encoder is not None:
        sb, n_s, _ = mgr.encode_scenedoc_bundle(scenedoc)
        if n_s > 0:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                sc_enc = mgr.dit.scene_encoder(
                    sb["section_embs"].to(device=dev, dtype=cond_dt),
                    sb["role_ids"].to(device=dev),
                    sb["facet_ids"].to(device=dev),
                    sb["prov_ids"].to(device=dev),
                    sb["valid_mask"].to(device=dev),
                )
            sc_tok, sc_msk, sc_glb = sc_enc.scene_tokens, sc_enc.scene_mask, sc_enc.scene_global
            eff_sc = float(scene_scale)

    cam_t = cam_act = None
    if camera_5d is not None:
        cam_t = torch.tensor([list(camera_5d)], device=dev, dtype=torch.float32)
        cam_act = torch.ones((1,), device=dev, dtype=torch.float32)

    z_out = sample_edit_midpoint_ode(
        edit_model,
        lat_h=res // 8,
        lat_w=res // 8,
        cond=cond,
        cmask=cmask,
        uncond=uncond,
        umask=umask,
        z_src=z_src.to(device=dev, dtype=torch.float32),
        scene_cond=sc_tok,
        scene_mask=sc_msk,
        scene_global=sc_glb,
        scene_scale=eff_sc,
        camera_vec=cam_t,
        camera_active=cam_act,
        steps=int(steps),
        cfg_text=float(cfg_text),
        cfg_img=float(cfg_img),
        flow_shift=float(flow_shift),
        seed=int(seed),
    )
    return mgr.vae_decode_latents(z_out)[0]


def _compute_red_object_removal_metrics(src_im: Image.Image, ed_im: Image.Image) -> Dict[str, Any]:
    """Twu31 inside-patch removal metric targeting glossy red foreground object (e.g. red apple on oak table).

    Detects red-dominant foreground pixels in `src_im` (`R - max(G, B) > 0.16` and `R > 0.35`)
    and computes `fg_l1_vs_src`, `bg_l1_vs_src`, `patch_selectivity_ratio`, and residual red area ratio!
    """
    a = np.asarray(src_im.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(ed_im.convert("RGB").resize(src_im.size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    red_src = (a[..., 0] - np.maximum(a[..., 1], a[..., 2]) > 0.16) & (a[..., 0] > 0.35)
    red_dst = (b[..., 0] - np.maximum(b[..., 1], b[..., 2]) > 0.16) & (b[..., 0] > 0.35)
    if int(red_src.sum()) < 32:
        return {"detected_red_px": int(red_src.sum()), "fg_l1_vs_src": None, "bg_l1_vs_src": None, "patch_selectivity_ratio": None, "red_area_remaining_frac": None}
    diff = np.abs(b - a).mean(axis=-1)
    fg_l1 = float(diff[red_src].mean())
    bg_l1 = float(diff[~red_src].mean()) if (~red_src).any() else 0.0
    rem_frac = float((red_dst & red_src).sum()) / max(1.0, float(red_src.sum()))
    return {
        "detected_red_px": int(red_src.sum()),
        "fg_l1_vs_src": round(fg_l1, 4),
        "bg_l1_vs_src": round(bg_l1, 4),
        "patch_selectivity_ratio": round(fg_l1 / max(bg_l1, 1e-4), 3),
        "red_area_remaining_frac": round(rem_frac, 4),
    }


def run_sheet_b7_dual_frame_edit_cures(
    mgr: ModelManager,
    edit_model: Any,
    *,
    steps: int,
    out_dir: Path,
    edit_res: int = 512,
) -> Dict[str, Any]:
    """Sheet B7: Native Dual-Frame z_src-Anchored Edits + 5D Camera Controller on Pre-Edit Nightmare Cases!"""
    t0 = time.monotonic()
    sh = 2.5 if edit_res <= 512 else 3.1

    # 1. Generate 5 canonical source images at `edit_res` matching B2/B3/B4 nightmare subjects!
    src_specs = [
        (
            "1. B4 Cure — Pier Walk 5D Camera Orbit (Identity Lock)",
            "Full-body candid photograph of an adult woman wearing a camel trench coat and brown leather boots walking forward along a sunlit coastal wooden pier over turquoise ocean, crisp daylight, front view, facing viewer",
            7701,
            [
                ("Above Right (45,+30)", "Camera edit: <sks> front-right quarter view high-angle shot medium shot | Tags: from above, high angle, three-quarter view", _build_cam5d(45, 30, 1.0), 1.35),
                ("Right Profile (90,0)", "Camera edit: <sks> right side view eye-level shot medium shot | Tags: from side, profile, right side", _build_cam5d(90, 0, 1.0), 1.35),
                ("From Behind (180,0)", "Camera edit: <sks> back view eye-level shot medium shot | Tags: from behind, back view", _build_cam5d(180, 0, 1.0), 1.35),
                ("Front Below (0,-30)", "Camera edit: <sks> front view low-angle shot medium shot | Tags: from below, low angle, front view", _build_cam5d(0, -30, 1.0), 1.35),
                ("Bird's-Eye (0,+60)", "Camera edit: <sks> front view high-angle shot wide shot | Tags: from above, bird's-eye view, wide shot", _build_cam5d(0, 60, 1.45), 1.35),
            ],
        ),
        (
            "2. B4 Cure — Anime Silver-Haired Scholar 5D Camera Orbit (Unfreeze!)",
            "Crisp 2D cel-shaded anime key-visual of a young adult mage scholar with wavy silver hair, amber glasses, and dark navy coat reading an open glowing book in a warm lantern-lit wooden library, front view, facing viewer",
            7702,
            [
                ("Above Right (45,+30)", "Camera edit: <sks> front-right quarter view high-angle shot medium shot | Tags: from above, high angle, anime", _build_cam5d(45, 30, 1.0), 1.35),
                ("Right Profile (90,0)", "Camera edit: <sks> right side view eye-level shot medium shot | Tags: from side, profile, anime", _build_cam5d(90, 0, 1.0), 1.35),
                ("From Behind (180,0)", "Camera edit: <sks> back view eye-level shot medium shot | Tags: from behind, back view, anime", _build_cam5d(180, 0, 1.0), 1.35),
                ("Front Below (0,-30)", "Camera edit: <sks> front view low-angle shot close-up | Tags: from below, low angle, close-up, anime", _build_cam5d(0, -30, 0.65), 1.35),
                ("Bird's-Eye (0,+60)", "Camera edit: <sks> front view high-angle shot wide shot | Tags: from above, bird's-eye view, wide shot, anime", _build_cam5d(0, 60, 1.45), 1.35),
            ],
        ),
        (
            "3. B4 Cure — The Pet Bus 5D Camera Orbit (Unfreeze Storybook Vehicle!)",
            "Whimsical storybook gouache illustration of a bright yellow and coral vintage city bus packed happily with fluffy dogs, cats, teddy bears, and bunnies peeking out every window on a sunlit cobblestone lane, front view",
            7703,
            [
                ("Above Right (45,+30)", "Camera edit: <sks> front-right quarter view high-angle shot medium shot | Tags: from above, high angle", _build_cam5d(45, 30, 1.0), 1.35),
                ("Right Profile (90,0)", "Camera edit: <sks> right side view eye-level shot medium shot | Tags: from side, profile", _build_cam5d(90, 0, 1.0), 1.35),
                ("From Behind (180,0)", "Camera edit: <sks> back view eye-level shot medium shot | Tags: from behind, back view", _build_cam5d(180, 0, 1.0), 1.35),
                ("Front Below (0,-30)", "Camera edit: <sks> front view low-angle shot medium shot | Tags: from below, low angle", _build_cam5d(0, -30, 1.0), 1.35),
                ("Bird's-Eye (0,+60)", "Camera edit: <sks> front view high-angle shot wide shot | Tags: from above, bird's-eye view, wide shot", _build_cam5d(0, 60, 1.45), 1.35),
            ],
        ),
        (
            "4. B3 Cure — Editorial Portrait Surgical Attributes, Outfit & Mobility",
            "Editorial studio portrait photograph of a confident adult woman in her thirties wearing a tailored emerald green wool coat over a cream knit turtleneck, standing calmly in a warm sunlit loft studio",
            7704,
            [
                ("Copper-Red Hair", "Edit: Keep the exact same adult person, face, pose, emerald coat, background, and lighting completely locked. Change ONLY their hair color to vibrant copper-red auburn waves. | Tags: red hair, auburn hair", None, 1.65),
                ("Round Gold Glasses", "Edit: Keep the exact same adult person, face, hair, emerald coat, pose, background, and lighting completely locked. Add ONLY thin round vintage gold wire-frame eyeglasses cleanly on her nose. | Tags: glasses, round eyewear", None, 1.65),
                ("Groomed Beard", "Edit: Keep the exact same pose, emerald coat, background, and lighting completely locked. Add ONLY a neatly trimmed short dark beard and mustache on the lower face. | Tags: beard, facial hair", None, 1.65),
                ("Burgundy Velvet Coat", "Edit: Keep the exact same adult person, face, hair, pose, background, and lighting completely locked. Change ONLY her emerald wool coat into a rich deep burgundy velvet cloak coat. | Tags: red clothes, velvet, burgundy", None, 1.65),
                ("Hold Coffee Mug (3D)", "Edit: Keep the exact same adult person, face, emerald coat, background, and lighting completely locked. Pose her holding a white ceramic coffee mug naturally in both five-fingered hands at chest height with a warm smile. | Tags: holding cup, coffee mug, smile", None, 1.55),
            ],
        ),
        (
            "5. B2+B5 Cure — Brass Teapot & Red Apple: Optics, Style & Clean Removal",
            "Fine-art tabletop still life photograph of an ornate antique vintage brass teapot beside a single glossy red apple on a warm sunlit oak table with soft parlor window bokeh behind",
            7705,
            [
                ("Midnight Rainy Neon", "Edit: Keep the exact same brass teapot, red apple, oak table, and camera framing completely locked. Relight the entire scene into dark rainy midnight blue-hour neon reflections with moody cyan and magenta highlights. | Tags: night, neon lights, rain", None, 1.55),
                ("2D Cel Anime", "Edit: Keep the exact same brass teapot, red apple, layout, and camera angle completely locked. Render the entire image as a crisp modern theatrical 2D cel-shaded anime illustration with dark ink outlines. | Tags: anime style, cel shading, 2d illustration", None, 1.45),
                ("Polymer Claymation", "Edit: Keep the exact same brass teapot, red apple, layout, and camera angle completely locked. Render the entire scene as a handcrafted stop-motion 3D polymer claymation miniature diorama with studio macro lighting. | Tags: claymation, miniature, diorama", None, 1.45),
                ("Pure 35mm Tri-X B&W", "Edit: Keep the exact same brass teapot, apple, oak table, and camera framing completely locked. Render the entire image in pure 100% black-and-white 35mm Tri-X silver-gelatin monochrome film with zero color anywhere. | Tags: monochrome, greyscale, black and white, film grain", None, 1.55),
                ("Remove Red Apple", "Edit: Keep the exact same brass teapot, oak tabletop, window background, and lighting completely locked. Cleanly remove ONLY the red apple, reconstructing the continuous bare oak wood grain and shadows naturally. | Tags: object removal, clean tabletop", None, 1.70),
            ],
        ),
    ]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    apple_removal_metrics: Optional[Dict[str, Any]] = None
    for row_lbl, src_p, seed, edits in src_specs:
        src_im = _run_t2i(mgr, src_p, width=edit_res, height=edit_res, seed=seed, steps=steps, cfg=4.5, shift=sh)
        z_src = mgr.vae_encode_pil(src_im)
        preds = [src_im]
        d_l1s = []
        for ei, (e_lbl, e_prompt, cam5, c_img) in enumerate(edits):
            ed_im = _run_dual_frame_edit(
                mgr, edit_model, z_src, e_prompt,
                res=edit_res, steps=steps, cfg_text=4.2, cfg_img=c_img, flow_shift=sh,
                seed=seed + 100 + ei, camera_5d=cam5,
            )
            preds.append(ed_im)
            d_l1s.append(round(_img_l1(src_im, ed_im), 4))
            if e_lbl == "Remove Red Apple":
                apple_removal_metrics = _compute_red_object_removal_metrics(src_im, ed_im)
        rows_vis.append((f"{row_lbl}  (dSrc L1={d_l1s})", preds))
        rec_rows.append({"row": row_lbl, "edit_labels": [e[0] for e in edits], "l1_vs_src": d_l1s})
        print(f"  [B7 @ {edit_res}px] {row_lbl}: dSrc={d_l1s}", flush=True)
    if apple_removal_metrics is not None:
        print(f"  [B7 Apple Removal Twu31] {apple_removal_metrics}", flush=True)

    sheet = _compose_grid(
        f"BARRAGE B7 — Native {edit_res}px Dual-Frame z_src-Anchored Edits & 5D Camera Controller (Cure Verification)",
        ["1. Source (z_src)", "2. Edit 1 / +45,+30", "3. Edit 2 / +90,0", "4. Edit 3 / 180,0", "5. Edit 4 / 0,-30", "6. Edit 5 / 0,+60"],
        rows_vis, tile_sz=300,
    )
    out_p = out_dir / "barrage_B7_dual_frame_edit_cures_512px.png"
    sheet.save(out_p)
    return {
        "sheet": str(out_p),
        "wall_s": round(time.monotonic() - t0, 1),
        "res": edit_res,
        "apple_removal_metrics": apple_removal_metrics,
        "rows": rec_rows,
    }


def run_sheet_b8_zeroshot_768_edit_probe(
    mgr: ModelManager,
    edit_model: Any,
    *,
    steps: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Sheet B8: 768x768 Dual-Frame Scene Edit Probe (includes Twu31 inside-patch apple removal check!)."""
    t0 = time.monotonic()
    res768 = 768
    sh = 3.1
    cases = [
        (
            "1. 768px Portrait Edit (Hair | Burgundy Velvet Coat | Hold Coffee Mug)",
            "Editorial studio portrait photograph of a confident adult woman in her thirties wearing a tailored emerald green wool coat over a cream knit turtleneck, standing calmly in a warm sunlit loft studio",
            7801,
            [
                ("Edit: Keep the exact same adult person, face, pose, emerald coat, background, and lighting completely locked. Change ONLY her hair color to vibrant copper-red auburn waves. | Tags: red hair", None, 1.65),
                ("Edit: Keep the exact same adult person, face, hair, pose, background, and lighting completely locked. Change ONLY her emerald wool coat into a rich deep burgundy velvet coat. | Tags: red clothes, velvet", None, 1.65),
                ("Edit: Keep the exact same adult person, face, emerald coat, background, and lighting completely locked. Pose her holding a white ceramic coffee mug naturally in both hands with a warm smile. | Tags: holding cup, smile", None, 1.55),
            ],
        ),
        (
            "2. 768px 5D Camera Orbit (Pier Walk -> Right Profile | From Behind | Bird's-Eye)",
            "Full-body candid photograph of an adult woman wearing a camel trench coat and brown leather boots walking forward along a sunlit coastal wooden pier over turquoise ocean, crisp daylight, front view",
            7802,
            [
                ("Camera edit: <sks> right side view eye-level shot medium shot | Tags: from side, profile", _build_cam5d(90, 0, 1.0), 1.35),
                ("Camera edit: <sks> back view eye-level shot medium shot | Tags: from behind, back view", _build_cam5d(180, 0, 1.0), 1.35),
                ("Camera edit: <sks> front view high-angle shot wide shot | Tags: from above, bird's-eye view", _build_cam5d(0, 60, 1.45), 1.35),
            ],
        ),
        (
            "3. 768px Teapot & Apple (Midnight Neon | Polymer Claymation | Remove Apple)",
            "Fine-art tabletop still life photograph of an ornate antique vintage brass teapot beside a single glossy red apple on a warm sunlit oak table with soft parlor window bokeh behind",
            7803,
            [
                ("Edit: Keep the exact same brass teapot, red apple, table, and framing locked. Relight the entire scene into dark rainy midnight blue-hour neon reflections with cyan and magenta highlights. | Tags: night, neon lights", None, 1.55),
                ("Edit: Keep the exact same brass teapot, apple, table, and framing locked. Render the entire scene as a handcrafted stop-motion 3D polymer claymation miniature diorama with soft macro studio lighting and subtle clay texture. | Tags: claymation, miniature, diorama", None, 1.45),
                ("Edit: Keep the exact same brass teapot, oak table, window background, and lighting locked. Cleanly remove ONLY the red apple, reconstructing the continuous bare oak tabletop naturally. | Tags: object removal", None, 1.70),
            ],
        ),
    ]

    rows_vis: List[Tuple[str, List[Image.Image]]] = []
    rec_rows: List[Dict[str, Any]] = []
    apple_removal_metrics: Optional[Dict[str, Any]] = None
    for row_lbl, src_p, seed, edits in cases:
        src_im = _run_t2i(mgr, src_p, width=res768, height=res768, seed=seed, steps=steps, cfg=4.5, shift=sh)
        z_src = mgr.vae_encode_pil(src_im)
        preds = [src_im]
        d_l1s = []
        for ei, (e_prompt, cam5, c_img) in enumerate(edits):
            ed_im = _run_dual_frame_edit(
                mgr, edit_model, z_src, e_prompt,
                res=res768, steps=steps, cfg_text=4.2, cfg_img=c_img, flow_shift=sh,
                seed=seed + 100 + ei, camera_5d=cam5,
            )
            preds.append(ed_im)
            d_l1s.append(round(_img_l1(src_im, ed_im), 4))
            if "Remove Apple" in row_lbl and ei == 2:
                apple_removal_metrics = _compute_red_object_removal_metrics(src_im, ed_im)
        rows_vis.append((f"{row_lbl}  (dSrc L1={d_l1s})", preds))
        rec_rows.append({"row": row_lbl, "l1_vs_src": d_l1s})
        print(f"  [B8 @ 768px] {row_lbl}: dSrc={d_l1s}", flush=True)
    if apple_removal_metrics is not None:
        print(f"  [B8 768px Apple Removal Twu31] {apple_removal_metrics}", flush=True)

    sheet = _compose_grid(
        "BARRAGE B8 — 768x768 Dual-Frame Scene Edit Probe (Portrait, 5D Orbit, Neon, Claymation, Hero Removal)",
        ["1. Source 768px (z_src)", "2. 768px Edit 1", "3. 768px Edit 2", "4. 768px Edit 3"],
        rows_vis, tile_sz=360,
    )
    out_p = out_dir / "barrage_B8_zeroshot_768px_edit_probe.png"
    sheet.save(out_p)
    return {
        "sheet": str(out_p),
        "wall_s": round(time.monotonic() - t0, 1),
        "res": res768,
        "apple_removal_metrics": apple_removal_metrics,
        "rows": rec_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ckpt-spec",
        default="AbstractPhil/lucia-diffusion-chicken-run::stages/stage_768px_v11/chicken_run_apache_706m_stage_768px_v11_phema_g8.safetensors",
    )
    ap.add_argument("--res", type=int, default=768, choices=[512, 768])
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg-single", type=float, default=4.5)
    ap.add_argument("--cfg-dual", type=float, default=3.8)
    ap.add_argument("--out-dir", type=str, default="/content/barrage_out")
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--hf-repo", type=str, default="AbstractPhil/lucia-diffusion-chicken-run")
    ap.add_argument("--audit-tag", type=str, default="pre_edit_v11_barrage_768px")
    args = ap.parse_args()

    t_start = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(args.res)
    shift = resolve_flow_shift(res, res, 3.1, True)

    print(f"[BARRAGE] Loading {args.ckpt_spec} @ {res}x{res} (shift={shift}, steps={args.steps}, cfg={args.cfg_single}/{args.cfg_dual})", flush=True)
    # 48 GB A40 holds DiT + Lucia 2B + FLUX.2 VAE cleanly with low_vram=False (zero offload lag!)
    mgr = ModelManager(default_spec=args.ckpt_spec, low_vram=False, autocast_dtype="bf16")
    mgr.ensure_dit_loaded()
    edit_model = _load_dual_frame_edit_model(mgr)
    print(f"[BARRAGE] {mgr.status_markdown()} | has_edit_organ={edit_model is not None}", flush=True)

    metrics: Dict[str, Any] = {
        "ckpt_spec": args.ckpt_spec,
        "audit_tag": args.audit_tag,
        "has_edit_organ": edit_model is not None,
        "res": res,
        "steps": args.steps,
        "cfg_single": args.cfg_single,
        "cfg_dual": args.cfg_dual,
        "shift": shift,
        "sheets": {},
    }

    metrics["sheets"]["B1"] = run_sheet_b1_causal_blob_swaps(mgr, res=res, steps=args.steps, cfg=args.cfg_single, shift=shift, out_dir=out_dir)
    metrics["sheets"]["B2"] = run_sheet_b2_scenedoc_optics_feel_swaps(mgr, res=res, steps=args.steps, cfg_dual=args.cfg_dual, shift=shift, out_dir=out_dir)
    metrics["sheets"]["B3"] = run_sheet_b3_character_attribute_swaps(mgr, res=res, steps=args.steps, cfg=args.cfg_single, shift=shift, out_dir=out_dir)
    metrics["sheets"]["B4"] = run_sheet_b4_camera_3d_viewpoint_barrage(mgr, res=res, steps=args.steps, cfg=args.cfg_single, shift=shift, out_dir=out_dir)
    metrics["sheets"]["B5"] = run_sheet_b5_spatial_drag_depth_occlusion(mgr, res=res, steps=args.steps, cfg=args.cfg_single, shift=shift, out_dir=out_dir)
    metrics["sheets"]["B6"] = run_sheet_b6_looseness_counterfactual_clash(mgr, res=res, steps=args.steps, cfg=args.cfg_single, shift=shift, out_dir=out_dir)

    if edit_model is not None:
        metrics["sheets"]["B7"] = run_sheet_b7_dual_frame_edit_cures(mgr, edit_model, steps=args.steps, out_dir=out_dir, edit_res=512)
        metrics["sheets"]["B8"] = run_sheet_b8_zeroshot_768_edit_probe(mgr, edit_model, steps=args.steps, out_dir=out_dir)

    metrics["total_wall_sec"] = round(time.monotonic() - t_start, 1)
    m_path = out_dir / "barrage_metrics.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    n_sh = len(metrics["sheets"])
    print(f"\n[BARRAGE DONE] All {n_sh} sheets generated in {metrics['total_wall_sec']:.1f}s -> {out_dir}", flush=True)

    if args.upload_hf:
        tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
        from huggingface_hub import CommitOperationAdd, HfApi
        api = HfApi(token=tok or None)
        ops = [CommitOperationAdd(path_in_repo=f"audits/{args.audit_tag}/barrage_metrics.json", path_or_fileobj=str(m_path))]
        for key, rec in metrics["sheets"].items():
            sp = Path(rec["sheet"])
            ops.append(CommitOperationAdd(path_in_repo=f"audits/{args.audit_tag}/{sp.name}", path_or_fileobj=str(sp)))
        info = api.create_commit(
            repo_id=args.hf_repo,
            repo_type="model",
            operations=ops,
            commit_message=f"Upload {n_sh}-sheet scene-swap & dual-frame edit barrage ({args.audit_tag})",
        )
        print(f"[HF] Uploaded all {n_sh} barrage sheets + metrics -> {info.commit_url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
