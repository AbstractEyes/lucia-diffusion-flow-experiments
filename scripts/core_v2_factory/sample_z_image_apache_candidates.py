#!/usr/bin/env python3
"""Benchmark & Visual Audit Sampler for Pure Apache-2.0 Z-Image Anime & Cartoon Candidates (Core v2 Wave C).

Samples 4 pure Apache-2.0 Z-Image variants on a single GPU in ~3-5 minutes by loading the shared
Qwen3-4B text encoder + FLUX.1 16ch VAE once and hot-swapping transformer state dicts with strict=True:
  1. SeeSee21/Z-Anime (Base, 30 steps, CFG 4.0, shift=6.0, negative prompt) — Plain English vs Booru-First
  2. SeeSee21/Z-Anime (Distill-8-Step BF16, 8 steps, CFG 1.0, shift=3.0) — Plain English vs Booru-First
  3. easygoing0114/Z-Image_clear_anime (BF16, 12 steps, CFG 1.0, shift=6.0, beta sigmas) — Plain English vs Booru-First
  4. Tongyi-MAI/Z-Image-Turbo (BF16, 8 steps, CFG 1.0, shift=3.0) + renderartist/Saturday-Morning-Z-Image-Turbo LoRA

Outputs 4 labeled high-resolution contact sheets + `metrics.json` for direct visual inspection.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from safetensors.torch import load_file


# 6 tough Age-23+ original anime stress tests (hands, weapons, 2-person anti-fusion, high-angle full body, scenery, creature)
ANIME_STRESS_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "A1_teacup_hands",
        "label": "A1: Teacup Hands (Train)",
        "plain": (
            "Anime illustration of an adult woman with short silver hair and warm brown eyes sitting by the window "
            "of a sunlit wooden passenger train, holding a steaming ceramic teacup carefully with both hands, "
            "wearing a cozy cream knit sweater and burgundy scarf, snow-covered pine mountains outside the window, "
            "crisp cel shading, warm winter sunlight."
        ),
        "booru_plus_plain": (
            "anime style, cel shading, solo, 1woman, adult, upper body, side view, short silver hair, brown eyes, "
            "gentle smile, cream sweater, burgundy scarf, holding cup, sitting, train interior, window, snowy mountains, "
            "warm sunlight, detailed background. "
            "An adult anime woman with short silver hair sits beside a wooden train window, cradling a steaming ceramic "
            "teacup with both hands while snow-covered pine mountains pass outside in crisp morning light."
        ),
    },
    {
        "id": "A2_katana_alley",
        "label": "A2: Swordsman & Katana",
        "plain": (
            "Anime illustration of a rugged adult male swordsman in his late twenties with dark windswept hair and "
            "steady grey eyes standing on a rain-slicked cobblestone alley at dusk, gripping the wrapped hilt of a "
            "drawn steel katana cleanly across his front with both hands, wearing a dark navy traveling coat and scarf, "
            "warm glowing paper lanterns reflecting in puddles, dramatic cinematic lighting."
        ),
        "booru_plus_plain": (
            "anime style, cel shading, solo, 1man, adult, cowboy shot, three-quarter view, messy black hair, grey eyes, "
            "serious expression, navy coat, scarf, holding katana, standing, rain, wet cobblestone alley, glowing lanterns, "
            "dusk, reflections, detailed background. "
            "A rugged adult anime swordsman in a dark navy coat stands in a rain-slicked lantern alley at dusk, "
            "cleanly gripping the hilt of a drawn steel katana with both hands."
        ),
    },
    {
        "id": "A3_two_adults_cafe",
        "label": "A3: 2 Adults Cafe (No-Fuse)",
        "plain": (
            "Anime illustration of two distinct adult friends seated across from each other at a small round wooden "
            "outdoor cafe table in a lively European plaza: on the left an older bearded chef in a striped apron "
            "gesturing cheerfully, on the right an adult woman botanist with braided auburn hair in an olive jacket "
            "smiling over two espresso cups and croissants, clear separation between both figures, bright afternoon light."
        ),
        "booru_plus_plain": (
            "anime style, cel shading, 2people, adults, 1man, 1woman, medium wide shot, seated across table, "
            "bearded older man, striped apron, auburn braid, olive jacket, smiling, coffee cups, croissants, "
            "outdoor cafe, cobblestone plaza, sunny afternoon, detailed background. "
            "Two clearly separated adult friends sit across from each other at a round wooden cafe table: a cheerful "
            "bearded chef in a striped apron on the left and an auburn-haired botanist in an olive jacket on the right."
        ),
    },
    {
        "id": "A4_high_angle_courier",
        "label": "A4: From-Above Full Body",
        "plain": (
            "High-angle anime illustration looking down from above at an adult female courier standing beside her "
            "vintage teal bicycle on a wide stone footbridge covered in golden autumn maple leaves, wearing a cropped "
            "tan canvas jacket, dark trousers, sturdy leather boots, and a messenger satchel, full body visible with "
            "both boots planted firmly on the flagstones, clear sparkling river below."
        ),
        "booru_plus_plain": (
            "anime style, cel shading, solo, 1woman, adult, full body, from above, high angle, looking up, "
            "ponytail, tan jacket, dark trousers, leather boots, messenger bag, standing beside bicycle, "
            "stone bridge, autumn maple leaves, river below, sunlight, detailed background. "
            "High-angle view looking down at an adult anime courier in a tan jacket and leather boots standing "
            "beside her teal bicycle on an autumn leaf-strewn stone bridge over a clear river."
        ),
    },
    {
        "id": "A5_tram_scenery",
        "label": "A5: Coastal Tram (No Humans)",
        "plain": (
            "Wide anime background illustration with no people: a classic cream-and-green hillside tram crossing an "
            "arched iron railway bridge above a terraced seaside town at golden sunset, warm glowing apartment windows, "
            "power lines against towering apricot cumulus clouds, shimmering ocean bay in the distance, crisp cel art."
        ),
        "booru_plus_plain": (
            "anime style, cel shading, no humans, wide shot, scenery, vintage tram, iron bridge, coastal town, "
            "hillside houses, ocean bay, golden sunset, dramatic cumulus clouds, utility poles, warm light, "
            "detailed background. "
            "Wide anime landscape of a cream-and-green tram crossing an arched iron bridge above a terraced seaside "
            "town and shimmering ocean bay under towering golden sunset clouds."
        ),
    },
    {
        "id": "A6_alchemist_fox",
        "label": "A6: Alchemist & Mountain Fox",
        "plain": (
            "Anime illustration of an adult woman apothecary with wavy chestnut hair and round brass spectacles, "
            "wearing a sage-green linen shirt and brown leather workshop apron, gently stroking the head of a fluffy "
            "orange mountain fox perched on a wooden counter lined with glass herb jars and dried lavender bundles, "
            "warm sunlit cottage workshop interior."
        ),
        "booru_plus_plain": (
            "anime style, cel shading, solo, 1woman, adult, animal companion, medium shot, wavy brown hair, "
            "round glasses, warm smile, sage shirt, leather apron, petting orange fox, wooden counter, "
            "apothecary shop, glass bottles, dried herbs, warm sunlight, detailed background. "
            "An adult anime apothecary in round brass glasses and a leather apron gently pets a fluffy orange "
            "mountain fox sitting on a sunlit wooden counter crowded with glass herb jars."
        ),
    },
]

ANIME_NEG_PROMPT = (
    "extra limbs, three legs, extra fingers, fused fingers, mutated hands, bad anatomy, fused bodies, "
    "character sheet, multiple views, turnaround, plain grey background, white background, watermark, "
    "signature, text, speech bubble, blurry, low quality, photorealistic, 3d render"
)

# 6 Western 2D Cartoon prompts for Tongyi-MAI/Z-Image-Turbo + Saturday-Morning LoRA
CARTOON_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "C1_pet_bus",
        "label": "C1: Pet Bus Critters",
        "prompt": (
            "saturd4ym0rning Classic 2D Saturday morning cartoon illustration of a cheerful golden retriever wearing "
            "a bus driver cap steering a bright yellow school bus packed with smiling tabby cats, a corgi, and a "
            "cockatiel peering out the windows along a sunny tree-lined avenue, bold clean ink outlines, vibrant flat colors."
        ),
    },
    {
        "id": "C2_bear_bakery",
        "label": "C2: Grizzly Baker",
        "prompt": (
            "saturd4ym0rning Classic 2D Saturday morning cartoon illustration of a friendly giant brown bear wearing "
            "a tall white chef hat and blue apron proudly holding a tray of frosted cinnamon rolls inside a cozy "
            "neighborhood bakery, crisp clean black outlines, expressive cartoon face, bright cel colors."
        ),
    },
    {
        "id": "C3_mechanic_garage",
        "label": "C3: Retro Mechanic",
        "prompt": (
            "saturd4ym0rning Classic 2D Saturday morning cartoon illustration of an upbeat older woman mechanic with "
            "silver hair in a red bandana and teal overalls holding a wrench beside a vintage turquoise pickup truck "
            "in a sunny roadside garage, clean hand-drawn outlines, vivid flat cel shading."
        ),
    },
    {
        "id": "C4_raccoon_sailor",
        "label": "C4: Raccoon Captain",
        "prompt": (
            "saturd4ym0rning Classic 2D Saturday morning cartoon illustration of a mischievous raccoon captain in a "
            "striped sailor shirt and captain hat looking through a brass spyglass from the bow of a small red wooden "
            "tugboat bouncing over bright blue ocean waves, bold ink outlines, vibrant retro animation colors."
        ),
    },
    {
        "id": "C5_owl_library",
        "label": "C5: Owl Librarian",
        "prompt": (
            "saturd4ym0rning Classic 2D Saturday morning cartoon illustration of a wise plump barn owl wearing big "
            "round spectacles and a green bow tie sorting tall stacks of colorful hardcover books at a wooden library "
            "desk with a warm desk lamp, crisp cartoon lineart, charming retro TV animation style."
        ),
    },
    {
        "id": "C6_fox_detective",
        "label": "C6: Fox Detective",
        "prompt": (
            "saturd4ym0rning Classic 2D Saturday morning cartoon illustration of a clever red fox detective wearing "
            "a tan trench coat and fedora inspecting glowing footprints on a rainy cobblestone street corner under "
            "a warm streetlamp with a magnifying glass, crisp outlines, vibrant 2D cartoon color palette."
        ),
    },
]


def convert_comfy_zimage_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert ComfyUI/Lumina-Next single-file Z-Image transformer keys (453) -> Diffusers ZImageTransformer2DModel (521)."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k[len("model.diffusion_model.") :] if k.startswith("model.diffusion_model.") else k
        if nk.startswith("x_embedder."):
            nk = "all_x_embedder.2-1." + nk[len("x_embedder.") :]
        elif nk.startswith("final_layer."):
            nk = "all_final_layer.2-1." + nk[len("final_layer.") :]
        nk = nk.replace(".attention.q_norm.", ".attention.norm_q.")
        nk = nk.replace(".attention.k_norm.", ".attention.norm_k.")
        nk = nk.replace(".attention.out.", ".attention.to_out.0.")
        if nk.endswith(".attention.qkv.weight"):
            pfx = nk[: -len("qkv.weight")]
            q, kk, vv = torch.chunk(v, 3, dim=0)
            out[pfx + "to_q.weight"] = q.contiguous()
            out[pfx + "to_k.weight"] = kk.contiguous()
            out[pfx + "to_v.weight"] = vv.contiguous()
        else:
            out[nk] = v
    return out


def set_scheduler(pipe: ZImagePipeline, *, shift: float, use_beta_sigmas: bool = False) -> None:
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=float(shift),
        use_dynamic_shifting=False,
        use_beta_sigmas=bool(use_beta_sigmas),
    )


def swap_comfy_transformer(pipe: ZImagePipeline, repo_id: str, filename: str, device: torch.device) -> float:
    t0 = time.monotonic()
    local_p = hf_hub_download(repo_id, filename, repo_type="model")
    raw_sd = load_file(local_p, device="cpu")
    diff_sd = convert_comfy_zimage_state_dict(raw_sd)
    del raw_sd
    missing, unexpected = pipe.transformer.load_state_dict(diff_sd, strict=True)
    del diff_sd
    assert not missing and not unexpected, f"Key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()
    return time.monotonic() - t0


def render_sheet(
    title: str,
    rows_spec: List[Tuple[str, List[Tuple[str, Image.Image]]]],
    out_path: Path,
    tile_sz: int = 384,
    hf_upload: Optional[Tuple[str, str]] = None,
) -> None:
    n_rows = len(rows_spec)
    n_cols = max(len(r[1]) for r in rows_spec)
    pad, hdr_h, row_hdr_h, cap_h = 10, 48, 28, 22
    W = pad + n_cols * (tile_sz + pad)
    H = hdr_h + n_rows * (row_hdr_h + tile_sz + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 14), title, fill=(240, 245, 255))

    y = hdr_h
    for r_label, tiles in rows_spec:
        draw.rectangle([pad, y, W - pad, y + row_hdr_h - 4], fill=(34, 38, 48))
        draw.text((pad + 8, y + 5), r_label, fill=(130, 210, 255))
        y += row_hdr_h
        for ci, (lbl, im) in enumerate(tiles):
            x = pad + ci * (tile_sz + pad)
            canvas.paste(im.resize((tile_sz, tile_sz), Image.LANCZOS), (x, y))
            draw.text((x + 2, y + tile_sz + 3), lbl[:48], fill=(205, 212, 224))
        y += tile_sz + cap_h + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    print(f"[SHEET] Saved {out_path} ({W}x{H})", flush=True)
    if hf_upload:
        repo_id, prefix = hf_upload
        tok = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or None
        if tok:
            from huggingface_hub import HfApi
            HfApi(token=tok).upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=f"{prefix.rstrip('/')}/{out_path.name}",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Z-Image Apache-2.0 audit sheet: {out_path.name}",
            )
            print(f"[HF] Uploaded {out_path.name} -> {repo_id}::{prefix}/{out_path.name}", flush=True)


def run_arm_ab(
    pipe: ZImagePipeline,
    arm_name: str,
    *,
    steps: int,
    cfg: float,
    neg_prompt: Optional[str],
    seed_base: int = 202612,
    size: int = 1024,
) -> Tuple[List[Tuple[str, Image.Image]], List[Tuple[str, Image.Image]], Dict[str, Any]]:
    plain_tiles: List[Tuple[str, Image.Image]] = []
    booru_tiles: List[Tuple[str, Image.Image]] = []
    times: List[float] = []

    for mode, key, dst in (("plain", "plain", plain_tiles), ("booru+plain", "booru_plus_plain", booru_tiles)):
        for i, spec in enumerate(ANIME_STRESS_PROMPTS):
            seed = seed_base + i * 17
            gen = torch.Generator(device="cuda").manual_seed(seed)
            t0 = time.monotonic()
            kw: Dict[str, Any] = dict(
                prompt=spec[key],
                height=size,
                width=size,
                num_inference_steps=steps,
                guidance_scale=cfg,
                generator=gen,
            )
            if neg_prompt and cfg > 1.0:
                kw["negative_prompt"] = neg_prompt
                kw["cfg_normalization"] = False
            with torch.inference_mode():
                im = pipe(**kw).images[0].convert("RGB")
            dt = time.monotonic() - t0
            times.append(dt)
            dst.append((f"{spec['label']} ({dt:.2f}s)", im))
            print(f"  [{arm_name} | {mode:11s}] {spec['id']} seed={seed} -> {dt:.2f}s", flush=True)

    return plain_tiles, booru_tiles, {
        "steps": steps,
        "cfg": cfg,
        "mean_sec_per_img": round(sum(times) / max(1, len(times)), 3),
        "total_sec": round(sum(times), 2),
        "n_images": len(times),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="/tmp/z_image_apache_audit")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed-base", type=int, default=202612)
    ap.add_argument("--base-steps", type=int, default=22)
    ap.add_argument("--hf-upload-repo", default="AbstractPhil/qwen-image-edit-extractions-prep")
    ap.add_argument("--hf-upload-prefix", default="audits/z_image_apache_v1")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_up = (args.hf_upload_repo, args.hf_upload_prefix) if args.hf_upload_repo else None
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Z-IMAGE APACHE AUDIT] GPU={gpu_name} | size={args.size}x{args.size}", flush=True)

    metrics: Dict[str, Any] = {"gpu": gpu_name, "size": args.size, "arms": {}}

    # ---- Load shared Tongyi-MAI/Z-Image-Turbo base ONCE (Qwen3-4B text encoder + FLUX.1 16ch VAE) ----
    t_init = time.monotonic()
    print("\n[INIT] Loading shared Tongyi-MAI/Z-Image-Turbo pipeline (bf16)...", flush=True)
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    init_sec = time.monotonic() - t_init
    print(f"  Loaded Tongyi-MAI/Z-Image-Turbo in {init_sec:.1f}s", flush=True)

    # ---- ARM 4 (Run First while Z-Image-Turbo transformer is live!): Saturday-Morning Cartoon LoRA ----
    print("\n[ARM 1/4 RUN -> CARTOON] Loading renderartist/Saturday-Morning-Z-Image-Turbo LoRA (8 NFEs, CFG 0.0, shift 3.0)...", flush=True)
    t4 = time.monotonic()
    set_scheduler(pipe, shift=3.0, use_beta_sigmas=False)
    pipe.load_lora_weights(
        "renderartist/Saturday-Morning-Z-Image-Turbo",
        weight_name="Saturday_Morning_Z_Image_Turbo_v1_renderartist_1500.safetensors",
    )
    load4 = time.monotonic() - t4

    cart_tiles: List[Tuple[str, Image.Image]] = []
    c_times: List[float] = []
    for i, spec in enumerate(CARTOON_PROMPTS):
        seed = args.seed_base + 500 + i * 17
        gen = torch.Generator(device="cuda").manual_seed(seed)
        t0 = time.monotonic()
        with torch.inference_mode():
            im = pipe(
                prompt=spec["prompt"],
                height=args.size,
                width=args.size,
                num_inference_steps=9,
                guidance_scale=0.0,
                generator=gen,
            ).images[0].convert("RGB")
        dt = time.monotonic() - t0
        c_times.append(dt)
        cart_tiles.append((f"{spec['label']} ({dt:.2f}s)", im))
        print(f"  [Z-Turbo+SatMorning] {spec['id']} seed={seed} -> {dt:.2f}s", flush=True)

    m4 = {
        "steps": 9,
        "cfg": 0.0,
        "mean_sec_per_img": round(sum(c_times) / max(1, len(c_times)), 3),
        "total_sec": round(sum(c_times), 2),
        "n_images": len(c_times),
        "load_sec": round(init_sec + load4, 2),
    }
    metrics["arms"]["z_turbo_saturday_morning_cartoon"] = m4
    pipe.unload_lora_weights()
    gc.collect()
    torch.cuda.empty_cache()

    # ---- ARM 2 (Fastest Anime First!): SeeSee21/Z-Anime Distill-8-Step (BF16, 8 NFEs, CFG 0.0, shift=3.0) ----
    print("\n[ARM 2/4 RUN -> Z-ANIME 8-STEP] Hot-swapping transformer -> SeeSee21/Z-Anime Distill-8-Step BF16...", flush=True)
    load2 = swap_comfy_transformer(pipe, "SeeSee21/Z-Anime", "diffusion_models/z-anime-distill-8step-bf16.safetensors", device)
    set_scheduler(pipe, shift=3.0, use_beta_sigmas=True)
    print(f"  Swapped in {load2:.1f}s (521/521 strict match)", flush=True)

    d8_plain, d8_booru, m2 = run_arm_ab(
        pipe, "Z-Anime-8Step", steps=9, cfg=0.0, neg_prompt=None, seed_base=args.seed_base, size=args.size
    )
    m2["load_sec"] = round(load2, 2)
    metrics["arms"]["seesee21_z_anime_distill8"] = m2
    render_sheet(
        f"ARM 2: SeeSee21/Z-Anime DISTILL-8-STEP (Apache-2.0 | 8 NFEs, CFG 0.0, shift 3.0 | {m2['mean_sec_per_img']:.2f}s/img on {gpu_name})",
        [
            ("Row 1 — Plain English Prompt Only", d8_plain),
            ("Row 2 — Booru-First + Plain-English-Second Prompt (Same Seeds)", d8_booru),
        ],
        out_dir / "z_audit_sheet2_z_anime_8step_ab.png",
        hf_upload=hf_up,
    )

    # ---- ARM 3: easygoing0114/Z-Image_clear_anime (BF16, 12 NFEs, CFG 0.0, shift=6.0, beta sigmas) ----
    print("\n[ARM 3/4 RUN -> Z-CLEAR-ANIME] Hot-swapping transformer -> easygoing0114/Z-Image_clear_anime BF16...", flush=True)
    load3 = swap_comfy_transformer(pipe, "easygoing0114/Z-Image_clear_anime", "Z-Image_clear_anime_BF16.safetensors", device)
    set_scheduler(pipe, shift=6.0, use_beta_sigmas=True)
    print(f"  Swapped in {load3:.1f}s (521/521 strict match)", flush=True)

    clr_plain, clr_booru, m3 = run_arm_ab(
        pipe, "Z-Clear-Anime", steps=13, cfg=0.0, neg_prompt=None, seed_base=args.seed_base, size=args.size
    )
    m3["load_sec"] = round(load3, 2)
    metrics["arms"]["easygoing_z_image_clear_anime"] = m3
    render_sheet(
        f"ARM 3: easygoing0114/Z-Image_clear_anime (Apache-2.0 | 12 NFEs, CFG 0.0, shift 6.0, beta | {m3['mean_sec_per_img']:.2f}s/img on {gpu_name})",
        [
            ("Row 1 — Plain English Prompt Only", clr_plain),
            ("Row 2 — Booru-First + Plain-English-Second Prompt (Same Seeds)", clr_booru),
        ],
        out_dir / "z_audit_sheet3_clear_anime_ab.png",
        hf_upload=hf_up,
    )

    # ---- ARM 1 (Last): SeeSee21/Z-Anime Base (BF16, 22 steps, CFG 4.0, shift=6.0, negative prompt) ----
    print(f"\n[ARM 4/4 RUN -> Z-ANIME BASE] Hot-swapping transformer -> SeeSee21/Z-Anime Base BF16 ({args.base_steps} steps)...", flush=True)
    load1 = swap_comfy_transformer(pipe, "SeeSee21/Z-Anime", "diffusion_models/z-anime-base-bf16.safetensors", device)
    set_scheduler(pipe, shift=6.0, use_beta_sigmas=True)
    print(f"  Swapped in {load1:.1f}s (521/521 strict match)", flush=True)

    base_plain, base_booru, m1 = run_arm_ab(
        pipe, "Z-Anime-Base", steps=args.base_steps, cfg=4.0, neg_prompt=ANIME_NEG_PROMPT, seed_base=args.seed_base, size=args.size
    )
    m1["load_sec"] = round(load1, 2)
    metrics["arms"]["seesee21_z_anime_base"] = m1
    render_sheet(
        f"ARM 1: SeeSee21/Z-Anime BASE (Apache-2.0 | {args.base_steps} steps, CFG 4.0, shift 6.0, neg prompt | {m1['mean_sec_per_img']:.2f}s/img on {gpu_name})",
        [
            ("Row 1 — Plain English Prompt Only", base_plain),
            ("Row 2 — Booru-First + Plain-English-Second Prompt (Same Seeds)", base_booru),
        ],
        out_dir / "z_audit_sheet1_z_anime_base_ab.png",
        hf_upload=hf_up,
    )

    # ---- SHEET 4: 4-Way Master Comparison (Booru-First Anime x 3 + Saturday Morning Cartoon x 1) ----
    render_sheet(
        f"MASTER 4-WAY APACHE-2.0 Z-IMAGE COMPARISON (1024x1024 on {gpu_name})",
        [
            (f"Row 1 — SeeSee21/Z-Anime Base ({args.base_steps}s, CFG 4.0, Booru+Eng | {m1['mean_sec_per_img']:.2f}s/img)", base_booru),
            (f"Row 2 — SeeSee21/Z-Anime Distill-8 (8 NFEs, CFG 0.0, Booru+Eng | {m2['mean_sec_per_img']:.2f}s/img)", d8_booru),
            (f"Row 3 — easygoing0114/Z-Image_clear_anime (12 NFEs, CFG 0.0, Booru+Eng | {m3['mean_sec_per_img']:.2f}s/img)", clr_booru),
            (f"Row 4 — Tongyi-MAI/Z-Image-Turbo + Saturday-Morning LoRA (8 NFEs, CFG 0.0 | {m4['mean_sec_per_img']:.2f}s/img)", cart_tiles),
        ],
        out_dir / "z_audit_sheet4_master_4way.png",
        tile_sz=340,
        hf_upload=hf_up,
    )

    m_path = out_dir / "z_audit_metrics.json"
    m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if hf_up:
        tok = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or None
        if tok:
            from huggingface_hub import HfApi
            HfApi(token=tok).upload_file(
                path_or_fileobj=str(m_path),
                path_in_repo=f"{hf_up[1].rstrip('/')}/{m_path.name}",
                repo_id=hf_up[0],
                repo_type="dataset",
                commit_message="Z-Image Apache-2.0 audit metrics",
            )
    print("\n=== Z-IMAGE APACHE AUDIT COMPLETE ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
