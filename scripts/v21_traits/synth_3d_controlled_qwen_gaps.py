#!/usr/bin/env python3
"""3D-Controlled Qwen Weakspot Gap-Filler Worker (100% Apache-2.0).

Consumes the deficit ledger from `mine_cc0_skeleton_buckets.py` (`bucket_deficits`),
renders parametric 3D articulated humanoid rigs (`articulated_3d_pose_rig.py`), and
synthesizes clean adult anime & photo characters locked to those exact 3D poses and
camera angles via `Qwen/Qwen-Image-Edit-2511` (`Apache-2.0`) — with bandaids, finger wraps,
extra fingers, and plastic mannequin artifacts hard-banned in negatives.

Saves synchronized Div A solid-backdrop WebPs, 3D mannequin depth/mask references, and exact
17-joint 3D/2D ground-truth metadata ready for:
  1. Fast human pre-composite squash audit,
  2. `ZhengPeng7/BiRefNet_HR` (`MIT`) Division B open-floor background compositing, and
  3. Direct `3D_ON` / SceneDoc geometric supervision.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from articulated_3d_pose_rig import (  # noqa: E402
    QWEN_3D_CLEAN_NEGATIVE,
    PoseRigParams,
    plan_weakspot_gap_jobs,
    render_pose_rig,
)


ADULT_PERSONAS: Tuple[Tuple[str, str], ...] = (
    ("east_asian_f_01", "26-year-old East Asian woman with shoulder-length black hair, wearing a fitted cream knit cardigan, navy pleated trousers, and clean white sneakers"),
    ("caucasian_f_01", "27-year-old fair-skinned Caucasian woman with auburn wavy hair in a ponytail, wearing an olive utility jacket, fitted dark jeans, and brown leather boots"),
    ("black_f_01", "28-year-old Black woman with deep dark brown skin and neat braided hair, wearing a terracotta linen overshirt, beige wide-leg pants, and tan loafers"),
    ("hispanic_f_01", "25-year-old Latina woman with warm olive skin and dark wavy hair, wearing a mustard cropped sweatshirt, charcoal joggers, and athletic sneakers"),
    ("south_asian_f_01", "29-year-old South Asian woman with warm brown skin and long dark braid, wearing a teal tailored tunic top, slim cream trousers, and flat sandals"),
    ("east_asian_m_01", "28-year-old East Asian man with short messy dark hair, wearing a slate bomber jacket over a white tee, black straight jeans, and grey running shoes"),
    ("caucasian_m_01", "30-year-old fair-skinned Caucasian man with short light-brown hair and light stubble, wearing a forest-green flannel shirt, khaki chinos, and suede sneakers"),
    ("black_m_01", "29-year-old Black man with deep brown skin and short fade haircut, wearing a crisp cobalt hoodie, charcoal cargo trousers, and clean trainers"),
    ("hispanic_m_01", "27-year-old Latino man with tan skin and curly dark hair, wearing a burgundy henley long-sleeve shirt, dark denim jeans, and canvas shoes"),
    ("mideast_m_01", "31-year-old Middle Eastern man with olive skin and short trimmed beard, wearing a sand-colored collared overshirt, navy tailored trousers, and leather sneakers"),
    ("caucasian_f_02", "34-year-old fair-skinned blonde Caucasian woman with sleek bob hair, wearing a navy turtleneck sweater, tan corduroy trousers, and white leather sneakers"),
    ("black_f_02", "32-year-old Black woman with rich dark skin and natural curly afro hair, wearing a sage-green denim jacket over a white tee, black slim trousers, and ankle boots"),
    ("east_asian_f_02", "24-year-old East Asian woman with twin low braids and round glasses, wearing a rust knit vest over a crisp white shirt, charcoal skirt, and loafers"),
    ("mideast_f_01", "28-year-old Middle Eastern woman with warm olive skin and dark wavy hair, wearing a plum tailored blazer over a cream blouse, slim black pants, and flats"),
    ("south_asian_m_01", "33-year-old South Asian man with medium brown skin, neat beard and glasses, wearing a light-blue oxford shirt, dark brown chinos, and casual oxfords"),
    ("caucasian_m_02", "54-year-old fair-skinned silver-haired Caucasian man with warm expression, wearing a charcoal zip-up cardigan over a grey tee, dark indigo jeans, and brown boots"),
    ("black_m_02", "42-year-old Black man with deep brown skin and clean shaved head, wearing an oatmeal crewneck sweatshirt, olive chino trousers, and crisp white trainers"),
    ("hispanic_f_02", "31-year-old Latina woman with tan skin and high bun hairstyle, wearing a coral athletic zip jacket, black running leggings, and lightweight sport shoes"),
    ("east_asian_m_02", "36-year-old East Asian man with short parted black hair, wearing a camel trench-style overshirt, charcoal tailored trousers, and black derby shoes"),
    ("caucasian_f_03", "58-year-old fair-skinned Caucasian woman with shoulder-length silver-grey hair, wearing a soft lavender knit sweater, navy straight trousers, and comfy flats"),
    ("se_asian_f_01", "26-year-old Southeast Asian woman with warm tan skin and straight dark hair, wearing a sky-blue button-down shirt, white relaxed jeans, and canvas sneakers"),
    ("se_asian_m_01", "27-year-old Southeast Asian man with warm brown skin and textured short hair, wearing a burnt-orange polo shirt, dark slate shorts or chinos, and sneakers"),
    ("hispanic_m_02", "38-year-old Latino man with olive skin and neat mustache, wearing a denim work jacket over a cream henley, black jeans, and sturdy leather boots"),
    ("south_asian_f_02", "24-year-old South Asian woman with deep warm brown skin and curly dark hair, wearing a soft ochre sweater, dark denim trousers, and neutral trainers"),
)

BUCKET_SUPPORT_PHRASE: Dict[str, str] = {
    "leg_seated_chair_action": "seated naturally on a simple minimalist wooden bench or stool",
    "leg_reclining_lying": "reclining naturally on a simple clean padded studio mat",
    "leg_seated_floor_or_cross": "seated cross-legged comfortably on the clean studio floor",
    "leg_kneeling_lunge": "kneeling cleanly on one knee on the studio floor",
    "leg_crouch_squat": "crouching cleanly with feet planted on the studio floor",
}

PASTEL_BACKDROPS: Tuple[Tuple[str, str, Tuple[int, int, int]], ...] = (
    ("sky_blue", "soft pale sky-blue solid studio backdrop", (220, 234, 247)),
    ("warm_cream", "soft warm cream solid studio backdrop", (245, 239, 228)),
    ("mint_sage", "soft pale sage-mint solid studio backdrop", (224, 240, 232)),
    ("soft_lavender", "soft pale lavender-grey solid studio backdrop", (234, 230, 244)),
    ("light_peach", "soft pale peach-beige solid studio backdrop", (247, 233, 224)),
)

STYLE_PREFIXES: Dict[str, str] = {
    "anime": "High-resolution modern Japanese anime key-visual cel illustration, clean delicate anime linework, vibrant natural cel shading, expressive anime face",
    "photo": "Sharp natural studio daylight candid full-body photograph, crisp 85mm lens focus, natural human skin texture and fabric folds",
}


def _params_from_dict(d: Dict[str, Any]) -> PoseRigParams:
    return PoseRigParams(
        pelvis_pitch=float(d["pelvis_pitch"]),
        pelvis_yaw=float(d["pelvis_yaw"]),
        pelvis_roll=float(d["pelvis_roll"]),
        spine_pitch=float(d["spine_pitch"]),
        spine_yaw=float(d["spine_yaw"]),
        spine_roll=float(d["spine_roll"]),
        head_pitch=float(d["head_pitch"]),
        head_yaw=float(d["head_yaw"]),
        l_sh=tuple(float(x) for x in d["l_sh"]),
        l_el_bend=float(d["l_el_bend"]),
        r_sh=tuple(float(x) for x in d["r_sh"]),
        r_el_bend=float(d["r_el_bend"]),
        l_hip=tuple(float(x) for x in d["l_hip"]),
        l_knee_bend=float(d["l_knee_bend"]),
        r_hip=tuple(float(x) for x in d["r_hip"]),
        r_knee_bend=float(d["r_knee_bend"]),
        cam_azim_deg=float(d["cam_azim_deg"]),
        cam_elev_deg=float(d["cam_elev_deg"]),
        cam_roll_deg=float(d["cam_roll_deg"]),
        cam_dist_m=float(d["cam_dist_m"]),
        cam_fov_deg=float(d["cam_fov_deg"]),
    )


def _save_atomic_webp(im: Image.Image, dst: Path, quality: int = 92) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    im.save(tmp, format="WEBP", quality=quality)
    os.replace(tmp, dst)


def _load_qwen_edit_pipeline(model_id: str, *, lightning_8step: bool = False):
    import math
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

    if lightning_8step:
        from huggingface_hub import hf_hub_download
        lora_p = hf_hub_download(
            "lightx2v/Qwen-Image-Edit-2511-Lightning",
            filename="Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
        )
        sched = FlowMatchEulerDiscreteScheduler.from_config({
            "base_image_seq_len": 256,
            "base_shift": math.log(3),
            "invert_sigmas": False,
            "max_image_seq_len": 8192,
            "max_shift": math.log(3),
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,
            "stochastic_sampling": False,
            "time_shift_type": "exponential",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        })
        pipe = QwenImageEditPlusPipeline.from_pretrained(model_id, scheduler=sched, torch_dtype=torch.bfloat16)
        pipe.load_lora_weights(lora_p)
        pipe.fuse_lora()
        pipe = pipe.to("cuda")
    else:
        pipe = QwenImageEditPlusPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def run_qwen_edit_3d_synthesis(
    jobs: List[Dict[str, Any]],
    out_root: Path,
    *,
    model_id: str = "Qwen/Qwen-Image-Edit-2511",
    width: int = 1024,
    height: int = 1024,
    steps: int = 28,
    true_cfg_scale: float = 4.0,
    lightning_8step: bool = False,
    rank: int = 0,
    world: int = 1,
) -> None:
    import torch

    divA_dir = out_root / "divA_3d_controlled"
    rig_dir = out_root / "rig_refs"
    meta_dir = out_root / "meta_3d"
    for d in (divA_dir, rig_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    eff_steps = 8 if lightning_8step else int(steps)
    eff_cfg = 1.0 if lightning_8step else float(true_cfg_scale)
    my_jobs = [j for i, j in enumerate(jobs) if i % world == rank]
    print(f"[3D-QWEN r{rank}/{world}] Loading {model_id} (lightning_8step={lightning_8step}, steps={eff_steps}, cfg={eff_cfg}) for {len(my_jobs)} weakspot jobs...", flush=True)
    t0 = time.monotonic()
    pipe = _load_qwen_edit_pipeline(model_id, lightning_8step=lightning_8step)
    print(f"  [3D-QWEN r{rank}] loaded in {time.monotonic()-t0:.1f}s", flush=True)

    for idx, j in enumerate(my_jobs):
        jid = j["job_id"]
        dst_img = divA_dir / f"{jid}.webp"
        dst_meta = meta_dir / f"{jid}.json"
        if dst_img.is_file() and dst_img.stat().st_size > 1024 and dst_meta.is_file():
            continue

        persona_id, persona_desc = ADULT_PERSONAS[j["seed"] % len(ADULT_PERSONAS)]
        bg_id, bg_desc, bg_rgb = PASTEL_BACKDROPS[(j["seed"] // 7) % len(PASTEL_BACKDROPS)]
        rig_p = _params_from_dict(j["rig_params"])
        rig = render_pose_rig(rig_p, width=width, height=height, bg_rgb=bg_rgb)

        style_pref = STYLE_PREFIXES.get(j["style"], STYLE_PREFIXES["anime"])
        support_phrase = BUCKET_SUPPORT_PHRASE.get(j["bucket"], "posed cleanly")
        prompt = (
            f"Replace the grey articulated 3D pose mannequin completely with a fully clothed real human character "
            f"matching the exact body pose, arm positions, leg stance, torso angle, and camera viewpoint: "
            f"{style_pref} of a {persona_desc}, {j['pose_desc']}, "
            f"{support_phrase} against a uniform {bg_desc}, exact five bare natural fingers per hand with no bandages or wraps, "
            f"clean anatomical limbs, zero mannequin seams."
        )

        g = torch.Generator("cuda").manual_seed(int(j["seed"]))
        call_kwargs = dict(
            image=[rig["mannequin_rgb"]],
            prompt=prompt,
            num_inference_steps=eff_steps,
            true_cfg_scale=eff_cfg,
            width=width,
            height=height,
            generator=g,
        )
        if not lightning_8step:
            call_kwargs["negative_prompt"] = j.get("negative_prompt") or QWEN_3D_CLEAN_NEGATIVE
        with torch.inference_mode():
            im_out = pipe(**call_kwargs).images[0]

        _save_atomic_webp(im_out, dst_img, quality=92)
        _save_atomic_webp(rig["mannequin_rgb"], rig_dir / f"{jid}_mannequin.webp", quality=85)
        _save_atomic_webp(rig["depth_rgb"], rig_dir / f"{jid}_depth.webp", quality=88)
        dst_meta.write_text(json.dumps({
            "job_id": jid,
            "bucket": j["bucket"],
            "style": j["style"],
            "persona_id": persona_id,
            "backdrop_id": bg_id,
            "bg_rgb": list(bg_rgb),
            "prompt": prompt,
            "seed": j["seed"],
            "lightning_8step": bool(lightning_8step),
            "camera": rig["camera"],
            "joints_3d": rig["joints_3d"],
            "joints_2d": rig["joints_2d"],
        }, indent=2), encoding="utf-8")

        if (idx + 1) % 8 == 0 or (idx + 1) == len(my_jobs):
            el = time.monotonic() - t0
            print(f"  [3D-QWEN r{rank}] {idx+1}/{len(my_jobs)} ({el:.0f}s, {el/max(1,idx+1):.2f}s/img)", flush=True)


def build_pilot_18_paired_jobs(seed: int = 20261230) -> List[Dict[str, Any]]:
    """Build 36 paired jobs (1 shared 3D mannequin per bucket x [anime, photo]) across all 18 buckets."""
    import hashlib
    from articulated_3d_pose_rig import SKELETON_BUCKET_WEIGHTS, sample_rig_for_bucket

    rng = np.random.default_rng(seed)
    jobs: List[Dict[str, Any]] = []
    for b_idx, bname in enumerate(SKELETON_BUCKET_WEIGHTS.keys()):
        rig_p, pose_desc = sample_rig_for_bucket(bname, rng)
        rig_dict = {
            "pelvis_pitch": round(rig_p.pelvis_pitch, 2),
            "pelvis_yaw": round(rig_p.pelvis_yaw, 2),
            "pelvis_roll": round(rig_p.pelvis_roll, 2),
            "spine_pitch": round(rig_p.spine_pitch, 2),
            "spine_yaw": round(rig_p.spine_yaw, 2),
            "spine_roll": round(rig_p.spine_roll, 2),
            "head_pitch": round(rig_p.head_pitch, 2),
            "head_yaw": round(rig_p.head_yaw, 2),
            "l_sh": [round(x, 2) for x in rig_p.l_sh],
            "l_el_bend": round(rig_p.l_el_bend, 2),
            "r_sh": [round(x, 2) for x in rig_p.r_sh],
            "r_el_bend": round(rig_p.r_el_bend, 2),
            "l_hip": [round(x, 2) for x in rig_p.l_hip],
            "l_knee_bend": round(rig_p.l_knee_bend, 2),
            "r_hip": [round(x, 2) for x in rig_p.r_hip],
            "r_knee_bend": round(rig_p.r_knee_bend, 2),
            "cam_azim_deg": round(rig_p.cam_azim_deg, 2),
            "cam_elev_deg": round(rig_p.cam_elev_deg, 2),
            "cam_roll_deg": round(rig_p.cam_roll_deg, 2),
            "cam_dist_m": round(rig_p.cam_dist_m, 2),
            "cam_fov_deg": round(rig_p.cam_fov_deg, 2),
        }
        for st in ("anime", "photo"):
            h_seed = int(hashlib.sha256(f"pilot18:{bname}:{st}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
            jobs.append({
                "job_id": f"pilot3d_{b_idx:02d}_{bname}_{st}",
                "bucket": bname,
                "bucket_idx": b_idx,
                "style": st,
                "pose_desc": pose_desc,
                "seed": h_seed,
                "negative_prompt": QWEN_3D_CLEAN_NEGATIVE,
                "rig_params": rig_dict,
            })
    return jobs


def render_pilot_18_sheets(jobs: List[Dict[str, Any]], out_root: Path, cell: int = 320) -> List[Path]:
    """Render two crisp 9-row x 3-col ([3D Mannequin | Qwen Anime | Qwen Photo]) audit sheets."""
    from PIL import ImageDraw

    by_bucket: Dict[str, Dict[str, str]] = {}
    order: List[str] = []
    for j in jobs:
        b = j["bucket"]
        if b not in by_bucket:
            by_bucket[b] = {}
            order.append(b)
        by_bucket[b][j["style"]] = j["job_id"]

    divA_dir = out_root / "divA_3d_controlled"
    rig_dir = out_root / "rig_refs"
    written: List[Path] = []
    chunks = [
        ("pilot_3d_qwen_part1_b00_b08.png", order[:9]),
        ("pilot_3d_qwen_part2_b09_b17.png", order[9:]),
    ]
    for fname, b_slice in chunks:
        if not b_slice:
            continue
        pad, hh = 8, 24
        cols = 3  # Mannequin | Anime | Photo
        # Lay out 3 buckets side-by-side per row -> 3 rows x 9 cells wide OR 3 cols of (3-tile) blocks?
        # 3 rows x 3 bucket-triplets? No: 9 rows x 3 cols is tall & super readable at 320px (992 x 3160)!
        # Better: 3 columns of bucket-triplets (each triplet = 3x288) -> 3 rows x 3 triplets = 9 buckets on a 2650 x 980 landscape sheet!
        c_px = 288
        trip_w = c_px * 3 + 4
        grid_cols = 3
        grid_rows = (len(b_slice) + grid_cols - 1) // grid_cols
        W = grid_cols * (trip_w + pad) + pad
        H = grid_rows * (c_px + hh + pad) + pad
        canvas = Image.new("RGB", (W, H), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        for idx, bname in enumerate(b_slice):
            r, c = divmod(idx, grid_cols)
            x0 = pad + c * (trip_w + pad)
            y0 = pad + r * (c_px + hh + pad)
            j_anm = by_bucket[bname].get("anime", "")
            j_pho = by_bucket[bname].get("photo", "")
            paths = [
                rig_dir / f"{j_anm}_mannequin.webp",
                divA_dir / f"{j_anm}.webp",
                divA_dir / f"{j_pho}.webp",
            ]
            for ti, p in enumerate(paths):
                if p.is_file():
                    with Image.open(p) as im0:
                        im = im0.convert("RGB").resize((c_px, c_px), Image.LANCZOS)
                    canvas.paste(im, (x0 + ti * (c_px + 2), y0 + hh))
            draw.text((x0 + 4, y0 + 5), f"{bname}  [ 3D Rig | Qwen-2511 Anime | Qwen-2511 Photo ]", fill=(238, 243, 250))
        dst = out_root / fname
        canvas.save(dst)
        written.append(dst)
        print(f"[PILOT SHEET] Saved {dst} ({W}x{H})", flush=True)
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deficit-json", default="/workspace/datasets/core_v2_1_traits/v21_megalith_cc0_skeleton_poses/_DONE.json")
    ap.add_argument("--out-root", default="/workspace/runs/v21_3d_controlled_pose_gaps_v1")
    ap.add_argument("--budget", type=int, default=1200)
    ap.add_argument("--styles", default="anime,photo")
    ap.add_argument("--model-id", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--true-cfg", type=float, default=4.0)
    ap.add_argument("--lightning-8step", action="store_true", help="Use lightx2v Qwen-Image-Edit-2511-Lightning 8-step fused LoRA (~6.9x faster)")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--pilot-18-paired", action="store_true", help="Run 36 paired jobs (1 anime + 1 photo per bucket across all 18 buckets) and render side-by-side audit sheets")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    def_p = Path(args.deficit_json)
    if not def_p.is_file():
        prog = def_p.with_name("_PROGRESS.json")
        def_p = prog if prog.is_file() else def_p

    if args.pilot_18_paired:
        jobs = build_pilot_18_paired_jobs()
    else:
        jobs = plan_weakspot_gap_jobs(def_p if def_p.is_file() else None, total_budget=int(args.budget), styles=styles)
    out_root = Path(args.out_root)
    if args.dry_run:
        by_b = {}
        for j in jobs:
            by_b[j["bucket"]] = by_b.get(j["bucket"], 0) + 1
        print(json.dumps({
            "dry_run": True,
            "pilot_18_paired": bool(args.pilot_18_paired),
            "model_id": args.model_id,
            "lightning_8step": bool(args.lightning_8step),
            "effective_steps": 8 if args.lightning_8step else int(args.steps),
            "effective_true_cfg": 1.0 if args.lightning_8step else float(args.true_cfg),
            "total_jobs": len(jobs),
            "styles": styles,
            "per_bucket": by_b,
            "sample_job": jobs[0] if jobs else None,
        }, indent=2))
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    if args.rank == 0:
        (out_root / "plan_manifest.json").write_text(json.dumps({
            "schema": "v21_3d_controlled_qwen_gaps_v1",
            "pilot_18_paired": bool(args.pilot_18_paired),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "model_id": args.model_id,
            "lightning_8step": bool(args.lightning_8step),
            "deficit_source": str(def_p),
            "total_jobs": len(jobs),
            "jobs": jobs,
        }, indent=2), encoding="utf-8")

    run_qwen_edit_3d_synthesis(
        jobs,
        out_root,
        model_id=args.model_id,
        steps=int(args.steps),
        true_cfg_scale=float(args.true_cfg),
        lightning_8step=bool(args.lightning_8step),
        rank=int(args.rank),
        world=int(args.world),
    )
    if args.pilot_18_paired and args.rank == 0 and int(args.world) == 1:
        render_pilot_18_sheets(jobs, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
