#!/usr/bin/env python3
"""Identity-Locked 360-Degree Multi-View Turntable Synthesizer (`Qwen/Qwen-Image-Edit-2511`, 100% Apache-2.0).

For each character + 3D pose recipe:
  1. Renders an 8-angle 360-degree camera orbit (`0, 45, 90, 135, 180, 225, 270, 315 deg`, plus
     optional high +45 deg & low -25 deg elevation) of the exact same articulated 3D humanoid rig.
  2. Synthesizes the `0 deg` front anchor character from `[rig_0deg]`.
  3. Synthesizes every orbit angle `theta` using `Qwen/Qwen-Image-Edit-2511` two-image conditioning
     `image=[anchor_char_0deg, rig_theta]` so character identity, hair, skin tone, and outfit stay
     locked while camera viewpoint and 3D occlusion follow `rig_theta` degree-for-degree.
  4. Saves synchronized full-res WebPs, exact 17-joint 3D/2D coordinates + camera extrinsics,
     side-by-side `[3D Rig | Qwen-2511]` turnaround contact sheets, AND an ordered
     `(view_A -> view_B)` camera-rotation edit-pair manifest for `chicken-run-v2-1024-edit`!
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from articulated_3d_pose_rig import (  # noqa: E402
    QWEN_3D_CLEAN_NEGATIVE,
    PoseRigParams,
    render_pose_rig,
    sample_rig_for_bucket,
)
from synth_3d_controlled_qwen_gaps import (  # noqa: E402
    ADULT_PERSONAS,
    BUCKET_SUPPORT_PHRASE,
    PASTEL_BACKDROPS,
    STYLE_PREFIXES,
    _params_from_dict,
    _save_atomic_webp,
)

ORBIT_8_ANGLES: Tuple[Tuple[str, float, float, str], ...] = (
    ("az000_front", 0.0, 2.0, "straight-on front view facing the camera"),
    ("az045_front_r", 45.0, 2.0, "front-right three-quarter view rotated 45 degrees"),
    ("az090_prof_r", 90.0, 2.0, "strict 90-degree side profile view facing left"),
    ("az135_back_r", 135.0, 2.0, "back-right three-quarter view seen mostly from behind"),
    ("az180_back", 180.0, 2.0, "strict 180-degree rear view seen directly from behind"),
    ("az225_back_l", 225.0, 2.0, "back-left three-quarter view seen mostly from behind"),
    ("az270_prof_l", 270.0, 2.0, "strict 90-degree side profile view facing right"),
    ("az315_front_l", 315.0, 2.0, "front-left three-quarter view rotated 315 degrees"),
)

EXTRA_ELEV_ANGLES: Tuple[Tuple[str, float, float, str], ...] = (
    ("el_high45", 25.0, 48.0, "steep high-angle bird's-eye view looking down from above"),
    ("el_lown25", -25.0, -24.0, "dramatic low-angle worm's-eye view looking upward"),
)

TURNTABLE_POSE_BUCKETS: Tuple[str, ...] = (
    "arm_one_raised",
    "arm_both_raised",
    "arm_wide_horizontal",
    "arm_behind_head_or_akimbo",
    "arm_crossed_or_asymmetric",
    "leg_crouch_squat",
    "leg_kneeling_lunge",
    "leg_seated_floor_or_cross",
    "leg_seated_chair_action",
    "leg_stride_run_wide",
    "leg_bending_twisting",
)


def _mannequin_grey_leak_ratio(im_out: Image.Image, rig_im: Image.Image, mask_u8: np.ndarray) -> float:
    """Detect if dark/neutral grey 3D mannequin cylinders leaked into the generated lower-body output."""
    out_arr = np.asarray(im_out.convert("RGB"), dtype=np.float32)
    rig_arr = np.asarray(rig_im.convert("RGB"), dtype=np.float32)
    h, w = mask_u8.shape[:2]
    lower = np.zeros((h, w), dtype=bool)
    lower[int(h * 0.48) : int(h * 0.94), :] = True
    m = (mask_u8 > 127) & lower
    n_m = int(m.sum())
    if n_m < 200:
        return 0.0
    # Pixels in lower-body mask that stay nearly identical to the grey mannequin cylinder RGB & low chroma
    diff = np.mean(np.abs(out_arr[m] - rig_arr[m]), axis=-1)
    chroma = np.max(out_arr[m], axis=-1) - np.min(out_arr[m], axis=-1)
    leaked = (diff < 18.0) & (chroma < 14.0)
    return float(np.mean(leaked))


def _rig_to_dict(rig_p: PoseRigParams) -> Dict[str, Any]:
    return {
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


def plan_360_turntables(
    n_subjects: int = 40,
    styles: Sequence[str] = ("anime", "photo"),
    include_elev: bool = False,
    seed: int = 20261231,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    angles = list(ORBIT_8_ANGLES) + (list(EXTRA_ELEV_ANGLES) if include_elev else [])
    subjects: List[Dict[str, Any]] = []
    for s_idx in range(n_subjects):
        style = styles[s_idx % len(styles)]
        bucket = TURNTABLE_POSE_BUCKETS[s_idx % len(TURNTABLE_POSE_BUCKETS)]
        persona_id, persona_desc = ADULT_PERSONAS[s_idx % len(ADULT_PERSONAS)]
        bg_id, bg_desc, bg_rgb = PASTEL_BACKDROPS[s_idx % len(PASTEL_BACKDROPS)]
        rig_base, pose_desc = sample_rig_for_bucket(bucket, rng)
        # Lock canonical orbit distance & zero roll so the 360 camera orbits smoothly around the subject
        rig_base.cam_roll_deg = 0.0
        rig_base.cam_dist_m = max(2.85, min(3.35, float(rig_base.cam_dist_m)))
        rig_base.cam_fov_deg = 42.0
        sub_id = f"tt360_{s_idx:03d}_{style}_{bucket}"
        views: List[Dict[str, Any]] = []
        for v_idx, (a_tag, az_deg, el_deg, a_desc) in enumerate(angles):
            rp = copy.deepcopy(rig_base)
            rp.cam_azim_deg = float(az_deg)
            rp.cam_elev_deg = float(el_deg)
            h_seed = int(hashlib.sha256(f"tt360:{sub_id}:{a_tag}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
            views.append({
                "view_id": f"{sub_id}__{a_tag}",
                "angle_tag": a_tag,
                "angle_idx": v_idx,
                "azim_deg": float(az_deg),
                "elev_deg": float(el_deg),
                "angle_desc": a_desc,
                "seed": h_seed,
                "rig_params": _rig_to_dict(rp),
            })
        subjects.append({
            "subject_id": sub_id,
            "subject_idx": s_idx,
            "style": style,
            "bucket": bucket,
            "pose_desc": pose_desc,
            "persona_id": persona_id,
            "persona_desc": persona_desc,
            "bg_id": bg_id,
            "bg_desc": bg_desc,
            "bg_rgb": list(bg_rgb),
            "views": views,
        })
    return subjects


def render_turntable_contact_sheet(
    subjects: List[Dict[str, Any]],
    out_root: Path,
    out_png: Path,
    max_subjects: int = 4,
    cell: int = 256,
) -> Path:
    """Render 2 rows per subject: [3D Rig 0..315 deg] directly above [Qwen-2511 0..315 deg]."""
    sub_slice = subjects[:max_subjects]
    n_cols = max((len(s["views"]) for s in sub_slice), default=8)
    pad, hh = 8, 24
    W = pad + n_cols * (cell + 2) + pad
    H = pad + len(sub_slice) * (hh + cell * 2 + 4 + pad)
    canvas = Image.new("RGB", (W, H), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    img_dir = out_root / "views_360"
    rig_dir = out_root / "rig_360"
    for si, sub in enumerate(sub_slice):
        y0 = pad + si * (hh + cell * 2 + 4 + pad)
        draw.text(
            (pad + 4, y0 + 5),
            f"{sub['subject_id']}  |  {sub['persona_id']}  |  Top: 3D Rig Orbit   Bottom: Qwen-2511 Locked 360 Views",
            fill=(238, 243, 250),
        )
        for vi, v in enumerate(sub["views"]):
            x0 = pad + vi * (cell + 2)
            p_rig = rig_dir / f"{v['view_id']}_rig.webp"
            p_img = img_dir / f"{v['view_id']}.webp"
            if p_rig.is_file():
                with Image.open(p_rig) as im0:
                    canvas.paste(im0.convert("RGB").resize((cell, cell), Image.LANCZOS), (x0, y0 + hh))
            if p_img.is_file():
                with Image.open(p_img) as im0:
                    canvas.paste(im0.convert("RGB").resize((cell, cell), Image.LANCZOS), (x0, y0 + hh + cell + 2))
            draw.text((x0 + 4, y0 + hh + 4), f"{v['azim_deg']:.0f}d/{v['elev_deg']:.0f}d", fill=(20, 24, 30))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"[360 SHEET] Saved {out_png} ({W}x{H})", flush=True)
    return out_png


def run_turntables(
    subjects: List[Dict[str, Any]],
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
    from synth_3d_controlled_qwen_gaps import _load_qwen_edit_pipeline

    img_dir = out_root / "views_360"
    rig_dir = out_root / "rig_360"
    meta_dir = out_root / "meta_360"
    for d in (img_dir, rig_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    eff_steps = 8 if lightning_8step else int(steps)
    eff_cfg = 1.0 if lightning_8step else float(true_cfg_scale)
    my_subs = [s for i, s in enumerate(subjects) if i % world == rank]
    print(f"[360-QWEN r{rank}/{world}] Loading {model_id} (lightning_8step={lightning_8step}, steps={eff_steps}) for {len(my_subs)} subjects...", flush=True)
    t0 = time.monotonic()
    pipe = _load_qwen_edit_pipeline(model_id, lightning_8step=lightning_8step)
    print(f"  [360-QWEN r{rank}] loaded in {time.monotonic()-t0:.1f}s", flush=True)

    n_done = 0
    total_views = sum(len(s["views"]) for s in my_subs)
    for sub in my_subs:
        bg_rgb = tuple(int(c) for c in sub["bg_rgb"])
        style_pref = STYLE_PREFIXES.get(sub["style"], STYLE_PREFIXES["anime"])
        support_phrase = BUCKET_SUPPORT_PHRASE.get(sub["bucket"], "posed cleanly")

        anchor_im: Image.Image | None = None
        for v in sub["views"]:
            vid = v["view_id"]
            dst_img = img_dir / f"{vid}.webp"
            dst_meta = meta_dir / f"{vid}.json"
            if dst_img.is_file() and dst_img.stat().st_size > 1024 and dst_meta.is_file():
                if v["angle_idx"] == 0:
                    anchor_im = Image.open(dst_img).convert("RGB")
                n_done += 1
                continue

            rig_p = _params_from_dict(v["rig_params"])
            rig = render_pose_rig(rig_p, width=width, height=height, bg_rgb=bg_rgb)

            if v["angle_idx"] == 0 or anchor_im is None:
                in_imgs = [rig["mannequin_rgb"]]
                prompt = (
                    f"Replace the grey articulated 3D pose mannequin completely with a fully clothed real human character "
                    f"matching the exact body pose, arm positions, leg stance, and {v['angle_desc']}: "
                    f"{style_pref} of a {sub['persona_desc']}, {sub['pose_desc']}, "
                    f"{support_phrase} against a uniform {sub['bg_desc']}, exact five bare natural fingers per hand with no bandages or wraps, "
                    f"clean anatomical limbs, zero mannequin seams."
                )
            else:
                in_imgs = [anchor_im, rig["mannequin_rgb"]]
                prompt = (
                    f"Full-body head-to-toe shot showing complete legs, trousers or skirt, and shoes. "
                    f"Keep the exact same person, face, hairstyle, skin tone, clothing, shoes, and studio backdrop from image 1, "
                    f"and rotate the camera around the character to match the exact full-body pose, limb occlusion, and {v['angle_desc']} "
                    f"shown by the grey 3D pose mannequin in image 2. Completely replace 100% of the grey mannequin from head to toe "
                    f"with the clothed human character: {style_pref} of the same {sub['persona_desc']}, "
                    f"{sub['pose_desc']}, {support_phrase} against the same uniform {sub['bg_desc']}, "
                    f"consistent outfit details from every angle, exact five bare natural fingers per hand with no bandages or wraps, "
                    f"clean anatomical limbs, zero grey mannequin parts or seams anywhere."
                )

            used_seed = int(v["seed"])
            leak_ratio = 0.0
            for attempt in range(2):
                cur_seed = used_seed if attempt == 0 else (used_seed + 7919) % (2**31 - 1)
                g = torch.Generator("cuda").manual_seed(cur_seed)
                call_kwargs = dict(
                    image=in_imgs,
                    prompt=prompt,
                    num_inference_steps=eff_steps,
                    true_cfg_scale=eff_cfg,
                    width=width,
                    height=height,
                    generator=g,
                )
                if not lightning_8step:
                    call_kwargs["negative_prompt"] = QWEN_3D_CLEAN_NEGATIVE
                with torch.inference_mode():
                    im_out = pipe(**call_kwargs).images[0]
                leak_ratio = _mannequin_grey_leak_ratio(im_out, rig["mannequin_rgb"], rig["mask_u8"])
                used_seed = cur_seed
                if leak_ratio <= 0.14 or attempt == 1:
                    break
                print(f"  [360-LEAK-RETRY r{rank}] {vid} leak={leak_ratio:.3f} -> retrying seed={used_seed + 7919}", flush=True)

            if v["angle_idx"] == 0:
                anchor_im = im_out.convert("RGB")
            _save_atomic_webp(im_out, dst_img, quality=92)
            _save_atomic_webp(rig["mannequin_rgb"], rig_dir / f"{vid}_rig.webp", quality=85)
            _save_atomic_webp(rig["depth_rgb"], rig_dir / f"{vid}_depth.webp", quality=88)
            dst_meta.write_text(json.dumps({
                "subject_id": sub["subject_id"],
                "view_id": vid,
                "angle_tag": v["angle_tag"],
                "angle_idx": v["angle_idx"],
                "azim_deg": v["azim_deg"],
                "elev_deg": v["elev_deg"],
                "style": sub["style"],
                "bucket": sub["bucket"],
                "persona_id": sub["persona_id"],
                "bg_id": sub["bg_id"],
                "prompt": prompt,
                "seed": used_seed,
                "lightning_8step": bool(lightning_8step),
                "mannequin_leak_ratio": round(leak_ratio, 4),
                "camera": rig["camera"],
                "joints_3d": rig["joints_3d"],
                "joints_2d": rig["joints_2d"],
            }, indent=2), encoding="utf-8")
            n_done += 1
            if n_done % 4 == 0 or n_done == total_views:
                el = time.monotonic() - t0
                print(f"  [360-QWEN r{rank}] {n_done}/{total_views} views ({el:.0f}s, {el/max(1,n_done):.1f}s/view)", flush=True)


def write_edit_pairs_manifest(subjects: List[Dict[str, Any]], out_root: Path) -> int:
    """Emit all ordered same-character (view_A -> view_B) camera-rotation pairs for chicken-run-v2-1024-edit."""
    dst = out_root / "turntable_edit_pairs.jsonl"
    n_pairs = 0
    with open(dst, "w", encoding="utf-8") as fh:
        for sub in subjects:
            vs = sub["views"]
            for va in vs:
                for vb in vs:
                    if va["view_id"] == vb["view_id"]:
                        continue
                    d_az = ((vb["azim_deg"] - va["azim_deg"] + 180.0) % 360.0) - 180.0
                    d_el = vb["elev_deg"] - va["elev_deg"]
                    rec = {
                        "subject_id": sub["subject_id"],
                        "style": sub["style"],
                        "bucket": sub["bucket"],
                        "src_view_id": va["view_id"],
                        "dst_view_id": vb["view_id"],
                        "src_azim": va["azim_deg"],
                        "dst_azim": vb["azim_deg"],
                        "delta_azim_deg": round(d_az, 1),
                        "delta_elev_deg": round(d_el, 1),
                        "edit_instruction": (
                            f"Keep the exact same character, outfit, and pose, and orbit the camera "
                            f"by {d_az:+.0f} degrees azimuth ({d_el:+.0f} degrees elevation) to a {vb['angle_desc']}."
                        ),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    n_pairs += 1
    print(f"[360 EDIT PAIRS] Wrote {n_pairs:,} ordered camera-orbit edit pairs -> {dst}", flush=True)
    return n_pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/workspace/runs/v21_360_turntables_v1")
    ap.add_argument("--n-subjects", type=int, default=40)
    ap.add_argument("--styles", default="anime,photo")
    ap.add_argument("--include-elev", action="store_true")
    ap.add_argument("--model-id", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--true-cfg", type=float, default=4.0)
    ap.add_argument("--lightning-8step", action="store_true", help="Use lightx2v Qwen-Image-Edit-2511-Lightning 8-step fused LoRA (~6.9x faster)")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--render-sheet-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    subjects = plan_360_turntables(
        n_subjects=int(args.n_subjects),
        styles=styles,
        include_elev=bool(args.include_elev),
    )
    total_views = sum(len(s["views"]) for s in subjects)
    total_pairs = sum(len(s["views"]) * (len(s["views"]) - 1) for s in subjects)
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "lightning_8step": bool(args.lightning_8step),
            "effective_steps": 8 if args.lightning_8step else int(args.steps),
            "effective_true_cfg": 1.0 if args.lightning_8step else float(args.true_cfg),
            "n_subjects": len(subjects),
            "views_per_subject": len(subjects[0]["views"]) if subjects else 0,
            "total_views": total_views,
            "total_ordered_edit_pairs": total_pairs,
            "sample_subject": subjects[0]["subject_id"] if subjects else None,
        }, indent=2))
        return 0

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.render_sheet_only:
        render_turntable_contact_sheet(subjects, out_root, out_root / "turntable_360_sheet.png", max_subjects=min(4, len(subjects)))
        write_edit_pairs_manifest(subjects, out_root)
        return 0

    if args.rank == 0:
        (out_root / "turntable_manifest.json").write_text(json.dumps({
            "schema": "v21_360_turntables_v1",
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "model_id": args.model_id,
            "lightning_8step": bool(args.lightning_8step),
            "n_subjects": len(subjects),
            "total_views": total_views,
            "subjects": subjects,
        }, indent=2), encoding="utf-8")

    run_turntables(
        subjects,
        out_root,
        model_id=args.model_id,
        steps=int(args.steps),
        true_cfg_scale=float(args.true_cfg),
        lightning_8step=bool(args.lightning_8step),
        rank=int(args.rank),
        world=int(args.world),
    )
    if args.rank == 0 and int(args.world) == 1:
        render_turntable_contact_sheet(subjects, out_root, out_root / "turntable_360_sheet.png", max_subjects=min(4, len(subjects)))
        write_edit_pairs_manifest(subjects, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
