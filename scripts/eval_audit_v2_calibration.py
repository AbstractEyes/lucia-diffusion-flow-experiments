#!/usr/bin/env python3
"""Audit v2 Calibration Benchmark Runner against Phil's 467-Record (490-Tile) Human Ground Truth.

Runs Audit v2 (OWLv2 deterministic detector + Multi-View ROI crops + Evidence-First Thinking VLM +
MediaPipe hand gate + Bug #1/#2 fixes) directly on EXISTING saved crucible PNG tiles (zero
diffusion generation!) and scores Audit v1 vs Audit v2 head-to-head against
`tests/fixtures/crucible_human_audit_v1.json`.

Supports:
  - `--subset hard_fps`: 30 highest-signal FP/FN stress prompts (fast validation)
  - `--subset all_audited`: all 70 human-audited prompts across all 7 models (490 tiles)
  - `--models r3,arm0,arm1,arm2,arm3,arm4,arm5` (or any subset for fast iteration)
  - `--detector-only`: runs OWLv2 + deterministic fixes on CPU/GPU without loading a VLM
  - `--from-local-sheets`: fallback mode for CPU testing directly on local contact-sheet PNGs
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

_SCRIPTS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SCRIPTS_DIR.parent
for _p in (str(_ROOT_DIR / "src"), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_v2_trait_weakness_battery as ev1
from lucia_flow_exp.chicken_run.audit_v2 import (
    AuditV2VLMJudge,
    HARD_FP_STRESS_PROMPTS,
    OWLv2StructuralDetector,
    build_audit_v2_prompt,
    build_multiview_images,
    evaluate_against_human_benchmark,
    score_v2_verdict,
)


DEFAULT_MODEL_DIRS: Dict[str, List[str]] = {
    "r3": [
        "/workspace/runs/chicken_run_v21_r3/eval_v21_traits",
        "/workspace/runs/chicken_run_v21_phase3_r3_eval",
        "/workspace/runs/chicken_run_v21_phase3_r3/eval_v21_traits",
    ],
    "arm0": [
        "/workspace/runs/crucible_svd_oplora_20261227/svd_optim/crucible_arm0_ctrl_ns5_bf16/eval_v21_traits",
        "/workspace/runs/crucible_svd_oplora_20261227/crucible_arm0_ctrl_ns5_bf16/eval_v21_traits",
    ],
    "arm1": [
        "/workspace/runs/crucible_svd_oplora_20261227/svd_optim/crucible_arm1_svd_ns7_s8_fp16/eval_v21_traits",
        "/workspace/runs/crucible_svd_oplora_20261227/crucible_arm1_svd_ns7_s8_fp16/eval_v21_traits",
    ],
    "arm2": [
        "/workspace/runs/crucible_svd_oplora_20261227/svd_optim/crucible_arm2_svd_pe7_notch035_s8_fp16/eval_v21_traits",
        "/workspace/runs/crucible_svd_oplora_20261227/crucible_arm2_svd_pe7_notch035_s8_fp16/eval_v21_traits",
    ],
    "arm3": [
        "/workspace/runs/crucible_svd_oplora_20261227/oplora/crucible_arm3_oplora_e35_r64/eval_v21_traits",
        "/workspace/runs/crucible_svd_oplora_20261227/crucible_arm3_oplora_e35_r64/eval_v21_traits",
    ],
    "arm4": [
        "/workspace/runs/crucible_svd_oplora_20261227/oplora/crucible_arm4_oplora_e55_r64/eval_v21_traits",
        "/workspace/runs/crucible_svd_oplora_20261227/crucible_arm4_oplora_e55_r64/eval_v21_traits",
    ],
    "arm5": [
        "/workspace/runs/crucible_svd_oplora_20261227/oplora/crucible_arm5_oplora_e75_r64/eval_v21_traits",
        "/workspace/runs/crucible_svd_oplora_20261227/crucible_arm5_oplora_e75_r64/eval_v21_traits",
    ],
}


def discover_model_eval_dirs(runs_root: Path, requested_models: List[str]) -> Dict[str, Path]:
    """Locate each model's `eval_v21_traits` directory containing `tiles/` and `phase0_trait_weakness_report.json`."""
    found: Dict[str, Path] = {}
    for mid in requested_models:
        # 1. Check explicit defaults
        for cand_s in DEFAULT_MODEL_DIRS.get(mid, []):
            cand = Path(cand_s)
            if (cand / "tiles").is_dir():
                found[mid] = cand
                break
        if mid in found:
            continue
        # 2. Search under runs_root
        patterns = [f"*{mid}*"] if mid != "r3" else ["*r3*eval*", "*v21_r3*"]
        for pat in patterns:
            for d in sorted(runs_root.rglob(pat)):
                if not d.is_dir():
                    continue
                for sub in (d, d / "eval_v21_traits"):
                    if (sub / "tiles").is_dir() and any(sub.glob("*trait*report*.json")):
                        found[mid] = sub
                        break
                if mid in found:
                    break
            if mid in found:
                break
    return found


def build_item_lookup() -> Dict[str, Dict[str, Any]]:
    core, ab = ev1.build_phase0_battery()
    s7b, s8 = ev1.build_v21_extended_eval_items()
    return {it["id"]: it for it in (core + ab + s7b + s8)}


def load_v1_mp_geo(eval_dir: Path) -> Dict[str, Dict[str, Any]]:
    cands = sorted(eval_dir.glob("*trait*report*.json"))
    if not cands:
        return {}
    rep = json.loads(cands[0].read_text(encoding="utf-8"))
    return {r["id"]: r.get("mp_geo", {}) for r in rep.get("per_prompt", [])}


def run_calibration(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    fixture_path = Path(args.fixture)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    item_lookup = build_item_lookup()
    requested_models = [m.strip() for m in args.models.split(",") if m.strip()]

    eval_dirs = discover_model_eval_dirs(Path(args.runs_root), requested_models)
    print(f"[AUDIT-V2 CAL] Discovered model tile dirs ({len(eval_dirs)}/{len(requested_models)}):", flush=True)
    for mid, d in sorted(eval_dirs.items()):
        n_png = len(list((d / "tiles").glob("*.png")))
        print(f"  {mid:5s} -> {d} ({n_png} PNG tiles)", flush=True)
    if not eval_dirs:
        print("[ERROR] No tile directories found! Pass --runs-root pointing to saved tiles.", flush=True)
        return 2

    # Select target tiles from Phil's human benchmark fixture
    if args.subset == "hard_fps":
        allow_pids = set(HARD_FP_STRESS_PROMPTS)
    elif args.subset == "v1_errors":
        allow_pids = {t["prompt_id"] for t in fixture["tiles"] if t["v1_fp"] or t["v1_fn"]}
    else:
        allow_pids = {t["prompt_id"] for t in fixture["tiles"]}

    if args.only_v1_fp:
        target_tiles = [
            t for t in fixture["tiles"]
            if t["model_id"] in eval_dirs and t["prompt_id"] in allow_pids and t["v1_fp"]
        ]
    else:
        target_tiles = [
            t for t in fixture["tiles"]
            if t["model_id"] in eval_dirs and t["prompt_id"] in allow_pids
        ]
    if args.max_tiles > 0:
        target_tiles = target_tiles[: int(args.max_tiles)]
    print(
        f"[AUDIT-V2 CAL] Selected {len(target_tiles)} tiles "
        f"(subset={args.subset}, models={sorted(eval_dirs.keys())}, judge={args.judge_model}, thinking={not args.no_thinking})",
        flush=True,
    )

    mp_geo_by_model = {mid: load_v1_mp_geo(d) for mid, d in eval_dirs.items()}

    # Optional warm reuse of already-evaluated tiles from a matching stress-test report
    reused_by_pm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if args.reuse_report and Path(args.reuse_report).is_file():
        prev = json.loads(Path(args.reuse_report).read_text(encoding="utf-8"))
        if (
            prev.get("judge_model") == args.judge_model
            and bool(prev.get("enable_thinking")) == (not args.no_thinking)
        ):
            for r in prev.get("per_tile", []):
                rv = r.get("v2_raw_verdict")
                if isinstance(rv, dict) and not rv.get("_parse_error"):
                    reused_by_pm[(r["prompt_id"], r["model_id"])] = {
                        "v2_raw_verdict": rv,
                        "owlv2_flags": r.get("owlv2_flags", []),
                    }
            print(f"[AUDIT-V2 CAL] Reusing {len(reused_by_pm)} verified tiles from {args.reuse_report}", flush=True)

    # Filter tiles that still need fresh inference
    fresh_tiles = [t for t in target_tiles if (t["prompt_id"], t["model_id"]) not in reused_by_pm]
    print(f"[AUDIT-V2 CAL] Fresh tiles to score={len(fresh_tiles)} | Reused={len(target_tiles)-len(fresh_tiles)}", flush=True)

    # Stage 1: Deterministic OWLv2 structural detection (Apache-2.0)
    det_by_pm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not args.skip_owlv2 and fresh_tiles:
        t_owl = time.monotonic()
        print(f"[AUDIT-V2 CAL · STAGE 1] Loading Apache-2.0 OWLv2 detector ({args.owlv2_model})...", flush=True)
        owl = OWLv2StructuralDetector(model_id=args.owlv2_model)
        for idx, t in enumerate(fresh_tiles, 1):
            pid, mid = t["prompt_id"], t["model_id"]
            tile_path = eval_dirs[mid] / "tiles" / f"{pid}.png"
            if not tile_path.is_file():
                continue
            item = item_lookup[pid]
            with Image.open(tile_path) as im0:
                im = im0.convert("RGB")
            det_by_pm[(pid, mid)] = owl.analyze_item(im, item)
            if idx % 25 == 0 or idx == len(fresh_tiles):
                n_flagged = sum(1 for v in det_by_pm.values() if v.get("flags"))
                print(f"  [OWLv2] {idx:3d}/{len(fresh_tiles)} | flagged={n_flagged} | elapsed={time.monotonic()-t_owl:.1f}s", flush=True)
        del owl
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if args.detector_only:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        flagged_rows = []
        for t in fresh_tiles:
            key = (t["prompt_id"], t["model_id"])
            di = det_by_pm.get(key, {})
            if di.get("flags"):
                flagged_rows.append({**t, "owlv2": di})
        summary = {
            "mode": "detector_only",
            "n_tiles": len(fresh_tiles),
            "n_flagged": len(flagged_rows),
            "flagged_on_v1_fp": sum(1 for r in flagged_rows if r["v1_fp"]),
            "flagged_on_human_fail": sum(1 for r in flagged_rows if r["human_score"] <= 0.45),
            "flagged_on_human_pass": sum(1 for r in flagged_rows if r["human_score"] >= 0.70),
            "rows": flagged_rows,
        }
        (out_dir / "audit_v2_detector_only.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
        return 0

    # Stage 2: Build Multi-View [Full, Zoomed ROI] inputs + Evidence-First Prompts for fresh tiles
    image_groups: List[List[Image.Image]] = []
    prompts: List[str] = []
    valid_fresh_tiles: List[Dict[str, Any]] = []
    for t in fresh_tiles:
        pid, mid = t["prompt_id"], t["model_id"]
        tile_path = eval_dirs[mid] / "tiles" / f"{pid}.png"
        if not tile_path.is_file():
            continue
        item = item_lookup[pid]
        with Image.open(tile_path) as im0:
            full_im = im0.convert("RGB")
        hand_crop = None
        if item.get("category") == "hands":
            hc_path = eval_dirs[mid] / "hand_crops_1to1" / f"{pid}_crop256.png"
            if hc_path.is_file():
                with Image.open(hc_path) as hc0:
                    hand_crop = hc0.convert("RGB")
        det_info = det_by_pm.get((pid, mid), {})
        imgs, vlabels = build_multiview_images(
            full_im,
            item,
            hand_crop=hand_crop,
            det_info=det_info,
            full_max_side=int(args.full_max_side),
            roi_size=int(args.roi_size),
        )
        pr = build_audit_v2_prompt(item, vlabels, det_info=det_info)
        image_groups.append(imgs)
        prompts.append(pr)
        valid_fresh_tiles.append(t)

    # Stage 3: Run Apache-2.0 Thinking Multi-View VLM Judge on fresh tiles
    fresh_verdicts_by_pm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if valid_fresh_tiles:
        t_vlm = time.monotonic()
        print(f"[AUDIT-V2 CAL · STAGE 2] Loading VLM judge {args.judge_model} (enable_thinking={not args.no_thinking}, bs={args.batch_size})...", flush=True)
        judge = AuditV2VLMJudge(model_id=args.judge_model, enable_thinking=(not args.no_thinking))
        raw_verdicts: List[Dict[str, Any]] = []
        bs = int(args.batch_size)
        for i0 in range(0, len(valid_fresh_tiles), bs):
            i1 = min(len(valid_fresh_tiles), i0 + bs)
            chunk_v = judge.ask_batch_multiview_json(
                image_groups[i0:i1],
                prompts[i0:i1],
                batch_size=bs,
                max_new_tokens=int(args.max_new_tokens),
            )
            raw_verdicts.extend(chunk_v)
            done = len(raw_verdicts)
            if done % max(bs, 16) == 0 or done == len(valid_fresh_tiles):
                el = time.monotonic() - t_vlm
                rate = el / max(1, done)
                rem = (len(valid_fresh_tiles) - done) * rate / 60.0
                print(f"  [VLM] {done:3d}/{len(valid_fresh_tiles)} | {rate:.2f}s/tile | ETA={rem:.1f}m", flush=True)
        for t, rv in zip(valid_fresh_tiles, raw_verdicts):
            fresh_verdicts_by_pm[(t["prompt_id"], t["model_id"])] = rv

    # Stage 4: Fuse VLM + MediaPipe + OWLv2 and benchmark against Phil's human ground truth!
    pred_scores: Dict[Tuple[str, str], float] = {}
    per_tile_out: List[Dict[str, Any]] = []
    for t in target_tiles:
        pid, mid = t["prompt_id"], t["model_id"]
        key = (pid, mid)
        if key in reused_by_pm:
            scored = reused_by_pm[key]["v2_raw_verdict"]
            owl_flags = reused_by_pm[key]["owlv2_flags"]
        elif key in fresh_verdicts_by_pm:
            item = item_lookup[pid]
            mp_geo = mp_geo_by_model.get(mid, {}).get(pid, {})
            det_info = det_by_pm.get(key, {})
            scored = score_v2_verdict(item, fresh_verdicts_by_pm[key], mp_geo=mp_geo, det_info=det_info)
            owl_flags = det_info.get("flags", [])
        else:
            continue
        pred_scores[key] = float(scored["final_score"])
        per_tile_out.append({
            "prompt_id": pid,
            "model_id": mid,
            "category": t["category"],
            "v1_judge_score": t["v1_judge_score"],
            "v2_judge_score": float(scored["final_score"]),
            "human_score": t["human_score"],
            "v1_fp": t["v1_fp"],
            "v1_fn": t["v1_fn"],
            "v2_fp": bool(float(scored["final_score"]) >= 0.70 and t["human_score"] <= 0.45),
            "v2_fn": bool(float(scored["final_score"]) <= 0.40 and t["human_score"] >= 0.70),
            "human_defects": t["defects"],
            "human_note": t["human_note"],
            "v2_failure_reasons": scored.get("failure_reasons", []),
            "v2_defects_found": scored.get("defects_found", []),
            "owlv2_flags": owl_flags,
            "v2_raw_verdict": scored,
        })

    bench = evaluate_against_human_benchmark(fixture, pred_scores, use_sym_human=False)
    bench_sym = evaluate_against_human_benchmark(fixture, pred_scores, use_sym_human=True)

    # Summarize per-prompt hard-FP catch rates
    by_prompt_fp: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"v1_fp": 0, "v2_fp": 0, "v1_fn": 0, "v2_fn": 0, "n": 0})
    for r in per_tile_out:
        d = by_prompt_fp[r["prompt_id"]]
        d["n"] += 1
        d["v1_fp"] += int(r["v1_fp"])
        d["v2_fp"] += int(r["v2_fp"])
        d["v1_fn"] += int(r["v1_fn"])
        d["v2_fn"] += int(r["v2_fn"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "judge_model": args.judge_model,
        "enable_thinking": not args.no_thinking,
        "owlv2_model": None if args.skip_owlv2 else args.owlv2_model,
        "subset": args.subset,
        "wall_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "benchmark_raw_human": bench,
        "benchmark_sym_human": bench_sym,
        "by_prompt_error_counts": dict(sorted(by_prompt_fp.items())),
        "per_tile": per_tile_out,
    }
    rep_path = out_dir / "audit_v2_calibration_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ AUDIT V1 vs AUDIT V2 CALIBRATION VERDICT ================", flush=True)
    print(json.dumps({
        "judge_model": args.judge_model,
        "enable_thinking": not args.no_thinking,
        "wall_minutes": report["wall_minutes"],
        "n_tiles": bench["n_tiles"],
        "v1": {k: v for k, v in bench["v1"].items() if k != "by_category"},
        "v2": {k: v for k, v in bench["v2"].items() if k != "by_category"},
        "v1_fp_fixed": bench["v1_fp_fixed"],
        "v1_fn_fixed": bench["v1_fn_fixed"],
        "v1_by_category": bench["v1"]["by_category"],
        "v2_by_category": bench["v2"]["by_category"],
    }, indent=2), flush=True)
    print(f"[AUDIT-V2 CAL COMPLETE] Saved -> {rep_path}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture", default=str(_ROOT_DIR / "tests" / "fixtures" / "crucible_human_audit_v1.json"))
    ap.add_argument("--runs-root", default="/workspace/runs")
    ap.add_argument("--out-dir", default="/workspace/runs/audit_v2_calibration")
    ap.add_argument("--subset", default="hard_fps", choices=["hard_fps", "v1_errors", "all_audited"])
    ap.add_argument("--models", default="r3,arm0,arm1,arm2,arm3,arm4,arm5")
    ap.add_argument("--only-v1-fp", action="store_true")
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--judge-model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--full-max-side", type=int, default=896)
    ap.add_argument("--roi-size", type=int, default=512)
    ap.add_argument("--owlv2-model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--skip-owlv2", action="store_true")
    ap.add_argument("--detector-only", action="store_true")
    ap.add_argument("--reuse-report", default="", help="Optional path to a prior report JSON with matching judge_model to reuse already-scored tiles.")
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_calibration(parse_args()))
