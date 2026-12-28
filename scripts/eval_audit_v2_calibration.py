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
    AuditV2VLLMJudge,
    HARD_FP_STRESS_PROMPTS,
    OWLv2StructuralDetector,
    build_audit_v2_prompt,
    build_multiview_images,
    create_audit_v2_judge,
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


def build_item_lookup() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    core, ab = ev1.build_phase0_battery()
    s7b, s8 = ev1.build_v21_extended_eval_items()
    full_140 = core + s7b + s8
    return {it["id"]: it for it in (core + ab + s7b + s8)}, full_140


def wb_category(item: Dict[str, Any]) -> str:
    pid = str(item.get("id") or "")
    if pid.startswith("s7b_"):
        return "s7b"
    if pid.startswith("s8_"):
        return "s8_neg" if (item.get("category") == "standard_neg" or item.get("neg_prompt")) else "s8_std"
    return str(item.get("category") or "")


def load_v1_report_maps(eval_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    cands = sorted(eval_dir.glob("*trait*report*.json"))
    if not cands:
        return {}, {}
    rep = json.loads(cands[0].read_text(encoding="utf-8"))
    mp_map: Dict[str, Dict[str, Any]] = {}
    sc_map: Dict[str, float] = {}
    for r in rep.get("per_prompt", []):
        pid = r["id"]
        mp_map[pid] = dict(r.get("mp_geo") or {})
        sc_map[pid] = float(r.get("final_score", r.get("score", 0.0)))
    return mp_map, sc_map


def enrich_pose_mp_hands(
    mp_python: str,
    target_tiles: List[Dict[str, Any]],
    eval_dirs: Dict[str, Path],
    item_lookup: Dict[str, Dict[str, Any]],
    mp_geo_by_model: Dict[str, Dict[str, Dict[str, Any]]],
) -> int:
    """Run MediaPipe Hands in isolated venv on pose/crouch tiles to deterministically catch 3+ extra hands."""
    import subprocess
    import tempfile

    if not mp_python or not Path(mp_python).is_file():
        return 0
    rows = []
    for t in target_tiles:
        pid, mid = t["prompt_id"], t["model_id"]
        it = item_lookup.get(pid, {})
        if it.get("category") == "pose" or "crouch" in pid:
            p = eval_dirs[mid] / "tiles" / f"{pid}.png"
            if p.is_file():
                rows.append({"key": f"{pid}||{mid}", "path": str(p)})
    if not rows:
        return 0

    worker_code = r"""
import json, sys, numpy as np
from PIL import Image
import mediapipe as mp

in_p, out_p = sys.argv[1], sys.argv[2]
rows = json.loads(open(in_p).read())
hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4, min_detection_confidence=0.45)
out = {}
for r in rows:
    im = np.array(Image.open(r["path"]).convert("RGB"))
    res = hands.process(im)
    lms = res.multi_hand_landmarks or []
    out[r["key"]] = {"mp_available": True, "hands_detected": len(lms)}
hands.close()
open(out_p, "w").write(json.dumps(out))
"""
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.json"
        out_p = Path(td) / "out.json"
        in_p.write_text(json.dumps(rows), encoding="utf-8")
        res = subprocess.run([mp_python, "-c", worker_code, str(in_p), str(out_p)], capture_output=True, text=True, timeout=300)
        if res.returncode != 0 or not out_p.is_file():
            print(f"[WARN] MediaPipe pose-hands worker failed (rc={res.returncode}): {res.stderr[:240]}", flush=True)
            return 0
        mp_out = json.loads(out_p.read_text(encoding="utf-8"))
    extra_n = 0
    for k, val in mp_out.items():
        pid, mid = k.split("||", 1)
        mp_geo_by_model.setdefault(mid, {}).setdefault(pid, {})["mp_hands"] = val
        if int(val.get("hands_detected", 0)) >= 3:
            extra_n += 1
    print(f"[AUDIT-V2 CAL · MP-POSE] Scanned {len(mp_out)} pose/crouch tiles | >=3 hands detected on {extra_n} tiles", flush=True)
    return len(mp_out)


# Exact Core 3D / MSE preservation metadata from crucible workbench (unchanged across audit versions)
CRUCIBLE_CORE3D_META: Dict[str, Dict[str, Any]] = {
    "r3":   {"name": "v2.1-r3 (Parent)",        "off_mse": 0.662443, "cf5_r": 0.9264},
    "arm0": {"name": "Arm 0: ctrl_ns5_bf16",    "off_mse": 0.663739, "cf5_r": 0.9171},
    "arm1": {"name": "Arm 1: svd_ns7_s8_fp16",  "off_mse": 0.664015, "cf5_r": 0.9144},
    "arm2": {"name": "Arm 2: svd_pe7_notch035", "off_mse": 0.664049, "cf5_r": 0.9146},
    "arm3": {"name": "Arm 3: oplora_e35_r64",   "off_mse": 0.662533, "cf5_r": 0.9259},
    "arm4": {"name": "Arm 4: oplora_e55_r64",   "off_mse": 0.662527, "cf5_r": 0.9263},
    "arm5": {"name": "Arm 5: oplora_e75_r64",   "off_mse": 0.662516, "cf5_r": 0.9265},
}

DEFAULT_PRIORITY_WEIGHTS: Dict[str, float] = {
    "hands": 1.0,
    "pose": 1.0,
    "multi_entity": 1.0,
    "race_skin": 1.0,
    "niche": 1.0,
    "s7b": 0.5,
    "s8": 0.5,
    "core_3d": 0.5,
}


def compute_dual_meters(
    per_tile: List[Dict[str, Any]],
    fixture: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute Meter 1 (Pure Automated Audit v2, excluding human overrides) vs Meter 2 (Human-Adjusted Audit v2)."""
    w = weights or DEFAULT_PRIORITY_WEIGHTS
    w_sum = sum(w.values()) or 1.0
    human_by_pm = {(t["prompt_id"], t["model_id"]): t for t in fixture.get("tiles", [])}
    models_present = sorted({r["model_id"] for r in per_tile}, key=lambda m: list(CRUCIBLE_CORE3D_META.keys()).index(m) if m in CRUCIBLE_CORE3D_META else 99)

    def _core_norm(mid: str) -> float:
        m = CRUCIBLE_CORE3D_META.get(mid)
        if not m:
            return 1.0
        mse_pen = max(0.0, (m["off_mse"] - 0.662443) * 40.0)
        cf5_sc = max(0.0, min(1.0, (m["cf5_r"] - 0.85) / 0.08))
        return max(0.0, min(1.0, 0.5 * (1.0 - mse_pen) + 0.5 * cf5_sc))

    def _build_meter(mode: str) -> List[Dict[str, Any]]:
        rows_out = []
        for mid in models_present:
            m_tiles = [r for r in per_tile if r["model_id"] == mid]
            cats: Dict[str, List[float]] = collections.defaultdict(list)
            for r in m_tiles:
                key = (r["prompt_id"], mid)
                h_rec = human_by_pm.get(key)
                if mode == "meter1_raw_v2":
                    sc = float(r["v2_judge_score"])
                elif mode == "meter2_human_adjusted_all_audited":
                    sc = float(h_rec["human_score"]) if h_rec is not None else float(r["v2_judge_score"])
                elif mode == "meter2b_human_explicit_overrides_only":
                    sc = float(h_rec["human_score"]) if (h_rec is not None and h_rec.get("overridden")) else float(r["v2_judge_score"])
                else:
                    sc = float(r["v1_judge_score"])
                cats[r["category"]].append(sc)
            means = {c: (sum(v) / len(v) if v else 0.0) for c, v in cats.items()}
            s8_std = means.get("s8_std", 0.0)
            s8_neg = means.get("s8_neg", 0.0)
            s8 = 0.5 * (s8_std + s8_neg)
            c3d = _core_norm(mid)
            comp = (
                w["hands"] * means.get("hands", 0.0)
                + w["pose"] * means.get("pose", 0.0)
                + w["multi_entity"] * means.get("multi_entity", 0.0)
                + w["race_skin"] * means.get("race_skin", 0.0)
                + w["niche"] * means.get("niche", 0.0)
                + w["s7b"] * means.get("s7b", 0.0)
                + w["s8"] * s8
                + w["core_3d"] * c3d
            ) / w_sum
            rows_out.append({
                "model_id": mid,
                "name": CRUCIBLE_CORE3D_META.get(mid, {}).get("name", mid),
                "n_tiles": len(m_tiles),
                "hands": round(means.get("hands", 0.0), 4),
                "race_skin": round(means.get("race_skin", 0.0), 4),
                "niche": round(means.get("niche", 0.0), 4),
                "pose": round(means.get("pose", 0.0), 4),
                "multi_entity": round(means.get("multi_entity", 0.0), 4),
                "s7b": round(means.get("s7b", 0.0), 4),
                "s8_std": round(s8_std, 4),
                "s8_neg": round(s8_neg, 4),
                "s8": round(s8, 4),
                "core_3d": round(c3d, 4),
                "weighted": round(comp, 4),
            })
        rows_out.sort(key=lambda x: x["weighted"], reverse=True)
        for rank, row in enumerate(rows_out, 1):
            row["rank"] = rank
        return rows_out

    m1 = _build_meter("meter1_raw_v2")
    m2 = _build_meter("meter2_human_adjusted_all_audited")
    m2b = _build_meter("meter2b_human_explicit_overrides_only")
    m0 = _build_meter("meter0_raw_v1")
    m1_by_id = {r["model_id"]: r["weighted"] for r in m1}
    for r in m2:
        r["delta_vs_meter1"] = round(r["weighted"] - m1_by_id.get(r["model_id"], 0.0), 4)
    for r in m2b:
        r["delta_vs_meter1"] = round(r["weighted"] - m1_by_id.get(r["model_id"], 0.0), 4)
    return {
        "weights": w,
        "meter1_pure_v2_excluding_human": m1,
        "meter2_human_adjusted_on_v2": m2,
        "meter2b_explicit_overrides_only_on_v2": m2b,
        "meter0_raw_v1_reference": m0,
    }


def merge_calibration_reports(merge_paths: List[Path], fixture_path: Path, out_dir: Path) -> int:
    """Merge sharded multi-GPU calibration reports cleanly into one unified report + Meter 1 / Meter 2 standings."""
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    by_pm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    meta: Dict[str, Any] = {}
    wall_max = 0.0
    for p in merge_paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not meta:
            meta = {
                "judge_model": d.get("judge_model"),
                "enable_thinking": d.get("enable_thinking"),
                "owlv2_model": d.get("owlv2_model"),
                "subset": d.get("subset"),
            }
        wall_max = max(wall_max, float(d.get("wall_minutes", 0.0)))
        for r in d.get("per_tile", []):
            by_pm[(r["prompt_id"], r["model_id"])] = r
    per_tile_out = list(by_pm.values())
    pred_scores = {(r["prompt_id"], r["model_id"]): float(r["v2_judge_score"]) for r in per_tile_out}
    bench = evaluate_against_human_benchmark(fixture, pred_scores, use_sym_human=False)
    bench_sym = evaluate_against_human_benchmark(fixture, pred_scores, use_sym_human=True)
    meters = compute_dual_meters(per_tile_out, fixture)

    by_prompt_fp: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"v1_fp": 0, "v2_fp": 0, "v1_fn": 0, "v2_fn": 0, "n": 0})
    for r in per_tile_out:
        d = by_prompt_fp[r["prompt_id"]]
        d["n"] += 1
        d["v1_fp"] += int(bool(r.get("v1_fp")))
        d["v2_fp"] += int(bool(r.get("v2_fp")))
        d["v1_fn"] += int(bool(r.get("v1_fn")))
        d["v2_fn"] += int(bool(r.get("v2_fn")))

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **meta,
        "merged_from": [str(p) for p in merge_paths],
        "n_total_tiles": len(per_tile_out),
        "wall_minutes_max_worker": round(wall_max, 2),
        "benchmark_raw_human": bench,
        "benchmark_sym_human": bench_sym,
        "dual_meters": meters,
        "by_prompt_error_counts": dict(sorted(by_prompt_fp.items())),
        "per_tile": per_tile_out,
    }
    rep_path = out_dir / "audit_v2_calibration_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[MERGED {len(merge_paths)} SHARDS -> {len(per_tile_out)} tiles] Saved -> {rep_path}", flush=True)
    print("\n=== METER 1: PURE AUDIT v2.3 (EXCLUDING HUMAN OVERRIDES) ===", flush=True)
    for row in meters["meter1_pure_v2_excluding_human"]:
        print(f"  #{row['rank']} {row['name']:26s} | weighted={row['weighted']:.4f} | H={row['hands']:.3f} R={row['race_skin']:.3f} N={row['niche']:.3f} P={row['pose']:.3f} M={row['multi_entity']:.3f} S7b={row['s7b']:.3f} S8={row['s8_std']:.2f}/{row['s8_neg']:.2f}", flush=True)
    print("\n=== METER 2: HUMAN-ADJUSTED ON AUDIT v2.3 ===", flush=True)
    for row in meters["meter2_human_adjusted_on_v2"]:
        print(f"  #{row['rank']} {row['name']:26s} | weighted={row['weighted']:.4f} (d={row['delta_vs_meter1']:+.4f}) | H={row['hands']:.3f} R={row['race_skin']:.3f} N={row['niche']:.3f} P={row['pose']:.3f} M={row['multi_entity']:.3f} S7b={row['s7b']:.3f} S8={row['s8_std']:.2f}/{row['s8_neg']:.2f}", flush=True)
    print("\n=== HUMAN BENCHMARK (490 AUDITED TILES) ===", flush=True)
    print(json.dumps({
        "n_tiles": bench.get("n_tiles"),
        "v1": {k: v for k, v in bench.get("v1", {}).items() if k != "by_category"},
        "v2": {k: v for k, v in bench.get("v2", {}).items() if k != "by_category"},
        "v1_fp_fixed": bench.get("v1_fp_fixed"),
        "v1_fn_fixed": bench.get("v1_fn_fixed"),
    }, indent=2), flush=True)
    return 0


def run_calibration(args: argparse.Namespace) -> int:
    if args.merge_reports:
        merge_paths = [Path(p.strip()) for p in args.merge_reports.split(",") if p.strip()]
        return merge_calibration_reports(merge_paths, Path(args.fixture), Path(args.out_dir))

    t0 = time.monotonic()
    fixture_path = Path(args.fixture)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    human_by_pm = {(t["prompt_id"], t["model_id"]): t for t in fixture.get("tiles", [])}
    item_lookup, full_140_items = build_item_lookup()
    requested_models = [m.strip() for m in args.models.split(",") if m.strip()]

    eval_dirs = discover_model_eval_dirs(Path(args.runs_root), requested_models)
    print(f"[AUDIT-V2 CAL] Discovered model tile dirs ({len(eval_dirs)}/{len(requested_models)}):", flush=True)
    for mid, d in sorted(eval_dirs.items()):
        n_png = len(list((d / "tiles").glob("*.png")))
        print(f"  {mid:5s} -> {d} ({n_png} PNG tiles)", flush=True)
    if not eval_dirs:
        print("[ERROR] No tile directories found! Pass --runs-root pointing to saved tiles.", flush=True)
        return 2

    mp_geo_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    v1_score_by_model: Dict[str, Dict[str, float]] = {}
    for mid, d in eval_dirs.items():
        mp_m, sc_m = load_v1_report_maps(d)
        mp_geo_by_model[mid] = mp_m
        v1_score_by_model[mid] = sc_m

    # Build target tile list
    if args.subset == "full_140":
        target_tiles: List[Dict[str, Any]] = []
        for mid in [m for m in requested_models if m in eval_dirs]:
            for it in full_140_items:
                pid = it["id"]
                h_rec = human_by_pm.get((pid, mid))
                v1_sc = float(h_rec["v1_judge_score"]) if h_rec else float(v1_score_by_model.get(mid, {}).get(pid, 0.0))
                target_tiles.append({
                    "prompt_id": pid,
                    "model_id": mid,
                    "category": wb_category(it),
                    "v1_judge_score": v1_sc,
                    "human_score": float(h_rec["human_score"]) if h_rec else None,
                    "human_audited": h_rec is not None,
                    "v1_fp": bool(h_rec["v1_fp"]) if h_rec else False,
                    "v1_fn": bool(h_rec["v1_fn"]) if h_rec else False,
                    "defects": list(h_rec["defects"]) if h_rec else [],
                    "human_note": str(h_rec["human_note"]) if h_rec else "",
                })
    else:
        if args.subset == "hard_fps":
            allow_pids = set(HARD_FP_STRESS_PROMPTS)
        elif args.subset == "v1_errors":
            allow_pids = {t["prompt_id"] for t in fixture["tiles"] if t["v1_fp"] or t["v1_fn"]}
        else:
            allow_pids = {t["prompt_id"] for t in fixture["tiles"]}
        target_tiles = [
            {**t, "human_audited": True}
            for t in fixture["tiles"]
            if t["model_id"] in eval_dirs and t["prompt_id"] in allow_pids and (not args.only_v1_fp or t["v1_fp"])
        ]

    if args.max_tiles > 0:
        target_tiles = target_tiles[: int(args.max_tiles)]
    print(
        f"[AUDIT-V2 CAL] Selected {len(target_tiles)} tiles "
        f"(subset={args.subset}, models={sorted(eval_dirs.keys())}, judge={args.judge_model}, thinking={not args.no_thinking})",
        flush=True,
    )

    if args.mp_python:
        enrich_pose_mp_hands(args.mp_python, target_tiles, eval_dirs, item_lookup, mp_geo_by_model)

    # Optional warm reuse of already-evaluated tiles from a matching report or per-model checkpoints
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pm_dir = out_dir / "per_model"
    pm_dir.mkdir(parents=True, exist_ok=True)

    reused_by_pm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    reuse_sources: List[Path] = []
    if args.reuse_report and Path(args.reuse_report).is_file():
        reuse_sources.append(Path(args.reuse_report))
    for p in sorted(pm_dir.glob("*.json")):
        reuse_sources.append(p)
    for src in reuse_sources:
        try:
            prev = json.loads(src.read_text(encoding="utf-8"))
        except Exception:
            continue
        if prev.get("judge_model") == args.judge_model and bool(prev.get("enable_thinking")) == (not args.no_thinking):
            for r in prev.get("per_tile", []):
                rv = r.get("v2_raw_verdict")
                if isinstance(rv, dict) and not rv.get("_parse_error"):
                    reused_by_pm[(r["prompt_id"], r["model_id"])] = {
                        "v2_raw_verdict": rv,
                        "owlv2_flags": r.get("owlv2_flags", []),
                    }
    if reused_by_pm:
        print(f"[AUDIT-V2 CAL] Reusing {len(reused_by_pm)} verified tiles from prior checkpoints", flush=True)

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
            if idx % 40 == 0 or idx == len(fresh_tiles):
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
            "flagged_on_human_fail": sum(1 for r in flagged_rows if r["human_score"] is not None and r["human_score"] <= 0.45),
            "flagged_on_human_pass": sum(1 for r in flagged_rows if r["human_score"] is not None and r["human_score"] >= 0.70),
            "rows": flagged_rows,
        }
        (out_dir / "audit_v2_detector_only.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
        return 0

    # Stage 2 & 3: Score fresh tiles model-by-model (saving incremental per_model/<mid>.json checkpoints!)
    fresh_verdicts_by_pm: Dict[Tuple[str, str], Dict[str, Any]] = {}
    used_backend = args.judge_backend
    if fresh_tiles:
        t_vlm = time.monotonic()
        print(
            f"[AUDIT-V2 CAL · STAGE 2] Loading VLM judge {args.judge_model} "
            f"(backend={args.judge_backend}, enable_thinking={not args.no_thinking}, bs={args.batch_size})...",
            flush=True,
        )
        judge = create_audit_v2_judge(
            model_id=args.judge_model,
            backend=args.judge_backend,
            enable_thinking=(not args.no_thinking),
            tensor_parallel_size=int(args.vllm_tp),
            max_model_len=int(args.vllm_max_model_len),
            max_num_seqs=int(args.vllm_max_num_seqs),
            gpu_memory_utilization=float(args.vllm_gpu_util),
            use_mtp=bool(args.vllm_mtp),
        )
        used_backend = getattr(judge, "backend_name", args.judge_backend)
        is_vllm = used_backend == "vllm"
        bs = int(args.batch_size)
        done_global = 0
        total_fresh = len(fresh_tiles)

        models_in_fresh = []
        for t in fresh_tiles:
            if t["model_id"] not in models_in_fresh:
                models_in_fresh.append(t["model_id"])

        for mid in models_in_fresh:
            t_mid = time.monotonic()
            m_tiles = [t for t in fresh_tiles if t["model_id"] == mid]
            image_groups: List[List[Image.Image]] = []
            prompts: List[str] = []
            valid_m: List[Dict[str, Any]] = []
            for t in m_tiles:
                pid = t["prompt_id"]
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
                valid_m.append(t)

            # On vLLM, submit ALL tiles of the model in ONE continuous-batching pass so GPU stays saturated!
            step_bs = len(valid_m) if is_vllm else bs
            m_per_tile: List[Dict[str, Any]] = []
            for i0 in range(0, len(valid_m), max(1, step_bs)):
                i1 = min(len(valid_m), i0 + max(1, step_bs))
                chunk_v = judge.ask_batch_multiview_json(
                    image_groups[i0:i1],
                    prompts[i0:i1],
                    batch_size=max(1, step_bs),
                    max_new_tokens=int(args.max_new_tokens),
                )
                for t, rv in zip(valid_m[i0:i1], chunk_v):
                    key = (t["prompt_id"], mid)
                    fresh_verdicts_by_pm[key] = rv
                    item = item_lookup[t["prompt_id"]]
                    mp_geo = mp_geo_by_model.get(mid, {}).get(t["prompt_id"], {})
                    det_info = det_by_pm.get(key, {})
                    scored = score_v2_verdict(item, rv, mp_geo=mp_geo, det_info=det_info)
                    hs = t["human_score"]
                    m_per_tile.append({
                        "prompt_id": t["prompt_id"],
                        "model_id": mid,
                        "category": t["category"],
                        "v1_judge_score": t["v1_judge_score"],
                        "v2_judge_score": float(scored["final_score"]),
                        "human_score": hs,
                        "human_audited": bool(t.get("human_audited")),
                        "v1_fp": t["v1_fp"],
                        "v1_fn": t["v1_fn"],
                        "v2_fp": bool(hs is not None and float(scored["final_score"]) >= 0.70 and hs <= 0.45),
                        "v2_fn": bool(hs is not None and float(scored["final_score"]) <= 0.40 and hs >= 0.70),
                        "human_defects": t["defects"],
                        "human_note": t["human_note"],
                        "v2_failure_reasons": scored.get("failure_reasons", []),
                        "v2_defects_found": scored.get("defects_found", []),
                        "owlv2_flags": det_info.get("flags", []),
                        "v2_raw_verdict": scored,
                    })
                done_global += (i1 - i0)
                if is_vllm or done_global % max(bs, 24) == 0 or done_global == total_fresh or i1 == len(valid_m):
                    el = time.monotonic() - t_vlm
                    m_el = time.monotonic() - t_mid
                    rate = el / max(1, done_global)
                    rem = (total_fresh - done_global) * rate / 60.0
                    print(
                        f"  [VLM:{used_backend} {mid}] {done_global:3d}/{total_fresh} | "
                        f"model={m_el:.1f}s ({m_el/max(1,len(valid_m)):.2f}s/tile) | avg={rate:.2f}s/tile | ETA={rem:.1f}m",
                        flush=True,
                    )

            # Persist per-model checkpoint immediately!
            (pm_dir / f"{mid}.json").write_text(json.dumps({
                "model_id": mid,
                "judge_model": args.judge_model,
                "judge_backend": used_backend,
                "enable_thinking": not args.no_thinking,
                "per_tile": m_per_tile,
            }, indent=2), encoding="utf-8")
            print(f"  [CKPT] Saved incremental checkpoint -> {pm_dir / f'{mid}.json'} ({len(m_per_tile)} tiles)", flush=True)

    # Stage 4: Assemble final report + benchmark + dual meters!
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
        hs = t["human_score"]
        per_tile_out.append({
            "prompt_id": pid,
            "model_id": mid,
            "category": t["category"],
            "v1_judge_score": t["v1_judge_score"],
            "v2_judge_score": float(scored["final_score"]),
            "human_score": hs,
            "human_audited": bool(t.get("human_audited")),
            "v1_fp": t["v1_fp"],
            "v1_fn": t["v1_fn"],
            "v2_fp": bool(hs is not None and float(scored["final_score"]) >= 0.70 and hs <= 0.45),
            "v2_fn": bool(hs is not None and float(scored["final_score"]) <= 0.40 and hs >= 0.70),
            "human_defects": t["defects"],
            "human_note": t["human_note"],
            "v2_failure_reasons": scored.get("failure_reasons", []),
            "v2_defects_found": scored.get("defects_found", []),
            "owlv2_flags": owl_flags,
            "v2_raw_verdict": scored,
        })

    bench = evaluate_against_human_benchmark(fixture, pred_scores, use_sym_human=False)
    bench_sym = evaluate_against_human_benchmark(fixture, pred_scores, use_sym_human=True)
    meters = compute_dual_meters(per_tile_out, fixture)

    by_prompt_fp: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"v1_fp": 0, "v2_fp": 0, "v1_fn": 0, "v2_fn": 0, "n": 0})
    for r in per_tile_out:
        d = by_prompt_fp[r["prompt_id"]]
        d["n"] += 1
        d["v1_fp"] += int(r["v1_fp"])
        d["v2_fp"] += int(r["v2_fp"])
        d["v1_fn"] += int(r["v1_fn"])
        d["v2_fn"] += int(r["v2_fn"])

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "judge_model": args.judge_model,
        "judge_backend": used_backend,
        "enable_thinking": not args.no_thinking,
        "owlv2_model": None if args.skip_owlv2 else args.owlv2_model,
        "subset": args.subset,
        "n_total_tiles": len(per_tile_out),
        "wall_minutes": round((time.monotonic() - t0) / 60.0, 2),
        "benchmark_raw_human": bench,
        "benchmark_sym_human": bench_sym,
        "dual_meters": meters,
        "by_prompt_error_counts": dict(sorted(by_prompt_fp.items())),
        "per_tile": per_tile_out,
    }
    rep_path = out_dir / "audit_v2_calibration_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ AUDIT V1 vs AUDIT V2 CALIBRATION VERDICT ================", flush=True)
    print(json.dumps({
        "judge_model": args.judge_model,
        "judge_backend": used_backend,
        "enable_thinking": not args.no_thinking,
        "wall_minutes": report["wall_minutes"],
        "n_total_tiles": len(per_tile_out),
        "n_human_audited": bench.get("n_tiles", 0),
        "v1": {k: v for k, v in bench.get("v1", {}).items() if k != "by_category"},
        "v2": {k: v for k, v in bench.get("v2", {}).items() if k != "by_category"},
        "v1_fp_fixed": bench.get("v1_fp_fixed"),
        "v1_fn_fixed": bench.get("v1_fn_fixed"),
    }, indent=2), flush=True)
    print(f"[AUDIT-V2 CAL COMPLETE] Saved -> {rep_path}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture", default=str(_ROOT_DIR / "tests" / "fixtures" / "crucible_human_audit_v1.json"))
    ap.add_argument("--runs-root", default="/workspace/runs")
    ap.add_argument("--out-dir", default="/workspace/runs/audit_v2_calibration")
    ap.add_argument("--subset", default="hard_fps", choices=["hard_fps", "v1_errors", "all_audited", "full_140"])
    ap.add_argument("--models", default="r3,arm0,arm1,arm2,arm3,arm4,arm5")
    ap.add_argument("--only-v1-fp", action="store_true")
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--judge-model", default="Qwen/Qwen3.5-27B-FP8")
    ap.add_argument("--judge-backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--vllm-tp", type=int, default=1)
    ap.add_argument("--vllm-max-model-len", type=int, default=8192)
    ap.add_argument("--vllm-max-num-seqs", type=int, default=64)
    ap.add_argument("--vllm-gpu-util", type=float, default=0.88)
    ap.add_argument("--vllm-mtp", action="store_true", default=False)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=720)
    ap.add_argument("--full-max-side", type=int, default=896)
    ap.add_argument("--roi-size", type=int, default=512)
    ap.add_argument("--owlv2-model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--skip-owlv2", action="store_true")
    ap.add_argument("--detector-only", action="store_true")
    ap.add_argument("--mp-python", default="", help="Optional isolated MediaPipe venv python to run MediaPipe Hands on pose/crouch tiles.")
    ap.add_argument("--reuse-report", default="", help="Optional path to a prior report JSON with matching judge_model to reuse already-scored tiles.")
    ap.add_argument("--merge-reports", default="", help="Comma-separated shard report JSONs to merge into one unified report + Meter 1/2 standings.")
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_calibration(parse_args()))
