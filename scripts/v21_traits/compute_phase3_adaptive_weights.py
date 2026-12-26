#!/usr/bin/env python3
"""Phase 3 Outcome-Adaptive Weighting Calculator (`v2.0 -> v2.1 R1 -> v2.1 R2`).

Reads the Phase 0 baseline trait report JSON (`s_c^(0)`) and Phase 2 Round 1 Unified Trait Eval JSON
(`s_c^(1)` + Core v2 preservation delta `Delta p_orig^(1)`), computes per-leaf empirical training
effectiveness `eta_c^(1) = (s_c^(1) - s_c^(0)) / max(1e-3, 1.0 - s_c^(0))`, and emits a deterministic
`leaf_weight_mults.json` + `--replay-frac` / `--bg-teacher-weight` recommendation following Rules A-D:
  - Rule A (Stubborn Weakness, `s_c^(1) < 0.70` & low `eta_c^(1)`): boost leaf `1.6x-2.2x`
  - Rule B (Strong Progress, `0.70 <= s_c^(1) < 0.85`): keep leaf steady `1.0x-1.2x`
  - Rule C (Saturated Win, `s_c^(1) >= 0.88`): gently taper leaf to `0.65x-0.80x` to free budget
  - Rule D (Preservation Guard, `Delta p_orig^(1) < -0.02`): raise replay fraction `0.30 -> 0.40`
    and frozen-teacher anchor (`bg_teacher_weight` `0.10 -> 0.14`, `replay_teacher_weight` `0.15 -> 0.22`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def compute_adaptive_weights(
    phase0_report: Dict[str, Any],
    phase2_report: Dict[str, Any],
    *,
    core_v2_delta: float = 0.0,
) -> Dict[str, Any]:
    s0_map: Dict[str, float] = {}
    s1_map: Dict[str, float] = {}

    def _collect_subcats(rep: Dict[str, Any]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        by_sub = rep.get("by_subcategory") or {}
        for k, v in by_sub.items():
            if isinstance(v, dict):
                sc = v.get("mean_score") if v.get("mean_score") is not None else v.get("score")
            else:
                sc = v
            if sc is not None:
                out[str(k)] = float(sc)
        # Also collect per-item subcategories if by_subcategory absent
        if not out:
            buckets: Dict[str, list] = {}
            for it in rep.get("items") or []:
                sub = str(it.get("subcategory") or "")
                sc = it.get("final_score") if it.get("final_score") is not None else it.get("score")
                if sub and sc is not None:
                    buckets.setdefault(sub, []).append(float(sc))
            for k, vals in buckets.items():
                out[k] = sum(vals) / max(1, len(vals))
        return out

    s0_map = _collect_subcats(phase0_report)
    s1_map = _collect_subcats(phase2_report)

    leaf_mults: Dict[str, float] = {}
    diagnostics: Dict[str, Dict[str, Any]] = {}
    for leaf in sorted(set(s0_map.keys()) | set(s1_map.keys())):
        s0 = float(s0_map.get(leaf, 0.40))
        s1 = float(s1_map.get(leaf, s0))
        eta = (s1 - s0) / max(0.05, 1.0 - s0)
        if s1 < 0.65:
            rule, mult = ("A_stubborn_boost", 2.10 if eta < 0.35 else 1.65)
        elif s1 < 0.78:
            rule, mult = ("B_progress_hold", 1.25 if eta < 0.45 else 1.05)
        elif s1 < 0.88:
            rule, mult = ("B_near_gate", 1.00)
        else:
            rule, mult = ("C_saturated_taper", 0.70)
        leaf_mults[leaf] = round(mult, 3)
        diagnostics[leaf] = {
            "s0": round(s0, 4),
            "s1": round(s1, 4),
            "delta": round(s1 - s0, 4),
            "eta": round(eta, 4),
            "rule": rule,
            "mult": round(mult, 3),
        }

    # Rule D: Preservation Guard
    if core_v2_delta < -0.02:
        replay_frac = 0.40
        bg_tw = 0.14
        rep_tw = 0.22
        rule_d = "TRIGGERED_BOOST_REPLAY_ANCHOR"
    else:
        replay_frac = 0.30
        bg_tw = 0.10
        rep_tw = 0.15
        rule_d = "CLEAR_NOMINAL"

    return {
        "leaf_weight_mults": leaf_mults,
        "recommended_hparams": {
            "replay_frac": replay_frac,
            "bg_teacher_weight": bg_tw,
            "replay_teacher_weight": rep_tw,
            "lr": 1.5e-5,
            "steps": 3000,
            "rule_d_status": rule_d,
            "core_v2_delta": round(float(core_v2_delta), 4),
        },
        "diagnostics": diagnostics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase0-json", required=True)
    ap.add_argument("--phase2-json", required=True)
    ap.add_argument("--core-v2-delta", type=float, default=0.0)
    ap.add_argument("--out-leaf-json", required=True)
    ap.add_argument("--out-report-json", required=True)
    args = ap.parse_args()

    p0 = json.loads(Path(args.phase0_json).read_text(encoding="utf-8"))
    p2 = json.loads(Path(args.phase2_json).read_text(encoding="utf-8"))
    res = compute_adaptive_weights(p0, p2, core_v2_delta=float(args.core_v2_delta))

    Path(args.out_leaf_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_leaf_json).write_text(json.dumps(res["leaf_weight_mults"], indent=2), encoding="utf-8")
    Path(args.out_report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["recommended_hparams"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
