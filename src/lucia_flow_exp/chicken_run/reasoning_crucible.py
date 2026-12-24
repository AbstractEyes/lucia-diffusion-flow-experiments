"""Shared Core v2 Three-Level Reasoning Strength (`off/quick/medium/deep` + `uncond`) Training Primitives.

Reused identically by:
  1. Small-scale `256px` / `512px` Three-Level Reasoning Crucible ablations (`Arm R0 / R1`)
  2. Full `1024px` `chicken-run-v2` production DDP trainer

Enforces all engineering & collaboration invariants:
  - Deterministic dataloader text sanitization (`saturd4ym0rning` stripped, clean commas/spaces).
  - Cryptographic cache & manifest provenance (`compute_cache_provenance_digest`) so smoke and
    production caches NEVER silently collide on directory prefix or stale `READY` markers.
  - Balanced 4-mode conditioning mix (`uncond` + `text-only` + `scene-only(q/m/d)` + `dual(q/m/d)`
    + `30% facet-only`) with explicit `reasoning_level in {0, 1, 2, 3}`.
  - Clean separation between real inference `full_uncond` (`3D=off`) and matched-geometry evaluation
    plans (`U|geom, T|geom, D|geom, TD|geom` at identical `geometry_on=True` or `geometry_on=False`)
    so 4-corner algebra and claimed depth gains NEVER absorb an accidental geometry-on delta.
  - True warmup-freeze helper (`clear_frozen_grads_to_none`) clearing frozen trunk `.grad = None`
    prior to `optimizer.step()` so Muon/AdamW weight decay and step state NEVER mutate frozen tensors.
  - Fail-closed, unrounded paired validation MSE evaluator (`summarize_monotonic_depth_mse`) with
    exact ordered `sample_id` + `(timestep, noise, geometry_mode)` pairing verification and paired
    mean/std/95%-CI/win-rate diagnostics.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from geofractal.model.unified_flow_dit.lucia_scene import (
    REASONING_DEPTH_TO_LEVEL,
    REASONING_LEVELS,
)

_TRIGGER_LEAK_RE = re.compile(r"\bsaturd4ym0rning\b", re.IGNORECASE)
_MULTI_COMMA_RE = re.compile(r"(?:\s*,\s*){2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

REQUIRED_DEPTH_CONDITIONS: Tuple[str, ...] = ("uncond", "text_only", "quick", "medium", "deep")


def sanitize_prompt_text(text: str) -> str:
    """Strip leaked LoRA triggers (`saturd4ym0rning`) cleanly without mutating SceneDoc newlines."""
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = _TRIGGER_LEAK_RE.sub("", raw)
    out_lines: List[str] = []
    for ln in cleaned.splitlines():
        s = _MULTI_COMMA_RE.sub(", ", ln)
        s = re.sub(r"^\s*,\s*", "", s)
        s = re.sub(r",\s*\.", ".", s)
        s = _MULTI_SPACE_RE.sub(" ", s).strip()
        out_lines.append(s)
    return "\n".join(out_lines).strip()


@dataclass(frozen=True)
class ThreeLevelModalityMix:
    """Training-time modality & reasoning-depth distribution (sums to 1.0)."""

    p_uncond: float = 0.10          # Pure CFG unconditional (text=" ", scene=off, level=0, 3D=off)
    p_text_only: float = 0.20       # Plain English/Booru text only (scene=off, level=0) -> anchors v(text, empty)
    p_scene_only: float = 0.20      # Standalone SceneDoc (text=" ", level in {1,2,3}) -> Pentachoron authority
    p_dual: float = 0.50            # Full Dual Text + SceneDoc (level in {1,2,3})
    p_depth_quick: float = 0.25     # Conditional split among active SceneDoc steps
    p_depth_medium: float = 0.35
    p_depth_deep: float = 0.40
    p_facet_only: float = 0.30      # Among active SceneDoc steps, expose ONLY the 5 Pentachoron vertices

    def validate(self) -> None:
        m_sum = self.p_uncond + self.p_text_only + self.p_scene_only + self.p_dual
        d_sum = self.p_depth_quick + self.p_depth_medium + self.p_depth_deep
        if abs(m_sum - 1.0) > 1e-6:
            raise ValueError(f"Modality probabilities must sum to 1.0, got {m_sum}")
        if abs(d_sum - 1.0) > 1e-6:
            raise ValueError(f"Depth probabilities must sum to 1.0, got {d_sum}")


@dataclass(frozen=True)
class SampledConditioningPlan:
    """Per-sample conditioning decision for one training or evaluation step."""

    mode: str                 # "uncond" | "text_only" | "scene_only" | "dual" | "full_uncond"
    use_text: bool
    use_scene: bool
    use_3d: bool              # For training: whether 3D curriculum is allowed; for eval: exact 3D on/off
    reasoning_level: int      # 0=off, 1=quick, 2=medium, 3=deep
    depth_name: str           # "off" | "quick" | "medium" | "deep"
    facet_only: bool
    geometry_mode: str = "curriculum_mixed"  # "3d_off" | "3d_on" | "full_uncond_3d_off" | "curriculum_mixed"


def sample_modality_and_depth(
    rng: random.Random,
    mix: ThreeLevelModalityMix = ThreeLevelModalityMix(),
    *,
    available_depths: Tuple[bool, bool, bool] = (True, True, True),
) -> SampledConditioningPlan:
    """Draw one sample's modality mode, reasoning depth (`0..3`), and facet-only mask cleanly."""
    u = rng.random()
    if u < mix.p_uncond:
        return SampledConditioningPlan(
            mode="uncond",
            use_text=False,
            use_scene=False,
            use_3d=False,
            reasoning_level=0,
            depth_name="off",
            facet_only=False,
            geometry_mode="full_uncond_3d_off",
        )
    if u < mix.p_uncond + mix.p_text_only:
        return SampledConditioningPlan(
            mode="text_only",
            use_text=True,
            use_scene=False,
            use_3d=True,
            reasoning_level=0,
            depth_name="off",
            facet_only=False,
            geometry_mode="curriculum_mixed",
        )

    is_scene_only = u < (mix.p_uncond + mix.p_text_only + mix.p_scene_only)
    mode = "scene_only" if is_scene_only else "dual"

    weights = [
        mix.p_depth_quick if available_depths[0] else 0.0,
        mix.p_depth_medium if available_depths[1] else 0.0,
        mix.p_depth_deep if available_depths[2] else 0.0,
    ]
    w_tot = sum(weights)
    if w_tot <= 0.0:
        return SampledConditioningPlan(
            mode="text_only",
            use_text=True,
            use_scene=False,
            use_3d=True,
            reasoning_level=0,
            depth_name="off",
            facet_only=False,
            geometry_mode="curriculum_mixed",
        )
    r = rng.random() * w_tot
    if r < weights[0]:
        lvl, dname = 1, "quick"
    elif r < weights[0] + weights[1]:
        lvl, dname = 2, "medium"
    else:
        lvl, dname = 3, "deep"

    return SampledConditioningPlan(
        mode=mode,
        use_text=not is_scene_only,
        use_scene=True,
        use_3d=True,
        reasoning_level=lvl,
        depth_name=dname,
        facet_only=(rng.random() < mix.p_facet_only),
        geometry_mode="curriculum_mixed",
    )


def build_matched_geometry_eval_plans(geometry_on: bool) -> Dict[str, SampledConditioningPlan]:
    """Build exact matched-geometry evaluation branches (`U|g, T|g, D|g, TD|g`) at fixed `geometry_on`.

    Guarantees that 4-corner bilinear comparisons (`U|g, T|g, D|g, TD|g`) and depth sweeps
    (`U|g, T|g, quick|g, medium|g, deep|g`) NEVER accidentally mix a geometry-on delta into
    text or reasoning-depth differences.
    """
    g_on = bool(geometry_on)
    g_tag = "3d_on" if g_on else "3d_off"
    return {
        "uncond": SampledConditioningPlan(
            mode="uncond", use_text=False, use_scene=False, use_3d=g_on,
            reasoning_level=0, depth_name="off", facet_only=False, geometry_mode=g_tag,
        ),
        "text_only": SampledConditioningPlan(
            mode="text_only", use_text=True, use_scene=False, use_3d=g_on,
            reasoning_level=0, depth_name="off", facet_only=False, geometry_mode=g_tag,
        ),
        "scene_quick": SampledConditioningPlan(
            mode="scene_only", use_text=False, use_scene=True, use_3d=g_on,
            reasoning_level=1, depth_name="quick", facet_only=False, geometry_mode=g_tag,
        ),
        "scene_medium": SampledConditioningPlan(
            mode="scene_only", use_text=False, use_scene=True, use_3d=g_on,
            reasoning_level=2, depth_name="medium", facet_only=False, geometry_mode=g_tag,
        ),
        "scene_deep": SampledConditioningPlan(
            mode="scene_only", use_text=False, use_scene=True, use_3d=g_on,
            reasoning_level=3, depth_name="deep", facet_only=False, geometry_mode=g_tag,
        ),
        "quick": SampledConditioningPlan(
            mode="dual", use_text=True, use_scene=True, use_3d=g_on,
            reasoning_level=1, depth_name="quick", facet_only=False, geometry_mode=g_tag,
        ),
        "medium": SampledConditioningPlan(
            mode="dual", use_text=True, use_scene=True, use_3d=g_on,
            reasoning_level=2, depth_name="medium", facet_only=False, geometry_mode=g_tag,
        ),
        "deep": SampledConditioningPlan(
            mode="dual", use_text=True, use_scene=True, use_3d=g_on,
            reasoning_level=3, depth_name="deep", facet_only=False, geometry_mode=g_tag,
        ),
    }


def build_full_uncond_eval_plan() -> SampledConditioningPlan:
    """Real inference full-unconditional branch (`text=off, scene=off, 3D=off`), tracked separately."""
    return SampledConditioningPlan(
        mode="full_uncond",
        use_text=False,
        use_scene=False,
        use_3d=False,
        reasoning_level=0,
        depth_name="off",
        facet_only=False,
        geometry_mode="full_uncond_3d_off",
    )


def build_pairing_metadata(
    *,
    sample_ids: Sequence[str],
    timesteps: Sequence[float],
    noise_digest: str,
    geometry_mode: str,
) -> Dict[str, Any]:
    """Build deterministic pairing metadata verifying identical samples, timesteps, noise, and geometry."""
    h_t = hashlib.sha256()
    for t in timesteps:
        h_t.update(f"{float(t):.8f}\n".encode("utf-8"))
    h_id = hashlib.sha256()
    for sid in sample_ids:
        h_id.update(f"{sid}\n".encode("utf-8"))
    return {
        "n_samples": len(sample_ids),
        "ordered_sample_ids_sha256": h_id.hexdigest(),
        "timestep_hash": h_t.hexdigest(),
        "noise_hash": str(noise_digest),
        "geometry_mode": str(geometry_mode),
    }


def compute_cache_provenance_digest(
    *,
    ordered_sample_ids: Sequence[str],
    resolution: int,
    triple_depth_sha256: str,
    weights_v2_sha256: str,
    latent_mean: Sequence[float],
    latent_std: Sequence[float],
    text_encoder_id: str,
    scene_encoder_version: str = "lucia_2b_v12_triple_depth_v1",
    cache_kind: str = "crucible",
    extra_bindings: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding a tensor cache to its exact inputs & normalization."""
    h = hashlib.sha256()
    header: Dict[str, Any] = {
        "cache_kind": str(cache_kind),
        "resolution": int(resolution),
        "n_rows": len(ordered_sample_ids),
        "triple_depth_sha256": str(triple_depth_sha256),
        "weights_v2_sha256": str(weights_v2_sha256),
        "latent_mean": [round(float(x), 6) for x in latent_mean],
        "latent_std": [round(float(x), 6) for x in latent_std],
        "text_encoder_id": str(text_encoder_id),
        "scene_encoder_version": str(scene_encoder_version),
    }
    if extra_bindings:
        header["extra_bindings"] = extra_bindings
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    h.update(b"\n--IDS--\n")
    for sid in ordered_sample_ids:
        h.update(str(sid).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def verify_or_invalidate_cache_manifest(cache_dir: Path, expected_digest: str) -> bool:
    """Return True ONLY if `cache_dir/cache_provenance.json` matches `expected_digest` and `READY` exists."""
    prov_p = cache_dir / "cache_provenance.json"
    ready_p = cache_dir / "READY"
    if not (prov_p.is_file() and ready_p.is_file()):
        return False
    try:
        data = json.loads(prov_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(data.get("provenance_sha256") or "") == str(expected_digest)


def clear_frozen_grads_to_none(frozen_params: Iterable[nn.Parameter]) -> int:
    """Clear gradients of frozen parameters strictly to `None` before `optimizer.step()`.

    Prevents Muon/AdamW weight decay or optimizer state advancement on frozen trunk tensors
    during organ/toggle warmup (enforcing bmo's warmup-freeze invariant).
    """
    n = 0
    for p in frozen_params:
        if p.grad is not None:
            p.grad = None
        n += 1
    return n


def compute_param_fingerprint(params: Iterable[nn.Parameter]) -> str:
    """Fast SHA-256 fingerprint over detached parameter tensors to prove bit-exact freeze invariance."""
    h = hashlib.sha256()
    for p in params:
        t = p.detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _paired_delta_stats(better_vals: Sequence[float], worse_vals: Sequence[float]) -> Dict[str, Any]:
    """Compute exact unrounded paired per-sample difference (`better - worse`, negative = improvement)."""
    n = len(better_vals)
    diffs = [float(a) - float(b) for a, b in zip(better_vals, worse_vals)]
    mean_d = sum(diffs) / float(n)
    if n > 1:
        var_d = sum((d - mean_d) ** 2 for d in diffs) / float(n - 1)
        std_d = math.sqrt(max(0.0, var_d))
    else:
        std_d = 0.0
    hw95 = 1.96 * std_d / math.sqrt(float(n))
    wins = sum(1 for d in diffs if d < 0.0)
    ties = sum(1 for d in diffs if d == 0.0)
    return {
        "n_pairs": n,
        "mean_delta_exact": mean_d,
        "mean_delta": round(mean_d, 6),
        "std_delta": round(std_d, 6),
        "ci95": [round(mean_d - hw95, 6), round(mean_d + hw95, 6)],
        "win_rate_pct": round(100.0 * wins / float(n), 2),
        "tie_rate_pct": round(100.0 * ties / float(n), 2),
    }


compute_paired_delta_stats = _paired_delta_stats


@torch.no_grad()
def summarize_monotonic_depth_mse(
    mse_by_condition: Mapping[str, Sequence[float]],
    *,
    sample_ids_by_condition: Optional[Mapping[str, Sequence[str]]] = None,
    pairing_metadata_by_condition: Optional[Mapping[str, Mapping[str, Any]]] = None,
    required_conditions: Sequence[str] = REQUIRED_DEPTH_CONDITIONS,
    strict: bool = False,
) -> Dict[str, Any]:
    """Fail-closed paired validation MSE summary across matched-noise, matched-geometry conditions.

    Validation rules (any violation yields `valid=False` and `strict_monotonic_chain=False`, or raises
    `ValueError` when `strict=True`):
      1. `mse_by_condition` must be non-empty and contain every condition in `required_conditions`.
      2. Every condition sequence must be non-empty and have the EXACT same length `N` (no truncation).
      3. Every MSE value must be finite (`math.isfinite`).
      4. When `strict=True`, BOTH `sample_ids_by_condition` AND `pairing_metadata_by_condition` are
         REQUIRED (a strict paired pass cannot succeed without executed IDs & pairing hashes).
      5. When `sample_ids_by_condition` is provided, every condition must have unique, non-empty,
         EXACTLY equal ordered `sample_ids` of length `N`.
      6. When `pairing_metadata_by_condition` is provided, every condition must agree identically on
         `timestep_hash`, `noise_hash`, and `geometry_mode` (prevents mixing `full_uncond` 3D=off
         into a `3d_on` matched-geometry delta).
      7. Ordering compares UNROUNDED `float64` means and is explicitly marked descriptive (independent
         SceneDoc extractions are not guaranteed nested, and visual/geometry adherence matters too).
    """
    errors: List[str] = []
    req = tuple(required_conditions)

    if not mse_by_condition:
        errors.append("mse_by_condition is empty.")
    missing_conds = [k for k in req if k not in mse_by_condition]
    if missing_conds:
        errors.append(f"Missing required condition(s): {missing_conds}")
    if strict:
        if sample_ids_by_condition is None:
            errors.append("strict=True requires sample_ids_by_condition from executed batches.")
        if pairing_metadata_by_condition is None:
            errors.append("strict=True requires pairing_metadata_by_condition (timestep/noise/geometry hashes).")

    # Convert and check finiteness + exact length equality across ALL provided conditions
    clean_vals: Dict[str, List[float]] = {}
    lengths: Dict[str, int] = {}
    for k, seq in mse_by_condition.items():
        vals = [float(x) for x in seq]
        lengths[k] = len(vals)
        if len(vals) == 0:
            errors.append(f"Condition '{k}' has 0 samples.")
        non_fin = [i for i, v in enumerate(vals) if not math.isfinite(v)]
        if non_fin:
            errors.append(f"Condition '{k}' has {len(non_fin)} non-finite value(s) (first idx={non_fin[0]}).")
        clean_vals[k] = vals

    unique_lens = set(lengths.values())
    if len(unique_lens) > 1:
        errors.append(f"Unequal condition lengths (refusing silent truncation): {lengths}")
    n_samples = next(iter(unique_lens)) if len(unique_lens) == 1 else 0

    # Verify exact ordered sample_ids when supplied
    if sample_ids_by_condition is not None:
        ref_ids: Optional[List[str]] = None
        ref_k: Optional[str] = None
        for k in mse_by_condition.keys():
            if k not in sample_ids_by_condition:
                errors.append(f"sample_ids_by_condition missing key '{k}'.")
                continue
            ids_k = [str(x).strip() for x in sample_ids_by_condition[k]]
            if len(ids_k) != lengths[k]:
                errors.append(f"sample_ids length mismatch for '{k}': {len(ids_k)} vs {lengths[k]}")
            if any(not s for s in ids_k):
                errors.append(f"Empty sample_id found in '{k}'.")
            if len(set(ids_k)) != len(ids_k):
                errors.append(f"Duplicate sample_ids found in '{k}'.")
            if ref_ids is None:
                ref_ids, ref_k = ids_k, k
            elif ids_k != ref_ids:
                errors.append(f"Ordered sample_ids mismatch between '{ref_k}' and '{k}'.")

    # Verify exact paired timestep/noise/geometry metadata when supplied
    shared_geometry_mode: Optional[str] = None
    if pairing_metadata_by_condition is not None:
        ref_meta: Optional[Mapping[str, Any]] = None
        ref_mk: Optional[str] = None
        for k in mse_by_condition.keys():
            if k not in pairing_metadata_by_condition:
                errors.append(f"pairing_metadata_by_condition missing key '{k}'.")
                continue
            m = pairing_metadata_by_condition[k]
            for fld in ("timestep_hash", "noise_hash", "geometry_mode"):
                if not str(m.get(fld) or "").strip():
                    errors.append(f"pairing_metadata['{k}'] missing required field '{fld}'.")
            if ref_meta is None:
                ref_meta, ref_mk = m, k
                shared_geometry_mode = str(m.get("geometry_mode") or "")
            else:
                for fld in ("timestep_hash", "noise_hash", "geometry_mode"):
                    if str(m.get(fld) or "") != str(ref_meta.get(fld) or ""):
                        errors.append(
                            f"Pairing metadata mismatch on '{fld}' between '{ref_mk}' "
                            f"({ref_meta.get(fld)}) and '{k}' ({m.get(fld)})."
                        )

    if errors:
        if strict:
            raise ValueError("Invalid paired depth MSE evaluation: " + " | ".join(errors))
        return {
            "valid": False,
            "errors": errors,
            "n_samples": n_samples,
            "geometry_mode": shared_geometry_mode,
            "mean_mse_exact": {},
            "mean_mse": {},
            "descriptive_monotonic_mse_order": False,
            "strict_monotonic_chain": False,
            "ordering_note": "invalid_input_failed_closed",
            "paired_deltas": {},
            "win_rates_pct": {},
            "delta_mse": {},
        }

    # Exact unrounded float64 means
    means_exact: Dict[str, float] = {k: sum(vals) / float(n_samples) for k, vals in clean_vals.items()}
    means_disp: Dict[str, float] = {k: round(v, 6) for k, v in means_exact.items()}

    # Compare UNROUNDED means across required_conditions chain (e.g. uncond > text_only > quick > medium > deep)
    mono_ok = all(
        means_exact[req[i]] > means_exact[req[i + 1]]
        for i in range(len(req) - 1)
    )

    pair_specs = [
        ("text_vs_uncond", "text_only", "uncond"),
        ("quick_vs_text", "quick", "text_only"),
        ("medium_vs_quick", "medium", "quick"),
        ("deep_vs_medium", "deep", "medium"),
        ("deep_vs_quick", "deep", "quick"),
        ("deep_vs_text", "deep", "text_only"),
        ("scene_deep_vs_uncond", "scene_deep", "uncond"),
        ("deep_vs_scene_deep", "deep", "scene_deep"),
    ]
    paired_deltas: Dict[str, Dict[str, Any]] = {}
    for pname, better_k, worse_k in pair_specs:
        if better_k in clean_vals and worse_k in clean_vals:
            paired_deltas[pname] = _paired_delta_stats(clean_vals[better_k], clean_vals[worse_k])

    def _wr(pname: str) -> Optional[float]:
        return paired_deltas[pname]["win_rate_pct"] if pname in paired_deltas else None

    def _dm(pname: str) -> Optional[float]:
        return paired_deltas[pname]["mean_delta"] if pname in paired_deltas else None

    return {
        "valid": True,
        "errors": [],
        "n_samples": n_samples,
        "geometry_mode": shared_geometry_mode,
        "mean_mse_exact": means_exact,
        "mean_mse": means_disp,
        "descriptive_monotonic_mse_order": bool(mono_ok),
        "strict_monotonic_chain": bool(mono_ok),
        "ordering_note": (
            "descriptive_only_on_unrounded_paired_means; independent_scenedocs_not_guaranteed_nested; "
            "interpret_alongside_factual_and_geometry_adherence"
        ),
        "paired_deltas": paired_deltas,
        "win_rates_pct": {
            "text_beats_uncond": _wr("text_vs_uncond"),
            "quick_beats_text": _wr("quick_vs_text"),
            "medium_beats_quick": _wr("medium_vs_quick"),
            "deep_beats_medium": _wr("deep_vs_medium"),
            "deep_beats_quick": _wr("deep_vs_quick"),
            "deep_beats_text": _wr("deep_vs_text"),
        },
        "delta_mse": {
            "text_vs_uncond": _dm("text_vs_uncond"),
            "deep_vs_text": _dm("deep_vs_text"),
            "deep_vs_quick": _dm("deep_vs_quick"),
        },
    }
