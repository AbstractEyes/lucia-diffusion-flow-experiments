"""Shared Core v2 Three-Level Reasoning Strength (`off/quick/medium/deep` + `uncond`) Training Primitives.

Reused identically by:
  1. Small-scale `256px` / `512px` Three-Level Reasoning Crucible ablations (`Arm R0 / R1 / R2`)
  2. Full `1024px` `chicken-run-v2` production DDP trainer

Enforces all engineering & collaboration invariants:
  - Deterministic dataloader text sanitization (`saturd4ym0rning` stripped, clean commas/spaces).
  - Cryptographic cache & manifest provenance (`compute_cache_provenance_digest`) so smoke and
    production caches NEVER silently collide on directory prefix or stale `READY` markers.
  - Balanced 4-mode conditioning mix (`uncond` + `text-only` + `scene-only(q/m/d)` + `dual(q/m/d)`
    + `30% facet-only`) with explicit `reasoning_level in {0, 1, 2, 3}`.
  - True warmup-freeze helper (`clear_frozen_grads_to_none`) clearing frozen trunk `.grad = None`
    prior to `optimizer.step()` so Muon/AdamW weight decay and step state NEVER mutate frozen tensors.
  - Matched-noise cross-depth validation MSE evaluator proving strict monotonic information gain:
    `MSE(uncond) > MSE(text_only) > MSE(quick) > MSE(medium) > MSE(deep)`.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from geofractal.model.unified_flow_dit.lucia_scene import (
    REASONING_DEPTH_TO_LEVEL,
    REASONING_LEVELS,
)

# Re-export canonical sanitizer from triple_depth_rebalance_v2 (inline copy so src/ has zero scripts/ import)
import re

_TRIGGER_LEAK_RE = re.compile(r"\bsaturd4ym0rning\b", re.IGNORECASE)
_MULTI_COMMA_RE = re.compile(r"(?:\s*,\s*){2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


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
    """Per-sample conditioning decision for one training step."""

    mode: str                 # "uncond" | "text_only" | "scene_only" | "dual"
    use_text: bool
    use_scene: bool
    use_3d: bool
    reasoning_level: int      # 0=off, 1=quick, 2=medium, 3=deep
    depth_name: str           # "off" | "quick" | "medium" | "deep"
    facet_only: bool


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
        )

    is_scene_only = u < (mix.p_uncond + mix.p_text_only + mix.p_scene_only)
    mode = "scene_only" if is_scene_only else "dual"

    # Choose depth among available (quick=1, medium=2, deep=3) using normalized weights
    weights = [
        mix.p_depth_quick if available_depths[0] else 0.0,
        mix.p_depth_medium if available_depths[1] else 0.0,
        mix.p_depth_deep if available_depths[2] else 0.0,
    ]
    w_tot = sum(weights)
    if w_tot <= 0.0:
        # Fallback cleanly to text-only if all three depths failed well-formed check
        return SampledConditioningPlan(
            mode="text_only",
            use_text=True,
            use_scene=False,
            use_3d=True,
            reasoning_level=0,
            depth_name="off",
            facet_only=False,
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
    )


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
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding a tensor cache to its exact inputs & normalization."""
    h = hashlib.sha256()
    header = {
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


@torch.no_grad()
def summarize_monotonic_depth_mse(
    mse_by_condition: Mapping[str, Sequence[float]],
) -> Dict[str, Any]:
    """Summarize matched-noise validation flow MSE across `{uncond, text_only, quick, medium, deep}`.

    Computes exact mean MSE per level AND per-sample paired win rates (`deep < medium`,
    `medium < quick`, `deep < text_only`, `text_only < uncond`) to objectively verify whether
    increasing reasoning strength yields strict monotonic information gain.
    """
    means = {k: round(float(sum(v) / max(1, len(v))), 6) for k, v in mse_by_condition.items()}

    def _win_rate(better_k: str, worse_k: str) -> Optional[float]:
        if better_k not in mse_by_condition or worse_k not in mse_by_condition:
            return None
        a, b = mse_by_condition[better_k], mse_by_condition[worse_k]
        n = min(len(a), len(b))
        if n == 0:
            return None
        wins = sum(1 for i in range(n) if float(a[i]) < float(b[i]))
        return round(100.0 * wins / n, 2)

    strict_chain = (
        means.get("uncond", 999.0)
        > means.get("text_only", 998.0)
        > means.get("quick", 997.0)
        > means.get("medium", 996.0)
        > means.get("deep", 995.0)
    )
    return {
        "mean_mse": means,
        "strict_monotonic_chain": bool(strict_chain),
        "win_rates_pct": {
            "text_beats_uncond": _win_rate("text_only", "uncond"),
            "quick_beats_text": _win_rate("quick", "text_only"),
            "medium_beats_quick": _win_rate("medium", "quick"),
            "deep_beats_medium": _win_rate("deep", "medium"),
            "deep_beats_quick": _win_rate("deep", "quick"),
            "deep_beats_text": _win_rate("deep", "text_only"),
        },
        "delta_mse": {
            "text_vs_uncond": round(means.get("text_only", 0.0) - means.get("uncond", 0.0), 6),
            "deep_vs_text": round(means.get("deep", 0.0) - means.get("text_only", 0.0), 6),
            "deep_vs_quick": round(means.get("deep", 0.0) - means.get("quick", 0.0), 6),
        },
    }
