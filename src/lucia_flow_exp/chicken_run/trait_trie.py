"""Weakness-Curated Trait Association Trie, 4,096-Token Resolution-Potential Arbitrator & Dual Mask Aligner.

Built directly from Phase 0 empirical findings on `chicken-run-v2-1024-polished` to restructure
conditioning, token length/complexity, and spatial mask supervision around native `1024px`
(`64x64 = 4,096` DiT patch tokens, `16x16 px` per patch):

  1. `TraitConditioningTrie`:
     - Hierarchical taxonomy tree spanning BOTH measured Phase 0 weaknesses (`hands`,
       `full_body_limbs`, `multi_entity_arbitration`, `race_mst_lighting`, `niche_blindspots_ocr`)
       AND standard use-case strengths (`petbus_vehicles`, `interiors_arch`, `3d_diorama_imprint`,
       `anime_cartoon_clean`, `landscape_optics`, `neg_prompt_repulsion`).
     - Assigns explicit token length budgets & complexity tiers `C in [1..5]` and produces
       distributed conditioning mixtures aligned with `Arm R1` reasoning strength (`0=off,
       1=quick, 2=medium, 3=deep`):
         - `short_tags`             (12-30 tok, R1=0)
         - `plain_caption`          (25-55 tok, R1=0)
         - `tags_plus_caption`      (45-95 tok, R1=0)
         - `large_composite`        (75-160 tok, R1=0)
         - `caption_plus_scenedoc`  (medium/deep, R1 in {1, 2, 3})
         - `composite_plus_scenedoc`(full conjunctive + composite + deep 5-facet, R1=3)
         - `scenedoc_only`          (R1 in {1, 2, 3})
         - `uncond`                 (true empty uncond for x0-APG & 3Br-Std negative prompting)

  2. `ResolutionPotentialArbitrator`:
     - Enforces Nyquist / patch-token resolvability at `4,096` spatial tokens (`16x16 px` per patch):
       never supervises sub-resolution micro-claims (e.g. `5 distinct fingernails` on a 1-patch hand
       or `heterochromia` on a 1-patch eye) and never spikes spatial loss on unresolvable pixels!
     - Arbitrates every detected ROI into:
         - `RESOLVABLE`: claim active in conditioning + full weakness spatial weight `M_trait`
         - `MARGINAL`:   coarse claim only + attenuated spatial weight (`1.5x` max)
         - `SUB_RES`:    micro-claim pruned from prompt/tags + spatial weight clamped to `1.0x`

  3. `DualAlignedMaskBundle` (7-Channel `64x64` / `gh x gw` Maskable Schema):
     - Aligns pixel/patch supervision simultaneously to:
         - **Weakness ROIs** (`M_hand=4.0x`, `M_niche_ocr=3.0x`, `M_limbs_body=2.5x`,
           `M_face_skin=2.5x`, `M_contact_halo=2.5x`, `M_entity_id -> SceneBlobBridge`)
         - **Standard Use-Case Strength Anchor** (`M_std_strength_anchor`: frozen-teacher velocity
           & blind-3D-spine anchor on non-weakness canvas `1 - M_weakness` and Core v2 replay!)
"""
from __future__ import annotations

import dataclasses
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- 4,096-Token Patch Geometry

PATCH_PX = 16  # FLUX.2 8x VAE stride * 2x2 DiT patchify = 16x16 px per spatial token (64x64 = 4,096 at 1024px)

# Minimum DiT patch-token area (in 16x16 px patches) & min bounding-box side (px) for reliable 4,096-token resolution
RESOLVABILITY_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "hand": {
        "min_tokens_full": 9.0,      # >= 3x3 patches (48x48 px) for distinct 5-finger + knuckle supervision
        "min_tokens_marginal": 4.0,  # 2x2 patches (32x32 px): coarse hand presence only
        "min_side_px_full": 48.0,
        "target_weight": 4.0,
        "marginal_weight": 1.6,
    },
    "eye_iris": {
        "min_tokens_full": 2.0,      # >= 2 patches (~24x24 px per eye) for heterochromia / crisp iris detail
        "min_tokens_marginal": 1.0,
        "min_side_px_full": 22.0,
        "target_weight": 3.0,
        "marginal_weight": 1.4,
    },
    "face_skin": {
        "min_tokens_full": 48.0,     # >= ~112x112 px face for MST skin-tone + freckles/vitiligo/scar clarity
        "min_tokens_marginal": 16.0,
        "min_side_px_full": 96.0,
        "target_weight": 2.5,
        "marginal_weight": 1.5,
    },
    "limbs_body": {
        "min_tokens_full": 120.0,    # >= ~20-patch tall human silhouette for global 2-arm/2-leg limb topology
        "min_tokens_marginal": 40.0,
        "min_side_px_full": 224.0,
        "target_weight": 2.5,
        "marginal_weight": 1.5,
    },
    "niche_roi": {
        "min_tokens_full": 12.0,     # >= 3.5x3.5 patches for vitiligo patch / scar / tattoo / prosthetic / wheelchair
        "min_tokens_marginal": 4.0,
        "min_side_px_full": 48.0,
        "target_weight": 3.0,
        "marginal_weight": 1.5,
    },
    "ocr_text": {
        "min_tokens_full": 8.0,      # >= ~24px glyph height across a short word for crisp stroke formation
        "min_tokens_marginal": 3.0,
        "min_side_px_full": 24.0,
        "target_weight": 3.0,
        "marginal_weight": 1.5,
    },
    "contact_halo": {
        "min_tokens_full": 6.0,      # 8-16px feathered contact ring (hand-object / entity-entity boundary)
        "min_tokens_marginal": 2.0,
        "min_side_px_full": 24.0,
        "target_weight": 2.5,
        "marginal_weight": 1.4,
    },
    "entity_instance": {
        "min_tokens_full": 64.0,     # >= 8x8 patches for distinct SceneBlobBridge slot routing
        "min_tokens_marginal": 24.0,
        "min_side_px_full": 128.0,
        "target_weight": 1.8,
        "marginal_weight": 1.2,
    },
}

# Exact Phase 0 Visual-Audited Weakness + Standard-Strength Trie Priors
PHASE0_VISUAL_BASELINE: Dict[str, Dict[str, Any]] = {
    "hands": {
        "visual_score": 0.15,
        "priority": 2.0,
        "role": "weakness",
        "target_data_share": 0.35,
        "mask_channel": "M_hand",
        "min_complexity": 2,
        "leaves": [
            "hanging_sides", "open_palm", "precision_grip", "power_grasp",
            "gesture_peace_point_thumb", "two_hand_action", "hand_on_face", "foreshortened_reach",
        ],
    },
    "full_body_limbs": {
        "visual_score": 0.18,
        "priority": 2.0,
        "role": "weakness",
        "target_data_share": 0.22,
        "mask_channel": "M_limbs_body",
        "min_complexity": 2,
        "leaves": [
            "crouching", "low_angle_fullbody", "kneeling_tying", "midair_leap",
            "contrapposto", "overhead_reach", "arms_crossed", "reclining",
            "running_stride", "back_view_ots", "birds_eye_topdown", "anime_dynamic_action",
        ],
    },
    "multi_entity": {
        "visual_score": 0.35,
        "priority": 1.5,
        "role": "weakness",
        "target_data_share": 0.16,
        "mask_channel": "M_entity_id",
        "min_complexity": 3,
        "leaves": [
            "cross_pose_interaction", "color_garment_prop_swap", "race_contrast_pair",
            "three_entity_rgb_order", "human_pet_prop_coexistence", "anti_bleed_beard_glasses_instrument",
        ],
    },
    "niche_ocr": {
        "visual_score": 0.42,
        "priority": 1.1,
        "role": "weakness",
        "target_data_share": 0.12,
        "mask_channel": "M_niche_ocr",
        "min_complexity": 2,
        "leaves": [
            "vitiligo", "heterochromia", "facial_scar", "sleeve_tattoo",
            "bionic_prosthetic", "manual_wheelchair", "bare_ocr_short_sign", "bare_ocr_two_word",
        ],
    },
    "race_mst_lighting": {
        "visual_score": 0.68,
        "priority": 1.6,
        "role": "weakness",
        "target_data_share": 0.15,
        "mask_channel": "M_face_skin",
        "min_complexity": 2,
        "leaves": [
            "caucasian_mst1_2_warm_cool", "black_mst9_10_women_men", "south_asian_distinct",
            "middle_eastern_distinct", "hispanic_latino_distinct", "indigenous_mixed_distinct",
            "east_asian_neutral",
        ],
    },
    "standard_strengths": {
        "visual_score": 0.92,
        "priority": 1.0,
        "role": "strength_anchor",
        "target_data_share": 0.0,  # Served via 30% Core v2 Preservation Replay + M_std_strength_anchor!
        "mask_channel": "M_std_strength_anchor",
        "min_complexity": 1,
        "leaves": [
            "petbus_vehicles", "wildlife_animals", "interiors_architecture",
            "3d_diorama_imprint", "anime_cartoon_clean", "optics_pentachoron",
            "decoupled_negative_prompting", "multi_aspect_16x9_9x16",
        ],
    },
}


# --------------------------------------------------------------------------- Conditioning Mixture & Complexity

@dataclass(frozen=True)
class ConditioningRegime:
    name: str
    prob: float
    token_budget_min: int
    token_budget_max: int
    reasoning_levels: Tuple[int, ...]   # 0=off, 1=quick, 2=medium, 3=deep
    uses_tags: bool
    uses_plain: bool
    uses_composite: bool
    uses_scenedoc: bool
    complexity_floor: int = 1


# Distributed v2.1 Conditioning Mixture across Tags, Captions, Large Composites & Arm R1 Reasoning Strength
V21_CONDITIONING_REGIMES: Tuple[ConditioningRegime, ...] = (
    ConditioningRegime("uncond",                  0.10,   1,   4, (0,),       False, False, False, False, 1),
    ConditioningRegime("short_tags",              0.08,  12,  32, (0,),       True,  False, False, False, 1),
    ConditioningRegime("plain_caption",           0.12,  24,  58, (0,),       False, True,  False, False, 1),
    ConditioningRegime("tags_plus_caption",       0.10,  42,  95, (0,),       True,  True,  False, False, 2),
    ConditioningRegime("large_composite",         0.10,  75, 160, (0,),       True,  True,  True,  False, 3),
    ConditioningRegime("scenedoc_only",           0.06,   1,   4, (1, 2, 3),  False, False, False, True,  2),
    ConditioningRegime("caption_plus_scenedoc",   0.22,  24,  70, (1, 2, 3),  False, True,  False, True,  2),
    ConditioningRegime("composite_plus_scenedoc", 0.22,  65, 160, (2, 3),     True,  True,  True,  True,  3),
)


@dataclass
class TrieNode:
    key: str
    tier: int                         # 0=global/optics, 1=entity_topology, 2=identity/pose, 3=micro_roi
    role: str = "weakness"            # "weakness" | "strength_anchor" | "structural"
    weakness_score: float = 0.5       # Phase 0 visual-audited score s_c^(0)
    priority: float = 1.0
    complexity_delta: int = 1
    token_cost: Tuple[int, int] = (4, 12)
    mask_channel: str = ""
    resolvability_kind: str = ""      # key in RESOLVABILITY_THRESHOLDS
    children: Dict[str, "TrieNode"] = field(default_factory=dict)
    canonical_tags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "tier": self.tier,
            "role": self.role,
            "weakness_score": self.weakness_score,
            "priority": self.priority,
            "complexity_delta": self.complexity_delta,
            "token_cost": list(self.token_cost),
            "mask_channel": self.mask_channel,
            "resolvability_kind": self.resolvability_kind,
            "canonical_tags": list(self.canonical_tags),
            "children": {k: v.to_dict() for k, v in self.children.items()},
        }


class TraitConditioningTrie:
    """Weakness-curated hierarchical association trie coupling token length, complexity, and 4,096-token masks."""

    def __init__(self) -> None:
        self.root = self._build_default_trie()
        self._leaf_index: Dict[str, TrieNode] = {}
        self._index_nodes(self.root, prefix="")

    def _index_nodes(self, node: TrieNode, prefix: str) -> None:
        path = f"{prefix}/{node.key}".lstrip("/") if prefix else node.key
        if not node.children:
            self._leaf_index[node.key] = node
            self._leaf_index[path] = node
        for ch in node.children.values():
            self._index_nodes(ch, path)

    def _build_default_trie(self) -> TrieNode:
        root = TrieNode("root", tier=0, role="structural", weakness_score=0.5, complexity_delta=0, token_cost=(0, 0))

        # Tier 0: Scene / Domain / Lighting / Aspect (Standard strengths + lighting-invariant optics)
        t0 = TrieNode(
            "scene_optics_domain", tier=0, role="strength_anchor", weakness_score=0.92, priority=1.0,
            complexity_delta=0, token_cost=(6, 16), mask_channel="M_std_strength_anchor",
        )
        t0.children["lighting_decoupled"] = TrieNode(
            "lighting_decoupled", tier=0, role="weakness", weakness_score=0.68, priority=1.6,
            complexity_delta=1, token_cost=(5, 14), mask_channel="M_face_skin",
            canonical_tags=("warm_golden_hour_light", "cool_overcast_daylight", "neutral_studio_light", "intrinsic_skin_preserved"),
        )
        t0.children["standard_strengths"] = TrieNode(
            "standard_strengths", tier=0, role="strength_anchor", weakness_score=0.92, priority=1.0,
            complexity_delta=1, token_cost=(8, 24), mask_channel="M_std_strength_anchor",
            canonical_tags=("petbus_vehicles", "3d_diorama_imprint", "interiors_arch", "anime_cartoon_clean", "wildlife_nature"),
        )
        root.children[t0.key] = t0

        # Tier 1: Multi-Entity Topology & Associative Arbitration
        t1 = TrieNode(
            "entity_arbitration", tier=1, role="weakness", weakness_score=0.35, priority=1.5,
            complexity_delta=2, token_cost=(16, 48), mask_channel="M_entity_id", resolvability_kind="entity_instance",
        )
        for leaf in PHASE0_VISUAL_BASELINE["multi_entity"]["leaves"]:
            t1.children[leaf] = TrieNode(
                leaf, tier=1, role="weakness", weakness_score=0.35, priority=1.5,
                complexity_delta=2, token_cost=(14, 42), mask_channel="M_entity_id",
                resolvability_kind="entity_instance",
                canonical_tags=(leaf, "distinct_entities", "zero_attribute_bleed", "explicit_left_right_binding"),
            )
        root.children[t1.key] = t1

        # Tier 2a: Balanced 7-Demographic × MST 1-10 Identity
        t2_race = TrieNode(
            "race_mst_identity", tier=2, role="weakness", weakness_score=0.68, priority=1.6,
            complexity_delta=1, token_cost=(8, 22), mask_channel="M_face_skin", resolvability_kind="face_skin",
        )
        for leaf in PHASE0_VISUAL_BASELINE["race_mst_lighting"]["leaves"]:
            ws = 0.55 if ("caucasian" in leaf or "south_asian" in leaf or "middle_eastern" in leaf) else 0.72
            t2_race.children[leaf] = TrieNode(
                leaf, tier=2, role="weakness", weakness_score=ws, priority=1.6,
                complexity_delta=1, token_cost=(6, 18), mask_channel="M_face_skin",
                resolvability_kind="face_skin",
                canonical_tags=(leaf, "explicit_skin_tone", "mst_verified_ita"),
            )
        root.children[t2_race.key] = t2_race

        # Tier 2b: Full-Body Limb Topology & Dynamic Poses (Co-#1 Priority!)
        t2_pose = TrieNode(
            "full_body_limbs", tier=2, role="weakness", weakness_score=0.18, priority=2.0,
            complexity_delta=2, token_cost=(10, 28), mask_channel="M_limbs_body", resolvability_kind="limbs_body",
        )
        for leaf in PHASE0_VISUAL_BASELINE["full_body_limbs"]["leaves"]:
            t2_pose.children[leaf] = TrieNode(
                leaf, tier=2, role="weakness", weakness_score=0.18, priority=2.0,
                complexity_delta=2, token_cost=(10, 26), mask_channel="M_limbs_body",
                resolvability_kind="limbs_body",
                canonical_tags=(leaf, "intact_two_arms_two_legs", "single_head", "coherent_joints"),
            )
        root.children[t2_pose.key] = t2_pose

        # Tier 3a: Articulated Hands & Fingers (Co-#1 Priority!)
        t3_hands = TrieNode(
            "hands_articulation", tier=3, role="weakness", weakness_score=0.15, priority=2.0,
            complexity_delta=2, token_cost=(12, 34), mask_channel="M_hand", resolvability_kind="hand",
        )
        for leaf in PHASE0_VISUAL_BASELINE["hands"]["leaves"]:
            t3_hands.children[leaf] = TrieNode(
                leaf, tier=3, role="weakness", weakness_score=0.15, priority=2.0,
                complexity_delta=2, token_cost=(10, 30), mask_channel="M_hand",
                resolvability_kind="hand",
                canonical_tags=(leaf, "five_distinct_fingers", "natural_thumb_opposition", "zero_fused_digits"),
            )
        root.children[t3_hands.key] = t3_hands

        # Tier 3b: Niche Blind Spots & Bare-Prompt Short OCR
        t3_niche = TrieNode(
            "niche_blindspots_ocr", tier=3, role="weakness", weakness_score=0.42, priority=1.1,
            complexity_delta=2, token_cost=(10, 28), mask_channel="M_niche_ocr", resolvability_kind="niche_roi",
        )
        for leaf in PHASE0_VISUAL_BASELINE["niche_ocr"]["leaves"]:
            rk = "eye_iris" if leaf == "heterochromia" else ("ocr_text" if "ocr" in leaf else "niche_roi")
            t3_niche.children[leaf] = TrieNode(
                leaf, tier=3, role="weakness", weakness_score=0.0 if leaf in ("vitiligo", "heterochromia", "facial_scar", "sleeve_tattoo", "bare_ocr_short_sign", "bare_ocr_two_word") else 0.30,
                priority=1.2, complexity_delta=2, token_cost=(8, 24),
                mask_channel="M_niche_ocr", resolvability_kind=rk,
                canonical_tags=(leaf, "sharp_micro_detail"),
            )
        root.children[t3_niche.key] = t3_niche
        return root

    def score_sample_complexity(
        self,
        active_leaves: Sequence[str],
        *,
        n_entities: int = 1,
        has_ocr: bool = False,
        has_hands: bool = False,
    ) -> Dict[str, Any]:
        """Compute complexity tier `C in [1..5]`, recommended token budget, and Arm R1 depth alignment."""
        c_sum = 1
        tok_lo, tok_hi = 14, 34
        matched_tiers: List[int] = []
        mask_channels: List[str] = []
        for lf in active_leaves:
            node = self._leaf_index.get(lf)
            if node is not None:
                c_sum += int(node.complexity_delta)
                tok_lo += int(node.token_cost[0])
                tok_hi += int(node.token_cost[1])
                matched_tiers.append(int(node.tier))
                if node.mask_channel and node.mask_channel not in mask_channels:
                    mask_channels.append(node.mask_channel)
        if n_entities >= 2:
            c_sum += min(2, n_entities - 1)
            tok_lo += 16 * (n_entities - 1)
            tok_hi += 36 * (n_entities - 1)
        if has_ocr:
            c_sum += 1
        if has_hands:
            c_sum += 1
        c_tier = max(1, min(5, int(round(1.0 + (c_sum - 1) * 0.55))))
        # Higher complexity aligns naturally with deeper Arm R1 reasoning levels AND larger composite captions!
        if c_tier <= 2:
            rec_r1_probs = {0: 0.45, 1: 0.30, 2: 0.15, 3: 0.10}
        elif c_tier == 3:
            rec_r1_probs = {0: 0.35, 1: 0.15, 2: 0.30, 3: 0.20}
        else:
            rec_r1_probs = {0: 0.30, 1: 0.08, 2: 0.22, 3: 0.40}
        return {
            "complexity_tier": c_tier,
            "raw_complexity_units": c_sum,
            "recommended_token_range": [min(160, tok_lo), min(220, tok_hi)],
            "recommended_r1_probs": rec_r1_probs,
            "active_mask_channels": mask_channels,
            "max_trie_tier": max(matched_tiers) if matched_tiers else 0,
        }

    def sample_conditioning_mixture(
        self,
        *,
        short_tags: str,
        plain_caption: str,
        large_composite: str,
        scenedoc_quick: str = "",
        scenedoc_medium: str = "",
        scenedoc_deep: str = "",
        complexity_tier: int = 3,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        """Draw a balanced Tags / Caption / Large Composite / SceneDoc + Arm R1 reasoning strength training view."""
        r = rng or random
        # Complexity-weighted regime probability modulation (high complexity boosts composite + deeper R1!)
        weights = []
        for reg in V21_CONDITIONING_REGIMES:
            w = float(reg.prob)
            if complexity_tier >= 4 and (reg.uses_composite or 3 in reg.reasoning_levels):
                w *= 1.25
            elif complexity_tier <= 2 and (reg.name in ("short_tags", "plain_caption")):
                w *= 1.20
            weights.append(w)
        tot = sum(weights) or 1.0
        u = r.random() * tot
        chosen = V21_CONDITIONING_REGIMES[0]
        acc = 0.0
        for reg, w in zip(V21_CONDITIONING_REGIMES, weights):
            acc += w
            if u <= acc:
                chosen = reg
                break

        # Resolve reasoning level & active text/SceneDoc strings
        r_level = r.choice(chosen.reasoning_levels)
        text_parts: List[str] = []
        if chosen.uses_tags and short_tags.strip():
            text_parts.append(short_tags.strip())
        if chosen.uses_composite and large_composite.strip():
            text_parts.append(large_composite.strip())
        elif chosen.uses_plain and plain_caption.strip():
            text_parts.append(plain_caption.strip())
        final_text = ". ".join(p.rstrip(".") for p in text_parts if p).strip()
        if chosen.name in ("uncond", "scenedoc_only"):
            final_text = ""

        doc_map = {1: scenedoc_quick or scenedoc_medium or scenedoc_deep, 2: scenedoc_medium or scenedoc_deep, 3: scenedoc_deep or scenedoc_medium}
        final_doc = doc_map.get(r_level, "") if chosen.uses_scenedoc else ""
        if chosen.uses_scenedoc and not final_doc:
            r_level = 0
        # Continuous reasoning_strength sampling (10% continuous dial augmentation matching Stage 3 contract!)
        if r_level > 0 and r.random() < 0.12:
            r_strength = round(r.uniform(0.25, 1.0), 3)
        else:
            r_strength = float(r_level) / 3.0

        return {
            "regime": chosen.name,
            "text_prompt": final_text,
            "scenedoc": final_doc,
            "reasoning_level": int(r_level),
            "reasoning_strength": float(r_strength),
            "complexity_tier": int(complexity_tier),
            "is_uncond": chosen.name == "uncond",
        }

    def export_json(self, path: Path) -> None:
        payload = {
            "schema": "v21_trait_association_trie_v1",
            "patch_px": PATCH_PX,
            "target_spatial_tokens_1024": 4096,
            "resolvability_thresholds": RESOLVABILITY_THRESHOLDS,
            "conditioning_regimes": [dataclasses.asdict(r) for r in V21_CONDITIONING_REGIMES],
            "trie": self.root.to_dict(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- 4,096-Token Resolution Arbitrator & Dual Masks

@dataclass
class ROIArbitrationResult:
    kind: str
    bbox_px: Tuple[float, float, float, float]
    area_tokens: float
    min_side_px: float
    status: str              # "RESOLVABLE" | "MARGINAL" | "SUB_RES"
    assigned_weight: float
    allow_micro_claims: bool


class ResolutionPotentialArbitrator:
    """Arbitrates ROI maskability, prompt claims, and spatial loss weights against `4,096`-token resolution potential."""

    def __init__(self, patch_px: int = PATCH_PX) -> None:
        self.patch_px = int(patch_px)

    def arbitrate_roi(
        self,
        kind: str,
        bbox_px: Sequence[float],
        *,
        img_w: int = 1024,
        img_h: int = 1024,
        mask_px_area: Optional[float] = None,
    ) -> ROIArbitrationResult:
        """Evaluate whether ROI `bbox_px = [x0, y0, x1, y1]` is resolvable at `16x16 px` DiT patch granularity."""
        spec = RESOLVABILITY_THRESHOLDS.get(kind, RESOLVABILITY_THRESHOLDS["niche_roi"])
        x0 = max(0.0, min(float(img_w), float(bbox_px[0])))
        y0 = max(0.0, min(float(img_h), float(bbox_px[1])))
        x1 = max(x0, min(float(img_w), float(bbox_px[2])))
        y1 = max(y0, min(float(img_h), float(bbox_px[3])))
        bw = max(0.0, x1 - x0)
        bh = max(0.0, y1 - y0)
        min_side = min(bw, bh)
        area_px = float(mask_px_area) if (mask_px_area is not None and mask_px_area > 0) else (bw * bh)
        area_tok = area_px / float(self.patch_px * self.patch_px)

        if area_tok >= spec["min_tokens_full"] and min_side >= spec["min_side_px_full"] * 0.75:
            return ROIArbitrationResult(
                kind=kind, bbox_px=(x0, y0, x1, y1), area_tokens=round(area_tok, 2),
                min_side_px=round(min_side, 1), status="RESOLVABLE",
                assigned_weight=float(spec["target_weight"]), allow_micro_claims=True,
            )
        if area_tok >= spec["min_tokens_marginal"] and min_side >= spec["min_side_px_full"] * 0.40:
            return ROIArbitrationResult(
                kind=kind, bbox_px=(x0, y0, x1, y1), area_tokens=round(area_tok, 2),
                min_side_px=round(min_side, 1), status="MARGINAL",
                assigned_weight=float(spec["marginal_weight"]), allow_micro_claims=False,
            )
        return ROIArbitrationResult(
            kind=kind, bbox_px=(x0, y0, x1, y1), area_tokens=round(area_tok, 2),
            min_side_px=round(min_side, 1), status="SUB_RES",
            assigned_weight=1.0, allow_micro_claims=False,
        )

    def build_dual_aligned_patch_weights(
        self,
        *,
        gh: int,
        gw: int,
        img_w: int,
        img_h: int,
        rois: Sequence[Dict[str, Any]],
        is_standard_strength_replay: bool = False,
        bg_teacher_weight: float = 0.12,
        replay_teacher_weight: float = 0.18,
    ) -> Dict[str, Any]:
        """Build 4,096-token (`gh x gw`) weakness spatial weights + frozen-teacher strength anchor map.

        Each ROI dict may contain:
          - `kind`: key in `RESOLVABILITY_THRESHOLDS`
          - `bbox_px`: `[x0, y0, x1, y1]`
          - `mask_grid` (optional): `[gh, gw]` float/bool patch mask (exact SAM-2.1 / MediaPipe rasterization)
          - `entity_slot` (optional): `1..8` for `SceneBlobBridge` `token_cluster_map`

        Returns:
          - `spatial_weight`: `[gh, gw]` float32 mean-normalized to `1.0` (plugs straight into flow loss!)
          - `teacher_anchor_mask`: `[gh, gw]` float32 aligned to standard strengths & non-weakness canvas!
          - `token_cluster_map`: `[gh, gw]` int64 (`0=bg`, `1..8=entities`) for `SceneBlobBridge`
          - `weakness_union_mask`: `[gh, gw]` bool showing exact maskable weakness coverage
          - `arbitrations`: per-ROI resolvability audit list
          - `maskable_fraction`: fraction of `gh*gw` tokens covered by resolvable weakness ROIs
        """
        raw_w = np.ones((gh, gw), dtype=np.float32)
        weak_union = np.zeros((gh, gw), dtype=bool)
        cluster_map = np.zeros((gh, gw), dtype=np.int64)
        arbs: List[Dict[str, Any]] = []

        if not is_standard_strength_replay:
            for roi in rois:
                kind = str(roi["kind"])
                bbox = roi["bbox_px"]
                mg = roi.get("mask_grid")
                mask_px_area = None
                if mg is not None:
                    mg_b = np.asarray(mg, dtype=bool)
                    assert mg_b.shape == (gh, gw), f"Expected mask_grid {(gh, gw)}, got {mg_b.shape}"
                    mask_px_area = float(mg_b.sum()) * float(self.patch_px * self.patch_px)
                else:
                    # Rasterize bbox cleanly onto gh x gw patch grid
                    gx0 = max(0, min(gw, int(math.floor(float(bbox[0]) * gw / max(1, img_w)))))
                    gx1 = max(gx0 + 1, min(gw, int(math.ceil(float(bbox[2]) * gw / max(1, img_w)))))
                    gy0 = max(0, min(gh, int(math.floor(float(bbox[1]) * gh / max(1, img_h)))))
                    gy1 = max(gy0 + 1, min(gh, int(math.ceil(float(bbox[3]) * gh / max(1, img_h)))))
                    mg_b = np.zeros((gh, gw), dtype=bool)
                    mg_b[gy0:gy1, gx0:gx1] = True

                arb = self.arbitrate_roi(kind, bbox, img_w=img_w, img_h=img_h, mask_px_area=mask_px_area)
                arbs.append(dataclasses.asdict(arb))

                if arb.status != "SUB_RES":
                    raw_w = np.where(mg_b, np.maximum(raw_w, float(arb.assigned_weight)), raw_w)
                    weak_union |= mg_b
                slot = int(roi.get("entity_slot", 0) or 0)
                if 1 <= slot <= 8 and arb.status != "SUB_RES":
                    cluster_map = np.where(mg_b, slot, cluster_map)

        # Mean-normalize spatial_weight to 1.0 so effective LR never spikes regardless of ROI coverage!
        mean_w = float(raw_w.mean()) if raw_w.size > 0 else 1.0
        norm_w = raw_w / max(mean_w, 1e-6)

        # Dual Alignment:
        #   - On Standard-Strength Replay rows: FULL-FRAME frozen-teacher preservation anchor (`replay_teacher_weight`)!
        #   - On Augmented Weakness rows: ZERO teacher lock inside `weak_union` (100% free to overwrite melted hands,
        #     extra limbs, missing vitiligo, orange-tan Caucasian drift!), gentle `bg_teacher_weight` outside `weak_union`
        #     so existing background rendering, lighting, and global composition stay rock-steady!
        if is_standard_strength_replay:
            teacher_anchor = np.full((gh, gw), float(replay_teacher_weight), dtype=np.float32)
        else:
            teacher_anchor = np.where(weak_union, 0.0, float(bg_teacher_weight)).astype(np.float32)

        return {
            "spatial_weight": norm_w,
            "raw_spatial_weight": raw_w,
            "teacher_anchor_mask": teacher_anchor,
            "token_cluster_map": cluster_map,
            "weakness_union_mask": weak_union,
            "arbitrations": arbs,
            "maskable_fraction": round(float(weak_union.mean()), 4),
            "n_resolvable": sum(1 for a in arbs if a["status"] == "RESOLVABLE"),
            "n_marginal": sum(1 for a in arbs if a["status"] == "MARGINAL"),
            "n_sub_res_pruned": sum(1 for a in arbs if a["status"] == "SUB_RES"),
        }


def filter_subres_micro_claims(tags: Sequence[str], arbitrations: Sequence[Mapping[str, Any]]) -> List[str]:
    """Prune sub-resolution micro-detail tags when an ROI falls below `4,096`-token Nyquist resolvability."""
    allow_hand = any(a["kind"] == "hand" and a["allow_micro_claims"] for a in arbitrations)
    allow_eye = any(a["kind"] == "eye_iris" and a["allow_micro_claims"] for a in arbitrations)
    allow_ocr = any(a["kind"] == "ocr_text" and a["allow_micro_claims"] for a in arbitrations)
    has_hand_roi = any(a["kind"] == "hand" for a in arbitrations)
    has_eye_roi = any(a["kind"] == "eye_iris" for a in arbitrations)
    has_ocr_roi = any(a["kind"] == "ocr_text" for a in arbitrations)

    hand_micro_kw = ("five_fingers", "five_distinct_fingers", "fingernails", "knuckles", "tripod_grip")
    eye_micro_kw = ("heterochromia", "iris", "left_eye_", "right_eye_")
    ocr_micro_kw = ("readable_text", "crisp_lettering", "exact_spelling")

    kept: List[str] = []
    for t in tags:
        tl = str(t).strip().lower()
        if not tl:
            continue
        if has_hand_roi and not allow_hand and any(k in tl for k in hand_micro_kw):
            continue
        if has_eye_roi and not allow_eye and any(k in tl for k in eye_micro_kw):
            continue
        if has_ocr_roi and not allow_ocr and any(k in tl for k in ocr_micro_kw):
            continue
        kept.append(str(t).strip())
    return kept
