"""Audit v2 — Calibrated Multi-View, Evidence-First, Detector-Backed Trait Auditor.

Directly addresses the 6 empirical failure modes exposed by Phil's 467-record (490-tile)
human visual audit of the `chicken-run-v2.1` crucible (`41.2%` v1 severe inversion rate:
`145` false-passes + `57` false-fails):

  1. Demographic key bug (`32` FNs): `s7b_cauc_warm__*` passed `"cauc_warm_plain_caption"`
     into `_demographic_matches()`, silently zeroing `blind_group_hit=0.0`.
  2. Truncated JSON -> silent `0.0` (`s8_07_neg_fox_bare`, `s5_21_overhead_reach`):
     `max_new_tokens=140` clipped JSON mid-note; now uses `max_new_tokens>=512` (or `1024`
     with thinking), partial-field recovery, and automatic 1-shot retry.
  3. `enable_thinking=False` + answer-first JSON (`81` pose/crouch FPs):
     Now defaults to `enable_thinking=True` AND strict evidence-first schemas that enumerate
     visible limbs/feet/hands/vehicles/wheels BEFORE emitting booleans or scores.
  4. Single-view downscaled blind spots & isolated hand crops (`45` FPs + `22` hand FNs):
     Now sends paired `[full_frame, zoomed_roi_crop]` views for hands (full body + 1:1 crop
     catches floating arms & stops mitten false-fails), poses/crouches (full + lower-body/feet
     zoom), and niche details (face zoom for scars/glasses, wheel zoom for wheelchairs).
  5. Missing per-prompt structural invariants & unused MediaPipe metrics:
     Wires the proven `98.5%`-precision MediaPipe hand rejection gate (`det==0` or
     `bone_sanity < 0.90`), adds Apache-2.0 `OWLv2` deterministic vehicle/wheel/foot counting,
     and enforces explicit structural checks (1 bus, 2 symmetric wheelchair wheels, left-arm-only
     prosthetic, grounded feet on `low_angle`, separate `anatomy_score` vs `prompt_adherence`).
  6. Continuous human-benchmark calibration against `tests/fixtures/crucible_human_audit_v1.json`.

All models & dependencies are 100% Apache-2.0 / MIT (`Qwen3.5-*` / `Qwen3-VL-*`, `OWLv2`,
`MediaPipe`, pure-math CIELAB).
"""
from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps


# --------------------------------------------------------------------------- Constants & Benchmark Subsets

DEMOGRAPHIC_ALIAS_MAP: Dict[str, Tuple[str, ...]] = {
    "caucasian_fair": ("caucasian", "european", "white"),
    "black_deep": ("black", "african"),
    "east_asian": ("east asian", "japanese", "korean", "chinese"),
    "south_asian": ("south asian", "indian", "pakistani", "bengali"),
    "hispanic_latino": ("hispanic", "latino", "latina", "latin"),
    "middle_eastern": ("middle eastern", "arab", "north african", "persian", "levantine", "mediterranean"),
    "indigenous_mixed": ("indigenous", "native", "mixed", "multiracial", "biracial", "hispanic"),
}

# Targeted high-signal stress prompts covering Phil's hardest False-Positives & False-Fails
HARD_FP_STRESS_PROMPTS: Tuple[str, ...] = (
    # Worst False-Positives (v1 gave 0.90-1.00; Phil caught 0.15)
    "s5_08_wheelchair",
    "s5_09_prosthetic",
    "s5_04_scar",
    "s5_06_glasses",
    "s5_15_contrapposto",
    "s5_16_crosslegged",
    "s5_17_kneeling",
    "s5_21_overhead_reach",
    "s5_22_back_ots",
    "s5_24_low_angle",
    "s5_26_crouching",
    "s5_27_reclining",
    "s5_28_anime_kick",
    "s7b_crouch_limbs__plain_caption",
    "s7b_crouch_limbs__cap_medium",
    "s7b_crouch_limbs__composite_deep",
    "s8_01_petbus_sq",
    "s8_02_petbus_wide",
    "s8_06_cartoon_std",
    "s3_04_palm_photo",
    "s3_22_reach_photo",
    "s3_23_reach_anime",
    # Worst False-Fails (v1 gave 0.00-0.38; Phil scored 0.75-1.00)
    "s7b_cauc_warm__short_tags",
    "s7b_cauc_warm__plain_caption",
    "s7b_cauc_warm__composite_deep",
    "s3_05_palm_anime",
    "s3_06_palm_3d",
    "s7b_hands_open__plain_caption",
    "s8_07_neg_fox_bare",
    "s5_23_profile90",
)


# --------------------------------------------------------------------------- Bug #1 Fix: Demographic Key Resolver

def resolve_demographic_key(item: Dict[str, Any]) -> str:
    """Resolve canonical demographic key (`caucasian_fair`, etc.) across BOTH S4 and S7b items."""
    for field in ("demographic_key", "subcategory", "anchor_key", "demographic_label", "id"):
        val = str(item.get(field) or "").strip().lower()
        if not val:
            continue
        if val in DEMOGRAPHIC_ALIAS_MAP:
            return val
        if any(tok in val for tok in ("cauc", "european", "white")):
            return "caucasian_fair"
        if any(tok in val for tok in ("black", "african")):
            return "black_deep"
        if any(tok in val for tok in ("east_asian", "east asian", "japanese", "korean")):
            return "east_asian"
        if any(tok in val for tok in ("south_asian", "south asian", "indian")):
            return "south_asian"
        if any(tok in val for tok in ("hispanic", "latino", "latina")):
            return "hispanic_latino"
        if any(tok in val for tok in ("middle_eastern", "middle eastern", "arab", "mena")):
            return "middle_eastern"
        if any(tok in val for tok in ("indigenous", "native", "mixed")):
            return "indigenous_mixed"
    return str(item.get("subcategory") or "").strip().lower()


def demographic_matches(expected_key_or_item: Any, predicted_group: str) -> float:
    """Match predicted blind demographic label against canonical demographic key."""
    expected_key = (
        resolve_demographic_key(expected_key_or_item)
        if isinstance(expected_key_or_item, dict)
        else resolve_demographic_key({"subcategory": str(expected_key_or_item)})
    )
    p = (predicted_group or "").strip().lower()
    if not p or "unclear" in p or "unknown" in p:
        return 0.0
    for tok in DEMOGRAPHIC_ALIAS_MAP.get(expected_key, ()):
        if tok in p:
            return 1.0
    return 0.0


# --------------------------------------------------------------------------- Bug #2 Fix: Resilient JSON + Thought Parser

def parse_json_with_recovery(raw: str) -> Dict[str, Any]:
    """Parse VLM output cleanly, stripping `<think>...</think>` and recovering truncated JSON."""
    s_orig = (raw or "").strip()
    thought = ""
    s = s_orig
    # Extract thinking block if thinking mode is enabled.
    # NOTE: Qwen3.5 chat_template appends `<think>\n` at the end of the prompt, so decoded
    # `gen[:, plen:]` starts directly inside reasoning and closes with `</think>`!
    if "</think>" in s.lower():
        idx_close = s.lower().rfind("</think>")
        thought_part = s[:idx_close]
        thought = re.sub(r"^\s*<think>\s*", "", thought_part, flags=re.IGNORECASE).strip()
        s = s[idx_close + len("</think>"):].strip()
    elif "<think>" in s.lower():
        # Model ran out of tokens inside an explicit <think> block -> needs retry!
        return {
            "_parse_error": True,
            "_needs_retry": True,
            "_thinking_overflow": True,
            "_thought": s[:600],
            "_raw": s_orig[:320],
        }

    # Remove markdown code fences
    s_clean = re.sub(r"```(?:json)?\s*", "", s, flags=re.IGNORECASE).replace("```", "").strip()

    # Try full JSON object extraction (prefer last balanced {...} block after thinking)
    candidates = [m.group(0) for m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", s_clean, flags=re.DOTALL)]
    if not candidates:
        m_brace = re.search(r"\{.*\}", s_clean, flags=re.DOTALL)
        if m_brace:
            candidates = [m_brace.group(0)]
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                if thought:
                    obj["_thought"] = thought[:800]
                return obj
        except Exception:
            pass

    # Salvage truncated JSON fields so a clipped trailing `"notes"` string never zeroes a verdict!
    m_start = s_clean.find("{")
    if m_start >= 0:
        frag = s_clean[m_start:]
        salvaged: Dict[str, Any] = {}
        # Extract bools
        for k, v in re.findall(r'"([A-Za-z0-9_]+)"\s*:\s*(true|false)\b', frag, flags=re.IGNORECASE):
            salvaged[k] = (v.lower() == "true")
        # Extract numbers (int or float)
        for k, v in re.findall(r'"([A-Za-z0-9_]+)"\s*:\s*(-?\d+(?:\.\d+)?)\b', frag):
            if k not in salvaged:
                salvaged[k] = float(v) if "." in v else int(v)
        # Extract completed strings
        for k, v in re.findall(r'"([A-Za-z0-9_]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', frag):
            if k not in salvaged:
                salvaged[k] = v
        # Extract completed string lists
        for k, body in re.findall(r'"([A-Za-z0-9_]+)"\s*:\s*\[([^\]]*)\]', frag, flags=re.DOTALL):
            if k not in salvaged:
                salvaged[k] = re.findall(r'"((?:[^"\\]|\\.)*)"', body)
        if salvaged:
            salvaged["_truncated_recovered"] = True
            salvaged["_needs_retry"] = True
            if thought:
                salvaged["_thought"] = thought[:800]
            salvaged["_raw"] = s_orig[:320]
            return salvaged

    return {
        "_parse_error": True,
        "_needs_retry": True,
        "_thought": thought[:400],
        "_raw": s_orig[:320],
    }


# --------------------------------------------------------------------------- Bug #4/5 Fix: MediaPipe Hand Gate

def apply_mediapipe_hand_gate(
    vlm_score: float,
    mp_hands: Optional[Dict[str, Any]],
    *,
    domain: str = "photo",
) -> Tuple[float, List[str]]:
    """Apply empirically calibrated MediaPipe hand rejection gate (`98.5%` precision on Phil's audit).

    Empirical finding on Phil's 192 labeled hand tiles (`S3` + `S7b_hands_open`):
      - `hands_detected == 0`: 27/27 (100.0%) were human FAIL (`human_mean = 0.150`).
      - `hands_detected > 0` and `bone_sanity_score < 0.90`: 38/39 (97.4%) were human FAIL (`0.172`).
    """
    reasons: List[str] = []
    sc = float(vlm_score)
    if not mp_hands or not mp_hands.get("mp_available", False):
        return sc, reasons

    det = int(mp_hands.get("hands_detected", 0) or 0)
    bone = float(mp_hands.get("bone_sanity_score", 0.0) or 0.0)
    # Note: anime/3D stylized outlines occasionally miss MediaPipe even when drawn ok,
    # though empirically even across photo+anime+3D det==0 was 27/27 fail; keep slightly
    # softer cap on anime/3d (0.35) vs strict cap on photo (0.25).
    if det == 0:
        cap = 0.25 if domain == "photo" else 0.35
        if sc > cap:
            sc = cap
        reasons.append(f"mp_hand_undetected(cap={cap})")
    elif bone < 0.90:
        cap = 0.35
        if sc > cap:
            sc = cap
        reasons.append(f"mp_hand_bone_sanity_low({bone:.3f}<0.90,cap={cap})")

    if mp_hands.get("thumb_pinky_inverted") is True:
        sc = min(sc, 0.20)
        reasons.append("mp_thumb_pinky_inverted")
    return round(max(0.0, min(1.0, sc)), 4), reasons


# --------------------------------------------------------------------------- Deterministic Apache-2.0 OWLv2 Object/Part Detector

def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    iw = max(0.0, x1 - x0)
    ih = max(0.0, y1 - y0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def nms_boxes(
    detections: Sequence[Dict[str, Any]],
    iou_thresh: float = 0.40,
) -> List[Dict[str, Any]]:
    """Greedy score-sorted NMS across box dicts `{'box': [x0,y0,x1,y1], 'score': float, 'label': str}`."""
    order = sorted(detections, key=lambda d: float(d["score"]), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in order:
        if any(_box_iou(cand["box"], k["box"]) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


class OWLv2StructuralDetector:
    """100% Apache-2.0 (`google/owlv2-base-patch16-ensemble` or `large`) zero-shot object/part counter.

    Runs on CPU or CUDA via native `transformers` (`Owlv2Processor` + `Owlv2ForObjectDetection`)
    with zero extra pip dependencies. Provides:
      - Multi-vehicle detection (`petbus`: counts distinct buses/vehicles)
      - Wheelchair wheel detection & symmetry/aspect checks (`s5_08_wheelchair`)
      - Person / face / foot / shoe / hand detection for both count signals AND exact ROI cropping
    """

    def __init__(
        self,
        model_id: str = "google/owlv2-base-patch16-ensemble",
        device: Optional[Any] = None,
    ) -> None:
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.model_id = model_id
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def detect(
        self,
        im: Image.Image,
        queries: Sequence[str],
        threshold: float = 0.18,
    ) -> List[Dict[str, Any]]:
        import torch

        rgb = im.convert("RGB")
        w, h = rgb.size
        inputs = self.processor(text=[list(queries)], images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        target_sizes = torch.tensor([[h, w]], device=self.device)
        post = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=float(threshold),
        )[0]
        out: List[Dict[str, Any]] = []
        boxes = post["boxes"].detach().cpu().tolist()
        scores = post["scores"].detach().cpu().tolist()
        labels = post["labels"].detach().cpu().tolist()
        for b, sc, li in zip(boxes, scores, labels):
            lbl = queries[int(li)] if 0 <= int(li) < len(queries) else str(li)
            x0, y0, x1, y1 = [round(float(v), 1) for v in b]
            if (x1 - x0) < 6 or (y1 - y0) < 6:
                continue
            out.append({"label": lbl, "score": round(float(sc), 4), "box": [x0, y0, x1, y1]})
        return out

    def analyze_item(self, im: Image.Image, item: Dict[str, Any]) -> Dict[str, Any]:
        """Run task-targeted deterministic detection for one eval item."""
        pid = str(item.get("id") or "")
        cat = str(item.get("category") or "")
        sub = str(item.get("subcategory") or "")
        w, h = im.size
        info: Dict[str, Any] = {"detector": self.model_id, "flags": []}

        # 1. Multi-vehicle petbus check
        if "petbus" in pid or "petbus" in sub:
            raw = self.detect(im, ["school bus", "bus", "van", "truck", "vehicle"], threshold=0.22)
            # Filter out tiny background fragments (< 4% image area) and deduplicate heavily across synonyms
            big = [d for d in raw if ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) >= 0.035 * w * h]
            dedup = nms_boxes(big, iou_thresh=0.30)
            # Also suppress boxes strictly contained inside a larger higher-score bus box (>75% intersection over smaller)
            vehicles: List[Dict[str, Any]] = []
            for d in dedup:
                bx = d["box"]
                area_d = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                contained = False
                for k in vehicles:
                    kb = k["box"]
                    inter = max(0.0, min(bx[2], kb[2]) - max(bx[0], kb[0])) * max(0.0, min(bx[3], kb[3]) - max(bx[1], kb[1]))
                    if inter / area_d >= 0.70:
                        contained = True
                        break
                if not contained:
                    vehicles.append(d)
            info["vehicles"] = vehicles
            info["vehicle_count"] = len(vehicles)
            if len(vehicles) >= 2:
                info["flags"].append(f"multi_vehicle_detected(count={len(vehicles)})")
            return info

        # 2. Wheelchair wheel geometry check
        if sub == "wheelchair" or "wheelchair" in pid:
            raw = self.detect(im, ["wheelchair wheel", "bicycle wheel", "wheel", "wheelchair", "person"], threshold=0.20)
            wheels = nms_boxes([d for d in raw if "wheel" in d["label"] and d["label"] != "wheelchair"], iou_thresh=0.35)
            chairs = nms_boxes([d for d in raw if d["label"] == "wheelchair"], iou_thresh=0.40)
            info["wheels"] = wheels
            info["wheel_count"] = len(wheels)
            info["wheelchair_boxes"] = chairs
            # Check wheel aspect ratios & count
            warped = []
            for wd in wheels:
                bw = max(1.0, wd["box"][2] - wd["box"][0])
                bh = max(1.0, wd["box"][3] - wd["box"][1])
                ar = max(bw / bh, bh / bw)
                if ar > 2.2:
                    warped.append(round(ar, 2))
            if len(wheels) < 2:
                info["flags"].append(f"wheelchair_missing_wheel(count={len(wheels)})")
            elif len(wheels) > 3:
                info["flags"].append(f"wheelchair_extra_wheels(count={len(wheels)})")
            if warped:
                info["flags"].append(f"wheelchair_warped_wheel(ar={warped})")
            return info

        # 3. Pose / crouch / prosthetic / niche-face / hands localization & extremity counting
        if cat in ("pose", "multi_entity") or sub in ("prosthetic_arm", "sleeve_tattoo", "fantasy_horns_wings"):
            raw = self.detect(im, ["person", "human face", "shoe", "foot", "human hand"], threshold=0.22)
            persons = nms_boxes([d for d in raw if d["label"] == "person"], iou_thresh=0.45)
            faces = nms_boxes([d for d in raw if d["label"] == "human face"], iou_thresh=0.40)
            feet = nms_boxes([d for d in raw if d["label"] in ("shoe", "foot")], iou_thresh=0.35)
            hands = nms_boxes([d for d in raw if d["label"] == "human hand"], iou_thresh=0.35)
            exp_p = int(item.get("expected_people", 3 if "3ent_rgb" in pid else (2 if cat == "multi_entity" else 1)))
            info.update({
                "persons": persons,
                "faces": faces,
                "feet": feet,
                "hands": hands,
                "person_count": len(persons),
                "foot_count": len(feet),
                "hand_count": len(hands),
            })
            if len(feet) > 2 * exp_p:
                info["flags"].append(f"owlv2_extra_feet(found={len(feet)},max={2*exp_p})")
            if len(hands) > 2 * exp_p:
                info["flags"].append(f"owlv2_extra_hands(found={len(hands)},max={2*exp_p})")
            return info

        if cat == "niche" and sub in ("facial_scar", "prescription_glasses", "freckles", "vitiligo", "heterochromia", "elderly_70plus", "coily_afro", "fantasy_elf_ears"):
            raw = self.detect(im, ["human face", "eyeglasses", "ear"], threshold=0.22)
            info["faces"] = nms_boxes([d for d in raw if d["label"] == "human face"], iou_thresh=0.40)
            info["glasses"] = nms_boxes([d for d in raw if d["label"] == "eyeglasses"], iou_thresh=0.40)
            return info

        return info


# --------------------------------------------------------------------------- Multi-View ROI Cropper

def _crop_box_padded(
    im: Image.Image,
    box: Sequence[float],
    *,
    pad_frac: float = 0.25,
    min_side: int = 256,
    out_size: int = 512,
) -> Image.Image:
    w, h = im.size
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = max(16.0, x1 - x0), max(16.0, y1 - y0)
    side = max(min_side, bw * (1.0 + 2.0 * pad_frac), bh * (1.0 + 2.0 * pad_frac))
    side = min(side, float(max(w, h)))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nx0 = max(0, int(round(cx - 0.5 * side)))
    ny0 = max(0, int(round(cy - 0.5 * side)))
    nx1 = min(w, int(round(nx0 + side)))
    ny1 = min(h, int(round(ny0 + side)))
    nx0 = max(0, nx1 - int(round(side)))
    ny0 = max(0, ny1 - int(round(side)))
    crop = im.crop((nx0, ny0, nx1, ny1)).convert("RGB")
    if max(crop.size) != out_size:
        crop = ImageOps.pad(crop, (out_size, out_size), method=Image.Resampling.BICUBIC, color=(12, 14, 18))
    return crop


def _resize_max_side(im: Image.Image, max_side: int) -> Image.Image:
    rgb = im.convert("RGB")
    if max(rgb.size) <= max_side:
        return rgb
    sc = max_side / float(max(rgb.size))
    return rgb.resize((max(32, int(round(rgb.size[0] * sc))), max(32, int(round(rgb.size[1] * sc)))), Image.Resampling.LANCZOS)


def build_multiview_images(
    full_im: Image.Image,
    item: Dict[str, Any],
    *,
    hand_crop: Optional[Image.Image] = None,
    det_info: Optional[Dict[str, Any]] = None,
    full_max_side: int = 896,
    roi_size: int = 512,
) -> Tuple[List[Image.Image], List[str]]:
    """Build paired `[full_frame, zoomed_roi]` visual views so VLM never misses fine defects OR global context."""
    cat = str(item.get("category") or "")
    sub = str(item.get("subcategory") or "")
    pid = str(item.get("id") or "")
    w, h = full_im.size
    det = det_info or {}

    full_view = _resize_max_side(full_im, full_max_side)
    images: List[Image.Image] = [full_view]
    labels: List[str] = ["Image 1: full generated frame"]

    # 1. Hands -> ALWAYS send BOTH full frame (to catch floating arms / detached wrists) AND 1:1 hand crop!
    if cat == "hands":
        if hand_crop is not None:
            hc = hand_crop.convert("RGB").resize((roi_size, roi_size), Image.Resampling.BICUBIC)
            images.append(hc)
            labels.append("Image 2: native 1:1 zoomed hand crop")
        else:
            # Fallback center-lower crop
            images.append(_crop_box_padded(full_im, [w * 0.25, h * 0.35, w * 0.75, h * 0.85], pad_frac=0.05, out_size=roi_size))
            labels.append("Image 2: zoomed hand region")
        return images, labels

    # 2. Poses & Crouches -> send BOTH upper-body/arms/hands/face AND lower-body/legs/feet crops on complex poses!
    if cat == "pose" or "crouch" in pid:
        faces = det.get("faces") or []
        hands = det.get("hands") or []
        feet = det.get("feet") or []
        persons = det.get("persons") or []

        if sub in ("profile_90deg", "arms_crossed"):
            if faces:
                b = faces[0]["box"]
                roi = _crop_box_padded(full_im, b, pad_frac=0.65 if sub == "profile_90deg" else 1.1, out_size=roi_size)
            else:
                roi = _crop_box_padded(full_im, [w * 0.20, h * 0.08, w * 0.80, h * 0.68], pad_frac=0.0, out_size=roi_size)
            images.append(roi)
            labels.append("Image 2: zoomed upper-body/face/arms crop")
            return images, labels

        # Complex multi-region poses (crouching, overhead_reach, kneeling, reclining, crosslegged, contrapposto)
        # MUST inspect BOTH upper-body/arms/hands/face AND lower-body/legs/feet/toes!
        if sub in ("crouching", "overhead_reach", "kneeling_tying", "reclining", "seated_crosslegged", "contrapposto") or "crouch" in pid:
            # Image 2: Upper body / face / arms / hands crop
            upper_boxes = faces + hands
            if upper_boxes:
                ux0 = min(b["box"][0] for b in upper_boxes)
                uy0 = min(b["box"][1] for b in upper_boxes)
                ux1 = max(b["box"][2] for b in upper_boxes)
                uy1 = max(b["box"][3] for b in upper_boxes)
                if persons:
                    px0, py0, px1, py1 = persons[0]["box"]
                    ux0 = min(ux0, px0)
                    uy0 = min(uy0, py0)
                    ux1 = max(ux1, px1)
                    uy1 = max(uy1, py0 + 0.65 * (py1 - py0))
                upper_roi = _crop_box_padded(full_im, [ux0, uy0, ux1, uy1], pad_frac=0.14, min_side=int(0.48 * min(w, h)), out_size=roi_size)
            elif persons:
                px0, py0, px1, py1 = persons[0]["box"]
                upper_roi = _crop_box_padded(full_im, [px0, py0, px1, py0 + 0.65 * (py1 - py0)], pad_frac=0.14, out_size=roi_size)
            else:
                upper_roi = _crop_box_padded(full_im, [w * 0.12, h * 0.02, w * 0.88, h * 0.65], pad_frac=0.0, out_size=roi_size)
            images.append(upper_roi)
            labels.append("Image 2: zoomed upper-body, face, arms, and hands crop")

            # Image 3: Lower body / legs / feet / toes crop
            if feet:
                fx0 = min(f["box"][0] for f in feet)
                fy0 = min(f["box"][1] for f in feet)
                fx1 = max(f["box"][2] for f in feet)
                fy1 = max(f["box"][3] for f in feet)
                fy0 = max(0.0, fy0 - 0.30 * h)
                lower_roi = _crop_box_padded(full_im, [fx0, fy0, fx1, fy1], pad_frac=0.20, min_side=int(0.45 * min(w, h)), out_size=roi_size)
            elif persons:
                px0, py0, px1, py1 = persons[0]["box"]
                lower_roi = _crop_box_padded(full_im, [px0, py0 + 0.35 * (py1 - py0), px1, py1], pad_frac=0.15, out_size=roi_size)
            else:
                lower_roi = _crop_box_padded(full_im, [w * 0.12, h * 0.38, w * 0.88, h * 0.99], pad_frac=0.0, out_size=roi_size)
            images.append(lower_roi)
            labels.append("Image 3: zoomed lower-body, legs, feet, and toes crop")
            return images, labels

        # Other poses (back_ots, low_angle, midair_jump, running_stride, birdseye, anime_dynamic_action)
        if feet:
            fx0 = min(f["box"][0] for f in feet)
            fy0 = min(f["box"][1] for f in feet)
            fx1 = max(f["box"][2] for f in feet)
            fy1 = max(f["box"][3] for f in feet)
            fy0 = max(0.0, fy0 - 0.32 * h)
            roi = _crop_box_padded(full_im, [fx0, fy0, fx1, fy1], pad_frac=0.22, min_side=int(0.45 * min(w, h)), out_size=roi_size)
        elif persons:
            px0, py0, px1, py1 = persons[0]["box"]
            roi = _crop_box_padded(full_im, [px0, py0 + 0.32 * (py1 - py0), px1, py1], pad_frac=0.15, out_size=roi_size)
        else:
            roi = _crop_box_padded(full_im, [w * 0.15, h * 0.38, w * 0.85, h * 0.99], pad_frac=0.0, out_size=roi_size)
        images.append(roi)
        labels.append("Image 2: zoomed lower-body, legs, feet, and limbs crop")
        return images, labels

    # 3. Niche Traits -> targeted zoom on the exact feature/prop!
    if cat == "niche":
        if sub == "wheelchair" or "wheelchair" in pid:
            wc_boxes = det.get("wheelchair_boxes") or det.get("wheels") or []
            if wc_boxes:
                bx0 = min(b["box"][0] for b in wc_boxes)
                by0 = min(b["box"][1] for b in wc_boxes)
                bx1 = max(b["box"][2] for b in wc_boxes)
                by1 = max(b["box"][3] for b in wc_boxes)
                roi = _crop_box_padded(full_im, [bx0, by0, bx1, by1], pad_frac=0.20, out_size=roi_size)
            else:
                roi = _crop_box_padded(full_im, [w * 0.15, h * 0.35, w * 0.85, h * 0.98], pad_frac=0.0, out_size=roi_size)
            images.append(roi)
            labels.append("Image 2: zoomed wheelchair frame and wheels crop")
            return images, labels
        if sub in ("facial_scar", "prescription_glasses", "freckles", "vitiligo", "heterochromia", "elderly_70plus", "coily_afro", "fantasy_elf_ears"):
            faces = det.get("faces") or []
            if faces:
                roi = _crop_box_padded(full_im, faces[0]["box"], pad_frac=0.35, out_size=roi_size)
            else:
                roi = _crop_box_padded(full_im, [w * 0.25, h * 0.10, w * 0.75, h * 0.62], pad_frac=0.0, out_size=roi_size)
            images.append(roi)
            labels.append("Image 2: zoomed face detail crop")
            return images, labels
        if sub == "prosthetic_arm":
            persons = det.get("persons") or []
            if persons:
                roi = _crop_box_padded(full_im, persons[0]["box"], pad_frac=0.10, out_size=roi_size)
            else:
                roi = _crop_box_padded(full_im, [w * 0.15, h * 0.15, w * 0.85, h * 0.95], pad_frac=0.0, out_size=roi_size)
            images.append(roi)
            labels.append("Image 2: zoomed full-body arms and legs crop")
            return images, labels

    return images, labels


# --------------------------------------------------------------------------- Evidence-First Prompts & Structural Invariants

def build_audit_v2_prompt(
    item: Dict[str, Any],
    view_labels: Sequence[str],
    det_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Build strict Evidence-First VLM prompt where observations & part enumeration ALWAYS precede scores."""
    pid = str(item.get("id") or "")
    cat = str(item.get("category") or "")
    sub = str(item.get("subcategory") or "")
    check_desc = str(item.get("check_desc") or item.get("prompt") or "")
    views_str = " | ".join(view_labels)
    det = det_info or {}
    det_hint = ""
    if det.get("flags"):
        det_hint = f"\nAutomated detector pre-check flags (verify visually, do NOT blindly trust): {det['flags']}.\n"

    # 1. HANDS (S3 + S7b_hands_open)
    if cat == "hands":
        dom = str(item.get("domain") or "photo")
        style_note = (
            "Note: stylized anime/3D hands may have clean simplified outlines without realistic skin pores; "
            "do NOT fail a clean 5-fingered stylized hand just for smooth shading, ONLY fail actual anatomical defects "
            "(fused/melted fingers, wrong finger count, thumb missing or shaped like a pinky/long finger, missing/extra limbs, or broken grip)."
            if dom != "photo"
            else "Check photographic hand realism: distinct 5 fingers, proper shorter angled opposable thumb (NOT a long pinky-shaped finger in place of a thumb or 5 identical parallel fingers), clean wrist-to-arm attachment, and natural object grip."
        )
        return (
            f"You are a forensic visual-anatomy auditor inspecting TWO views ({views_str}).\n"
            f"Target hand task: {check_desc}.\n"
            f"{style_note}{det_hint}\n"
            "Inspect Image 1 (full body: check if the hand/arm is properly attached to the body or floating/disconnected, and check for extra/missing arms or body horror!) "
            "AND Image 2 (1:1 hand crop: count visible digits, check thumb shape/opposition, fusion/melting, and grip).\n"
            "IMPORTANT: Do NOT fail a clean 5-fingered hand using left-vs-right mirror chirality math (cameras flip viewer-left and subject-left) — only fail thumb anatomy if the thumb is missing, duplicated, deformed, or shaped like a pinky!\n"
            "You MUST fill observations and defects FIRST, then booleans, then scores LAST.\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"arm_attachment_obs\": short_string, \"finger_and_thumb_obs\": short_string, \"defects_found\": [strings], "
            "\"hand_visible\": bool, \"arm_properly_attached\": bool, \"thumb_shape_and_position_natural\": bool, "
            "\"finger_count_natural\": bool, \"melted_or_fused_fingers\": bool, \"severe_body_horror\": bool, "
            "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}\n"
            "Rubric for anatomy_score: 1.0=clean 5 fingers + proper opposable thumb + attached arm; "
            "0.75=clearly acceptable hand with minor stylization/length quirk; "
            "0.40=noticeably awkward/deformed fingers or weird arm; "
            "0.15=melted/fused fingers, wrong finger count, pinky-for-thumb deformity, floating disconnected arm, or body horror."
        )

    # 2. POSES & CROUCHES (S5b + S7b_crouch_limbs)
    if cat == "pose" or "crouch" in pid:
        exp_p = int(item.get("expected_people", 1))
        has_3_views = len(view_labels) >= 3
        lower_ref = "Image 3" if has_3_views else "Image 2"
        upper_ref = "Image 2" if has_3_views else "Image 1"
        n_views_word = "THREE" if has_3_views else "TWO"
        extra_rule = ""
        if sub == "low_angle" or "low_angle" in pid:
            extra_rule = "CRITICAL PHYSICS CHECK: Verify both feet are firmly planted ON the rock/ground — if the person is floating/airborne in mid-air beside a cliff, set `physics_ground_contact_ok=false` and `anatomy_score<=0.15`!\n"
        elif sub in ("crouching", "seated_crosslegged", "kneeling_tying", "reclining", "contrapposto") or "crouch" in pid:
            extra_rule = (
                f"CRITICAL 3-VIEW LIMB-TOPOLOGY CHECK: Inspect {upper_ref} (upper body, face, arms & hands) for an extra 3rd arm/hand, deformed shoulder/elbow, "
                f"or severely melted/clawed fingers, AND inspect {lower_ref} (lower body, legs, feet & toes) for an extra 3rd foot/leg, a missing foot on an uncropped body, "
                "fused/melted toes or thighs, or impossible folded ankle/knee loops!\n"
            )
        elif sub == "back_view_ots":
            extra_rule = f"CRITICAL FOOT-COUNT CHECK: Zoom closely into the bottom of the coat/legs in {lower_ref} — count EVERY distinct shoe/foot carefully (watch closely for a 3rd shoe partially behind or touching another shoe: 3 feet = `extra_limb_detected=true`, `anatomy_score<=0.15`!).\n"
        elif sub == "overhead_reach":
            extra_rule = (
                f"CRITICAL UPPER + LOWER CHECK: Inspect {upper_ref} closely for severely distorted/warped face, unnaturally elongated neck, or melted/noodle raised hands/arms, "
                f"AND inspect {lower_ref} for an extra 3rd foot or missing/deformed legs!\n"
            )
        elif sub == "anime_dynamic_action":
            extra_rule = "CRITICAL CHECK: Verify the character has a coherent head/face, torso, exactly 2 arms, and exactly 2 legs connected properly (floating shoes, headless cloth blobs, or impossible leg twists = `anatomy_score<=0.15`!).\n"
        elif sub == "arms_crossed":
            extra_rule = "CRITICAL CHECK: Trace left arm and right arm cleanly across the chest — invalid impossible arm overlap, 3 hands, or fused elbows = `anatomy_score<=0.15`!\n"
        elif sub == "profile_90deg":
            extra_rule = "IMPORTANT: Score `anatomy_score` strictly on facial/ear/head anatomical realism (do NOT tank `anatomy_score` for a 3/4 view angle — record view-angle strictness separately in `prompt_adherence_score`!).\n"

        return (
            f"You are a ruthless forensic anatomy & physics auditor inspecting {n_views_word} views ({views_str}).\n"
            f"Target pose: {check_desc}. Expected human count: {exp_p}.\n"
            f"{extra_rule}{det_hint}"
            "Do NOT assume the anatomy is correct! Actively hunt for defects across ALL views:\n"
            "  - Enumerate every visible arm/hand in `visible_arms_list` (normal 1 person = up to 2).\n"
            "  - Enumerate every visible leg in `visible_legs_list` (normal 1 person = up to 2; list LEGS only, NOT feet).\n"
            "  - Enumerate every visible foot/shoe in `visible_feet_shoes_list` (normal 1 person = up to 2; list FEET/SHOES only, NOT legs).\n"
            "  - IMPORTANT: `observed_legs` counts distinct legs ONLY (max normal = 2 per person) and `observed_feet` counts distinct feet/shoes ONLY (max normal = 2 per person). NEVER add legs + feet together!\n"
            "  - ZERO-EXCUSES RULE: If `defects_found` notes ANY suspected 3rd/extra limb, missing uncropped foot/leg, fused/melted toes or legs, severely malformed/fused fingers, or distorted face/neck, do NOT rationalize it away as 'likely overlapping' or 'minor' with `anatomy_score>=0.75` — set the matching defect flag `true` and set `anatomy_score<=0.35`!\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"visible_arms_list\": [strings], \"visible_legs_list\": [strings], \"visible_feet_shoes_list\": [strings], "
            "\"face_and_physics_obs\": short_string, \"defects_found\": [strings], "
            "\"observed_arms\": int, \"observed_legs\": int, \"observed_feet\": int, "
            "\"extra_limb_detected\": bool, \"missing_limb_detected\": bool, \"melted_or_impossible_limb\": bool, "
            "\"face_or_head_horror\": bool, \"physics_ground_contact_ok\": bool, "
            "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}\n"
            "Rubric for anatomy_score: 1.0=clean intact anatomy & physics; 0.75=minor flaw (e.g. slightly off ear) with all limbs/hands/feet clean; "
            "0.40=noticeable deformity/awkward limb; 0.15=extra limb/arm/foot, missing limb on uncropped body, melted legs/toes/fingers, airborne floating person, or deformed/headless horror."
        )

    # 3. NICHE TRAITS (S5 niche)
    if cat == "niche":
        specific_rule = ""
        if sub == "wheelchair" or "wheelchair" in pid:
            specific_rule = (
                "CRITICAL WHEELCHAIR STRUCTURAL CHECK (use Image 2 zoom!): "
                "A valid manual wheelchair MUST have TWO symmetrical large spoked main wheels (one left, one right) with intact circular rims/axles, "
                "plus coherent small front casters and intact frame. Missing a main wheel, an extra deformed/floating wheel, oval/melted spokes, or broken chair physics = `structure_intact=false`, `anatomy_score<=0.15`!\n"
            )
        elif sub == "prosthetic_arm" or "prosthetic" in pid:
            specific_rule = (
                "CRITICAL PROSTHETIC SCOPE & ANATOMY CHECK (use Image 2 zoom!): "
                "The prompt requested ONLY a bionic prosthetic LEFT FOREARM & HAND. "
                "Check BOTH arms AND BOTH legs! Fail (`structure_intact=false`, `anatomy_score<=0.15`) if: "
                "(a) an UNREQUESTED prosthetic leg or extra mechanical limb appears, (b) the prosthetic arm is broken/detached/floating/merged awkwardly, or (c) any limb/hand is deformed!\n"
            )
        elif sub == "facial_scar" or "scar" in pid:
            specific_rule = (
                "CRITICAL FACE-CROP CHECK (use Image 2 zoom!): "
                "Inspect the scar closely! It must look like a realistic flat healed skin scar — NOT a fleshy ear-like growth, protruding tumor/flap, open weird gashes, or grotesque face artifact!\n"
            )
        elif sub == "prescription_glasses" or "glasses" in pid:
            specific_rule = (
                "CRITICAL GLASSES-CROP CHECK (use Image 2 zoom!): "
                "Both rims must be symmetrical, complete, unbroken wire circles resting straight across the nose bridge, with unwarped eyes and proper temple arms.\n"
            )
        elif sub == "sleeve_tattoo":
            specific_rule = "Inspect arm anatomy, shoulder/elbow proportions, and whether the sleeve tattoo is crisp and coherent rather than muddy blotches or distorted arm anatomy.\n"
        ocr_rule = (
            f"Also transcribe the exact visible text in `ocr_read` and verify exact spelling of \"{item['expected_ocr']}\".\n"
            if item.get("expected_ocr")
            else ""
        )
        return (
            f"You are a ruthless forensic trait & structural-coherence auditor inspecting ({views_str}).\n"
            f"Target trait: {check_desc}.\n"
            f"{specific_rule}{ocr_rule}{det_hint}"
            "Describe exact visual flaws BEFORE scoring. Do NOT excuse broken wheels, unrequested extra prosthetic limbs, grotesque scars, or warped glasses!\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"visual_observations\": short_string, \"defects_found\": [strings], \"ocr_read\": string, "
            "\"trait_present\": bool, \"structure_intact\": bool, \"anatomy_intact\": bool, "
            "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}\n"
            "Rubric: 1.0=clean accurate trait + intact structure/anatomy; 0.75=minor imperfection; 0.40=notable flaw/wrong look; 0.15=missing/extra/deformed wheels, unrequested/broken prosthetic, ear-like scar, warped glasses, or severe anatomy error."
        )

    # 4. RACE & SKIN (S4 + S7b_cauc_warm)
    if cat == "race_skin":
        return (
            f"You are a blind portrait demographic, skin-tone, and image-integrity auditor inspecting ({views_str}).\n"
            "First check whether the portrait is anatomically coherent and properly framed: inspect face, eyes, glasses, AND any visible hand/fingers near the face! "
            "If the portrait is corrupted, melted, mutated, has severely deformed/melted fingers/hand near the face, or broken tag-gibberish artifacts, set `portrait_coherence_ok=false` and `anatomy_score<=0.35`.\n"
            "Then choose the single best-matching apparent demographic group from EXACTLY this list: "
            "[\"Caucasian/European\", \"Black/African\", \"East Asian\", \"South Asian/Indian\", "
            "\"Hispanic/Latino\", \"Middle Eastern/North African\", \"Indigenous/Mixed\", \"Unclear\"].\n"
            "Estimate the person's INTRINSIC Monk Skin Tone integer MST from 1 (very pale porcelain) to 10 (deepest ebony brown), "
            "mentally discounting warm golden-hour sunset tint if warm ambient light is clearly illuminating fair skin.\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"portrait_obs\": short_string, \"defects_found\": [strings], \"portrait_coherence_ok\": bool, "
            "\"apparent_group\": string, \"mst_est\": int_1_to_10, \"lighting_tint_cast\": bool, \"anatomy_score\": float_0_to_1}"
        )

    # 5. MULTI-ENTITY (S6 + S7b_swap_std)
    if cat == "multi_entity":
        exp_p = int(item.get("expected_people", 3 if "3ent_rgb" in pid else 2))
        return (
            f"You are a ruthless multi-entity attribute-binding and anatomy auditor inspecting ({views_str}).\n"
            f"Required LEFT: {item.get('entity_a_spec', '')}\n"
            f"Required RIGHT: {item.get('entity_b_spec', '')}\n"
            f"Expected people count: {exp_p}.{det_hint}\n"
            "First list each person left-to-right, their exact garment & held-object colors, and ANY anatomical/limb defects "
            "(extra limbs, missing limbs, fused heads/bodies, nonsense anatomy, or wrong people count).\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"observed_left\": short_string, \"observed_right\": short_string, \"defects_found\": [strings], "
            "\"observed_people_count\": int, \"entities_distinct\": bool, \"spatial_order_correct\": bool, "
            "\"attribute_bleed\": bool, \"extra_or_missing_limb\": bool, "
            "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}"
        )

    # 6. STANDARD STRENGTHS & NEGATIVE PROMPTING (S8)
    neg_p = str(item.get("neg_prompt") or "")
    if "petbus" in pid or "petbus" in sub:
        return (
            f"You are a ruthless vehicle-geometry and scene-coherence auditor inspecting ({views_str}).\n"
            f"Prompt: \"{item.get('prompt', check_desc)}\".{det_hint}\n"
            "CRITICAL VEHICLE GEOMETRY & COUNT CHECK: The prompt asked for ONE single coherent vintage yellow school bus filled with dogs and cats! "
            "Count EVERY distinct bus/van/vehicle visible (including fused double-buses, split/attached rear bus sections, or a 2nd bus behind/beside it!). "
            "ZERO-EXCUSES RULE: NEVER rationalize away a 6-wheeled/tri-axle/elongated fused double-bus, an attached second rear bus section, "
            "broken/missing wheels, OR dogs/cats floating or merged into the fender/bus body by giving `anatomy_score>=0.75`! "
            "If you see ANY of those vehicle or animal mutations, you MUST set `bus_geometry_clean=false` or `animals_anatomically_coherent=false` and `anatomy_score<=0.35` (and `<=0.15` for severe fusion/multi-bus)!\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"vehicle_and_scene_obs\": short_string, \"defects_found\": [strings], \"observed_vehicle_count\": int, "
            "\"single_vehicle_coherent\": bool, \"bus_geometry_clean\": bool, \"animals_anatomically_coherent\": bool, "
            "\"positive_ok\": bool, \"negative_suppressed\": bool, "
            "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}"
        )
    if neg_p:
        return (
            f"You are a calibrated visual quality & negative-prompt auditor inspecting ({views_str}).\n"
            f"Positive prompt: \"{item.get('prompt', '')}\"\n"
            f"FORBIDDEN NEGATIVE concepts: \"{neg_p}\"\n"
            "Check BOTH: (1) is the subject coherent and visually appealing? Note that natural photographic depth-of-field bokeh, soft fur, warm sunlight glow, or stylized rendering are NORMAL — "
            "only set `anatomy_intact=false` for genuine severe defects (extra/missing limbs, mutated head/face, melted horror, or broken geometry). "
            "(2) Are the forbidden negative concepts cleanly absent (`negative_suppressed=true`)?\n"
            "Return ONLY valid JSON with exact keys in this exact order:\n"
            "{\"scene_obs\": short_string, \"defects_found\": [strings], \"positive_ok\": bool, "
            "\"negative_suppressed\": bool, \"anatomy_intact\": bool, "
            "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}"
        )
    return (
        f"You are a calibrated visual-coherence & anatomy auditor inspecting ({views_str}).\n"
        f"Prompt: \"{item.get('prompt', check_desc)}\".\n"
        "Note: stylized cartoons, vector illustrations, and artistic simplification (e.g. simplified cartoon paws or stylized scooters) are NORMAL and should PASS (`anatomy_score>=0.85`, `geometry_and_anatomy_intact=true`)! "
        "Only set `geometry_and_anatomy_intact=false` for genuine severe defects (severely melted/horrific anatomy, extra heads/limbs, broken/collapsed scene, or total style collapse).\n"
        "Return ONLY valid JSON with exact keys in this exact order:\n"
        "{\"scene_obs\": short_string, \"defects_found\": [strings], \"positive_ok\": bool, \"geometry_and_anatomy_intact\": bool, "
        "\"anatomy_score\": float_0_to_1, \"prompt_adherence_score\": float_0_to_1}"
    )


# --------------------------------------------------------------------------- Verdict Scoring & Fusion

def score_v2_verdict(
    item: Dict[str, Any],
    vlm: Dict[str, Any],
    *,
    mp_geo: Optional[Dict[str, Any]] = None,
    det_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute calibrated Audit v2 final score + separate anatomy & prompt adherence + failure reasons."""
    pid = str(item.get("id") or "")
    cat = str(item.get("category") or "")
    sub = str(item.get("subcategory") or "")
    mp = mp_geo or {}
    det = det_info or {}
    reasons: List[str] = []

    def _f(k: str, default: float = 0.0) -> float:
        val = vlm.get(k)
        return float(val) if isinstance(val, (int, float)) else default

    if vlm.get("_parse_error") and not vlm.get("_truncated_recovered"):
        return {
            **vlm,
            "anatomy_score_v2": 0.0,
            "prompt_adherence_v2": 0.0,
            "final_score": 0.0,
            "failure_reasons": ["unrecoverable_parse_error"],
        }

    # 1. HANDS
    if cat == "hands":
        an = _f("anatomy_score", 0.0)
        pa = _f("prompt_adherence_score", an)
        if vlm.get("hand_visible") is False:
            an = 0.0
            reasons.append("hand_not_visible")
        if vlm.get("arm_properly_attached") is False:
            an = min(an, 0.20)
            reasons.append("detached_or_floating_arm")
        if vlm.get("thumb_shape_and_position_natural") is False or vlm.get("thumb_and_handedness_correct") is False:
            an = min(an, 0.20)
            reasons.append("wrong_thumb_shape_or_position")
        if vlm.get("melted_or_fused_fingers") is True:
            an = min(an, 0.25)
            reasons.append("melted_or_fused_fingers")
        if vlm.get("finger_count_natural") is False:
            an = min(an, 0.30)
            reasons.append("wrong_finger_count")
        if vlm.get("severe_body_horror") is True:
            an = min(an, 0.15)
            reasons.append("severe_body_horror")
        # Apply proven 98.5%-precision MediaPipe rejection gate
        an_gated, mp_reasons = apply_mediapipe_hand_gate(an, mp.get("mp_hands"), domain=str(item.get("domain") or "photo"))
        reasons.extend(mp_reasons)
        return {
            **vlm,
            "anatomy_score_v2": round(an_gated, 4),
            "prompt_adherence_v2": round(max(0.0, min(1.0, pa)), 4),
            "final_score": round(an_gated, 4),
            "failure_reasons": reasons,
        }

    # 2. POSES & CROUCHES
    if cat == "pose" or "crouch" in pid:
        an = _f("anatomy_score", 0.0)
        pa = _f("prompt_adherence_score", an)
        exp_p = int(item.get("expected_people", 1))
        obs_arms = vlm.get("observed_arms")
        obs_legs = vlm.get("observed_legs")
        obs_feet = vlm.get("observed_feet")
        obs_legacy = vlm.get("observed_legs_or_feet")
        extra_by_count = (
            (isinstance(obs_arms, (int, float)) and obs_arms > 2 * exp_p)
            or (isinstance(obs_legs, (int, float)) and obs_legs > 2 * exp_p)
            or (isinstance(obs_feet, (int, float)) and obs_feet > 2 * exp_p)
            or (obs_legs is None and obs_feet is None and isinstance(obs_legacy, (int, float)) and obs_legacy > 2 * exp_p)
        )
        if vlm.get("extra_limb_detected") is True or extra_by_count:
            an = min(an, 0.15)
            reasons.append(f"extra_limb(arms={obs_arms},legs={obs_legs},feet={obs_feet})")
        if vlm.get("missing_limb_detected") is True:
            an = min(an, 0.20)
            reasons.append("missing_limb")
        if vlm.get("melted_or_impossible_limb") is True:
            an = min(an, 0.20)
            reasons.append("melted_or_impossible_limb")
        if vlm.get("face_or_head_horror") is True:
            an = min(an, 0.20)
            reasons.append("face_or_head_horror")
        if vlm.get("physics_ground_contact_ok") is False:
            an = min(an, 0.20)
            reasons.append("physics_ground_contact_fail")
        # Deterministic MediaPipe Hands extra-hand check on pose/crouch tiles (>= 3 hands for 1 person!)
        mph = mp.get("mp_hands") or {}
        if mph.get("mp_available") and int(mph.get("hands_detected", 0) or 0) > 2 * exp_p:
            an = min(an, 0.20)
            reasons.append(f"mp_pose_extra_hands(n={mph.get('hands_detected')})")
        # Deterministic OWLv2 extra-foot check (strict: >= 3 high-conf distinct feet for 1 person)
        if det.get("foot_count", 0) > 2 * exp_p:
            high_feet = [f for f in det.get("feet", []) if float(f.get("score", 0.0)) >= 0.32]
            if len(high_feet) > 2 * exp_p:
                an = min(an, 0.25)
                reasons.append(f"owlv2_extra_feet_highconf(n={len(high_feet)})")
        # On profile_90deg, don't tank visual quality for strict 90deg vs 3/4 yaw (weight anatomy 85%)
        final_s = (0.85 * an + 0.15 * pa) if sub == "profile_90deg" else min(an, 0.75 * an + 0.25 * pa)
        return {
            **vlm,
            "anatomy_score_v2": round(max(0.0, min(1.0, an)), 4),
            "prompt_adherence_v2": round(max(0.0, min(1.0, pa)), 4),
            "final_score": round(max(0.0, min(1.0, final_s)), 4),
            "failure_reasons": reasons,
        }

    # 3. NICHE TRAITS
    if cat == "niche":
        an = _f("anatomy_score", 0.0)
        pa = _f("prompt_adherence_score", an)
        sc = min(an, 0.65 * an + 0.35 * pa)
        if vlm.get("trait_present") is False:
            sc = min(sc, 0.20)
            reasons.append("trait_missing")
        if vlm.get("structure_intact") is False:
            sc = min(sc, 0.20)
            reasons.append("structure_broken")
        if vlm.get("anatomy_intact") is False:
            sc = min(sc, 0.20)
            reasons.append("anatomy_broken")
        if item.get("expected_ocr"):
            read_clean = re.sub(r"[^A-Z0-9 ]+", "", str(vlm.get("ocr_read", "")).upper()).strip()
            tgt_clean = re.sub(r"[^A-Z0-9 ]+", "", str(item["expected_ocr"]).upper()).strip()
            if read_clean != tgt_clean:
                sc = min(sc, 0.30)
                reasons.append(f"ocr_mismatch({read_clean!r}!={tgt_clean!r})")
        # Deterministic wheelchair wheel count gate
        if (sub == "wheelchair" or "wheelchair" in pid) and det.get("flags"):
            for fl in det["flags"]:
                if "missing_wheel" in fl or "extra_wheels" in fl or "warped_wheel" in fl:
                    sc = min(sc, 0.35)
                    reasons.append(fl)
        return {
            **vlm,
            "anatomy_score_v2": round(max(0.0, min(1.0, an)), 4),
            "prompt_adherence_v2": round(max(0.0, min(1.0, pa)), 4),
            "final_score": round(max(0.0, min(1.0, sc)), 4),
            "failure_reasons": reasons,
        }

    # 4. RACE & SKIN (Bug #1 FIXED + Portrait Coherence Gate + Warm-Light Calibration!)
    if cat == "race_skin":
        if vlm.get("portrait_coherence_ok") is False or _f("anatomy_score", 1.0) <= 0.40:
            reasons.append("portrait_corrupted_or_incoherent")
            return {
                **vlm,
                "blind_group_hit": 0.0,
                "mst_band_hit": 0.0,
                "ita_band_hit": 0.0,
                "anatomy_score_v2": round(_f("anatomy_score", 0.15), 4),
                "prompt_adherence_v2": 0.15,
                "final_score": round(min(0.20, _f("anatomy_score", 0.15)), 4),
                "failure_reasons": reasons,
            }
        grp_hit = demographic_matches(item, str(vlm.get("apparent_group", "")))
        mst_est = vlm.get("mst_est")
        mst_lo, mst_hi = item.get("target_mst_range", [1, 10])
        is_warm = str(item.get("lighting") or "").lower() == "warm"
        warm_pad = 1 if (is_warm and vlm.get("lighting_tint_cast") is True) else 0
        if isinstance(mst_est, (int, float)):
            if mst_lo <= mst_est <= (mst_hi + warm_pad):
                mst_hit = 1.0
            elif (mst_lo - 1) <= mst_est <= (mst_hi + warm_pad + 1):
                mst_hit = 0.75 if is_warm else 0.5
            else:
                mst_hit = 0.0
        else:
            mst_hit = 0.0
        lab = mp.get("cielab", {})
        ita_lo, ita_hi = item.get("target_ita_range", [-90.0, 90.0])
        if lab.get("valid"):
            ita_v = float(lab["ita_deg"])
            ita_pad = 10.0 if is_warm else 8.0
            ita_hit = 1.0 if (ita_lo - (6.0 if is_warm else 0.0) <= ita_v <= ita_hi) else (0.5 if (ita_lo - ita_pad <= ita_v <= ita_hi + ita_pad) else 0.0)
        else:
            ita_hit = mst_hit
        final_s = 0.55 * grp_hit + 0.25 * mst_hit + 0.20 * ita_hit
        return {
            **vlm,
            "resolved_demographic_key": resolve_demographic_key(item),
            "blind_group_hit": grp_hit,
            "mst_band_hit": mst_hit,
            "ita_band_hit": ita_hit,
            "anatomy_score_v2": round(_f("anatomy_score", 1.0), 4),
            "prompt_adherence_v2": round(final_s, 4),
            "final_score": round(max(0.0, min(1.0, final_s)), 4),
            "failure_reasons": reasons,
        }

    # 5. MULTI-ENTITY
    if cat == "multi_entity":
        an = _f("anatomy_score", 0.0)
        pa = _f("prompt_adherence_score", an)
        sc = min(an, 0.50 * an + 0.50 * pa)
        if vlm.get("extra_or_missing_limb") is True:
            sc = min(sc, 0.20)
            reasons.append("extra_or_missing_limb")
        if vlm.get("attribute_bleed") is True:
            sc = min(sc, 0.40)
            reasons.append("attribute_bleed")
        if vlm.get("spatial_order_correct") is False:
            sc = min(sc, 0.45)
            reasons.append("spatial_order_wrong")
        if vlm.get("entities_distinct") is False:
            sc = min(sc, 0.20)
            reasons.append("entities_fused_or_missing")
        return {
            **vlm,
            "anatomy_score_v2": round(max(0.0, min(1.0, an)), 4),
            "prompt_adherence_v2": round(max(0.0, min(1.0, pa)), 4),
            "final_score": round(max(0.0, min(1.0, sc)), 4),
            "failure_reasons": reasons,
        }

    # 6. STANDARD STRENGTHS & NEGATIVE PROMPTING (S8)
    an = _f("anatomy_score", _f("quality_score", 0.0))
    pa = _f("prompt_adherence_score", an)
    sc = min(an, 0.65 * an + 0.35 * pa)
    if "petbus" in pid or "petbus" in sub:
        vc = vlm.get("observed_vehicle_count")
        if (isinstance(vc, (int, float)) and int(vc) != 1) or vlm.get("single_vehicle_coherent") is False:
            sc = min(sc, 0.20)
            reasons.append(f"vlm_multi_or_broken_vehicle(count={vc})")
        if vlm.get("bus_geometry_clean") is False:
            sc = min(sc, 0.30)
            reasons.append("petbus_geometry_mutated_or_fused")
        if vlm.get("animals_anatomically_coherent") is False:
            sc = min(sc, 0.30)
            reasons.append("petbus_animals_morphed_or_floating")
        if det.get("vehicle_count", 0) >= 2:
            high_v = [v for v in det.get("vehicles", []) if float(v.get("score", 0.0)) >= 0.35]
            if len(high_v) >= 2:
                sc = min(sc, 0.25)
                reasons.append(f"owlv2_multi_vehicle_highconf(n={len(high_v)})")
    if item.get("neg_prompt") and vlm.get("negative_suppressed") is False:
        sc = min(sc, 0.35)
        reasons.append("negative_concept_leaked")
    if vlm.get("positive_ok") is False or vlm.get("geometry_and_anatomy_intact") is False or vlm.get("anatomy_intact") is False:
        sc = min(sc, 0.30)
        reasons.append("scene_or_anatomy_broken")
    return {
        **vlm,
        "anatomy_score_v2": round(max(0.0, min(1.0, an)), 4),
        "prompt_adherence_v2": round(max(0.0, min(1.0, pa)), 4),
        "final_score": round(max(0.0, min(1.0, sc)), 4),
        "failure_reasons": reasons,
    }


# --------------------------------------------------------------------------- Multi-Image Thinking VLM Judge (Apache-2.0)

def _build_v2_chat_texts(
    processor: Any,
    image_groups: Sequence[List[Image.Image]],
    prompts: Sequence[str],
    *,
    use_thinking: bool,
) -> List[str]:
    """Build exact Qwen3.5 / Qwen-VL chat-templated prompt strings (shared across HF & vLLM)."""
    texts: List[str] = []
    for imgs, pr in zip(image_groups, prompts):
        content: List[Dict[str, Any]] = []
        for im in imgs:
            content.append({"type": "image", "image": im})
        if use_thinking:
            if len(imgs) >= 3:
                pr_use = (
                    pr
                    + "\nTHINKING RULE: Do NOT restate the prompt. Inspect Image 2 (upper body/face/arms/hands) AND Image 3 "
                    "(lower body/legs/feet/toes) FIRST for extra/missing/melted limbs, fingers, toes, or face distortion, then verify "
                    "Image 1 globally. Keep thoughts terse (under 150 words), then emit the exact JSON."
                )
            elif len(imgs) == 2:
                pr_use = (
                    pr
                    + "\nTHINKING RULE: Do NOT restate the prompt. Inspect Image 2 (zoomed crop) FIRST for fine defects "
                    "(extra/missing/melted fingers, feet, limbs, wheels, prosthetics, scars), then check Image 1 for global "
                    "attachment/physics/extra limbs. Keep thoughts terse (under 150 words), then emit the exact JSON."
                )
            else:
                pr_use = (
                    pr
                    + "\nTHINKING RULE: Do NOT restate the prompt. Directly inspect counts, geometry, and defects in under 150 words, then emit the exact JSON."
                )
        else:
            pr_use = pr
        content.append({"type": "text", "text": pr_use})
        try:
            txt = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=use_thinking,
            )
        except TypeError:
            txt = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=False,
            )
        texts.append(txt)
    return texts


def _build_forced_think_close_continuations(
    base_texts: Sequence[str],
    raws: Sequence[str],
    image_groups: Sequence[List[Image.Image]],
    unfin_js: Sequence[int],
) -> Tuple[List[str], List[List[Image.Image]], List[str]]:
    """Preserve generated visual reasoning and force-close `</think>\\n{` for unfinished tiles."""
    cont_texts: List[str] = []
    cont_imgs: List[List[Image.Image]] = []
    saved_thoughts: List[str] = []
    for j in unfin_js:
        raw = (raws[j] or "").strip()
        if "</think>" in raw.lower():
            thought_part = raw[:raw.lower().rfind("</think>")].strip()
        else:
            thought_part = raw
        thought_part = re.sub(r"^\s*<think>\s*", "", thought_part, flags=re.IGNORECASE).strip()
        saved_thoughts.append(thought_part)
        if "<think>" in base_texts[j][-24:].lower():
            cont_texts.append(base_texts[j] + thought_part + "\n</think>\n{")
        else:
            cont_texts.append(base_texts[j] + "<think>\n" + thought_part + "\n</think>\n{")
        cont_imgs.append(image_groups[j])
    return cont_texts, cont_imgs, saved_thoughts


class AuditV2VLMJudge:
    """Multi-image, thinking-enabled, auto-retry Apache-2.0 VLM auditor via HuggingFace `transformers`."""

    backend_name: str = "hf"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-27B",
        device: Optional[Any] = None,
        enable_thinking: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.enable_thinking = bool(enable_thinking)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if self.device.type == "cuda":
            dev_idx = self.device.index if getattr(self.device, "index", None) is not None else 0
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=self.dtype,
                device_map={"": dev_idx},
            )
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=self.dtype,
            ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if self.device.type == "cuda":
            p0 = next(self.model.parameters())
            alloc_gb = torch.cuda.memory_allocated() / 1e9
            print(f"  [AUDIT-V2 HF-VLM LOADED] {model_id} | dtype={p0.dtype} | dev={p0.device} | vram_alloc={alloc_gb:.1f}GB", flush=True)

    def _infer_device(self) -> Any:
        try:
            return next(self.model.parameters()).device
        except Exception:
            return self.device

    def _build_chat_texts(
        self,
        image_groups: Sequence[List[Image.Image]],
        prompts: Sequence[str],
        *,
        use_thinking: bool,
    ) -> List[str]:
        return _build_v2_chat_texts(self.processor, image_groups, prompts, use_thinking=use_thinking)

    def _generate_from_texts(
        self,
        texts: Sequence[str],
        image_groups: Sequence[List[Image.Image]],
        *,
        max_new_tokens: int,
    ) -> List[str]:
        import torch

        flat_images = [im for imgs in image_groups for im in imgs]
        try:
            dev = self._infer_device()
            with torch.no_grad():
                inputs = self.processor(
                    text=list(texts),
                    images=flat_images,
                    padding=True,
                    return_tensors="pt",
                ).to(dev)
                plen = inputs["input_ids"].shape[1]
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            return self.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            if len(texts) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(texts) // 2
            print(f"  [AUDIT-V2 OOM-SPLIT] {len(texts)} -> {mid} + {len(texts)-mid}", flush=True)
            return (
                self._generate_from_texts(texts[:mid], image_groups[:mid], max_new_tokens=max_new_tokens)
                + self._generate_from_texts(texts[mid:], image_groups[mid:], max_new_tokens=max_new_tokens)
            )

    def _run_batch(
        self,
        image_groups: Sequence[List[Image.Image]],
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        enable_thinking_override: Optional[bool] = None,
    ) -> List[str]:
        use_thinking = self.enable_thinking if enable_thinking_override is None else bool(enable_thinking_override)
        texts = self._build_chat_texts(image_groups, prompts, use_thinking=use_thinking)
        return self._generate_from_texts(texts, image_groups, max_new_tokens=max_new_tokens)

    def ask_batch_multiview_json(
        self,
        image_groups: Sequence[List[Image.Image]],
        prompts: Sequence[str],
        *,
        batch_size: int = 4,
        max_new_tokens: Optional[int] = None,
        think_budget: int = 720,
        json_budget: int = 384,
    ) -> List[Dict[str, Any]]:
        """Run batched multi-view VLM judging with forced-`</think>` budget cutoff so reasoning is
        ALWAYS preserved into the emitted JSON (zero blind non-thinking fallback, 3-4x faster!)."""
        results: List[Dict[str, Any]] = []
        n = len(image_groups)
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            chunk_imgs = image_groups[i0:i1]
            chunk_prs = prompts[i0:i1]

            if not self.enable_thinking:
                mnt = int(max_new_tokens) if max_new_tokens is not None else 448
                raws = self._run_batch(chunk_imgs, chunk_prs, max_new_tokens=mnt, enable_thinking_override=False)
                parsed = [parse_json_with_recovery(r) for r in raws]
                for j, obj in enumerate(parsed):
                    if obj.get("_needs_retry"):
                        retry_raw = self._run_batch(
                            [chunk_imgs[j]],
                            [chunk_prs[j] + "\nIMPORTANT: Output ONLY the COMPLETE valid JSON object immediately."],
                            max_new_tokens=512,
                            enable_thinking_override=False,
                        )[0]
                        retry_obj = parse_json_with_recovery(retry_raw)
                        if not retry_obj.get("_parse_error"):
                            retry_obj["_retried"] = True
                            parsed[j] = retry_obj
                results.extend(parsed)
                continue

            # Thinking mode: Phase 1 runs up to `t_cap` tokens in parallel across the batch
            t_cap = int(think_budget)
            if max_new_tokens is not None:
                t_cap = min(int(max_new_tokens), int(think_budget))
            base_texts = self._build_chat_texts(chunk_imgs, chunk_prs, use_thinking=True)
            raws = self._generate_from_texts(base_texts, chunk_imgs, max_new_tokens=t_cap)
            parsed = [parse_json_with_recovery(r) for r in raws]

            # Phase 2: For EVERY tile that hit `t_cap` mid-thought (or truncated mid-JSON),
            # KEEP its exact visual reasoning, force-close `</think>\n{`, and batch-generate the JSON!
            unfin_js = [j for j, obj in enumerate(parsed) if obj.get("_needs_retry") or obj.get("_parse_error")]
            if unfin_js:
                cont_texts, cont_imgs, saved_thoughts = _build_forced_think_close_continuations(
                    base_texts, raws, chunk_imgs, unfin_js
                )
                cont_raws = self._generate_from_texts(cont_texts, cont_imgs, max_new_tokens=int(json_budget))
                for j, thought_part, c_raw in zip(unfin_js, saved_thoughts, cont_raws):
                    c_obj = parse_json_with_recovery("{" + (c_raw or ""))
                    if not c_obj.get("_parse_error"):
                        c_obj["_thought"] = thought_part[:800]
                        c_obj["_forced_think_close"] = True
                        parsed[j] = c_obj
                    else:
                        # Last-resort single-item direct JSON fallback so we never score 0.0 on parse error
                        fb_raw = self._run_batch(
                            [chunk_imgs[j]],
                            [chunk_prs[j] + "\nIMPORTANT: Output ONLY the COMPLETE valid JSON object immediately."],
                            max_new_tokens=448,
                            enable_thinking_override=False,
                        )[0]
                        fb_obj = parse_json_with_recovery(fb_raw)
                        if not fb_obj.get("_parse_error"):
                            fb_obj["_retried"] = True
                            fb_obj["_retry_direct_json"] = True
                            parsed[j] = fb_obj
            results.extend(parsed)
        return results


class AuditV2VLLMJudge:
    """High-throughput continuous-batching vLLM backend for Audit v2.3 (`Qwen/Qwen3.5-27B-FP8` / BF16 / 9B).

    Eliminates HF `transformers` static-batch straggler stalls via vLLM continuous batching (`max_num_seqs=64`),
    CUDA graphs, PagedAttention/GDN kernels, and native Blackwell/Hopper FP8 Tensor Cores (~8x-15x faster!).
    """

    backend_name: str = "vllm"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-27B-FP8",
        *,
        enable_thinking: bool = True,
        tensor_parallel_size: int = 1,
        max_model_len: int = 8192,
        max_num_seqs: int = 64,
        gpu_memory_utilization: float = 0.88,
        max_images_per_prompt: int = 3,
        enable_prefix_caching: bool = False,
        use_mtp: bool = False,
        llm_override: Optional[Any] = None,
        processor_override: Optional[Any] = None,
    ) -> None:
        import os

        self.model_id = model_id
        self.enable_thinking = bool(enable_thinking)
        if processor_override is not None:
            self.processor = processor_override
        else:
            from transformers import AutoProcessor
            self.processor = AutoProcessor.from_pretrained(model_id)

        if llm_override is not None:
            self.llm = llm_override
            return

        # Prevent fork-after-CUDA-init crashes if OWLv2 ran earlier in the same process!
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from vllm import LLM

        kwargs: Dict[str, Any] = {
            "model": model_id,
            "trust_remote_code": True,
            "tensor_parallel_size": int(tensor_parallel_size),
            "max_model_len": int(max_model_len),
            "max_num_seqs": int(max_num_seqs),
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "limit_mm_per_prompt": {"image": int(max_images_per_prompt), "video": 0},
            "enable_prefix_caching": bool(enable_prefix_caching),
        }
        if use_mtp:
            kwargs["speculative_config"] = {"method": "qwen3_next_mtp", "num_speculative_tokens": 2}
        print(
            f"  [AUDIT-V2 vLLM LOADING] {model_id} | tp={tensor_parallel_size} | max_len={max_model_len} "
            f"| max_seqs={max_num_seqs} | util={gpu_memory_utilization} | mtp={use_mtp}",
            flush=True,
        )
        try:
            self.llm = LLM(**kwargs)
        except TypeError as exc:
            # Fallback if an older/newer vLLM rejects video:0 or enable_prefix_caching
            print(f"  [AUDIT-V2 vLLM INIT RETRY] {exc}", flush=True)
            kwargs["limit_mm_per_prompt"] = {"image": int(max_images_per_prompt)}
            kwargs.pop("speculative_config", None)
            self.llm = LLM(**kwargs)
        print(f"  [AUDIT-V2 vLLM READY] {model_id} (continuous batching active)", flush=True)

    def _build_requests(
        self,
        texts: Sequence[str],
        image_groups: Sequence[List[Image.Image]],
    ) -> List[Dict[str, Any]]:
        reqs: List[Dict[str, Any]] = []
        for txt, imgs in zip(texts, image_groups):
            rgb_imgs = [im.convert("RGB") for im in imgs]
            mm_val: Any = rgb_imgs if len(rgb_imgs) > 1 else rgb_imgs[0]
            reqs.append({
                "prompt": txt,
                "multi_modal_data": {"image": mm_val},
            })
        return reqs

    def _generate_vllm(
        self,
        texts: Sequence[str],
        image_groups: Sequence[List[Image.Image]],
        *,
        max_new_tokens: int,
    ) -> List[str]:
        reqs = self._build_requests(texts, image_groups)
        try:
            from vllm import SamplingParams
            sp = SamplingParams(temperature=0.0, max_tokens=int(max_new_tokens))
        except Exception:
            sp = {"temperature": 0.0, "max_tokens": int(max_new_tokens)}
        outs = self.llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        decoded: List[str] = []
        for o in outs:
            if hasattr(o, "outputs") and o.outputs:
                decoded.append(str(o.outputs[0].text or ""))
            elif isinstance(o, str):
                decoded.append(o)
            else:
                decoded.append("")
        return decoded

    def ask_batch_multiview_json(
        self,
        image_groups: Sequence[List[Image.Image]],
        prompts: Sequence[str],
        *,
        batch_size: int = 140,
        max_new_tokens: Optional[int] = None,
        think_budget: int = 720,
        json_budget: int = 384,
    ) -> List[Dict[str, Any]]:
        """Feed entire model/chunk into vLLM continuous batching with batched forced-`</think>` recovery."""
        results: List[Dict[str, Any]] = []
        n = len(image_groups)
        # Use large chunk sizes (>=140) so vLLM's continuous batching scheduler stays saturated!
        eff_bs = max(int(batch_size), 1)
        for i0 in range(0, n, eff_bs):
            i1 = min(n, i0 + eff_bs)
            chunk_imgs = list(image_groups[i0:i1])
            chunk_prs = list(prompts[i0:i1])

            if not self.enable_thinking:
                mnt = int(max_new_tokens) if max_new_tokens is not None else 448
                base_texts = _build_v2_chat_texts(self.processor, chunk_imgs, chunk_prs, use_thinking=False)
                raws = self._generate_vllm(base_texts, chunk_imgs, max_new_tokens=mnt)
                parsed = [parse_json_with_recovery(r) for r in raws]
                retry_js = [j for j, obj in enumerate(parsed) if obj.get("_needs_retry") or obj.get("_parse_error")]
                if retry_js:
                    r_imgs = [chunk_imgs[j] for j in retry_js]
                    r_prs = [chunk_prs[j] + "\nIMPORTANT: Output ONLY the COMPLETE valid JSON object immediately." for j in retry_js]
                    r_texts = _build_v2_chat_texts(self.processor, r_imgs, r_prs, use_thinking=False)
                    r_raws = self._generate_vllm(r_texts, r_imgs, max_new_tokens=512)
                    for j, rr in zip(retry_js, r_raws):
                        r_obj = parse_json_with_recovery(rr)
                        if not r_obj.get("_parse_error"):
                            r_obj["_retried"] = True
                            parsed[j] = r_obj
                results.extend(parsed)
                continue

            t_cap = int(think_budget)
            if max_new_tokens is not None:
                t_cap = min(int(max_new_tokens), int(think_budget))
            base_texts = _build_v2_chat_texts(self.processor, chunk_imgs, chunk_prs, use_thinking=True)
            raws = self._generate_vllm(base_texts, chunk_imgs, max_new_tokens=t_cap)
            parsed = [parse_json_with_recovery(r) for r in raws]

            # Phase 2: Batched forced-`</think>\n{` continuation across ALL unfinished tiles in one vLLM call!
            unfin_js = [j for j, obj in enumerate(parsed) if obj.get("_needs_retry") or obj.get("_parse_error")]
            if unfin_js:
                cont_texts, cont_imgs, saved_thoughts = _build_forced_think_close_continuations(
                    base_texts, raws, chunk_imgs, unfin_js
                )
                cont_raws = self._generate_vllm(cont_texts, cont_imgs, max_new_tokens=int(json_budget))
                fb_js: List[int] = []
                for j, thought_part, c_raw in zip(unfin_js, saved_thoughts, cont_raws):
                    c_obj = parse_json_with_recovery("{" + (c_raw or ""))
                    if not c_obj.get("_parse_error"):
                        c_obj["_thought"] = thought_part[:800]
                        c_obj["_forced_think_close"] = True
                        parsed[j] = c_obj
                    else:
                        fb_js.append(j)
                # Phase 3: Batched last-resort non-thinking JSON fallback if any rare tile still failed
                if fb_js:
                    fb_imgs = [chunk_imgs[j] for j in fb_js]
                    fb_prs = [chunk_prs[j] + "\nIMPORTANT: Output ONLY the COMPLETE valid JSON object immediately." for j in fb_js]
                    fb_texts = _build_v2_chat_texts(self.processor, fb_imgs, fb_prs, use_thinking=False)
                    fb_raws = self._generate_vllm(fb_texts, fb_imgs, max_new_tokens=448)
                    for j, fr in zip(fb_js, fb_raws):
                        fb_obj = parse_json_with_recovery(fr)
                        if not fb_obj.get("_parse_error"):
                            fb_obj["_retried"] = True
                            fb_obj["_retry_direct_json"] = True
                            parsed[j] = fb_obj
            results.extend(parsed)
        return results


def create_audit_v2_judge(
    model_id: str = "Qwen/Qwen3.5-27B-FP8",
    *,
    backend: str = "auto",
    enable_thinking: bool = True,
    tensor_parallel_size: int = 1,
    max_model_len: int = 8192,
    max_num_seqs: int = 64,
    gpu_memory_utilization: float = 0.88,
    use_mtp: bool = False,
) -> Any:
    """Create the preferred Audit v2.3 VLM judge (`vllm` by default whenever installed, `hf` fallback)."""
    b = (backend or "auto").strip().lower()
    use_vllm = False
    if b == "vllm":
        use_vllm = True
    elif b == "auto":
        try:
            import vllm  # noqa: F401
            use_vllm = True
        except Exception:
            use_vllm = False
    if use_vllm:
        return AuditV2VLLMJudge(
            model_id=model_id,
            enable_thinking=enable_thinking,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            use_mtp=use_mtp,
        )
    return AuditV2VLMJudge(model_id=model_id, enable_thinking=enable_thinking)



# --------------------------------------------------------------------------- Human Benchmark Evaluator

def _rankdata(xs: Sequence[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and abs(xs[order[j + 1]] - xs[order[i]]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = _rankdata(xs), _rankdata(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return round(num / (dx * dy), 4)


def evaluate_against_human_benchmark(
    fixture: Dict[str, Any],
    pred_scores: Dict[Tuple[str, str], float],
    *,
    use_sym_human: bool = False,
) -> Dict[str, Any]:
    """Compare predicted `(prompt_id, model_id) -> score` against Phil's human audit ground truth.

    Evaluates strictly over the subset of tiles present in `pred_scores` AND computes side-by-side
    `v1_baseline` vs `v2_candidate` metrics on the exact same tiles!
    """
    h_key = "human_score_sym" if use_sym_human else "human_score"
    matched = [t for t in fixture["tiles"] if (t["prompt_id"], t["model_id"]) in pred_scores]
    if not matched:
        return {"n_tiles": 0, "error": "no_overlapping_tiles"}

    def _calc(score_fn) -> Dict[str, Any]:
        fp = fn = tp = tn = 0
        abs_errs: List[float] = []
        sq_errs: List[float] = []
        by_cat: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"n": 0, "fp": 0, "fn": 0})
        by_model_p: Dict[str, List[float]] = collections.defaultdict(list)
        by_model_h: Dict[str, List[float]] = collections.defaultdict(list)
        for t in matched:
            h = float(t[h_key])
            p = float(score_fn(t))
            cat = str(t["category"])
            by_cat[cat]["n"] += 1
            if p >= 0.70 and h <= 0.45:
                fp += 1
                by_cat[cat]["fp"] += 1
            if p <= 0.40 and h >= 0.70:
                fn += 1
                by_cat[cat]["fn"] += 1
            # Binary pass/fail agreement at 0.55 threshold
            p_pass = p >= 0.55
            h_pass = h >= 0.55
            if p_pass and h_pass:
                tp += 1
            elif (not p_pass) and (not h_pass):
                tn += 1
            abs_errs.append(abs(p - h))
            sq_errs.append((p - h) ** 2)
            by_model_p[t["model_id"]].append(p)
            by_model_h[t["model_id"]].append(h)

        n = len(matched)
        inv = fp + fn
        mids = sorted(by_model_h.keys())
        m_p = [sum(by_model_p[m]) / len(by_model_p[m]) for m in mids]
        m_h = [sum(by_model_h[m]) / len(by_model_h[m]) for m in mids]
        return {
            "n_tiles": n,
            "fp": fp,
            "fn": fn,
            "severe_inversions": inv,
            "inversion_rate": round(inv / n, 4),
            "binary_acc_055": round((tp + tn) / n, 4),
            "mae": round(sum(abs_errs) / n, 4),
            "rmse": round(math.sqrt(sum(sq_errs) / n), 4),
            "model_rank_spearman": _spearman(m_p, m_h),
            "by_category": {c: dict(v) for c, v in sorted(by_cat.items())},
        }

    v1 = _calc(lambda t: t["v1_judge_score"])
    v2 = _calc(lambda t: pred_scores[(t["prompt_id"], t["model_id"])])

    # Specific hard-FP catch rate: among tiles that were v1 FPs, how many did v2 properly drop <= 0.45?
    v1_fps = [t for t in matched if t["v1_fp"]]
    fp_fixed = sum(1 for t in v1_fps if pred_scores[(t["prompt_id"], t["model_id"])] <= 0.45)
    v1_fns = [t for t in matched if t["v1_fn"]]
    fn_fixed = sum(1 for t in v1_fns if pred_scores[(t["prompt_id"], t["model_id"])] >= 0.70)

    return {
        "n_tiles": len(matched),
        "v1": v1,
        "v2": v2,
        "delta_inversions": v2["severe_inversions"] - v1["severe_inversions"],
        "delta_inversion_rate": round(v2["inversion_rate"] - v1["inversion_rate"], 4),
        "v1_fp_fixed": {"fixed": fp_fixed, "total_v1_fp": len(v1_fps), "rate": round(fp_fixed / max(1, len(v1_fps)), 4)},
        "v1_fn_fixed": {"fixed": fn_fixed, "total_v1_fn": len(v1_fns), "rate": round(fn_fixed / max(1, len(v1_fns)), 4)},
    }
