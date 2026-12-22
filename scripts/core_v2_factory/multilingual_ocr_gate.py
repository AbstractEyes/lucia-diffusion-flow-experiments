"""Multilingual Visible-Text OCR Grounding & Script Classifier for Core v2 Captioning.

Prevents silent CJK / foreign-script glyph leakage during T2I training:
  - Runs Apache-2.0 RapidOCR (PP-OCRv4, natively supporting Chinese, Japanese Kanji, and
    English/Latin) on bounded CPU threads concurrently with GPU Pass 2 (`Qwen3.5-9B`) for
    near-zero wall-time overhead.
  - Detects exact Unicode writing scripts (`chinese_cjk`, `japanese_kana`, `korean_hangul`,
    `cyrillic`, `arabic`, `devanagari`, `thai`, `greek`, `latin`) on every legible text box.
  - Feeds detected visible text + explicit script labels into Pass 3 (`Lucia 9B v1.2`) and
    guarantees verbatim grounding inside `prompt`, `caption`, and the SceneDoc `check:` line
    so frozen Qwen3.5 text tokens bind cleanly to the exact visible script & characters.
  - Leaves text-free natural photographs 100% untouched.
"""
from __future__ import annotations

import queue
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


_SCRIPT_RANGES: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    ("chinese_cjk", "Chinese", re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")),
    ("japanese_kana", "Japanese", re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")),
    ("korean_hangul", "Korean", re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")),
    ("cyrillic", "Cyrillic", re.compile(r"[\u0400-\u04ff]")),
    ("arabic", "Arabic", re.compile(r"[\u0600-\u06ff\u0750-\u077f]")),
    ("devanagari", "Devanagari", re.compile(r"[\u0900-\u097f]")),
    ("thai", "Thai", re.compile(r"[\u0e00-\u0e7f]")),
    ("greek", "Greek", re.compile(r"[\u0370-\u03ff]")),
    ("latin", "English/Latin", re.compile(r"[A-Za-z]")),
)

NON_LATIN_SCRIPTS: frozenset[str] = frozenset({
    "chinese_cjk",
    "japanese_kana",
    "korean_hangul",
    "cyrillic",
    "arabic",
    "devanagari",
    "thai",
    "greek",
})

_SCRIPT_HUMAN_LABELS: Dict[str, str] = {
    "chinese_cjk": "Chinese",
    "japanese_kana": "Japanese",
    "korean_hangul": "Korean",
    "cyrillic": "Cyrillic",
    "arabic": "Arabic",
    "devanagari": "Devanagari",
    "thai": "Thai",
    "greek": "Greek",
    "latin": "English",
}


def detect_text_scripts(text: str) -> List[str]:
    """Return ordered canonical script IDs present in `text` (non-Latin scripts listed first)."""
    s = str(text or "")
    found: List[str] = []
    for code, _label, pat in _SCRIPT_RANGES:
        if pat.search(s):
            found.append(code)
    # If Japanese Kana AND CJK Kanji appear together, treat as Japanese + CJK clearly
    return found


def format_scripts_human(scripts: Sequence[str]) -> str:
    """Turn canonical script codes into clean natural-language script phrase (e.g. 'Chinese and English')."""
    labels: List[str] = []
    s_set = set(scripts)
    # If kana is present alongside CJK kanji, display "Japanese" rather than "Chinese and Japanese"
    for code in scripts:
        if code == "chinese_cjk" and "japanese_kana" in s_set:
            continue
        lbl = _SCRIPT_HUMAN_LABELS.get(code, code)
        if lbl not in labels:
            labels.append(lbl)
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


def _clean_ocr_line(txt: str) -> str:
    s = " ".join(str(txt or "").strip().split())
    # Strip stray unbalanced quotes so prompt embedding stays syntactically crisp
    s = s.replace('"', "'").strip(" \t\r\n")
    return s


def _is_meaningful_ocr_line(txt: str, scripts: Sequence[str]) -> bool:
    """Filter out single-char Latin OCR noise/punctuation while keeping genuine CJK glyphs & legible words."""
    if not txt or not scripts:
        return False
    has_non_latin = any(sc in NON_LATIN_SCRIPTS for sc in scripts)
    if has_non_latin:
        # Even 1-2 CJK/Kana/Hangul characters on a plaque/sign are semantically meaningful (e.g. "出口", "仰仪")
        non_latin_chars = sum(1 for ch in txt if ord(ch) > 127 and ch.isalnum())
        return non_latin_chars >= 1
    # For pure Latin text, require >= 3 alphanumeric characters so stray background shapes ("I", "11") don't trigger
    alnum = [ch for ch in txt if ch.isalnum()]
    return len(alnum) >= 3


def parse_rapidocr_result(
    raw_res: Any,
    *,
    img_w: int,
    img_h: int,
    min_score: float = 0.78,
    min_box_area_frac: float = 0.0008,
    max_lines: int = 8,
) -> Dict[str, Any]:
    """Parse raw RapidOCR output into structured, confidence-gated multilingual OCR metadata."""
    entries: List[Tuple[Any, str, float]] = []
    if isinstance(raw_res, tuple) and raw_res and raw_res[0]:
        for item in raw_res[0]:
            if len(item) >= 3:
                entries.append((item[0], str(item[1] or ""), float(item[2] or 0.0)))
    elif raw_res is not None:
        boxes = getattr(raw_res, "boxes", None) or []
        txts = getattr(raw_res, "txts", None) or []
        scores = getattr(raw_res, "scores", None) or []
        for b, t, sc in zip(boxes, txts, scores):
            entries.append((b, str(t or ""), float(sc or 0.0)))

    img_area = float(max(1, img_w * img_h))
    kept_boxes: List[Dict[str, Any]] = []
    all_scripts: List[str] = []
    seen_norm: set[str] = set()

    for box, raw_txt, score in entries:
        if score < float(min_score):
            continue
        txt = _clean_ocr_line(raw_txt)
        scripts = detect_text_scripts(txt)
        if not _is_meaningful_ocr_line(txt, scripts):
            continue
        bbox_norm = [0.0, 0.0, 1.0, 1.0]
        area_frac = 0.0
        try:
            pts = np.asarray(box, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 4 and pts.shape[1] >= 2:
                x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                area_frac = max(0.0, (x1 - x0) * (y1 - y0)) / img_area
                bbox_norm = [
                    round(max(0.0, min(1.0, x0 / max(1.0, float(img_w)))), 4),
                    round(max(0.0, min(1.0, y0 / max(1.0, float(img_h)))), 4),
                    round(max(0.0, min(1.0, x1 / max(1.0, float(img_w)))), 4),
                    round(max(0.0, min(1.0, y1 / max(1.0, float(img_h)))), 4),
                ]
        except Exception:
            area_frac = min_box_area_frac

        if area_frac < float(min_box_area_frac):
            continue
        norm_k = txt.lower()
        if norm_k in seen_norm:
            continue
        seen_norm.add(norm_k)
        kept_boxes.append({
            "text": txt,
            "score": round(score, 3),
            "scripts": scripts,
            "area_frac": round(area_frac, 4),
            "bbox_norm": bbox_norm,
        })
        for sc in scripts:
            if sc not in all_scripts:
                all_scripts.append(sc)

    # Prioritize largest / most legible signage lines first, then reading order (top-to-bottom)
    kept_boxes.sort(key=lambda d: (-d["area_frac"], -d["score"]))
    kept_boxes = kept_boxes[: int(max_lines)]
    kept_boxes.sort(key=lambda d: (round(d["bbox_norm"][1], 2), d["bbox_norm"][0]))

    # Recompute exact script list over retained boxes only
    final_scripts: List[str] = []
    for b in kept_boxes:
        for sc in b["scripts"]:
            if sc not in final_scripts:
                final_scripts.append(sc)

    has_non_latin = any(sc in NON_LATIN_SCRIPTS for sc in final_scripts)
    joined_lines = " | ".join(b["text"] for b in kept_boxes)
    return {
        "ocr_text": joined_lines,
        "ocr_lines": [b["text"] for b in kept_boxes],
        "ocr_scripts": final_scripts,
        "has_non_latin_text": bool(has_non_latin),
        "ocr_boxes": kept_boxes,
    }


def empty_ocr_record() -> Dict[str, Any]:
    return {
        "ocr_text": "",
        "ocr_lines": [],
        "ocr_scripts": [],
        "has_non_latin_text": False,
        "ocr_boxes": [],
    }


class MultilingualOCRBatchRunner:
    """Thread-safe bounded RapidOCR CPU batch runner (avoids ONNXRuntime cgroup thread thrashing)."""

    def __init__(
        self,
        *,
        num_workers: int = 2,
        intra_threads: int = 2,
        min_score: float = 0.78,
        min_box_area_frac: float = 0.0008,
    ) -> None:
        self._num_workers = max(1, int(num_workers))
        self.min_score = float(min_score)
        self.min_box_area_frac = float(min_box_area_frac)
        self._pool: queue.Queue[Any] = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=self._num_workers)
        self.backend = "unavailable"
        self.available = False

        def _make_engine() -> Any:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore

                self.backend = "rapidocr_onnxruntime"
                try:
                    return RapidOCR(intra_op_num_threads=int(intra_threads), inter_op_num_threads=1)
                except TypeError:
                    return RapidOCR()
            except Exception:
                from rapidocr import RapidOCR  # type: ignore

                self.backend = "rapidocr"
                return RapidOCR()

        try:
            for _ in range(self._num_workers):
                self._pool.put(_make_engine())
            self.available = True
        except Exception as e:
            print(f"[OCR WARN] RapidOCR unavailable ({e}); multilingual OCR grounding disabled.", flush=True)
            self.available = False

    def read_one(self, im: Image.Image) -> Dict[str, Any]:
        if not self.available:
            return empty_ocr_record()
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb)
        eng = self._pool.get()
        try:
            raw = eng(arr)
        except Exception:
            return empty_ocr_record()
        finally:
            self._pool.put(eng)
        return parse_rapidocr_result(
            raw,
            img_w=w,
            img_h=h,
            min_score=self.min_score,
            min_box_area_frac=self.min_box_area_frac,
        )

    def read_batch(self, imgs: Sequence[Image.Image]) -> List[Dict[str, Any]]:
        if not self.available or not imgs:
            return [empty_ocr_record() for _ in imgs]
        return list(self._executor.map(self.read_one, imgs))

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


def _format_quoted_snippets(lines: Sequence[str], *, max_snippets: int = 5, max_chars: int = 160) -> str:
    quoted: List[str] = []
    tot = 0
    for ln in lines:
        s = _clean_ocr_line(ln)
        if not s:
            continue
        piece = f'"{s}"'
        if quoted and (tot + len(piece) + 2 > max_chars or len(quoted) >= max_snippets):
            break
        if not quoted and len(piece) > max_chars:
            piece = f'"{s[: max_chars - 5].rstrip()}..."'
        quoted.append(piece)
        tot += len(piece) + 2
    return ", ".join(quoted)


def format_ocr_helper_context(ocr_rec: Optional[Dict[str, Any]]) -> str:
    """Build compact verified OCR hint appended to Pass 2 helper text before Pass 3 (`Lucia 9B`)."""
    if not ocr_rec or not ocr_rec.get("ocr_lines"):
        return ""
    lines = ocr_rec["ocr_lines"]
    scripts = ocr_rec.get("ocr_scripts") or []
    quoted = _format_quoted_snippets(lines, max_snippets=5, max_chars=160)
    if not quoted:
        return ""
    lang = format_scripts_human(scripts)
    if lang:
        return f"Visible {lang} text (OCR): {quoted}."
    return f"Visible text (OCR): {quoted}."


def ensure_multilingual_ocr_grounding(
    prompt_txt: str,
    caption_txt: str,
    raw_doc: str,
    ocr_rec: Optional[Dict[str, Any]],
    *,
    force_latin: bool = False,
) -> Tuple[str, str, str]:
    """Guarantee verbatim multilingual OCR grounding in prompt, caption, and Lucia SceneDoc.

    Always grounds when non-Latin text (Chinese/Japanese/Korean/Cyrillic/Arabic/etc.) is present,
    or when `force_latin=True` or prominent Latin signage (area_frac >= 0.015) is detected.
    Never duplicates text already quoted verbatim in the string.
    """
    if not ocr_rec or not ocr_rec.get("ocr_lines"):
        return prompt_txt, caption_txt, raw_doc

    has_non_latin = bool(ocr_rec.get("has_non_latin_text"))
    boxes = ocr_rec.get("ocr_boxes") or []
    max_area = max((float(b.get("area_frac") or 0.0) for b in boxes), default=0.0)
    if not has_non_latin and not force_latin and max_area < 0.015:
        return prompt_txt, caption_txt, raw_doc

    lines = ocr_rec["ocr_lines"]
    scripts = ocr_rec.get("ocr_scripts") or []
    quoted = _format_quoted_snippets(lines, max_snippets=5, max_chars=160)
    if not quoted:
        return prompt_txt, caption_txt, raw_doc

    lang = format_scripts_human(scripts)
    clause = f"Visible {lang} text reads {quoted}." if lang else f"Visible text reads {quoted}."

    # Check if the most prominent OCR line (or first non-Latin line) is already present verbatim
    anchor_line = next(
        (ln for ln in lines if any(sc in NON_LATIN_SCRIPTS for sc in detect_text_scripts(ln))),
        lines[0],
    )

    def _ground_str(s: str) -> str:
        s_clean = s.strip()
        if anchor_line and anchor_line.lower() in s_clean.lower():
            return s_clean
        sep = "" if (not s_clean or s_clean.endswith((".", "!", "?"))) else "."
        return f"{s_clean}{sep} {clause}".strip()

    out_prompt = _ground_str(prompt_txt)
    out_caption = _ground_str(caption_txt)

    out_doc = raw_doc.strip()
    if out_doc and anchor_line and (anchor_line.lower() not in out_doc.lower()):
        doc_lines = out_doc.splitlines()
        tag_note = f"visible {lang} OCR text {quoted}" if lang else f"visible OCR text {quoted}"
        patched = False
        for idx, ln in enumerate(doc_lines):
            if ln.strip().lower().startswith("check:"):
                doc_lines[idx] = f"{ln.rstrip()} ; {tag_note}"
                patched = True
                break
        if not patched:
            doc_lines.append(f"check: {tag_note}")
        out_doc = "\n".join(doc_lines)

    return out_prompt, out_caption, out_doc
