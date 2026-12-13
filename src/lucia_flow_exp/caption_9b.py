"""
Shared 3-Model Big-Girl `Lucia 9B` Apache Captioning Pipeline (`mega-liminal` & `COCO-2017`)
============================================================================================

Generates grounded multi-view annotations using our verified 3-model photo-only combo chain:

  Pass 1 — Pre-Tagger (`tags`):
    - `SmilingWolf/wd-eva02-large-tagger-v3` (Apache-2.0, strict fp32, BGR, gender/count stripped).
  Pass 2 — Plain-English Captioner (`plain_english`):
    - Base `Qwen/Qwen3.5-9B` (`disable_adapter()`, photo-only, ZERO human draft leak).
  Pass 3 — Big-Girl Structured Scene Looker (`lucia_raw`, `lucia_describing_text`, `lucia_scene_text`):
    - Merged `AbstractPhil/qwen3.5-9b-think-symbolic-image` (Lucia 9B v1.2, Apache-2.0) reading
      bounded images (<= 1,024px long side) alongside Pass-1 tags & Pass-2 caption.

Includes automatic OOM batch-halving and `1,024px` resolution capping so multi-aspect 4K photos
never OOM during batched Qwen3.5-9B inference.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image

from geofractal.model.unified_flow_dit.helped_caption_pipeline import (
    MAX_HELPER_TAGS,
    WDTaggerV3BatchRunner,
    build_describing_scene_text,
    clean_one_line,
    format_caption_ask,
    merge_helper_tags,
)
from geofractal.model.unified_flow_dit.lucia_scene import (
    LuciaSceneDocument,
    format_lucia_image_prompt,
    parse_lucia_document,
)

from .buckets import class_repeat_weight

LUCIA_WRITER_SPECS: Dict[str, Dict[str, Any]] = {
    "lucia_9b_v12": {
        "base_model": "Qwen/Qwen3.5-9B",
        "lora_adapter": "AbstractPhil/qwen3.5-9b-think-symbolic-image",
        "hidden_dim": 4096,
        "license": "apache-2.0",
    },
    "lucia_4b_v12": {
        "base_model": "Qwen/Qwen3.5-4B",
        "lora_adapter": "AbstractPhil/qwen3.5-4b-think-symbolic-image",
        "hidden_dim": 2560,
        "license": "apache-2.0",
    },
    "lucia_2b_v12": {
        "base_model": "Qwen/Qwen3.5-2B",
        "lora_adapter": "AbstractPhil/qwen3.5-2b-think-symbolic-image",
        "hidden_dim": 2048,
        "license": "apache-2.0",
    },
}


def resize_long_side(image: Image.Image, max_long_side: int = 1024) -> Image.Image:
    """Downscale large images to `max_long_side` preserving exact aspect ratio (never upscales)."""
    im = image.convert("RGB")
    w, h = im.size
    longest = max(w, h)
    if longest <= int(max_long_side):
        return im
    scale = float(max_long_side) / float(longest)
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return im.resize((nw, nh), Image.LANCZOS)


class SharedWeightLucia9BWriter:
    """Single-VRAM-load 3-model combo writer for `Lucia 9B` (or `4B`/`2B`) Apache v1.2.

    Loads base `Qwen/Qwen3.5-9B` once in `bf16`, runs Pass 2 via `disable_adapter()` (pure
    photo-only plain English caption), then merges the Lucia 9B LoRA in-place for Pass 3
    structured scene reading. Automatically halves micro-batch on CUDA OOM.
    """

    def __init__(self, writer_key: str = "lucia_9b_v12", device: Optional[torch.device] = None):
        if writer_key not in LUCIA_WRITER_SPECS:
            raise ValueError(f"Unknown writer_key={writer_key!r}; choose from {sorted(LUCIA_WRITER_SPECS)}")
        self.writer_key = writer_key
        self.spec = LUCIA_WRITER_SPECS[writer_key]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._merged = False

        import importlib
        from transformers import AutoModelForImageTextToText, AutoProcessor

        PeftModel = importlib.import_module("peft").PeftModel
        self.processor = AutoProcessor.from_pretrained(self.spec["lora_adapter"])
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForImageTextToText.from_pretrained(self.spec["base_model"], dtype=self.dtype)
        self.model = PeftModel.from_pretrained(base, self.spec["lora_adapter"]).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _generate_chunk_oom_safe(
        self,
        texts: List[str],
        images: List[Image.Image],
        *,
        max_new_tokens: int,
    ) -> List[str]:
        try:
            inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)
            plen = inputs["input_ids"].shape[1]
            gen = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            return self.processor.batch_decode(gen[:, plen:], skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            if len(texts) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(texts) // 2
            print(f"  [OOM-SPLIT] Halving batch {len(texts)} -> {mid} + {len(texts)-mid}", flush=True)
            left = self._generate_chunk_oom_safe(texts[:mid], images[:mid], max_new_tokens=max_new_tokens)
            right = self._generate_chunk_oom_safe(texts[mid:], images[mid:], max_new_tokens=max_new_tokens)
            return left + right

    @torch.no_grad()
    def generate_plain_captions_batch(
        self,
        images: Sequence[Image.Image],
        *,
        preset: str = "detailed",
        max_new_tokens: int = 160,
        batch_size: int = 8,
    ) -> List[str]:
        """Pass 2: Base Qwen3.5-9B (NO adapter, photo-only, ZERO draft leak) writes rich plain English."""
        if self._merged:
            raise RuntimeError("Adapter already merged; run Pass 2 before calling merge_for_lucia().")
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        out_caps: List[str] = []
        N = len(images)
        t0 = time.perf_counter()
        ask = format_caption_ask(preset, draft="")
        try:
            with self.model.disable_adapter():
                for s0 in range(0, N, batch_size):
                    s1 = min(N, s0 + batch_size)
                    chunk = [im.convert("RGB") for im in images[s0:s1]]
                    texts = [
                        self.processor.apply_chat_template(
                            [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": ask}]}],
                            add_generation_prompt=True,
                            tokenize=False,
                            enable_thinking=False,
                        )
                        for im in chunk
                    ]
                    decoded = self._generate_chunk_oom_safe(texts, chunk, max_new_tokens=max_new_tokens)
                    for raw in decoded:
                        out_caps.append(clean_one_line(raw))
                    if s1 % max(batch_size * 8, 64) == 0 or s1 == N:
                        el = time.perf_counter() - t0
                        rate = s1 / max(el, 1e-6)
                        eta = (N - s1) / max(rate, 1e-6)
                        print(
                            f"  [PASS2:{self.writer_key}-BASE] {s1}/{N} plain captions "
                            f"({rate:.2f} img/s, elapsed {el:.0f}s, eta {eta:.0f}s)",
                            flush=True,
                        )
        finally:
            self.tokenizer.padding_side = orig_side
        return out_caps

    def merge_for_lucia(self) -> None:
        """Merge Lucia LoRA in-place for zero-overhead Pass 3 generation."""
        if not self._merged:
            self.model = self.model.merge_and_unload().to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self._merged = True

    @torch.no_grad()
    def generate_lucia_docs_batch(
        self,
        images: Sequence[Image.Image],
        plain_captions: Sequence[str],
        helper_tags: Sequence[str],
        *,
        depth: str = "medium",
        full: bool = True,
        max_new_tokens: int = 384,
        batch_size: int = 8,
    ) -> List[LuciaSceneDocument]:
        """Pass 3: Merged Lucia 9B v1.2 reads every photo with Pass-1 tags & Pass-2 plain caption."""
        if not self._merged:
            self.merge_for_lucia()
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        docs: List[LuciaSceneDocument] = []
        N = len(images)
        t0 = time.perf_counter()
        try:
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                chunk_ims = [im.convert("RGB") for im in images[s0:s1]]
                chunk_hc = plain_captions[s0:s1]
                chunk_ht = helper_tags[s0:s1]
                texts = [
                    self.processor.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": im},
                                    {
                                        "type": "text",
                                        "text": format_lucia_image_prompt(
                                            depth=depth, full=full, helper_caption=hc, helper_tags=ht
                                        ),
                                    },
                                ],
                            }
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    for im, hc, ht in zip(chunk_ims, chunk_hc, chunk_ht)
                ]
                decoded = self._generate_chunk_oom_safe(texts, chunk_ims, max_new_tokens=max_new_tokens)
                for raw in decoded:
                    docs.append(parse_lucia_document(raw.strip(), depth=depth))
                if s1 % max(batch_size * 8, 64) == 0 or s1 == N:
                    el = time.perf_counter() - t0
                    rate = s1 / max(el, 1e-6)
                    eta = (N - s1) / max(rate, 1e-6)
                    n_ok = sum(1 for d in docs if d.is_well_formed)
                    print(
                        f"  [PASS3:{self.writer_key}] {s1}/{N} docs | well_formed={n_ok}/{len(docs)} "
                        f"({100.0*n_ok/max(len(docs),1):.1f}%) | {rate:.2f} img/s (elapsed {el:.0f}s, eta {eta:.0f}s)",
                        flush=True,
                    )
        finally:
            self.tokenizer.padding_side = orig_side
        return docs

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_mega_liminal_clean_rows(
    repo_id: str = "AbstractPhil/mega-liminal",
    *,
    drop_watermarks: bool = True,
    max_images: int = 0,
) -> List[Dict[str, Any]]:
    """Load deduplicated (`sha256`), watermark-filtered rows from `AbstractPhil/mega-liminal`.

    When an image appears in both `mega liminal` and a more specific class (`suburban`, `landscape`),
    prefers the more specific class so dampened class repeat weights stay accurate!
    """
    from huggingface_hub import hf_hub_download

    meta_p = hf_hub_download(repo_id, "data/metadata.jsonl", repo_type="dataset")
    seen: Dict[str, Dict[str, Any]] = {}
    with open(meta_p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if drop_watermarks and bool(r.get("watermark")):
                continue
            sha = str(r.get("sha256") or r.get("file_name"))
            cur = seen.get(sha)
            if cur is None:
                seen[sha] = r
            else:
                # Keep the more specific class (higher dampened repeat weight)
                if class_repeat_weight(r.get("class")) > class_repeat_weight(cur.get("class")):
                    seen[sha] = r

    rows = list(seen.values())
    if int(max_images) > 0:
        rows = rows[: int(max_images)]
    return rows


def build_tri_caption_record(
    item_id: str,
    *,
    file_name: str,
    width: int,
    height: int,
    bucket_name: str,
    existing_caption: str,
    helper_tags: str,
    plain_english_9b: str,
    doc: LuciaSceneDocument,
    writer_key: str,
    class_name: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble one unified JSONL record containing Plain English + Combined Tags + Full Lucia Scene Doc."""
    doc_tags = clean_one_line(doc.wordings.get("tags", ""))
    combined_tags = ", ".join(merge_helper_tags(doc_tags, [t.strip() for t in helper_tags.split(",") if t.strip()]))
    describing = build_describing_scene_text(doc, fallback=plain_english_9b)
    liminal_steps = ("see", "name", "count", "place", "relate", "colour", "light", "form", "say", "mood", "story")
    scene_full_text = build_describing_scene_text(doc, steps=liminal_steps, fallback=describing)
    rec: Dict[str, Any] = {
        "id": str(item_id),
        "file_name": str(file_name),
        "class": str(class_name or ""),
        "repeat_weight": class_repeat_weight(class_name),
        "width": int(width),
        "height": int(height),
        "bucket": str(bucket_name),
        "writer": str(writer_key),
        "existing_caption": clean_one_line(existing_caption),
        "plain_english": clean_one_line(plain_english_9b),
        "helper_tags": helper_tags,
        "combined_tags": combined_tags,
        "lucia_well_formed": bool(doc.is_well_formed),
        "lucia_caption": clean_one_line(doc.caption or plain_english_9b),
        "lucia_prompt": clean_one_line(doc.wordings.get("prompt", "")),
        "lucia_describing_text": describing,
        "lucia_scene_text": scene_full_text,
        "lucia_raw": doc.raw_text,
    }
    if extra:
        rec.update(extra)
    return rec


def caption_images_with_lucia_combo(
    images: Sequence[Image.Image],
    *,
    writer_key: str = "lucia_9b_v12",
    depth: str = "medium",
    max_long_side: int = 1024,
    vlm_batch_size: int = 8,
    device: Optional[torch.device] = None,
) -> Tuple[List[str], List[str], List[LuciaSceneDocument]]:
    """Run all 3 combo passes (`WD-EVA02` -> Base `Qwen3.5-9B` -> Merged `Lucia 9B`) cleanly in sequence."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepped = [resize_long_side(im, max_long_side=max_long_side) for im in images]

    tagger = WDTaggerV3BatchRunner(device=dev)
    tags = tagger.tag_images_batch(prepped, batch_size=64, max_tags=MAX_HELPER_TAGS)
    tagger.unload()

    writer = SharedWeightLucia9BWriter(writer_key=writer_key, device=dev)
    plain_caps = writer.generate_plain_captions_batch(
        prepped, preset="detailed", max_new_tokens=160, batch_size=vlm_batch_size
    )
    writer.merge_for_lucia()
    docs = writer.generate_lucia_docs_batch(
        prepped, plain_caps, tags, depth=depth, full=True, max_new_tokens=384, batch_size=vlm_batch_size
    )
    writer.unload()
    return tags, plain_caps, docs
