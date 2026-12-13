"""
Multi-Aspect Area-Preserving Buckets & Dampened Class Repeats (`mega-liminal`, etc.)
====================================================================================

Every bucket has pixel dimensions divisible by 32 (`FLUX.2` 8x VAE spatial compression +
2x2 latent patchify = 16x patch grid) and 1,008-1,024 latent tokens (~512x512 area),
matching `UnifiedFlowDiT`'s dynamic 2D axial RoPE with minimal cropping and uniform batch VRAM.

Also carries the curated 10-class dampened repeat weights for `AbstractPhil/mega-liminal`
so sparse classes (`movie theatre`, `cityscape`, `parking garage`, `empty mall`) contribute
fairly without duplicating image files on disk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from PIL import Image


@dataclass(frozen=True)
class AspectBucket:
    """Single multi-aspect resolution bucket aligned to 32px (`2x2` patches over 8x VAE)."""

    name: str
    width: int
    height: int

    @property
    def aspect_ratio(self) -> float:
        return float(self.width) / float(self.height)

    @property
    def lat_w(self) -> int:
        return self.width // 8

    @property
    def lat_h(self) -> int:
        return self.height // 8

    @property
    def grid_w(self) -> int:
        return self.width // 16

    @property
    def grid_h(self) -> int:
        return self.height // 16

    @property
    def num_tokens(self) -> int:
        return self.grid_h * self.grid_w


LIMINAL_BUCKETS_512: Tuple[AspectBucket, ...] = (
    AspectBucket("tall_portrait", 384, 672),  # 24x42 = 1008 tok (ar 0.571)
    AspectBucket("portrait", 448, 576),       # 28x36 = 1008 tok (ar 0.778)
    AspectBucket("square", 512, 512),         # 32x32 = 1024 tok (ar 1.000)
    AspectBucket("landscape", 576, 448),      # 36x28 = 1008 tok (ar 1.286)
    AspectBucket("wide", 672, 384),           # 42x24 = 1008 tok (ar 1.750)
    AspectBucket("ultrawide", 736, 352),      # 46x22 = 1012 tok (ar 2.091)
)

# Curated 10-class dampened repeats (alpha=0.5, capped at 8x) for AbstractPhil/mega-liminal
MEGA_LIMINAL_CLASS_REPEATS: Dict[str, float] = {
    "mega liminal": 1.0,
    "landscape": 1.0,
    "suburban": 3.0,
    "simulacrum": 5.0,
    "vanishing point": 6.0,
    "empty mall": 7.0,
    "hand sourced": 7.0,
    "parking garage": 8.0,
    "cityscape": 8.0,
    "movie theatre": 8.0,
}


def class_repeat_weight(class_name: Optional[str]) -> float:
    """Return dampened sampling weight for a `mega-liminal` class label (defaults to 1.0)."""
    if not class_name:
        return 1.0
    key = str(class_name).strip().lower().replace("_", " ")
    return float(MEGA_LIMINAL_CLASS_REPEATS.get(key, 1.0))


def assign_bucket(
    width: int,
    height: int,
    buckets: Sequence[AspectBucket] = LIMINAL_BUCKETS_512,
) -> AspectBucket:
    """Assign an image `(width, height)` to the bucket with closest log aspect ratio."""
    w = max(1, int(width))
    h = max(1, int(height))
    ar = float(w) / float(h)
    return min(buckets, key=lambda b: abs(math.log(ar / b.aspect_ratio)))


def bucket_crop_resize_pil(
    image: Image.Image,
    bucket: AspectBucket,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Resize preserving aspect ratio and minimally center-crop to exact `(bucket.width, bucket.height)`."""
    im = image.convert("RGB")
    sw, sh = im.size
    target_ar = bucket.aspect_ratio
    src_ar = float(sw) / max(float(sh), 1.0)

    if src_ar > target_ar:
        crop_h = sh
        crop_w = max(1, min(sw, int(round(sh * target_ar))))
    else:
        crop_w = sw
        crop_h = max(1, min(sh, int(round(sw / target_ar))))

    x0 = max(0, (sw - crop_w) // 2)
    y0 = max(0, (sh - crop_h) // 2)
    cropped = im.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    resized = cropped.resize((bucket.width, bucket.height), Image.LANCZOS)
    return resized, (x0, y0, crop_w, crop_h)


def unpatchify_rect_latents(
    tokens: torch.Tensor,
    grid_h: int,
    grid_w: int,
    channels: int = 32,
    patch_size: int = 2,
) -> torch.Tensor:
    """Convert rectangular latent patch tokens `[B, grid_h * grid_w, C * p * p]` -> `[B, C, grid_h * p, grid_w * p]`."""
    B = int(tokens.shape[0])
    p = int(patch_size)
    gh, gw = int(grid_h), int(grid_w)
    c = int(channels)
    return (
        tokens.view(B, gh, gw, c, p, p)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(B, c, gh * p, gw * p)
    )


class BucketBatchSampler:
    """Deterministic multi-aspect bucket batch sampler with optional dampened per-item weights.

    Every yielded tuple `(bucket_name, indices)` belongs to a SINGLE aspect bucket so each
    training batch forms a dense rectangular `[B, grid_h * grid_w, 128]` tensor with zero padding.
    """

    def __init__(
        self,
        bucket_names_per_item: Sequence[str],
        batch_size: int,
        *,
        item_weights: Optional[Sequence[float]] = None,
        seed: int = 1,
    ):
        self.batch_size = max(1, int(batch_size))
        n_total = len(bucket_names_per_item)
        if item_weights is not None and len(item_weights) != n_total:
            raise ValueError(f"item_weights length ({len(item_weights)}) != items ({n_total})")
        weights = [max(1e-6, float(w)) for w in item_weights] if item_weights is not None else [1.0] * n_total

        self.by_bucket: Dict[str, List[int]] = {}
        self.weights_by_bucket: Dict[str, torch.Tensor] = {}
        raw_w: Dict[str, List[float]] = {}
        for idx, (bname, w) in enumerate(zip(bucket_names_per_item, weights)):
            key = str(bname)
            self.by_bucket.setdefault(key, []).append(idx)
            raw_w.setdefault(key, []).append(w)

        self.bucket_keys = sorted(k for k, v in self.by_bucket.items() if v)
        if not self.bucket_keys:
            raise ValueError("BucketBatchSampler requires at least one non-empty bucket.")

        bucket_mass = []
        for k in self.bucket_keys:
            wt = torch.tensor(raw_w[k], dtype=torch.float64)
            bucket_mass.append(float(wt.sum().item()))
            self.weights_by_bucket[k] = wt / wt.sum()

        mass_t = torch.tensor(bucket_mass, dtype=torch.float64)
        self.probs = mass_t / mass_t.sum()
        self.gen = torch.Generator().manual_seed(int(seed))

    def sample_batch(self) -> Tuple[str, List[int]]:
        """Draw one single-bucket batch of size `self.batch_size` respecting class repeat weights."""
        b_i = int(torch.multinomial(self.probs, num_samples=1, generator=self.gen).item())
        bname = self.bucket_keys[b_i]
        pool = self.by_bucket[bname]
        pw = self.weights_by_bucket[bname]
        n = len(pool)
        # Allow replacement when pool is smaller than batch_size or weights are non-uniform
        uniform = bool((pw.max() - pw.min()).item() < 1e-12)
        if uniform and n >= self.batch_size:
            perm = torch.randperm(n, generator=self.gen)[: self.batch_size].tolist()
            return bname, [pool[p] for p in perm]
        picks = torch.multinomial(pw, num_samples=self.batch_size, replacement=(n < self.batch_size or not uniform), generator=self.gen).tolist()
        return bname, [pool[p] for p in picks]

    def __iter__(self) -> Iterator[Tuple[str, List[int]]]:
        while True:
            yield self.sample_batch()
