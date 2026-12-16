"""Lucia diffusion flow experiments: captioning, wonky multi-aspect buckets, all-layer tri-stream + DiT LoRA, Adam vs Muon, and HF adapter store."""

from .buckets import (
    LIMINAL_BUCKETS_512,
    MEGA_LIMINAL_CLASS_REPEATS,
    AspectBucket,
    BucketBatchSampler,
    assign_bucket,
    bucket_crop_resize_pil,
    class_repeat_weight,
    unpatchify_rect_latents,
)
from .hub_store import (
    DEFAULT_HF_LORA_REPO,
    format_step_folder,
    load_adapter_bundle,
    merge_index_readme,
    save_adapter_bundle,
    upload_adapter_checkpoint,
)
try:
    from .lora_and_scene import (
        ALL_STREAM_IDS,
        DEFAULT_DIT_LORA_TARGETS,
        AllLayerSceneCrossAttention,
        DiTLoRALinear,
        TriStreamBatch,
        TriStreamSceneConnector,
        UnifiedTriStreamDiTWrapper,
        extract_unpooled_scene_token_spans,
        sample_more_or_less_conditioning_masks,
        trunk_fingerprint,
    )
except ModuleNotFoundError as _exc:
    if _exc.name not in ("geofractal", "torch") and not (_exc.name or "").startswith("geofractal."):
        raise
from .optim_ablation import (
    DualOptimizer,
    assert_trainable_fp32,
    build_scene_optimizer,
    cosine_lr_scale,
)

__all__ = [
    "LIMINAL_BUCKETS_512",
    "MEGA_LIMINAL_CLASS_REPEATS",
    "AspectBucket",
    "BucketBatchSampler",
    "assign_bucket",
    "bucket_crop_resize_pil",
    "class_repeat_weight",
    "unpatchify_rect_latents",
    "DEFAULT_HF_LORA_REPO",
    "format_step_folder",
    "load_adapter_bundle",
    "merge_index_readme",
    "save_adapter_bundle",
    "upload_adapter_checkpoint",
    "ALL_STREAM_IDS",
    "DEFAULT_DIT_LORA_TARGETS",
    "AllLayerSceneCrossAttention",
    "DiTLoRALinear",
    "TriStreamBatch",
    "TriStreamSceneConnector",
    "UnifiedTriStreamDiTWrapper",
    "extract_unpooled_scene_token_spans",
    "sample_more_or_less_conditioning_masks",
    "trunk_fingerprint",
    "DualOptimizer",
    "assert_trainable_fp32",
    "build_scene_optimizer",
    "cosine_lr_scale",
]
