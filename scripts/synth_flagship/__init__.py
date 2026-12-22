"""Flagship pure-Apache-2.0 synthetic dataset builders (`AbstractPhil/synth-edit` & `AbstractPhil/synth-image`)."""
from .taxonomy import (
    MASKING_SPECS_BY_SPLIT,
    SYNTH_EDIT_SPLIT_ORDER,
    SYNTH_IMAGE_SPLIT_REGISTRY,
    MaskingSpec,
    build_simple_prompt_bank,
    route_synth_edit_split,
    sanitize_scenedoc_for_translation,
)

__all__ = [
    "MASKING_SPECS_BY_SPLIT",
    "SYNTH_EDIT_SPLIT_ORDER",
    "SYNTH_IMAGE_SPLIT_REGISTRY",
    "MaskingSpec",
    "build_simple_prompt_bank",
    "route_synth_edit_split",
    "sanitize_scenedoc_for_translation",
]
