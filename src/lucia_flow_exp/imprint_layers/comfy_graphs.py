"""Headless ComfyUI API prompt graph builders for Qwen Image 2.1 Turbo + Fun ControlNet Union.

All node IDs, input keys, and `TextEncodeQwenImage21` autogrow (`images.image_1`) and
`ZImageFunControlnet` (`QwenImage21FunControlPatch`) signatures are verified directly
against ComfyUI master (`comfy_extras/nodes_qwen.py` & `comfy_extras/nodes_model_patch.py`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

TURBO_SIGMAS_8STEP = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
TURBO_SIGMAS_HARMONIZE_5STEP = "0.89508, 0.845148, 0.704534, 0.414568, 0"

DEFAULT_UNET = "qwen_image_2.1_turbo_bf16.safetensors"
DEFAULT_CLIP = "qwen3vl_8b_bf16.safetensors"
DEFAULT_VAE = "qwen_image_2.1_vae_bf16.safetensors"
DEFAULT_FUN_CNET = "qwen_image_2.1_fun_controlnet_union_bf16.safetensors"


def _base_loaders(
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    cache_device: str = "gpu",
    cache_dtype: str = "default",
) -> Dict[str, Any]:
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "4": {
            "class_type": "QwenImage21Cache",
            "inputs": {"model": ["1", 0], "device": cache_device, "dtype": cache_dtype},
        },
    }


def build_pass1_t2i_fun_control_graph(
    prompt: str,
    control_image_filename: str,
    seed: int,
    filename_prefix: str = "pass1_imprint",
    resolution: int = 768,
    strength: float = 0.80,
    start_percent: float = 0.0,
    end_percent: float = 0.82,
    keep_alpha: bool = True,
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    fun_cnet_name: str = DEFAULT_FUN_CNET,
) -> Dict[str, Any]:
    """Pass 1: Generate an adult human-form imprint guided STRICTLY by depth control (no mannequin pixels!)."""
    g = _base_loaders(unet_name=unet_name, clip_name=clip_name, vae_name=vae_name)
    g.update(
        {
            "5": {
                "class_type": "ModelPatchLoader",
                "inputs": {"name": fun_cnet_name},
            },
            "6": {
                "class_type": "LoadImage",
                "inputs": {"image": control_image_filename},
            },
            "7": {
                "class_type": "ZImageFunControlnet",
                "inputs": {
                    "model": ["4", 0],
                    "model_patch": ["5", 0],
                    "vae": ["3", 0],
                    "image": ["6", 0],
                    "strength": float(strength),
                    "start_percent": float(start_percent),
                    "end_percent": float(end_percent),
                },
            },
            "8": {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {
                    "clip": ["2", 0],
                    "prompt": prompt,
                    "negative_prompt": "",
                    "vae": ["3", 0],
                    "resolution": int(resolution),
                },
            },
            "9": {
                "class_type": "CFGGuider",
                "inputs": {
                    "model": ["7", 0],
                    "positive": ["8", 0],
                    "negative": ["8", 1],
                    "cfg": 1.0,
                },
            },
            "10": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
            },
            "11": {
                "class_type": "ManualSigmas",
                "inputs": {"sigmas": TURBO_SIGMAS_8STEP},
            },
            "12": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": int(seed)},
            },
            "13": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["12", 0],
                    "guider": ["9", 0],
                    "sampler": ["10", 0],
                    "sigmas": ["11", 0],
                    "latent_image": ["8", 2],
                },
            },
            "14": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["13", 0], "vae": ["3", 0]},
            },
        }
    )
    if keep_alpha:
        g["15"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["14", 0], "filename_prefix": filename_prefix},
        }
    else:
        g["15"] = {
            "class_type": "SplitImageWithAlpha",
            "inputs": {"image": ["14", 0]},
        }
        g["16"] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["15", 0], "filename_prefix": filename_prefix},
        }
    return g


def build_bg_removal_graph(
    input_image_filename: str,
    seed: int,
    filename_prefix: str = "rgba_extract",
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
) -> Dict[str, Any]:
    """Official Qwen Image 2.1 Turbo RGBA background removal edit (extracts native 64ch RGBA matte)."""
    g = _base_loaders(unet_name=unet_name, clip_name=clip_name, vae_name=vae_name)
    g.update(
        {
            "6": {
                "class_type": "LoadImage",
                "inputs": {"image": input_image_filename},
            },
            "8": {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {
                    "clip": ["2", 0],
                    "prompt": "Remove the background, and output a PNG image",
                    "negative_prompt": "",
                    "vae": ["3", 0],
                    "resolution": 0,
                    "images.image_1": ["6", 0],
                },
            },
            "9": {
                "class_type": "CFGGuider",
                "inputs": {
                    "model": ["4", 0],
                    "positive": ["8", 0],
                    "negative": ["8", 1],
                    "cfg": 1.0,
                },
            },
            "10": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
            },
            "11": {
                "class_type": "ManualSigmas",
                "inputs": {"sigmas": TURBO_SIGMAS_8STEP},
            },
            "12": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": int(seed)},
            },
            "13": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["12", 0],
                    "guider": ["9", 0],
                    "sampler": ["10", 0],
                    "sigmas": ["11", 0],
                    "latent_image": ["8", 2],
                },
            },
            "14": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["13", 0], "vae": ["3", 0]},
            },
            "15": {
                "class_type": "SaveImage",
                "inputs": {"images": ["14", 0], "filename_prefix": filename_prefix},
            },
        }
    )
    return g


def build_pass2_masked_depth_edit_graph(
    prompt: str,
    reference_image_filename: str,
    depth_image_filename: str,
    mask_rgb_filename: str,
    seed: int,
    filename_prefix: str = "pass2_variant",
    strength: float = 0.85,
    start_percent: float = 0.0,
    end_percent: float = 0.88,
    use_latent_noise_mask: bool = True,
    sigmas: str = TURBO_SIGMAS_8STEP,
    unet_name: str = DEFAULT_UNET,
    clip_name: str = DEFAULT_CLIP,
    vae_name: str = DEFAULT_VAE,
    fun_cnet_name: str = DEFAULT_FUN_CNET,
) -> Dict[str, Any]:
    """Pass 2: Feathered inverted-mask geometric background edit with Fun ControlNet Depth + Inpaint.

    `mask_rgb_filename` MUST be a 3-channel RGB PNG where 255 = regenerate region (background)
    and 0 = keep region (protected foreground character).
    """
    g = _base_loaders(unet_name=unet_name, clip_name=clip_name, vae_name=vae_name)
    g.update(
        {
            "5": {
                "class_type": "ModelPatchLoader",
                "inputs": {"name": fun_cnet_name},
            },
            "6": {
                "class_type": "LoadImage",
                "inputs": {"image": reference_image_filename},
            },
            "7": {
                "class_type": "LoadImage",
                "inputs": {"image": depth_image_filename},
            },
            "8": {
                "class_type": "LoadImageMask",
                "inputs": {"image": mask_rgb_filename, "channel": "red"},
            },
            "9": {
                "class_type": "ZImageFunControlnet",
                "inputs": {
                    "model": ["4", 0],
                    "model_patch": ["5", 0],
                    "vae": ["3", 0],
                    "image": ["7", 0],
                    "inpaint_image": ["6", 0],
                    "mask": ["8", 0],
                    "strength": float(strength),
                    "start_percent": float(start_percent),
                    "end_percent": float(end_percent),
                },
            },
            "10": {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {
                    "clip": ["2", 0],
                    "prompt": prompt,
                    "negative_prompt": "",
                    "vae": ["3", 0],
                    "resolution": 0,
                    "images.image_1": ["6", 0],
                },
            },
            "11": {
                "class_type": "CFGGuider",
                "inputs": {
                    "model": ["9", 0],
                    "positive": ["10", 0],
                    "negative": ["10", 1],
                    "cfg": 1.0,
                },
            },
            "12": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
            },
            "13": {
                "class_type": "ManualSigmas",
                "inputs": {"sigmas": sigmas},
            },
            "14": {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": int(seed)},
            },
        }
    )

    if use_latent_noise_mask:
        g["15"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["6", 0], "vae": ["3", 0]},
        }
        g["16"] = {
            "class_type": "SetLatentNoiseMask",
            "inputs": {"samples": ["15", 0], "mask": ["8", 0]},
        }
        latent_ref = ["16", 0]
    else:
        latent_ref = ["10", 2]

    g.update(
        {
            "17": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["14", 0],
                    "guider": ["11", 0],
                    "sampler": ["12", 0],
                    "sigmas": ["13", 0],
                    "latent_image": latent_ref,
                },
            },
            "18": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["17", 0], "vae": ["3", 0]},
            },
            "19": {
                "class_type": "SplitImageWithAlpha",
                "inputs": {"image": ["18", 0]},
            },
            "20": {
                "class_type": "SaveImage",
                "inputs": {"images": ["19", 0], "filename_prefix": filename_prefix},
            },
        }
    )
    return g


def build_object_placement_edit_graph(
    prompt: str,
    base_surface_filename: str,
    depth_image_filename: str,
    placement_mask_rgb_filename: str,
    seed: int,
    filename_prefix: str = "obj_place",
    strength: float = 0.80,
    end_percent: float = 0.85,
    use_latent_noise_mask: bool = True,
) -> Dict[str, Any]:
    """Standalone object-on-surface masked placement edit graph (e.g. placing an apple onto a table)."""
    return build_pass2_masked_depth_edit_graph(
        prompt=prompt,
        reference_image_filename=base_surface_filename,
        depth_image_filename=depth_image_filename,
        mask_rgb_filename=placement_mask_rgb_filename,
        seed=seed,
        filename_prefix=filename_prefix,
        strength=strength,
        end_percent=end_percent,
        use_latent_noise_mask=use_latent_noise_mask,
    )


def build_seam_harmonize_graph(
    prompt: str,
    composite_filename: str,
    composite_depth_filename: str,
    seam_mask_rgb_filename: str,
    seed: int,
    filename_prefix: str = "layer_harmonized",
    strength: float = 0.70,
    end_percent: float = 0.80,
) -> Dict[str, Any]:
    """Piecemeal multi-layer seam & contact-shadow harmonization graph using masked Turbo tail sigmas."""
    return build_pass2_masked_depth_edit_graph(
        prompt=prompt,
        reference_image_filename=composite_filename,
        depth_image_filename=composite_depth_filename,
        mask_rgb_filename=seam_mask_rgb_filename,
        seed=seed,
        filename_prefix=filename_prefix,
        strength=strength,
        end_percent=end_percent,
        use_latent_noise_mask=True,
        sigmas=TURBO_SIGMAS_HARMONIZE_5STEP,
    )
