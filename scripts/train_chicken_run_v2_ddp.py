#!/usr/bin/env python3
"""Production Progressive Multi-Aspect Triple-Depth Trainer for `chicken-run-v2` (`256 -> 512 -> 1024`).

Fresh audited clean-room commercial foundation (`417,207` rows, 32 splits, `sample_weights_v2.parquet`,
`all_417k_triple_depth.parquet`, ZERO `chicken-run` v1 NC parent weights!):
  - Stage 1 (`256px` multi-aspect, FROM SCRATCH): `BUCKETS_256` (`256^2, 320x224, 224x320, 320x192, 192x320`),
    `flow_shift=1.5`, `B_eff=256`, `14,000` steps (`3.58M` views = `8.6x` epochs), `lr=2.0e-4`.
  - Stage 2 (`512px` multi-aspect, from Stage 1 `pHEMA g=8`): `BUCKETS_512` (`512^2, 640x448, 448x640, 640x384, 384x640`),
    `flow_shift=2.5`, `B_eff=128`, `16,000` steps (`2.05M` views = `4.9x` epochs), `lr=1.0e-4`.
  - Stage 3 (`1024px` multi-aspect, from Stage 2 `pHEMA g=8`): `BUCKETS_1024` (`1024^2, 1152x896, 896x1152, 1280x768, 768x1280`),
    `flow_shift=3.0`, `B_eff=128`, `14,000` steps (`1.79M` views), `lr=5.0e-5`,
    `patch_mask_ratio=0.30` for first `70%` -> `0.0` full `4,096`-token polish for final `30%`.

Core Architecture & Training Contracts:
  - `UnifiedFlowDiT-706M` (`geofractal@747fe03`, `fast_sdpa=True`, `torch.compile`) +
    `LuciaSceneDocumentEncoder` with **`Arm R1` zero-born toggle** (`level_emb` + `level_facet_gate`)
    live from Step 0, isolated in `scene_toggle_adam` (`3.0x` LR, `wd=0.0`, non-Muon).
  - Exact `ThreeLevelModalityMix` (`10% uncond / 10% text_only / 80% SceneDoc [20% quick, 25% medium, 35% deep]`
    + `10%` scene-only + `15%` facet-only Pentachoron dropout) + optional `10%` continuous
    `scene_scale ~ Uniform(0.25, 0.85)` microbatch augmentation (90% exact `1.0` + exact `0.0` via `sec_valid=0`).
  - `AsyncBucketedGradSync` (`overlap` + `fp32`), `DifferentialMuonAdamOptimizer` (`wd=0.01` ONLY on trunk
    Muon matrices), `PostHocEMA (gammas=(8.0, 16.0))` with `_orig_mod.`-stripped saves, per-step finiteness
    guard BEFORE `opt.step()`, and full end-of-stage `256`-holdout paired eval (`R1`–`R5` + `S1` multi-domain/
    text/multi-aspect showcase) uploaded privately to `AbstractPhil/lucia-diffusion-chicken-run-v2`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch as st
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from geofractal.model.unified_flow_dit import (  # noqa: E402
    PostHocEMA,
    UnifiedFlowDiT,
    build_core_imprint3d_param_groups,
    compute_subpredictor_3d_loss,
    export_hf_automodel,
    upload_hf_automodel,
)
from geofractal.model.unified_flow_dit.lucia_scene import FACET_TO_ID  # noqa: E402
from lucia_flow_exp.chicken_run.corpus import (  # noqa: E402
    MAX_SEQ_LEN,
    STAGE_BUCKETS,
    _expand_32_to_128,
)
from lucia_flow_exp.chicken_run.core_v2_store import (  # noqa: E402
    CORE_V2_PRODUCTION_MIX,
    CoreV2WindowedStore,
    move_v2_microbatch_to_device,
)
from lucia_flow_exp.chicken_run.reasoning_crucible import ThreeLevelModalityMix  # noqa: E402
from lucia_flow_exp.imprint_3d.hip_adapter import _patchify_4d  # noqa: E402
import run_3level_reasoning_crucible as c3  # noqa: E402
import run_core_imprint3d_stage_ab as ab  # noqa: E402
import train_chicken_run_apache_ddp as td  # noqa: E402


def parse_split_weight_mults(spec: str) -> Dict[str, float]:
    """Parse comma-separated `split=mult` pairs (e.g. `wave_c_z_anime_clear=2.2,wave_d_z_text_scenes=2.5`)."""
    out: Dict[str, float] = {}
    for item in str(spec or "").split(","):
        s = item.strip()
        if not s:
            continue
        if "=" not in s:
            raise ValueError(f"Invalid --split-weight-mults entry {s!r}; expected split=mult")
        k, v = s.split("=", 1)
        k = k.strip()
        mv = float(v.strip())
        if not k or mv < 0.0:
            raise ValueError(f"Invalid --split-weight-mults pair {s!r}")
        out[k] = mv
    return out


def build_v2_modality_mix(
    *,
    p_text_only: Optional[float] = None,
    p_scene_only: Optional[float] = None,
) -> ThreeLevelModalityMix:
    """Resolve production or polish modality mix while preserving 10% uncond and depth proportions."""
    if p_text_only is None and p_scene_only is None:
        return CORE_V2_PRODUCTION_MIX
    p_u = float(CORE_V2_PRODUCTION_MIX.p_uncond)
    p_t = float(CORE_V2_PRODUCTION_MIX.p_text_only if p_text_only is None else p_text_only)
    p_s = float(CORE_V2_PRODUCTION_MIX.p_scene_only if p_scene_only is None else p_scene_only)
    p_d = round(1.0 - p_u - p_t - p_s, 6)
    mix = ThreeLevelModalityMix(
        p_uncond=p_u,
        p_text_only=p_t,
        p_scene_only=p_s,
        p_dual=p_d,
        p_depth_quick=CORE_V2_PRODUCTION_MIX.p_depth_quick,
        p_depth_medium=CORE_V2_PRODUCTION_MIX.p_depth_medium,
        p_depth_deep=CORE_V2_PRODUCTION_MIX.p_depth_deep,
        p_facet_only=CORE_V2_PRODUCTION_MIX.p_facet_only,
    )
    mix.validate()
    return mix

DEFAULT_V2_HF_REPO = "AbstractPhil/lucia-diffusion-chicken-run-v2"

V2_STAGE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "256": {
        "micro_batch": 64,
        "grad_accum": 1,
        "steps": 14000,
        "lr": 2.0e-4,
        "x0_w": 0.15,
        "grad_w": 0.05,
        "shift": 1.5,
        "save_every": 3500,
        "grad_ckpt": False,
        "grad_ckpt_every": 2,
        "patch_mask_ratio": 0.0,
        "patch_mask_end_frac": 0.70,
        "window_shards": 128,
        "active_3d_prob": 0.30,
        "w_3d_override": 0.05,
    },
    "512": {
        "micro_batch": 32,
        "grad_accum": 1,
        "steps": 16000,
        "lr": 1.0e-4,
        "x0_w": 0.20,
        "grad_w": 0.10,
        "shift": 2.5,
        "save_every": 4000,
        "grad_ckpt": True,
        "grad_ckpt_every": 2,
        "patch_mask_ratio": 0.0,
        "patch_mask_end_frac": 0.70,
        "window_shards": 96,
        "active_3d_prob": 0.30,
        "w_3d_override": 0.05,
    },
    "1024": {
        "micro_batch": 8,
        "grad_accum": 4,
        "steps": 14000,
        "lr": 5.0e-5,
        "x0_w": 0.25,
        "grad_w": 0.15,
        "shift": 3.0,
        "save_every": 3500,
        "grad_ckpt": True,
        "grad_ckpt_every": 1,
        "patch_mask_ratio": 0.30,
        "patch_mask_end_frac": 0.70,
        "window_shards": 64,
        "active_3d_prob": 0.20,
        "w_3d_override": 0.03,
    },
}

SHOWCASE_S1_PROMPTS: List[Tuple[str, str]] = [
    ("Pet Bus", "A yellow vintage school bus packed with fluffy dogs, cats, and a golden retriever driving down a sunlit country lane, photorealistic"),
    ("Red Fox", "A sharp wildlife photograph of a red fox standing alert in a sunlit misty pine forest, natural morning light, 85mm lens"),
    ("Anime Heroine", "1girl, solo, silver hair, amber eyes, navy academy jacket with crimson ribbon, standing on a sunlit rooftop overlooking a coastal city, crisp anime cel shading"),
    ("Saturday Cartoon", "Classic hand-drawn Saturday morning cartoon scene of an energetic orange tabby cat piloting a red biplane through puffy white clouds, bold ink outlines"),
    ("3D PBR Diorama", "An isometric 3D PBR miniature diorama of a cozy brass-and-oak alchemist workshop with glowing emerald potions and tiny bookshelves, studio lighting"),
    ("Text: Cafe Sign", "A warm evening street photograph of a cozy brick coffee shop storefront with a glowing neon sign reading 'OPEN 24 HOURS' above wooden tables"),
    ("Text: Poster", "A clean graphic design poster on textured cream paper with bold vintage navy typography reading 'CHICKEN RUN V2' above a minimalist red hen emblem"),
    ("Sunlit Interior", "An architectural interior photograph of a warm sunlit living room with a cream linen sofa, oak coffee table, and tall glass windows overlooking a garden"),
]


# --------------------------------------------------------------------------- Helpers: Param Groups, Clean Saves, Prefetch

def build_v2_param_groups(
    dit: UnifiedFlowDiT,
    *,
    lr: float,
    muon_lr_ratio: float = 3.0,
    toggle_lr_mult: float = 3.0,
    weight_decay: float = 0.01,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build differential Muon + Adam param groups isolating `scene_toggle_adam` cleanly with zero unrouted params."""
    groups, grp_info = build_core_imprint3d_param_groups(
        dit,
        trunk_lr=lr,
        imprint3d_lr=lr,
        scene_lr=lr,
        coop_lr=lr,
        train_find_gain=True,
        muon_lr_ratio=float(muon_lr_ratio),
        weight_decay=float(weight_decay),
    )
    for g in groups:
        if not (g.get("muon", False) and str(g.get("name", "")).startswith("trunk")):
            g["weight_decay"] = 0.0

    if getattr(dit.scene_encoder, "level_emb", None) is not None and getattr(dit.scene_encoder, "level_facet_gate", None) is not None:
        t_ids = {id(dit.scene_encoder.level_emb.weight), id(dit.scene_encoder.level_facet_gate)}
        t_params = []
        for g in groups:
            kept = []
            for p in g["params"]:
                if id(p) in t_ids:
                    t_params.append(p)
                else:
                    kept.append(p)
            g["params"] = kept
        groups = [g for g in groups if g["params"]]
        if t_params:
            groups.append({
                "name": "scene_toggle_adam",
                "params": t_params,
                "lr": float(lr) * float(toggle_lr_mult),
                "weight_decay": 0.0,
                "muon": False,
            })

    routed = {id(p) for g in groups for p in g["params"]}
    missing = [n for n, p in dit.named_parameters() if p.requires_grad and id(p) not in routed]
    if missing:
        raise RuntimeError(f"Unrouted parameters in chicken-run-v2 optimizer: {missing[:10]}")
    return groups, grp_info


def extract_clean_phema_state_dict(
    dit: UnifiedFlowDiT,
    phema: Optional[PostHocEMA],
    *,
    gamma: float = 8.0,
    prefix: str = "model.",
) -> Dict[str, torch.Tensor]:
    """Extract clean `_orig_mod.`-stripped CPU state dict from `phema.shadows[gamma]` (or live weights)."""
    shadow = phema.shadows.get(float(gamma)) if (phema is not None and hasattr(phema, "shadows")) else None
    sd_save: Dict[str, torch.Tensor] = {}
    for raw_k, v in dit.state_dict().items():
        ck = raw_k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        src_t = shadow[ck] if (shadow is not None and ck in shadow) else v
        sd_save[prefix + ck] = src_t.detach().cpu().contiguous()
    return sd_save


def save_v2_checkpoint(
    dit: UnifiedFlowDiT,
    phema: Optional[PostHocEMA],
    dst_path: Path,
    *,
    gamma: float = 8.0,
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sd_save = extract_clean_phema_state_dict(dit, phema, gamma=gamma, prefix="model.")
    tmp_p = dst_path.with_suffix(dst_path.suffix + f".tmp.{os.getpid()}")
    st.save_file(sd_save, str(tmp_p), metadata={"format": "pt", **(metadata or {})})
    os.replace(tmp_p, dst_path)
    return dst_path


class _V2MicrobatchPrefetcher:
    """1-thread CPU microbatch prefetcher synchronized with `CoreV2WindowedStore`."""

    def __init__(
        self,
        store: CoreV2WindowedStore,
        bucket_plan: Sequence[str],
        batch_size: int,
        rng: random.Random,
        device: torch.device,
        *,
        enabled: bool = True,
        lookahead: int = 2,
    ) -> None:
        self.store = store
        self.plan = list(bucket_plan)
        self.batch_size = int(batch_size)
        self.rng = rng
        self.device = device
        self.enabled = bool(enabled)
        self.pin = (device.type == "cuda")
        self._idx = 0
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if self.enabled else None
        )
        self._q: collections.deque = collections.deque()
        if self._pool is not None:
            for _ in range(min(int(lookahead), len(self.plan))):
                self._submit_next()

    def _submit_next(self) -> None:
        if self._pool is None or self._idx >= len(self.plan):
            return
        bname = self.plan[self._idx]
        self._idx += 1
        fut = self._pool.submit(
            self.store.sample_microbatch_cpu,
            bname,
            self.batch_size,
            self.rng,
            pin_memory=self.pin,
        )
        self._q.append((bname, fut))

    def next_batch(self) -> Tuple[str, Dict[str, Any]]:
        if self._pool is None:
            bname = self.plan[self._idx]
            self._idx += 1
            cpu_b = self.store.sample_microbatch_cpu(bname, self.batch_size, self.rng, pin_memory=self.pin)
            return bname, move_v2_microbatch_to_device(cpu_b, self.device)
        bname, fut = self._q.popleft()
        self._submit_next()
        return bname, move_v2_microbatch_to_device(fut.result(), self.device)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


# --------------------------------------------------------------------------- Comprehensive End-of-Stage Eval & Sheets

@torch.no_grad()
def evaluate_v2_stage_gate(
    *,
    ckpt_path: Path,
    cache_root: Path,
    mean_32: torch.Tensor,
    std_32: torch.Tensor,
    stage: str,
    flow_shift: float,
    out_dir: Path,
    device: torch.device,
    arch: str = "706m",
    hf_token: str = "",
    causal_expansions: Sequence[Tuple[str, float]] = (),
    oplora_adapters: Sequence[Tuple[str, float]] = (),
    sigma_band_scales: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, Any]:
    """Run full 256-holdout paired MSE + CF1–CF5 + Sheets R1–R5 + S1 Multi-Domain/Text/Aspect showcase (Rank 0)."""
    import hashlib
    from diffusers import AutoencoderKLFlux2
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    res_px = int(stage)
    lat_s = res_px // 8
    val_txt = torch.load(cache_root / "text_3depth" / "val256_text.pt", map_location="cpu", weights_only=False)
    val_vis = torch.load(cache_root / "vision" / f"val256_vision_{stage}.pt", map_location="cpu", weights_only=True)
    val_data: Dict[str, Any] = {**val_txt, **val_vis}
    u_pt = torch.load(cache_root / "text_3depth" / "uncond.pt", map_location="cpu", weights_only=True)
    unc_e, unc_m = u_pt["uncond_emb"], u_pt["uncond_mask"]

    dit = td.build_chicken_run_dit(arch, flow_shift=float(flow_shift), fast_sdpa=True, device=device)
    dit.scene_encoder.enable_reasoning_strength()
    dit.scene_encoder.to(device)
    td.load_resume_weights(dit, str(ckpt_path), hf_token=hf_token or None)
    ckpt_sha = None
    if (causal_expansions or oplora_adapters) and Path(ckpt_path).is_file():
        h = hashlib.sha256()
        with open(ckpt_path, "rb") as fh:
            for ch in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(ch)
        ckpt_sha = h.hexdigest()
    if causal_expansions:
        from geofractal.model.unified_flow_dit import load_causal_expansion_bundle
        c_loaded = []
        for c_path, c_scale in causal_expansions:
            c_exp = load_causal_expansion_bundle(
                dit,
                c_path,
                scale=float(c_scale),
                expected_parent_sha256=(ckpt_sha or ""),
            )
            c_loaded.append({
                "path": str(c_path),
                "scale": float(c_scale),
                "name": str(c_exp.config.name),
                "domains": list(c_exp.config.domains),
            })
        print(f"  [EVAL CORE-V2] Attached {len(c_loaded)} standalone CRME-v1 causal expansion(s) BEFORE OP-LoRA: {c_loaded}", flush=True)
    if oplora_adapters:
        from lucia_flow_exp.chicken_run.sigma_oplora import apply_any_oplora_adapters
        a_info = apply_any_oplora_adapters(
            dit,
            list(oplora_adapters),
            hf_token=hf_token or None,
            expected_parent_sha256=ckpt_sha,
            sigma_band_scales=sigma_band_scales,
        )
        print(f"  [EVAL CORE-V2] Composed {a_info['applied_adapters']} standalone OP-LoRA/Sigma adapter(s) in memory: {a_info['specs']}", flush=True)
    dit.eval()

    # 1. Quantitative paired MSE + CF1–CF5 on all 256 leak-free holdout rows
    per_img: Dict[str, Any] = {}
    q_bs = 32 if res_px <= 256 else (12 if res_px <= 512 else 4)
    q_metrics = c3.evaluate_paired_val_mse_for_model(
        dit, val_data, unc_e, unc_m,
        has_reasoning_toggle=True,
        device=device,
        batch_size=q_bs,
        out_per_image=per_img,
    )
    le_w = dit.scene_encoder.level_emb.weight.detach().float().cpu()
    lfg = dit.scene_encoder.level_facet_gate
    lfg_t = (lfg.weight if hasattr(lfg, "weight") else lfg).detach().float().cpu()
    q_metrics["toggle_param_stats"] = {
        "level_emb_l2_norm": round(float(le_w.norm().item()), 6),
        "level_emb_row_l2_norms": [round(float(le_w[i].norm().item()), 6) for i in range(int(le_w.shape[0]))],
        "level_facet_gate_l2_norm": round(float(lfg_t.norm().item()), 6),
        "level_facet_gate_abs_max": round(float(lfg_t.abs().max().item()), 6),
        "level_facet_gate_matrix": [[round(float(x), 5) for x in row] for row in lfg_t.tolist()],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paired_p = out_dir / f"stage_{stage}px_paired_outcomes.json"
    paired_p.write_text(json.dumps({
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": stage,
        "arms": {"chicken_run_v2": per_img},
    }), encoding="utf-8")

    # 2. Pre-encode R4 + S1 text prompts using Lucia 2B
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        bm = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
    except Exception:
        bm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
    bm = PeftModel.from_pretrained(bm, "AbstractPhil/qwen3.5-2b-think-symbolic-image").merge_and_unload()
    inner = getattr(bm, "model", bm)
    lm = getattr(inner, "language_model", inner).to(device).eval().requires_grad_(False)

    def _enc_text(strs: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tok(list(strs), padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")
        ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.autocast("cuda", enabled=False):
            h = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[-2].to(torch.bfloat16)
        return h, am.bool()

    r4_prompts = [
        "A red fox standing in a sunlit pine forest",
        "A yellow vintage bus packed with fluffy dogs and cats on a sunny lane",
        "A sunlit wooden cafe table beside a bright window",
        "A warm sunlit living room with a linen sofa and oak coffee table",
    ]
    r4_negs = [
        "anime, cartoon, illustration, drawing, cel-shaded",
        "photorealistic, photograph, dslr camera, realistic",
        "coffee mug, cup, laptop, phone, teacup",
        "potted plant, television, floor lamp, rug",
    ]
    r4_pc, r4_pm = _enc_text(r4_prompts)
    r4_nc, r4_nm = _enc_text(r4_negs)
    s1_pc, s1_pm = _enc_text([p for _, p in SHOWCASE_S1_PROMPTS])
    del lm, bm, inner, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", torch_dtype=torch.float32).to(device).eval().requires_grad_(False)

    # Select 4 rich holdout scenes across key domains
    preferred_splits = ("megalith_cc0_v3", "scenedoc_translated_coco2017", "wave_c_z_anime_clear", "pxhere_cc0_v3")
    seen_sp: set = set()
    vis_idxs: List[int] = []
    for psp in preferred_splits:
        for idx, sp in enumerate(val_data["split_names"]):
            if sp == psp and sp not in seen_sp:
                seen_sp.add(sp)
                vis_idxs.append(idx)
                break
    for idx, sp in enumerate(val_data["split_names"]):
        if len(vis_idxs) >= 4:
            break
        if sp not in seen_sp:
            seen_sp.add(sp)
            vis_idxs.append(idx)

    def _sc_enc(key: str, idxs: Sequence[int], lvl: Optional[int], f_scales: Optional[torch.Tensor] = None, strength: Optional[float] = None):
        se, sr, sf, sp, sv = c3._pack_val_scene(val_data[key], idxs, device)
        kw: Dict[str, Any] = {}
        if strength is not None:
            kw["reasoning_strength"] = float(strength)
        elif lvl is not None:
            kw["reasoning_level"] = int(lvl)
        if f_scales is not None:
            kw["facet_scales"] = f_scales
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = dit.scene_encoder(se, sr, sf, sp, sv, **kw)
        return out.scene_tokens, out.scene_mask, out.scene_global

    def _samp(cond, cmask, **kw) -> List[Image.Image]:
        # Chunk batch for 1024px VRAM safety
        mb_s = 2 if res_px >= 1024 else 4
        imgs_all: List[Image.Image] = []
        N_s = int(cond.shape[0])
        lh = int(kw.pop("lat_h", lat_s))
        lw = int(kw.pop("lat_w", lat_s))
        for i0 in range(0, N_s, mb_s):
            i1 = min(N_s, i0 + mb_s)
            sub_kw = dict(kw)
            for tk in ("scene_tuple", "low_scene_tuple"):
                if sub_kw.get(tk) is not None:
                    st_t = sub_kw[tk]
                    sub_kw[tk] = (st_t[0][i0:i1], st_t[1][i0:i1], st_t[2][i0:i1])
            for nk in ("neg_cond", "neg_mask"):
                if sub_kw.get(nk) is not None:
                    sub_kw[nk] = sub_kw[nk][i0:i1]
            z = c3.sample_reasoning_ode(
                dit, lat_h=lh, lat_w=lw,
                cond=cond[i0:i1], cmask=cmask[i0:i1],
                uncond=unc_e, umask=unc_m,
                shift=float(flow_shift),
                device=device,
                **sub_kw,
            )
            imgs_all.extend(c3._pil_from_norm_latent(vae, z, mean_32, std_32, device))
        return imgs_all

    # Sheet R1: 4-Level Toggle across 4 domains
    vc, vm = c3._pack_val_text(val_data, vis_idxs, device)
    sc_q = _sc_enc("sec_quick", vis_idxs, 1)
    sc_m = _sc_enc("sec_medium", vis_idxs, 2)
    sc_d = _sc_enc("sec_deep", vis_idxs, 3)
    im_t = _samp(vc, vm, scene_tuple=None, seed=101)
    im_q = _samp(vc, vm, scene_tuple=sc_q, seed=101)
    im_m = _samp(vc, vm, scene_tuple=sc_m, seed=101)
    im_d = _samp(vc, vm, scene_tuple=sc_d, seed=101)
    im_3b = _samp(vc, vm, scene_tuple=sc_d, decomposition="3branch", text_scale=3.5, reason_scale=1.5, seed=101)
    r1_rows = [
        (f"{val_data['split_names'][vis_idxs[bi]][:20]}", [im_t[bi], im_q[bi], im_m[bi], im_d[bi], im_3b[bi]])
        for bi in range(len(vis_idxs))
    ]

    # Sheet R2: Continuous scene_scale & reasoning_strength dial
    vc0, vm0 = c3._pack_val_text(val_data, vis_idxs[:1], device)
    sc_d0 = _sc_enc("sec_deep", vis_idxs[:1], 3)
    r2_rows = [
        ("scene_scale", [_samp(vc0, vm0, scene_tuple=sc_d0, scene_scale=sv_x, seed=202)[0] for sv_x in (0.0, 0.25, 0.50, 0.75, 1.00, 1.25)]),
        ("strength_dial", [_samp(vc0, vm0, scene_tuple=_sc_enc("sec_deep", vis_idxs[:1], None, strength=st_v), scene_scale=1.0, seed=202)[0] for st_v in (0.0, 0.20, 0.40, 0.60, 0.80, 1.00)]),
    ]

    # Sheet R3: Counterfactuals & decoupled guidance
    sc_d_shuf = _sc_enc("sec_deep", vis_idxs[:1], 1)
    sc_dt0 = _sc_enc("sec_deep_trunc", vis_idxs[:1], 1)
    sc_q0 = _sc_enc("sec_quick", vis_idxs[:1], 1)
    r3_rows = [(
        f"v2-{stage}px",
        [
            _samp(vc0, vm0, scene_tuple=sc_d0, seed=303)[0],
            _samp(vc0, vm0, scene_tuple=sc_d_shuf, seed=303)[0],
            _samp(vc0, vm0, scene_tuple=sc_dt0, seed=303)[0],
            _samp(vc0, vm0, scene_tuple=sc_d0, decomposition="3branch", text_scale=3.5, reason_scale=1.5, seed=303)[0],
            _samp(vc0, vm0, scene_tuple=sc_d0, decomposition="4corner", text_scale=3.5, reason_scale=0.9, seed=303)[0],
            _samp(vc0, vm0, scene_tuple=sc_d0, low_scene_tuple=sc_q0, depth_contrast_scale=0.6, seed=303)[0],
        ],
    )]

    # Sheet R4: Uncond + Decoupled Negative Prompting (Bare / 3Br-Std / x0-APG at neg_scale=2.5)
    r4_rows = [
        ("Bare", _samp(r4_pc, r4_pm, seed=404)),
        ("3Br-Std Neg", _samp(r4_pc, r4_pm, neg_cond=r4_nc, neg_mask=r4_nm, neg_scale=2.5, guidance_mode="standard", seed=404)),
        ("x0-APG Neg", _samp(r4_pc, r4_pm, neg_cond=r4_nc, neg_mask=r4_nm, neg_scale=2.5, guidance_mode="apg", seed=404)),
    ]

    # Sheet R5: Pentachoron OPTICS Observed vs Absent/Inferred vs Muted
    optics_fid = FACET_TO_ID["optics"]
    muted_optics = torch.ones((5,), device=device, dtype=torch.float32)
    muted_optics[optics_fid] = 0.0
    vc2, vm2 = c3._pack_val_text(val_data, vis_idxs[:2], device)
    im_txt5 = _samp(vc2, vm2, scene_tuple=None, seed=505)
    im_mut5 = _samp(vc2, vm2, scene_tuple=_sc_enc("sec_deep_no_optics", vis_idxs[:2], 3, f_scales=muted_optics), seed=505)
    im_abs5 = _samp(vc2, vm2, scene_tuple=_sc_enc("sec_deep_no_optics", vis_idxs[:2], 3), seed=505)
    im_obs5 = _samp(vc2, vm2, scene_tuple=_sc_enc("sec_deep", vis_idxs[:2], 3), seed=505)
    r5_rows = [
        ("Sample 0", [im_txt5[0], im_mut5[0], im_abs5[0], im_obs5[0]]),
        ("Sample 1", [im_txt5[1], im_mut5[1], im_abs5[1], im_obs5[1]]),
    ]

    # Sheet S1: Zero-Shot 8-Domain Showcase (Seed A + Seed B + Multi-Aspect 16:9 & 9:16)
    s1_a = _samp(s1_pc, s1_pm, seed=606)
    s1_b = _samp(s1_pc, s1_pm, seed=707)
    s1_rows = [
        ("Domains 1-4 (A)", s1_a[:4]),
        ("Domains 1-4 (B)", s1_b[:4]),
        ("Domains 5-8 (A)", s1_a[4:8]),
        ("Domains 5-8 (B)", s1_b[4:8]),
    ]
    # Also render native multi-aspect 16:9 (wide) & 9:16 (tall) tiles for Pet Bus, Anime, Neon Cafe, Interior!
    wide_spec = STAGE_BUCKETS[stage][3]  # 16:9
    tall_spec = STAGE_BUCKETS[stage][4]  # 9:16
    ma_idxs = [0, 2, 5, 7]
    ma_pc, ma_pm = s1_pc[ma_idxs], s1_pm[ma_idxs]
    ma_wide = _samp(ma_pc, ma_pm, lat_h=wide_spec.lat_h, lat_w=wide_spec.lat_w, seed=808)
    ma_tall = _samp(ma_pc, ma_pm, lat_h=tall_spec.lat_h, lat_w=tall_spec.lat_w, seed=909)
    # Fit multi-aspect previews cleanly onto a side-by-side contact sheet
    def _compose_ma_sheet(w_imgs: List[Image.Image], t_imgs: List[Image.Image], titles: List[str]) -> Image.Image:
        pad = 12
        hdr = 44
        w0, h0 = w_imgs[0].size
        w1, h1 = t_imgs[0].size
        col_w = max(w0, w1)
        tot_w = pad + len(titles) * (col_w + pad)
        tot_h = hdr + h0 + pad + h1 + pad + 24
        cv = Image.new("RGB", (tot_w, tot_h), (14, 16, 20))
        dr = ImageDraw.Draw(cv)
        dr.text((12, 10), f"S2: Native Multi-Aspect Showcase ({wide_spec.name} 16:9 top | {tall_spec.name} 9:16 bottom)", fill=(240, 244, 252))
        for ci, ttl in enumerate(titles):
            x = pad + ci * (col_w + pad)
            dr.text((x + 4, 28), ttl, fill=(195, 215, 245))
            cv.paste(w_imgs[ci], (x + (col_w - w0) // 2, hdr))
            cv.paste(t_imgs[ci], (x + (col_w - w1) // 2, hdr + h0 + pad))
        return cv

    # Downscale sheet tiles to <=384px for 1024px so PNG contact sheets stay fast to transfer and crisp to inspect
    tile_cap = 384 if res_px >= 512 else res_px
    def _cap_rows(rows_in: List[Tuple[str, List[Image.Image]]]) -> List[Tuple[str, List[Image.Image]]]:
        out_r = []
        for lbl, ims in rows_in:
            out_r.append((lbl, [im.resize((tile_cap, tile_cap), Image.Resampling.LANCZOS) if im.size[0] > tile_cap else im for im in ims]))
        return out_r

    sheets = {
        f"sheet_R1_4level_toggle_{stage}px": c3._make_grid(_cap_rows(r1_rows), ["Text-Only (off)", "Quick (low)", "Medium (mid)", "Deep (high)", "Deep 3-Branch"], f"chicken-run-v2 Stage {stage}px — R1: 4-Level Reasoning Toggle"),
        f"sheet_R2_dose_and_strength_{stage}px": c3._make_grid(_cap_rows(r2_rows), ["0.00", "0.25/0.20", "0.50/0.40", "0.75/0.60", "1.00/0.80", "1.25/1.00"], f"chicken-run-v2 Stage {stage}px — R2: scene_scale & strength_dial"),
        f"sheet_R3_counterfactuals_{stage}px": c3._make_grid(_cap_rows(r3_rows), ["Deep (d=3)", "Shuffled (d=1)", "Trunc-Deep", "3-Branch", "4-Corner (0.9)", "Deep-Quick +0.6"], f"chicken-run-v2 Stage {stage}px — R3: Counterfactuals & Guidance"),
        f"sheet_R4_uncond_and_neg_{stage}px": c3._make_grid(_cap_rows(r4_rows), ["Fox (-anime)", "PetBus (-photo)", "Cafe (-mug/lap)", "LivingRm (-plant/rug)"], f"chicken-run-v2 Stage {stage}px — R4: Uncond & Decoupled Negative Prompting"),
        f"sheet_R5_optics_{stage}px": c3._make_grid(_cap_rows(r5_rows), ["Text Only", "OPTICS Muted", "OPTICS Absent/Inf", "OPTICS Observed"], f"chicken-run-v2 Stage {stage}px — R5: Pentachoron OPTICS"),
        f"sheet_S1_multidomain_text_{stage}px": c3._make_grid(_cap_rows(s1_rows), ["PetBus / 3D", "Fox / NeonSign", "Anime / Poster", "Cartoon / Interior"], f"chicken-run-v2 Stage {stage}px — S1: 8-Domain + Text Zero-Shot Showcase"),
        f"sheet_S2_multiaspect_{stage}px": _compose_ma_sheet(
            [im.resize((min(im.size[0], 480), int(round(im.size[1] * min(im.size[0], 480) / im.size[0]))), Image.Resampling.LANCZOS) for im in ma_wide],
            [im.resize((int(round(im.size[0] * min(im.size[1], 480) / im.size[1])), min(im.size[1], 480)), Image.Resampling.LANCZOS) for im in ma_tall],
            [SHOWCASE_S1_PROMPTS[i][0] for i in ma_idxs],
        ),
    }

    sheet_paths: Dict[str, str] = {}
    for sname, im in sheets.items():
        p = out_dir / f"{sname}.png"
        im.save(p)
        sheet_paths[sname] = str(p)
        print(f"  [SHEET] Saved {p.name}", flush=True)

    del dit, vae
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eval_out = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": stage,
        "ckpt_path": str(ckpt_path),
        "flow_shift": float(flow_shift),
        "quant": q_metrics,
        "paired_outcomes_path": str(paired_p),
        "sheet_paths": sheet_paths,
    }
    (out_dir / f"eval_metrics_stage_{stage}px.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    return eval_out


# --------------------------------------------------------------------------- Main Progressive Stage Trainer

def run_v2_stage(args: argparse.Namespace, rank: int, world: int, device: torch.device) -> int:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    stage = str(args.stage)
    sdef = V2_STAGE_DEFAULTS[stage]
    micro_batch = int(args.micro_batch or sdef["micro_batch"])
    grad_accum = int(args.grad_accum or sdef["grad_accum"])
    steps = int(args.steps or sdef["steps"])
    lr = float(args.lr or sdef["lr"])
    x0_w = float(args.x0_weight if args.x0_weight is not None else sdef["x0_w"])
    grad_w = float(args.grad_weight if args.grad_weight is not None else sdef["grad_w"])
    flow_shift = float(args.flow_shift if args.flow_shift is not None else sdef["shift"])
    save_every = int(args.save_every if args.save_every is not None else sdef["save_every"])
    grad_ckpt = bool(sdef["grad_ckpt"]) if args.grad_checkpointing is None else bool(args.grad_checkpointing)
    grad_ckpt_every = int(args.grad_ckpt_every or sdef["grad_ckpt_every"])
    patch_mask_ratio = float(sdef["patch_mask_ratio"]) if args.patch_mask_ratio is None else float(args.patch_mask_ratio)
    patch_mask_end_frac = float(args.patch_mask_end_frac if args.patch_mask_end_frac is not None else sdef["patch_mask_end_frac"])
    window_shards = int(args.window_shards or sdef["window_shards"])
    active_3d_prob = float(sdef["active_3d_prob"]) if args.active_3d_prob is None else float(args.active_3d_prob)
    w_3d = float(sdef["w_3d_override"]) if args.w_3d is None else float(args.w_3d)

    cache_root = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = (os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()

    st_j = json.loads(Path(args.latent_stats_json).read_text(encoding="utf-8"))
    mean_32 = torch.tensor(st_j["mean_32"], dtype=torch.float32)
    std_32 = torch.tensor(st_j["std_32"], dtype=torch.float32)
    stage_tag = str(args.run_tag).strip() if getattr(args, "run_tag", "") else f"stage_{stage}px"
    split_weight_mults = parse_split_weight_mults(getattr(args, "split_weight_mults", ""))
    modality_mix = build_v2_modality_mix(
        p_text_only=getattr(args, "p_text_only", None),
        p_scene_only=getattr(args, "p_scene_only", None),
    )
    final_g8 = out_dir / f"chicken_run_v2_{args.arch}_{stage_tag}_phema_g8.safetensors"
    final_g16 = out_dir / f"chicken_run_v2_{args.arch}_{stage_tag}_phema_g16.safetensors"

    if args.mode in ("all", "train"):
        dit = td.build_chicken_run_dit(args.arch, flow_shift=flow_shift, fast_sdpa=True, device=device)
        dit.scene_encoder.enable_reasoning_strength()
        dit.scene_encoder.to(device)

        if args.resume_ckpt:
            if rank == 0:
                print(f"[RESUME] Loading weights from {args.resume_ckpt}", flush=True)
            td.load_resume_weights(dit, args.resume_ckpt, hf_token=hf_tok or None)

        for p in dit.parameters():
            p.requires_grad_(True)
        if dist.is_initialized():
            for p in dit.parameters():
                dist.broadcast(p.data, src=0)
            dist.barrier()

        groups, grp_info = build_v2_param_groups(
            dit,
            lr=lr,
            muon_lr_ratio=float(args.muon_lr_ratio),
            toggle_lr_mult=float(args.toggle_lr_mult),
            weight_decay=float(args.weight_decay),
        )
        all_params = list(dit.parameters())
        grad_sync: Any = (
            td.AsyncBucketedGradSync(all_params, dit.blocks, device=device, sync_dtype="fp32", blocks_per_bucket=4)
            if str(args.grad_sync_mode) == "overlap"
            else td.FlatFp32GradSync(all_params, device=device, sync_dtype="fp32")
        )
        opt = ab.DifferentialMuonAdamOptimizer(groups)
        phema = PostHocEMA(dit, gammas=(8.0, 16.0)) if (rank == 0 and not args.no_phema) else None

        store = CoreV2WindowedStore(
            cache_root,
            stage=stage,
            rank=rank,
            world_size=world,
            seed=int(args.seed),
            window_shards=window_shards,
            rotate_count=int(args.rotate_count),
            modality_mix=modality_mix,
            active_3d_prob=active_3d_prob,
            async_rotate=True,
            split_weight_mults=split_weight_mults,
        )

        eff_batch = micro_batch * grad_accum * world
        if rank == 0:
            print(
                f"\n=== CHICKEN-RUN-V2 ({args.arch.upper()} | {stage_tag.upper()} | {world} GPUs | FRESH AUDITED LINEAGE) ===\n"
                f"  hf_repo={args.hf_upload_repo} (private staging) | resume_ckpt={args.resume_ckpt or 'FRESH_RANDOM_INIT'}\n"
                f"  params={sum(p.numel() for p in all_params):,} | toggle_lr_mult={args.toggle_lr_mult}x | w_3d={w_3d}\n"
                f"  micro_batch={micro_batch} x grad_accum={grad_accum} x world={world} -> B_eff={eff_batch}\n"
                f"  steps={steps:,} ({steps * eff_batch:,} views) | lr={lr:.1e} (muon {lr*args.muon_lr_ratio:.1e}) | shift={flow_shift} | x0_w={x0_w} grad_w={grad_w}\n"
                f"  grad_ckpt={grad_ckpt} (every={grad_ckpt_every}) | compile={bool(args.compile)} | patch_mask={patch_mask_ratio:.2f} (end={patch_mask_end_frac:.2f})\n"
                f"  modality_mix=uncond:{modality_mix.p_uncond:.2f}/text:{modality_mix.p_text_only:.2f}/scene:{modality_mix.p_scene_only:.2f}/dual:{modality_mix.p_dual:.2f}\n"
                f"  split_weight_mults={split_weight_mults or 'default_v2'}\n"
                f"  cont_scene_scale_prob={args.continuous_scene_scale_prob:.2f} | window_shards={store.window_shards}/{len(store.all_shard_ids)}\n"
                f"  buckets_probs={dict(zip(store.bucket_names, [round(x, 4) for x in store.bucket_probs]))}\n"
                f"  active_window_counts={store.active_bucket_counts()}",
                flush=True,
            )

        dit.train()
        dit.set_gradient_checkpointing(grad_ckpt, every=max(1, grad_ckpt_every))
        if bool(args.compile):
            n_cmp = td.compile_dit_modules(dit, dynamic=True, mode="default")
            if rank == 0:
                print(f"  [COMPILE] Compiled {n_cmp} DiT submodules (dynamic=True)", flush=True)

        # Deterministic rank-synchronized multi-aspect bucket schedule (exact full-corpus sample_weight_v2 proportions!)
        bucket_plan: List[str] = []
        for st_i in range(steps):
            for ga_i in range(grad_accum):
                rng_b = random.Random(int(args.seed) * 131 + st_i * 17 + ga_i)
                bucket_plan.append(rng_b.choices(store.bucket_names, weights=store.bucket_probs, k=1)[0])

        rng_local = random.Random(int(args.seed) + rank * 10007)
        rng_prefetch = random.Random(int(args.seed) + rank * 10007 + 555)
        g_t = torch.Generator(device=device).manual_seed(int(args.seed) + rank * 31337 + 19)
        use_ac = (device.type == "cuda")
        cont_sc_prob = float(args.continuous_scene_scale_prob)
        rotate_every = int(args.rotate_every)

        prefetcher = _V2MicrobatchPrefetcher(
            store, bucket_plan, micro_batch, rng_prefetch, device, enabled=(not args.no_prefetch), lookahead=2
        )

        hist_vel, hist_grad, hist_l3d = [], [], []
        non_finite_skips = 0
        rotations_completed = 0
        t0 = time.monotonic()

        try:
            for step in range(steps):
                # Trigger async background shard rotation cleanly on cadence and swap when ready
                if rotate_every > 0 and step > 0 and (step % rotate_every == 0):
                    store.start_async_rotation()
                swapped = store.finish_rotation_if_ready(wait=False)
                if swapped > 0:
                    rotations_completed += 1

                lr_mult = ab._cosine_lr_scale(step, steps, warmup_steps=int(args.warmup_steps), min_ratio=0.10)
                opt.set_lr_scale(lr_mult)
                opt.zero_grad(set_to_none=True)

                acc_vel = torch.zeros((), device=device, dtype=torch.float32)
                acc_grad = torch.zeros((), device=device, dtype=torch.float32)
                acc_l3d = torch.zeros((), device=device, dtype=torch.float32)
                step_finite = torch.ones((), device=device, dtype=torch.float32)
                last_bkt = ""

                for ga in range(grad_accum):
                    bkt_name, batch = prefetcher.next_batch()
                    last_bkt = bkt_name
                    x0 = batch["x0"]
                    u_t = torch.sigmoid(torch.randn((micro_batch,), generator=g_t, device=device, dtype=torch.float32)).clamp(0.015, 0.985)
                    t = (flow_shift * u_t) / (1.0 + (flow_shift - 1.0) * u_t)
                    eps = torch.randn(x0.shape, generator=g_t, device=device, dtype=torch.float32)
                    xt = (1.0 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
                    v_tgt = eps - x0
                    x_tok, gh, gw = _patchify_4d(xt, 2)
                    v_tgt_tok, _, _ = _patchify_4d(v_tgt, 2)

                    # Rank-synchronized spatial patch masking (first 70% of 1024px -> 0% final 30% polish!)
                    token_indices: Optional[torch.Tensor] = None
                    if td.should_apply_patch_mask(step, steps, patch_mask_ratio, patch_mask_end_frac):
                        rng_m = random.Random(int(args.seed) * 997 + step * 31 + ga)
                        if rng_m.random() >= 0.30:
                            full_n = int(gh * gw)
                            n_keep = max(16, (int(round(full_n * (1.0 - patch_mask_ratio))) // 16) * 16)
                            if n_keep < full_n:
                                token_indices = torch.randperm(full_n, generator=g_t, device=device)[:n_keep].sort().values
                                x_tok = x_tok[:, token_indices]
                                v_tgt_tok = v_tgt_tok[:, token_indices]

                    # Continuous scene_scale augmentation on 10% of microbatches (preserving 90% exact 1.0 + exact 0.0!)
                    sc_scale = float(rng_local.uniform(0.25, 0.85)) if (cont_sc_prob > 0.0 and rng_local.random() < cont_sc_prob) else 1.0

                    v_mask = batch["valid_3d_spine"]
                    has_any_valid_3d = bool(v_mask.any().item())
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
                        sc_enc = dit.scene_encoder(
                            batch["sec_embs"],
                            batch["sec_roles"],
                            batch["sec_facets"],
                            batch["sec_provs"],
                            batch["sec_valid"],
                            reasoning_level=batch["reasoning_level"],
                            facet_only_mask=batch["facet_only"],
                        )
                        v_pred_tok, pred_3d, _ = dit.forward_with_imprint3d(
                            x_tok, t, gh, gw,
                            cond=batch["cond"],
                            cond_valid_mask=batch["cmask"],
                            scene_cond=sc_enc.scene_tokens,
                            scene_valid_mask=sc_enc.scene_mask,
                            scene_global=sc_enc.scene_global,
                            scene_scale=sc_scale,
                            imprint3d_undertone=batch["u_in"],
                            imprint3d_looseness=batch["loose"],
                            imprint3d_active_mask=batch["active"],
                            imprint3d_token_cluster_map=batch["cm_in"],
                            scene_blob_coop_scale=1.0,
                            return_imprint3d_pred=((token_indices is None) and has_any_valid_3d),
                            return_imprint3d_writes=False,
                            token_indices=token_indices,
                        )

                    l_flow, l_vel, l_grad = td.compute_weighted_highres_flow_loss(
                        v_pred_tok, v_tgt_tok, t, gh, gw,
                        spatial_weight=None, channels=32, patch_size=2,
                        x0_weight=x0_w, grad_weight=grad_w,
                    )
                    if pred_3d is not None and has_any_valid_3d:
                        if bool(v_mask.all().item()):
                            l3_val = compute_subpredictor_3d_loss(pred_3d, batch["u_gt"])["loss_3d"]
                        else:
                            l3_val = compute_subpredictor_3d_loss(
                                {k: v[v_mask] for k, v in pred_3d.items()}, batch["u_gt"][v_mask]
                            )["loss_3d"]
                        loss_micro = (l_flow + w_3d * l3_val) / float(grad_accum)
                    else:
                        l3_val = l_vel.new_zeros(())
                        loss_micro = l_flow / float(grad_accum)

                    step_finite = step_finite * torch.isfinite(loss_micro).float()
                    if ga == grad_accum - 1 and isinstance(grad_sync, td.AsyncBucketedGradSync):
                        grad_sync.prepare_final_backward()
                    loss_micro.backward()

                    acc_vel = acc_vel + l_vel.detach() / float(grad_accum)
                    acc_grad = acc_grad + l_grad.detach() / float(grad_accum)
                    acc_l3d = acc_l3d + l3_val.detach() / float(grad_accum)

                grad_sync.sync()
                gnorm_t = torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)

                # Synchronize finiteness across ALL ranks BEFORE opt.step() so pHEMA/weights can NEVER be poisoned!
                fin_local = (step_finite.item() > 0.5) and math.isfinite(float(gnorm_t.item()))
                if dist.is_initialized():
                    ft = torch.tensor([1 if fin_local else 0], device=device, dtype=torch.int32)
                    dist.all_reduce(ft, op=dist.ReduceOp.MIN)
                    fin_all = int(ft.item()) == 1
                else:
                    fin_all = fin_local

                if not fin_all:
                    non_finite_skips += 1
                    opt.zero_grad(set_to_none=True)
                    if rank == 0:
                        print(f"  [WARN] Non-finite step={step} skipped safely (skips={non_finite_skips})", flush=True)
                    if non_finite_skips > 20:
                        raise RuntimeError(f"Aborted: exceeded 20 non-finite steps at step={step}")
                    continue

                opt.step()
                if phema is not None:
                    phema.update(dit)

                s_vel, s_grad, s_l3d, gnorm = float(acc_vel.item()), float(acc_grad.item()), float(acc_l3d.item()), float(gnorm_t.item())
                hist_vel.append(s_vel)
                hist_grad.append(s_grad)
                hist_l3d.append(s_l3d)

                if rank == 0 and ((step + 1) % int(args.log_every) == 0 or (step + 1) == steps or step == 0):
                    el = max(time.monotonic() - t0, 1e-3)
                    sps = (step + 1) / el
                    vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
                    eta_m = ((steps - (step + 1)) / max(sps, 1e-6)) / 60.0
                    print(
                        f"  [v2-{stage}px | step {step+1:5d}/{steps} | {last_bkt:9s}] "
                        f"vel={np.mean(hist_vel[-40:]):.4f} grad={np.mean(hist_grad[-40:]):.4f} "
                        f"l3d={np.mean(hist_l3d[-40:]):.4f} | gn={gnorm:.2f} lr={lr_mult:.3f} | "
                        f"{1.0/max(sps,1e-6):.3f}s/st VRAM={vram_gb:.1f}GB rot={rotations_completed} ETA={eta_m:.1f}m",
                        flush=True,
                    )

                if save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < steps:
                    if rank == 0:
                        ckpt_mid = out_dir / f"{stage_tag}_step{step+1:06d}_phema_g8.safetensors"
                        save_v2_checkpoint(
                            dit, phema, ckpt_mid, gamma=8.0,
                            metadata={"codename": "chicken-run-v2", "stage": stage, "step": str(step + 1), "arch": args.arch},
                        )
                        print(f"  [CKPT] Saved {ckpt_mid.name} ({ckpt_mid.stat().st_size/1e9:.2f} GB)", flush=True)
                        if hf_tok and args.upload_hf:
                            try:
                                from huggingface_hub import HfApi
                                api = HfApi(token=hf_tok)
                                api.create_repo(args.hf_upload_repo, repo_type="model", private=False, exist_ok=True)
                                api.upload_file(
                                    path_or_fileobj=str(ckpt_mid),
                                    path_in_repo=f"stages/{stage_tag}/{ckpt_mid.name}",
                                    repo_id=args.hf_upload_repo,
                                    repo_type="model",
                                )
                            except Exception as exc:
                                print(f"  [CKPT WARN] HF upload failed (non-fatal): {exc}", flush=True)
                    if dist.is_initialized():
                        dist.barrier()
        finally:
            prefetcher.close()
            store.close()

        overlap_hits = int(getattr(grad_sync, "overlap_hits", 0))
        fallback_hits = int(getattr(grad_sync, "fallback_hits", 0))
        if hasattr(grad_sync, "close"):
            grad_sync.close()

        dit.set_gradient_checkpointing(False, every=1)
        wall_s = time.monotonic() - t0
        if rank == 0:
            save_v2_checkpoint(
                dit, phema, final_g8, gamma=8.0,
                metadata={"codename": "chicken-run-v2", "stage": stage, "step": str(steps), "gamma": "8.0", "arch": args.arch},
            )
            save_v2_checkpoint(
                dit, phema, final_g16, gamma=16.0,
                metadata={"codename": "chicken-run-v2", "stage": stage, "step": str(steps), "gamma": "16.0", "arch": args.arch},
            )
            train_rec = {
                "codename": "chicken-run-v2",
                "run_tag": stage_tag,
                "lineage": "fresh_audited_core_v2_417k_32splits_from_step0",
                "arch": args.arch,
                "stage": stage,
                "resume_ckpt": args.resume_ckpt or None,
                "steps": int(steps),
                "world_size": int(world),
                "micro_batch": int(micro_batch),
                "grad_accum": int(grad_accum),
                "effective_batch": int(eff_batch),
                "total_views": int(steps * eff_batch),
                "lr": float(lr),
                "muon_lr_ratio": float(args.muon_lr_ratio),
                "toggle_lr_mult": float(args.toggle_lr_mult),
                "x0_weight": float(x0_w),
                "grad_weight": float(grad_w),
                "grad_ckpt_every": int(grad_ckpt_every),
                "flow_shift": float(flow_shift),
                "w_3d": float(w_3d),
                "active_3d_prob": float(active_3d_prob),
                "continuous_scene_scale_prob": float(cont_sc_prob),
                "patch_mask_ratio": float(patch_mask_ratio),
                "patch_mask_end_frac": float(patch_mask_end_frac),
                "modality_mix": {
                    "p_uncond": float(modality_mix.p_uncond),
                    "p_text_only": float(modality_mix.p_text_only),
                    "p_scene_only": float(modality_mix.p_scene_only),
                    "p_dual": float(modality_mix.p_dual),
                },
                "split_weight_mults": split_weight_mults,
                "grad_sync_overlap_hits": overlap_hits,
                "grad_sync_fallback_hits": fallback_hits,
                "non_finite_skips": non_finite_skips,
                "window_rotations": rotations_completed,
                "wall_sec": round(wall_s, 1),
                "sec_per_step": round(wall_s / max(1, steps), 4),
                "vel_start": round(float(np.mean(hist_vel[:16])), 5) if hist_vel else None,
                "vel_end": round(float(np.mean(hist_vel[-40:])), 5) if hist_vel else None,
                "grad_end": round(float(np.mean(hist_grad[-40:])), 5) if hist_grad else None,
                "l3d_end": round(float(np.mean(hist_l3d[-40:])), 5) if hist_l3d else None,
                "max_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / 1e9), 2) if device.type == "cuda" else 0.0,
                "final_g8_ckpt": str(final_g8),
                "final_g16_ckpt": str(final_g16),
            }
            (out_dir / f"train_receipt_stage_{stage}px.json").write_text(json.dumps(train_rec, indent=2), encoding="utf-8")
            print(f"[STAGE {stage}px TRAIN DONE] Saved {final_g8.name} + {final_g16.name} in {wall_s/60.0:.2f}m ({wall_s/max(1,steps):.3f}s/st)", flush=True)

        del dit, opt, phema
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()

    # End-of-stage automated quantitative + visual quality gate (Rank 0)
    if args.mode in ("all", "eval") and rank == 0:
        eval_ckpt = Path(args.eval_ckpt) if args.eval_ckpt else final_g8
        eval_rec = evaluate_v2_stage_gate(
            ckpt_path=eval_ckpt,
            cache_root=cache_root,
            mean_32=mean_32,
            std_32=std_32,
            stage=stage,
            flow_shift=flow_shift,
            out_dir=out_dir,
            device=device,
            arch=args.arch,
            hf_token=hf_tok,
        )
        g0 = eval_rec["quant"]["matched_geometry_3d_off"]
        print(
            f"[STAGE {stage}px EVAL GATE] mono={g0['descriptive_monotonic_mse_order']} | "
            f"U={g0['mean_mse'].get('uncond')} T={g0['mean_mse'].get('text_only')} "
            f"Q={g0['mean_mse'].get('quick')} M={g0['mean_mse'].get('medium')} D={g0['mean_mse'].get('deep')} | "
            f"blind3d_r={eval_rec['quant']['cf5_blind_3d_spine_zero_regression']['blind_3d_spine_r_detrend_mean']}",
            flush=True,
        )

        if hf_tok and args.upload_hf:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_tok)
            api.create_repo(args.hf_upload_repo, repo_type="model", private=False, exist_ok=True)
            uploads = [
                out_dir / f"train_receipt_stage_{stage}px.json",
                out_dir / f"eval_metrics_stage_{stage}px.json",
                Path(eval_rec["paired_outcomes_path"]),
                final_g8,
                final_g16,
                *[Path(p) for p in eval_rec["sheet_paths"].values()],
            ]
            for lp in uploads:
                if lp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(lp),
                        path_in_repo=f"stages/{stage_tag}/{lp.name}",
                        repo_id=args.hf_upload_repo,
                        repo_type="model",
                    )
            print(f"[HF] Uploaded stage {stage}px checkpoints, receipts, and 7 sheets -> {args.hf_upload_repo}/stages/{stage_tag}/", flush=True)

            if args.export_automodel:
                dit_exp = td.build_chicken_run_dit(args.arch, flow_shift=flow_shift, fast_sdpa=True, device=device)
                dit_exp.scene_encoder.enable_reasoning_strength()
                dit_exp.scene_encoder.to(device)
                td.load_resume_weights(dit_exp, str(eval_ckpt), hf_token=hf_tok or None)
                sq_spec = STAGE_BUCKETS[stage][0]
                exp_dir = out_dir / f"hf_export_{stage_tag}"
                idx_j = json.loads((cache_root / "cache_index.json").read_text(encoding="utf-8"))
                export_hf_automodel(
                    dit_exp,
                    out_dir=exp_dir,
                    grid_size=sq_spec.gh,
                    patch_side=2,
                    repo_id=args.hf_upload_repo,
                    vae_id="black-forest-labs/FLUX.2-klein-4B",
                    text_encoder_id="Qwen/Qwen3.5-2B",
                    lora_adapter_id="AbstractPhil/qwen3.5-2b-think-symbolic-image",
                    latent_channels=32,
                    latent_patch_size=2,
                    latent_mean=_expand_32_to_128(mean_32).tolist(),
                    latent_std=_expand_32_to_128(std_32).tolist(),
                    track_name=f"chicken-run-v2-{args.arch}-{stage_tag}",
                    image_files=[eval_rec["sheet_paths"][k] for k in sorted(eval_rec["sheet_paths"]) if Path(eval_rec["sheet_paths"][k]).is_file()],
                    license_id="apache-2.0",
                    license_name=None,
                    license_note="Fresh clean-room Core v2 417k corpus (32 splits from AbstractPhil/lucia-diffusion-train-set + AbstractPhil/synth-image; zero chicken-run v1 NC parent weights).",
                    datasets=sorted(idx_j["split_train_counts"].keys()),
                    receipt=eval_rec,
                )
                upload_hf_automodel(exp_dir, repo_id=args.hf_upload_repo, token=hf_tok, private=False)
                print(f"[HF] Exported public AutoModel -> https://huggingface.co/{args.hf_upload_repo}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["256", "512", "1024"])
    ap.add_argument("--mode", default="all", choices=["all", "train", "eval"])
    ap.add_argument("--arch", default="706m", choices=["290m", "468m", "706m", "1b"])
    ap.add_argument("--cache-dir", default="/workspace/caches/core_v2_unified")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--latent-stats-json", default="/workspace/caches/latent_stats_apache.json")
    ap.add_argument("--resume-ckpt", default="", help="Optional Stage N-1 checkpoint (empty for fresh Stage 1 random init)")
    ap.add_argument("--eval-ckpt", default="")
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--muon-lr-ratio", type=float, default=3.0)
    ap.add_argument("--toggle-lr-mult", type=float, default=3.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--x0-weight", type=float, default=None)
    ap.add_argument("--grad-weight", type=float, default=None)
    ap.add_argument("--flow-shift", type=float, default=None)
    ap.add_argument("--w-3d", type=float, default=None)
    ap.add_argument("--active-3d-prob", type=float, default=None)
    ap.add_argument("--continuous-scene-scale-prob", type=float, default=0.10)
    ap.add_argument("--p-text-only", type=float, default=None)
    ap.add_argument("--p-scene-only", type=float, default=None)
    ap.add_argument("--split-weight-mults", default="")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--patch-mask-ratio", type=float, default=None)
    ap.add_argument("--patch-mask-end-frac", type=float, default=None)
    ap.add_argument("--grad-checkpointing", dest="grad_checkpointing", action="store_true", default=None)
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--grad-ckpt-every", type=int, default=0)
    ap.add_argument("--grad-sync-mode", default="overlap", choices=["overlap", "flat"])
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--no-phema", action="store_true", default=False)
    ap.add_argument("--no-prefetch", action="store_true", default=False)
    ap.add_argument("--window-shards", type=int, default=0)
    ap.add_argument("--rotate-every", type=int, default=120)
    ap.add_argument("--rotate-count", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--hf-upload-repo", default=DEFAULT_V2_HF_REPO)
    ap.add_argument("--upload-hf", action="store_true", default=True)
    ap.add_argument("--no-upload-hf", dest="upload_hf", action="store_false")
    ap.add_argument("--export-automodel", action="store_true", default=False)
    args = ap.parse_args()
    if not args.out_dir:
        args.out_dir = f"/workspace/runs/chicken_run_v2_stage_{args.stage}px"
    return args


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    rank, world, _, device = td.init_dist_if_launched()
    return run_v2_stage(args, rank, world, device)


if __name__ == "__main__":
    raise SystemExit(main())
