"""
All-Layer Unpooled Tri-Stream Scene Cross-Attention & Seeded FP32 DiT LoRA
==========================================================================

Combines two clean, non-destructive mechanisms on top of any frozen pretrained `UnifiedFlowDiT`:

  1. **All-Layer Unpooled Tri-Stream Scene Cross-Attention (`layers 0..L-1`)**:
     - Keeps full unpooled per-token hidden states from `Lucia 2B` (`2048`-d) alongside per-token
       `role_id` (24 Lucia roles) and `facet_id` (5 Pentachoron facets) — zero sentence averaging.
     - Connects Plain English + Combined Tags + Unpooled Scene Tokens through a 3-layer
       bidirectional `TriStreamSceneConnector` (`d_model=768`).
     - Attaches zero-born, `bias=False` `AllLayerSceneCrossAttention` onto EVERY DiT block (`0..15`),
       eliminating constant-bias collapse and reaching both early layout and late detail layers.
     - Trains under MORE / LESS information-asymmetry dropout (`Tags Only`, `1-2 Facets`,
       `Plain English`, `Scene Only`, `Plain + Tags + Scene`).

  2. **Optional Seeded FP32 DiT LoRA (`DiTLoRALinear`)**:
     - Wraps targeted `FlowDiTBlock` linear projections (`qkv`, `proj`, `w1`, `w2`, optional `find_attn`)
       with strictly seeded `lora_A` init, zero-born `lora_B`, `fp32` master parameters (eliminating
       `bf16` sub-ULP freezing), bit-exact `lora_scale=0.0` toggle, and WiSE-FT scale sweeps.
     - Frozen trunk parameters are never mutated and verified via `trunk_fingerprint()` (`blake2b`).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from geofractal.model.unified_flow_dit.lucia_scene import (
    LUCIA_FACETS,
    LUCIA_ROLES,
    LuciaSceneDocument,
    render_with_section_spans,
)
from geofractal.model.unified_flow_dit.rotary_find import RMSNorm, fp32_guard

# Stream identity IDs inside TriStreamSceneConnector
STREAM_PLAIN_EN = 0
STREAM_TAGS = 1
STREAM_SCENE = 2
ALL_STREAM_IDS: Tuple[int, int, int] = (STREAM_PLAIN_EN, STREAM_TAGS, STREAM_SCENE)

# Default FlowDiTBlock linear targets when DiT LoRA is enabled
DEFAULT_DIT_LORA_TARGETS: Tuple[str, ...] = ("qkv", "proj", "w1", "w2")


class DiTLoRALinear(nn.Module):
    """Non-destructive, seeded FP32 LoRA wrapper around a frozen `nn.Linear` layer.

    Guarantees:
      - `base` stays frozen and unmodified (original weight tensor preserved for trunk fingerprinting).
      - `lora_A` (kaiming uniform) and `lora_B` (zeros) live in `torch.float32` so small gradients
        never stall under `bf16` ULP rounding; forward casts cleanly to `x.dtype`.
      - `scale == 0.0` (or untrained `lora_B == 0`) returns the exact `base(x)` output bit-for-bit.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 32,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ):
        super().__init__()
        if int(rank) <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.rank)
        self.scale: float = 1.0
        self.dropout_p = float(dropout)

        dev = base.weight.device
        # Strictly fp32 master weights on trainable LoRA leaves
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=torch.float32))
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            if generator is not None:
                a_cpu = torch.empty((self.rank, self.in_features), dtype=torch.float32).uniform_(-bound, bound, generator=generator)
                self.lora_A.copy_(a_cpu.to(dev))
            else:
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    @property
    def weight(self) -> torch.Tensor:
        """Expose base weight for compatibility with callers inspecting `.weight`."""
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        eff = float(self.scale)
        if eff == 0.0:
            return out
        x_in = F.dropout(x, p=self.dropout_p, training=self.training) if self.dropout_p > 0.0 else x
        delta = F.linear(F.linear(x_in.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (eff * self.scaling) * delta.to(out.dtype)


def trunk_fingerprint(base_dit: nn.Module) -> str:
    """Compute a deterministic `blake2b` fingerprint over every non-LoRA parameter in `base_dit`."""
    items: List[Tuple[str, torch.Tensor]] = []
    for name, p in base_dit.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            continue
        canon_name = name.replace(".base.", ".")
        items.append((canon_name, p))
    items.sort(key=lambda kv: kv[0])
    h = hashlib.blake2b(digest_size=16)
    for canon_name, p in items:
        h.update(canon_name.encode("utf-8"))
        arr = p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h.update(arr)
    return h.hexdigest()


@dataclass
class TriStreamBatch:
    """Unpooled token-level tri-stream conditioning batch (all states from Lucia 2B, `D=2048`)."""

    plain_h: torch.Tensor          # [B, L_en, D_cond]
    plain_m: torch.Tensor          # [B, L_en] bool
    tags_h: torch.Tensor           # [B, L_tag, D_cond]
    tags_m: torch.Tensor           # [B, L_tag] bool
    scene_h: torch.Tensor          # [B, L_sc, D_cond] (unpooled token sequence!)
    scene_m: torch.Tensor          # [B, L_sc] bool
    scene_role_ids: torch.Tensor   # [B, L_sc] long in [0, len(LUCIA_ROLES))
    scene_facet_ids: torch.Tensor  # [B, L_sc] long in [0, len(LUCIA_FACETS))

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> "TriStreamBatch":
        dt = dtype or self.plain_h.dtype
        return TriStreamBatch(
            plain_h=self.plain_h.to(device=device, dtype=dt, non_blocking=True),
            plain_m=self.plain_m.to(device=device, dtype=torch.bool, non_blocking=True),
            tags_h=self.tags_h.to(device=device, dtype=dt, non_blocking=True),
            tags_m=self.tags_m.to(device=device, dtype=torch.bool, non_blocking=True),
            scene_h=self.scene_h.to(device=device, dtype=dt, non_blocking=True),
            scene_m=self.scene_m.to(device=device, dtype=torch.bool, non_blocking=True),
            scene_role_ids=self.scene_role_ids.to(device=device, dtype=torch.long, non_blocking=True),
            scene_facet_ids=self.scene_facet_ids.to(device=device, dtype=torch.long, non_blocking=True),
        )


@torch.no_grad()
def extract_unpooled_scene_token_spans(
    lm: nn.Module,
    tokenizer: Any,
    docs: Sequence[LuciaSceneDocument],
    *,
    device: torch.device,
    max_scene_tokens: int = 160,
    max_doc_tokens: int = 448,
    exclude_wordings: Sequence[str] = ("caption", "tags", "prompt", "critique"),
    include_unknown: bool = False,
    batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Single-pass extraction of UNPOOLED per-token Lucia hidden states + per-token role & facet IDs."""
    N = len(docs)
    rendered: List[str] = []
    span_lists: List[List[Tuple[Any, int, int]]] = []
    for doc in docs:
        txt, sp = render_with_section_spans(
            doc, include_unknown=include_unknown, exclude_wordings=exclude_wordings
        )
        rendered.append(txt if txt.strip() else "see: empty scene")
        span_lists.append(sp)

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    out_h: Optional[torch.Tensor] = None
    out_m = torch.zeros((N, max_scene_tokens), dtype=torch.bool)
    out_roles = torch.zeros((N, max_scene_tokens), dtype=torch.long)
    out_facets = torch.zeros((N, max_scene_tokens), dtype=torch.long)

    try:
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            tok = tokenizer(
                rendered[s0:s1],
                padding=True,
                truncation=True,
                max_length=max_doc_tokens,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = tok.pop("offset_mapping")
            ids = tok["input_ids"].to(device)
            am = tok["attention_mask"].to(device)
            out = lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-2].float().cpu()
            if out_h is None:
                out_h = torch.zeros((N, max_scene_tokens, int(h.shape[-1])), dtype=torch.bfloat16)
            am_cpu = am.bool().cpu()

            for bi in range(s1 - s0):
                gi = s0 + bi
                offs = offsets[bi].tolist()
                valid_len = int(am_cpu[bi].sum().item())
                cursor = 0
                for sec, c_start, c_end in span_lists[gi]:
                    if sec.provenance == "unknown" and not include_unknown:
                        continue
                    for ti in range(valid_len):
                        if cursor >= max_scene_tokens:
                            break
                        if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c_start) and (offs[ti][0] < c_end):
                            out_h[gi, cursor] = h[bi, ti].to(torch.bfloat16)
                            out_m[gi, cursor] = True
                            out_roles[gi, cursor] = int(sec.role_id)
                            out_facets[gi, cursor] = int(sec.facet_id)
                            cursor += 1
                    if cursor >= max_scene_tokens:
                        break
    finally:
        tokenizer.padding_side = orig_side

    if out_h is None:
        out_h = torch.zeros((N, max_scene_tokens, 2048), dtype=torch.bfloat16)
    return {
        "scene_h": out_h,
        "scene_m": out_m,
        "scene_role_ids": out_roles,
        "scene_facet_ids": out_facets,
    }


def sample_more_or_less_conditioning_masks(
    batch: TriStreamBatch,
    generator: Optional[torch.Generator] = None,
    *,
    p_null: float = 0.10,
    p_less: float = 0.20,
    p_plain_only: float = 0.20,
    p_scene_only: float = 0.25,
) -> Tuple[TriStreamBatch, torch.Tensor]:
    """Apply MORE / LESS information-asymmetry stream & facet dropout per sample in a batch.

    Regimes:
      - `null` (10%): ALL 3 streams dropped (unconditional CFG branch).
      - `less` (20%): 50% Tags ONLY; 50% 1-2 random Pentachoron facets ONLY.
      - `plain_only` (20%): Plain English ONLY.
      - `scene_only` (25%): Plain English DROPPED; full unpooled Scene tokens active (+ 50% Tags).
      - `more` (25%): Plain English + Tags + Scene ALL connected together (mild 15% per-facet drop).

    Returns `(masked_batch, drop_primary_flag)` where `drop_primary_flag` (`[B]` bool) tells the
    trainer to swap the frozen base DiT's primary `cond` stream to the null prompt whenever plain
    English is masked out.
    """
    B = int(batch.plain_m.shape[0])
    dev = batch.plain_m.device
    u = torch.rand((B,), generator=generator).to(dev)

    t_null = p_null
    t_less = t_null + p_less
    t_plain = t_less + p_plain_only
    t_scene = t_plain + p_scene_only

    is_null = u < t_null
    is_less = (u >= t_null) & (u < t_less)
    is_plain = (u >= t_less) & (u < t_plain)
    is_scene = (u >= t_plain) & (u < t_scene)
    is_more = u >= t_scene

    less_tags_only = is_less & (torch.rand((B,), generator=generator).to(dev) < 0.50)
    less_facet_sub = is_less & (~less_tags_only)
    scene_with_tags = is_scene & (torch.rand((B,), generator=generator).to(dev) < 0.50)

    keep_plain = is_plain | is_more
    keep_tags = less_tags_only | scene_with_tags | is_more
    keep_scene = less_facet_sub | is_scene | is_more

    plain_m = batch.plain_m & keep_plain[:, None]
    tags_m = batch.tags_m & keep_tags[:, None]
    scene_m = batch.scene_m & keep_scene[:, None]

    n_facets = len(LUCIA_FACETS)
    facet_keep = torch.ones((B, n_facets), dtype=torch.bool, device=dev)
    if bool(less_facet_sub.any()):
        f_rand = torch.rand((B, n_facets), generator=generator).to(dev)
        sub_mask = f_rand < 0.35
        top1 = f_rand.argmin(dim=-1)
        sub_mask[torch.arange(B, device=dev), top1] = True
        facet_keep = torch.where(less_facet_sub[:, None], sub_mask, facet_keep)
    if bool(is_more.any()):
        m_rand = torch.rand((B, n_facets), generator=generator).to(dev)
        more_mask = m_rand > 0.15
        top1_m = m_rand.argmax(dim=-1)
        more_mask[torch.arange(B, device=dev), top1_m] = True
        facet_keep = torch.where(is_more[:, None], more_mask, facet_keep)

    tok_facet_ok = facet_keep.gather(1, batch.scene_facet_ids.clamp(0, n_facets - 1))
    scene_m = scene_m & tok_facet_ok

    masked = TriStreamBatch(
        plain_h=batch.plain_h,
        plain_m=plain_m,
        tags_h=batch.tags_h,
        tags_m=tags_m,
        scene_h=batch.scene_h,
        scene_m=scene_m,
        scene_role_ids=batch.scene_role_ids,
        scene_facet_ids=batch.scene_facet_ids,
    )
    return masked, (~keep_plain)


class _BidirectionalConnectorBlock(nn.Module):
    """Pre-RMSNorm bidirectional self-attention + squared-ReLU MLP block with QK-norm."""

    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 2.0):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(dim) // self.num_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        hid = max(64, int(round(dim * mlp_ratio)))
        self.w1 = nn.Linear(dim, hid, bias=False)
        self.w2 = nn.Linear(hid, dim, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        with fp32_guard(x.device):
            safe_m = valid_mask.bool()
            all_pad = ~safe_m.any(dim=-1, keepdim=True)
            safe_m = torch.where(all_pad, torch.ones_like(safe_m), safe_m)
            out = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=safe_m[:, None, None, :], is_causal=False
            ).to(x.dtype)
        x = x + self.proj(out.transpose(1, 2).reshape(B, L, D))
        x = x + self.w2(F.relu(self.w1(self.norm2(x))).square())
        return x


class TriStreamSceneConnector(nn.Module):
    """Connects Plain English + Tags + Unpooled Scene Tokens into one unified `d_model` context sequence."""

    def __init__(
        self,
        cond_dim: int = 2048,
        dim: int = 768,
        num_layers: int = 3,
        num_heads: int = 12,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.dim = int(dim)
        self.in_norm = RMSNorm(cond_dim)
        self.in_proj = nn.Linear(cond_dim, dim, bias=False)
        self.stream_emb = nn.Embedding(3, dim)
        self.role_emb = nn.Embedding(len(LUCIA_ROLES), dim)
        self.facet_emb = nn.Embedding(len(LUCIA_FACETS), dim)
        nn.init.normal_(self.stream_emb.weight, std=0.02)
        nn.init.normal_(self.role_emb.weight, std=0.02)
        nn.init.normal_(self.facet_emb.weight, std=0.02)
        self.layers = nn.ModuleList(
            [_BidirectionalConnectorBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.out_norm = RMSNorm(dim)

    def forward(self, batch: TriStreamBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        p_h = self.in_proj(self.in_norm(batch.plain_h)) + self.stream_emb.weight[STREAM_PLAIN_EN].view(1, 1, -1)
        t_h = self.in_proj(self.in_norm(batch.tags_h)) + self.stream_emb.weight[STREAM_TAGS].view(1, 1, -1)
        s_h = (
            self.in_proj(self.in_norm(batch.scene_h))
            + self.stream_emb.weight[STREAM_SCENE].view(1, 1, -1)
            + self.role_emb(batch.scene_role_ids.clamp(0, len(LUCIA_ROLES) - 1))
            + self.facet_emb(batch.scene_facet_ids.clamp(0, len(LUCIA_FACETS) - 1))
        )
        x = torch.cat((p_h, t_h, s_h), dim=1)
        m = torch.cat((batch.plain_m, batch.tags_m, batch.scene_m), dim=1).bool()
        x = x * m.to(x.dtype).unsqueeze(-1)
        for layer in self.layers:
            x = layer(x, m)
        x = self.out_norm(x) * m.to(x.dtype).unsqueeze(-1)
        return x, m


class AllLayerSceneCrossAttention(nn.Module):
    """Zero-born, BIAS-FREE cross-attention block attached to EVERY DiT layer (`0..L-1`)."""

    def __init__(self, dim: int = 768, num_heads: int = 12):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        h: torch.Tensor,
        tri_ctx: Optional[torch.Tensor],
        tri_mask: Optional[torch.Tensor],
        *,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if tri_ctx is None or float(scale) == 0.0:
            return h
        B, N, D = h.shape
        M = tri_ctx.shape[1]
        if tri_mask is not None:
            row_has = tri_mask.any(dim=-1)
            if (not torch.compiler.is_compiling()) and (not bool(row_has.any())):
                return h
            safe_mask = torch.where(row_has[:, None], tri_mask, torch.ones_like(tri_mask))
            row_gate = row_has.to(h.dtype)[:, None, None]
        else:
            safe_mask = None
            row_gate = None

        q = self.q_norm(self.q_proj(self.norm_q(h)).view(B, N, self.num_heads, self.head_dim).transpose(1, 2))
        kv = self.norm_kv(tri_ctx)
        k = self.k_norm(self.k_proj(kv).view(B, M, self.num_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(kv).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)

        with fp32_guard(h.device):
            attn_bias = None
            if safe_mask is not None:
                attn_bias = torch.zeros((B, 1, 1, M), device=h.device, dtype=torch.float32)
                attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e9)
            out = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=attn_bias, is_causal=False
            ).to(h.dtype)

        delta = self.out_proj(out.transpose(1, 2).reshape(B, N, D))
        if row_gate is not None:
            delta = delta * row_gate
        return h + float(scale) * delta


class UnifiedTriStreamDiTWrapper(nn.Module):
    """Non-destructive wrapper attaching `TriStreamSceneConnector` + ALL-LAYER cross-attention (`0..L-1`)
    and optional seeded FP32 DiT LoRA onto any pretrained `UnifiedFlowDiT` trunk.

    All trainable adapter/LoRA parameters remain strictly `torch.float32` master weights while
    running forward seamlessly under `torch.autocast("cuda", dtype=torch.bfloat16)` or `fp32`.
    """

    def __init__(
        self,
        base_dit: nn.Module,
        *,
        connector_layers: int = 3,
        mlp_ratio: float = 2.0,
        freeze_base: bool = True,
        enable_tri_stream: bool = True,
        lora_rank: int = 0,
        lora_alpha: Optional[float] = None,
        lora_dropout: float = 0.0,
        lora_targets: Sequence[str] = DEFAULT_DIT_LORA_TARGETS,
        lora_include_find_attn: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        if seed is not None:
            torch.manual_seed(int(seed))
        self.base_dit = base_dit
        cfg = base_dit.config
        self.dim = int(cfg.hidden_dim)
        self.cond_dim = int(cfg.cond_dim)
        self.num_layers = int(cfg.num_layers)
        self.num_heads = int(cfg.num_heads)
        self.flow_shift = float(getattr(cfg, "flow_shift", 2.5))

        self.enable_tri_stream = bool(enable_tri_stream)
        self.connector_layers = int(connector_layers)
        self.mlp_ratio = float(mlp_ratio)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_rank if lora_alpha is None else lora_alpha) if self.lora_rank > 0 else 0.0
        self.lora_dropout = float(lora_dropout)
        self.lora_targets = tuple(str(t) for t in lora_targets)
        self.lora_include_find_attn = bool(lora_include_find_attn)

        if freeze_base:
            self.set_base_trainable(False)

        self._lora_modules: List[Tuple[str, DiTLoRALinear]] = []
        if self.lora_rank > 0:
            gen = torch.Generator().manual_seed(int(seed if seed is not None else 1) + 9973)
            self._attach_dit_lora(gen)

        if self.enable_tri_stream:
            self.tri_connector: Optional[TriStreamSceneConnector] = TriStreamSceneConnector(
                cond_dim=self.cond_dim,
                dim=self.dim,
                num_layers=self.connector_layers,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
            )
            self.all_layer_scene_attn: Optional[nn.ModuleList] = nn.ModuleList(
                [AllLayerSceneCrossAttention(dim=self.dim, num_heads=self.num_heads) for _ in range(self.num_layers)]
            )
        else:
            self.tri_connector = None
            self.all_layer_scene_attn = None

        self.gradient_checkpointing: bool = False

    def _attach_dit_lora(self, generator: torch.Generator) -> None:
        target_set = set(self.lora_targets)
        for bi, blk in enumerate(self.base_dit.blocks):
            for attr in self.lora_targets:
                if attr in target_set and hasattr(blk, attr):
                    mod = getattr(blk, attr)
                    if isinstance(mod, nn.Linear):
                        wrapped = DiTLoRALinear(
                            mod,
                            rank=self.lora_rank,
                            alpha=self.lora_alpha,
                            dropout=self.lora_dropout,
                            generator=generator,
                        )
                        setattr(blk, attr, wrapped)
                        self._lora_modules.append((f"blocks.{bi}.{attr}", wrapped))
            if self.lora_include_find_attn and getattr(blk, "find_attn", None) is not None:
                fa = blk.find_attn
                for fattr in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    if hasattr(fa, fattr) and isinstance(getattr(fa, fattr), nn.Linear):
                        wrapped = DiTLoRALinear(
                            getattr(fa, fattr),
                            rank=self.lora_rank,
                            alpha=self.lora_alpha,
                            dropout=self.lora_dropout,
                            generator=generator,
                        )
                        setattr(fa, fattr, wrapped)
                        self._lora_modules.append((f"blocks.{bi}.find_attn.{fattr}", wrapped))

    def set_base_trainable(self, trainable: bool) -> None:
        for name, p in self.base_dit.named_parameters():
            if name.endswith(".lora_A") or name.endswith(".lora_B"):
                continue
            p.requires_grad_(bool(trainable))

    def set_tri_stream_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze the tri-stream connector & all-layer scene cross-attention (for Stage-B LoRA polish)."""
        flag = bool(trainable)
        if self.tri_connector is not None:
            for p in self.tri_connector.parameters():
                p.requires_grad_(flag)
        if self.all_layer_scene_attn is not None:
            for p in self.all_layer_scene_attn.parameters():
                p.requires_grad_(flag)

    def set_lora_scale(self, scale: float) -> None:
        s = float(scale)
        for _, m in self._lora_modules:
            m.scale = s

    def trunk_fingerprint(self) -> str:
        return trunk_fingerprint(self.base_dit)

    def adapter_named_parameters(self, *, trainable_only: bool = False) -> List[Tuple[str, nn.Parameter]]:
        """Return adapter parameters (`tri_connector`, `all_layer_scene_attn`, `dit_lora`)."""
        out: List[Tuple[str, nn.Parameter]] = []
        if self.tri_connector is not None:
            for n, p in self.tri_connector.named_parameters():
                if (not trainable_only) or p.requires_grad:
                    out.append((f"tri_connector.{n}", p))
        if self.all_layer_scene_attn is not None:
            for n, p in self.all_layer_scene_attn.named_parameters():
                if (not trainable_only) or p.requires_grad:
                    out.append((f"all_layer_scene_attn.{n}", p))
        for prefix, m in self._lora_modules:
            if (not trainable_only) or m.lora_A.requires_grad:
                out.append((f"dit_lora.{prefix}.lora_A", m.lora_A))
            if (not trainable_only) or m.lora_B.requires_grad:
                out.append((f"dit_lora.{prefix}.lora_B", m.lora_B))
        return out

    def extract_adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract ALL adapter/LoRA tensors (including frozen Stage-A weights for self-contained Stage-B bundles)."""
        return {k: v.detach().cpu().contiguous() for k, v in self.adapter_named_parameters(trainable_only=False)}

    def load_adapter_state_dict(self, state: Dict[str, torch.Tensor], strict: bool = True) -> Tuple[List[str], List[str]]:
        """Load compact adapter/LoRA tensors back onto the matching wrapper."""
        current = dict(self.adapter_named_parameters())
        missing = [k for k in current if k not in state]
        unexpected = [k for k in state if k not in current]
        if strict and (missing or unexpected):
            raise KeyError(f"Adapter state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        with torch.no_grad():
            for k, p in current.items():
                if k in state:
                    p.copy_(state[k].to(device=p.device, dtype=p.dtype))
        return missing, unexpected

    def adapter_config(self, *, base_model_id: str) -> Dict[str, Any]:
        return {
            "format": "lucia_flow_adapter_v1",
            "base_model_id": str(base_model_id),
            "hidden_dim": self.dim,
            "cond_dim": self.cond_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "flow_shift": self.flow_shift,
            "enable_tri_stream": self.enable_tri_stream,
            "connector_layers": self.connector_layers,
            "mlp_ratio": self.mlp_ratio,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "lora_targets": list(self.lora_targets),
            "lora_include_find_attn": self.lora_include_find_attn,
            "num_lora_modules": len(self._lora_modules),
            "num_adapter_params": sum(p.numel() for _, p in self.adapter_named_parameters()),
            "trunk_fingerprint": self.trunk_fingerprint(),
        }

    def weight_telemetry(self) -> Dict[str, Any]:
        """Measure actual weight RMS across all 16 scene cross-attention layers, connector, and DiT LoRA B matrices."""
        out: Dict[str, Any] = {}
        if self.all_layer_scene_attn is not None:
            layer_rms = [
                round(float(blk.out_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5)
                for blk in self.all_layer_scene_attn
            ]
            out["layer_out_proj_rms"] = layer_rms
            out["layer_rms_mean"] = round(sum(layer_rms) / max(len(layer_rms), 1), 5)
            out["layer_rms_min"] = min(layer_rms) if layer_rms else 0.0
            out["layer_rms_max"] = max(layer_rms) if layer_rms else 0.0
        if self.tri_connector is not None:
            out["connector_in_rms"] = round(
                float(self.tri_connector.in_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5
            )
        if self._lora_modules:
            b_rms = [
                float(m.lora_B.detach().float().pow(2).mean().sqrt().item())
                for _, m in self._lora_modules
            ]
            out["lora_b_rms_mean"] = round(sum(b_rms) / max(len(b_rms), 1), 5)
            out["lora_b_rms_max"] = round(max(b_rms), 5)
        return out

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        height: int,
        width: int,
        *,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        tri_batch: Optional[TriStreamBatch] = None,
        tri_scale: float = 1.0,
        lora_scale: Optional[float] = None,
        cond_bridge_scale: float = 1.0,
        find_enabled: bool = False,
    ) -> torch.Tensor:
        prev_lora_scales: Optional[List[float]] = None
        if lora_scale is not None and self._lora_modules:
            prev_lora_scales = [m.scale for _, m in self._lora_modules]
            self.set_lora_scale(float(lora_scale))

        try:
            dit = self.base_dit
            h = dit.patch_in(x_t)
            t_emb = dit.time_embed(t)

            # Primary pretrained AnimaCondBridge (old dormant scene_fusers explicitly bypassed via scale=0.0)
            if dit.cond_bridge is not None and cond is not None and float(cond_bridge_scale) != 0.0:
                cond = dit.cond_bridge(
                    cond,
                    cond_valid_mask=cond_valid_mask,
                    scale=float(cond_bridge_scale),
                    scene_cond=None,
                    scene_fusion_scale=0.0,
                )

            tri_ctx = tri_mask = None
            if (
                self.enable_tri_stream
                and self.tri_connector is not None
                and tri_batch is not None
                and float(tri_scale) != 0.0
            ):
                tri_ctx, tri_mask = self.tri_connector(tri_batch)

            use_ckpt = self.training and self.gradient_checkpointing
            for idx, blk in enumerate(dit.blocks):
                s_attn = self.all_layer_scene_attn[idx] if self.all_layer_scene_attn is not None else None
                if use_ckpt:
                    def _run(h_in, t_in, c_in, cm_in, tc_in, tm_in, _blk=blk, _sa=s_attn):
                        out_h, _ = _blk(
                            h_in, t_in, dit.axial_rope, height, width,
                            cond=c_in, cond_valid_mask=cm_in, find_enabled=find_enabled, return_find_attn=False,
                        )
                        if _sa is not None and tc_in is not None:
                            out_h = _sa(out_h, tc_in, tm_in, scale=float(tri_scale))
                        return out_h

                    h = torch.utils.checkpoint.checkpoint(
                        _run, h, t_emb, cond, cond_valid_mask, tri_ctx, tri_mask, use_reentrant=False
                    )
                else:
                    h, _ = blk(
                        h, t_emb, dit.axial_rope, height, width,
                        cond=cond, cond_valid_mask=cond_valid_mask, find_enabled=find_enabled, return_find_attn=False,
                    )
                    if s_attn is not None and tri_ctx is not None:
                        h = s_attn(h, tri_ctx, tri_mask, scale=float(tri_scale))

            # Match UnifiedFlowDiT.forward strictly in fp32 (with F.silu before final_ada!)
            with fp32_guard(h.device):
                hf = h.float()
                tf = t_emb.float()
                shift_f, scale_f = dit.final_ada(F.silu(tf)).chunk(2, dim=-1)
                hf = dit.final_norm(hf) * (1.0 + scale_f[:, None, :]) + shift_f[:, None, :]
                v_pred = dit.patch_out(hf)
            return v_pred
        finally:
            if prev_lora_scales is not None:
                for (_, m), sc in zip(self._lora_modules, prev_lora_scales):
                    m.scale = sc

    def rectified_flow_loss(
        self,
        x0: torch.Tensor,
        height: int,
        width: int,
        *,
        cond: Optional[torch.Tensor] = None,
        cond_valid_mask: Optional[torch.Tensor] = None,
        tri_batch: Optional[TriStreamBatch] = None,
        tri_scale: float = 1.0,
        lora_scale: Optional[float] = None,
        t: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        flow_shift: Optional[float] = None,
        grad_weight: float = 0.15,
        x0_weight: float = 0.10,
        patch_size: int = 2,
    ) -> Dict[str, torch.Tensor]:
        B = x0.shape[0]
        dev = x0.device
        eff_shift = float(self.flow_shift if flow_shift is None else flow_shift)
        with fp32_guard(dev):
            x0_f = x0.float()
            eps = torch.randn_like(x0_f) if noise is None else noise.float()
            if t is None:
                t_raw = torch.sigmoid(torch.randn((B,), device=dev, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
                t_val = (eff_shift * t_raw) / (1.0 + (eff_shift - 1.0) * t_raw) if eff_shift != 1.0 else t_raw
            else:
                t_val = t.float()
            t_col = t_val.view(B, 1, 1)
            x_t = (1.0 - t_col) * x0_f + t_col * eps
            v_target = eps - x0_f

        v_pred = self.forward(
            x_t.to(x0.dtype), t_val, height, width,
            cond=cond, cond_valid_mask=cond_valid_mask,
            tri_batch=tri_batch, tri_scale=tri_scale, lora_scale=lora_scale,
        )

        with fp32_guard(dev):
            vp = v_pred.float()
            v_loss = F.mse_loss(vp, v_target)
            x0_pred = x_t - t_col * vp
            x0_loss = (((1.0 - t_val).view(B, 1, 1)) * (x0_pred - x0_f).pow(2)).mean()
            total = v_loss + float(x0_weight) * x0_loss
            grad_loss = v_loss.new_zeros(())
            if float(grad_weight) > 0.0:
                p = int(patch_size)
                c = vp.shape[-1] // (p * p)
                vp_g = vp.view(B, height, width, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, height * p, width * p)
                vt_g = v_target.view(B, height, width, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, c, height * p, width * p)
                dx_l = F.mse_loss(vp_g[:, :, :, 1:] - vp_g[:, :, :, :-1], vt_g[:, :, :, 1:] - vt_g[:, :, :, :-1])
                dy_l = F.mse_loss(vp_g[:, :, 1:, :] - vp_g[:, :, :-1, :], vt_g[:, :, 1:, :] - vt_g[:, :, :-1, :])
                grad_loss = 0.5 * (dx_l + dy_l)
                total = total + float(grad_weight) * grad_loss

        return {"loss": total, "v_loss": v_loss, "grad_loss": grad_loss, "v_pred": v_pred}

    @torch.no_grad()
    def cfg_sample(
        self,
        noise: torch.Tensor,
        height: int,
        width: int,
        *,
        cond: torch.Tensor,
        uncond: torch.Tensor,
        cond_valid_mask: torch.Tensor,
        uncond_valid_mask: torch.Tensor,
        tri_batch: Optional[TriStreamBatch] = None,
        tri_scale: float = 1.0,
        lora_scale: Optional[float] = None,
        steps: int = 25,
        cfg_scale: float = 5.0,
        flow_shift: Optional[float] = None,
    ) -> torch.Tensor:
        """25-step Midpoint Rectified Flow ODE sampler with dual primary + tri-stream CFG & WiSE-FT scale control."""
        x = noise.float().clone()
        B = x.shape[0]
        eff_shift = float(self.flow_shift if flow_shift is None else flow_shift)

        def _vel(x_in: torch.Tensor, t_scalar: float) -> torch.Tensor:
            tb = torch.full((B,), t_scalar, device=x.device, dtype=torch.float32)
            v_c = self.forward(
                x_in.to(noise.dtype), tb, height, width,
                cond=cond, cond_valid_mask=cond_valid_mask,
                tri_batch=tri_batch, tri_scale=tri_scale, lora_scale=lora_scale,
            ).float()
            if float(cfg_scale) == 1.0:
                return v_c
            v_u = self.forward(
                x_in.to(noise.dtype), tb, height, width,
                cond=uncond, cond_valid_mask=uncond_valid_mask,
                tri_batch=None, tri_scale=0.0, lora_scale=lora_scale,
            ).float()
            return v_u + float(cfg_scale) * (v_c - v_u)

        with fp32_guard(x.device):
            u = torch.linspace(0.0, 1.0, steps + 1, device=x.device, dtype=torch.float32)
            ts = 1.0 - u
            if eff_shift != 1.0:
                ts = (eff_shift * ts) / (1.0 + (eff_shift - 1.0) * ts)
        for k in range(steps):
            t0, t1 = float(ts[k]), float(ts[k + 1])
            dt = t1 - t0
            v0 = _vel(x, t0)
            v_mid = _vel(x + 0.5 * dt * v0, 0.5 * (t0 + t1))
            x = x + dt * v_mid
        return x
