# `lucia-diffusion-flow-experiments`

Modular experimental codebase for **Lucia-conditioned `UnifiedFlowDiT`** scene-conditioning, LoRA, multi-aspect bucketing, and optimizer ablations.

Trained experimental weights and comparison grids are stored cleanly in the companion Hugging Face repository:
- **Weights Hub**: [`AbstractPhil/lucia-diffusion-flow-loras`](https://huggingface.co/AbstractPhil/lucia-diffusion-flow-loras) (`<model-name-version-size>/<experiment>/<steps>/`)
- **Core Model Library**: [`AbstractEyes/geofractal`](https://github.com/AbstractEyes/geofractal)

## Modules

1. **Shared 3-Model Big-Girl `Lucia 9B` Apache Captioner** (`src/lucia_flow_exp/caption_9b.py`, `scripts/caption_dataset_lucia9b.py`):
   - **Pass 1**: `SmilingWolf/wd-eva02-large-tagger-v3` (strict `fp32`, BGR, gender/count stripped) → visual tags.
   - **Pass 2**: Base `Qwen/Qwen3.5-9B` (`disable_adapter()`, photo-only, zero draft leak) → plain-English description.
   - **Pass 3**: Merged **Lucia 9B v1.2 Apache** (`AbstractPhil/qwen3.5-9b-think-symbolic-image`) reading the photo + tags + plain-English caption → structured symbolic scene document (`see`, `place`, `colour`, `light`, `form`, `mood`, `story`, `caption`, `prompt`, `tags`, `questions`).
   - Built with `1,024px` long-side cap, automatic OOM batch-halving, resumable JSONL writes, and RunPod Global Volume (`/workspace/datasets/...`) caching. Supports `AbstractPhil/mega-liminal` and `COCO-2017`.

2. **Wonky Multi-Aspect Buckets + Dampened Class Repeats** (`src/lucia_flow_exp/buckets.py`):
   - Six `~512²` area-preserving buckets (`384×672`, `448×576`, `512×512`, `576×448`, `672×384`, `736×352`), all divisible by `32` (`1,008–1,024` `FLUX.2` 2×2 latent tokens), matching `UnifiedFlowDiT`'s dynamic 2D axial RoPE.
   - Carries the curated 10-class dampened repeat weights for `AbstractPhil/mega-liminal` (`1×` to `8×`) applied cleanly on deduplicated (`sha256`), watermark-filtered images without duplicating files on disk.

3. **All-Layer Unpooled Tri-Stream Scene Cross-Attention + Optional DiT LoRA** (`src/lucia_flow_exp/lora_and_scene.py`):
   - **Full token resolution (no sentence averaging)**: `Lucia 2B` (`2048`-d) encodes plain English captions, combined tags, and unpooled per-token structured scene spans tagged with per-token Lucia role (`24`) and Pentachoron facet (`5`) embeddings.
   - **All 16 DiT layers (`0..15`)**: zero-born, `bias=False` cross-attention attached across every layer, eliminating constant-bias collapse.
   - **Optional seeded `fp32` DiT LoRA**: wraps `FlowDiTBlock` linear projections (`qkv`, `proj`, `w1`, `w2`, optional `find_attn`) with exact seeded initialization, `fp32` master parameters (preventing `bf16` sub-ULP freezing), bit-exact `s=0.0` toggle, WiSE-FT scale sweep (`s ∈ {0.0, 0.5, 1.0}`), and `blake2b` trunk-fingerprint verification.
   - **MORE / LESS information-asymmetry dropout**: trains across `Tags Only [LESS]`, `1–2 Facets [LESS]`, `Plain English Only`, `Scene Only`, and `Plain + Tags + Scene [MORE]`.

4. **Paired `Adam` vs Native `torch.optim.Muon` Ablation & Hub Store** (`src/lucia_flow_exp/optim_ablation.py`, `src/lucia_flow_exp/hub_store.py`, `scripts/train_liminal_lora_ablation.py`):
   - Pure `Adam(weight_decay=0.0)` vs native `torch.optim.Muon(weight_decay=0.0, adjust_lr_fn="match_rms_adamw")` (2D matrices) + `Adam(weight_decay=0.0)` (1D/embeddings) on identical seeds, buckets, and `fp32` trainable adapter weights.
   - Saves compact adapter/LoRA `.safetensors` (`adapter_weights.safetensors` + `adapter_config.json` + `metrics.json` + labeled comparison sheets) directly to `AbstractPhil/lucia-diffusion-flow-loras/<model_slug>/<experiment>/<steps>/` and updates only the delimited index block in `README.md`.

## License

- Code in this repository is licensed under **Apache License 2.0**.
- Derived checkpoints and image-derived caption datasets follow the license of their upstream image sources (`cc-by-nc-sa-4.0` for COCO-2017; `other / non-commercial-research` for `AbstractPhil/mega-liminal`).
