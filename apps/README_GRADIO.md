# UnifiedFlowDiT (289M) — 512 → 768 Multi-Aspect & 3D Blob Gradio Playground

Interactive local Gradio app for sampling and inspecting our `289M` `UnifiedFlowDiT` (`16L × 768d` trunk + `CoreImprint3D` + `ZeroBornSceneBlobBridge` + Simplex Rotary `FIND`) across all 8 trained multi-aspect resolutions (`768px` & `512px`), 3D primitive blob layouts, photo-to-3D reskinning, and the internal Blind RGB 3D Spine.

---

## 1. Local Setup

Make sure both `geofractal` and `lucia-diffusion-flow-experiments` are checked out (either installed editable or side-by-side in the same parent folder — the app auto-detects `../geofractal/src` and `./src`).

### Linux / macOS (bash)

```bash
cd lucia-diffusion-flow-experiments

# Create / activate your virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch (match your CUDA version if on GPU; see https://pytorch.org)
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install inference + UI dependencies
pip install gradio diffusers transformers peft accelerate safetensors huggingface_hub pillow numpy sentencepiece

# Editable install of geofractal & this repo (optional if sibling folders exist)
pip install -e ../geofractal --no-deps
pip install -e . --no-deps
```

### Windows (PowerShell)

```powershell
cd lucia-diffusion-flow-experiments

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install gradio diffusers transformers peft accelerate safetensors huggingface_hub pillow numpy sentencepiece

pip install -e ..\geofractal --no-deps
pip install -e . --no-deps
```

*(Optional)* If your HF repo or gated base model needs authentication, set your Hugging Face token before launching:

- **Linux / macOS:** `export HF_TOKEN="hf_..."`
- **Windows PowerShell:** `$env:HF_TOKEN="hf_..."`

---

## 2. Launching the Playground

Startup is **instant** by default (lazy-loads weights on your first Generate click or when you click **Load / Switch Checkpoint**). Pass `--preload` if you want weights loaded immediately on startup.

### Default: 768px Upscale — Step 3,000 (`pHEMA g=8`)

As soon as `ckpt_step003000_phema_g8.safetensors` lands on Hugging Face, just run:

```bash
# Linux / macOS
python apps/gradio_768_playground.py
```

```powershell
# Windows PowerShell
python apps\gradio_768_playground.py
```

Then open `http://127.0.0.1:7860` in your browser!

### Load Specific Checkpoints via CLI (or Hot-Swap Live in the UI)

```bash
# 768px Step 3,000 (explicit)
python apps/gradio_768_playground.py \
  --ckpt "AbstractPhil/lucia-diffusion-flow-loras::upscale_768_scene_blob_v1/checkpoints/ckpt_step003000_phema_g8.safetensors" \
  --preload

# 768px Step 6,000 or Step 9,000
python apps/gradio_768_playground.py \
  --ckpt "AbstractPhil/lucia-diffusion-flow-loras::upscale_768_scene_blob_v1/checkpoints/ckpt_step006000_phema_g8.safetensors"

# 768px Final V1 AutoModel repo
python apps/gradio_768_playground.py \
  --ckpt "AbstractPhil/unified-flow-dit-c007-768-scene-blob-v1"

# 512px Baseline Scene-Blob Coop V2 (available right now!)
python apps/gradio_768_playground.py \
  --ckpt "AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2"

# Any local downloaded .safetensors file (uses --base-repo for config.json unless sibling config.json exists)
python apps/gradio_768_playground.py \
  --ckpt "/path/to/ckpt_step003000_phema_g8.safetensors"
```

```powershell
# Windows PowerShell example with a local .safetensors file + 24 GB GPU (no CPU offload)
python apps\gradio_768_playground.py `
  --ckpt "C:\models\ckpt_step003000_phema_g8.safetensors" `
  --no-low-vram `
  --preload
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ckpt` | Step 3,000 preset | Checkpoint specifier: `repo_id::path_in_repo`, HF repo ID, local HF directory, or local `.safetensors` file. |
| `--base-repo` | `AbstractPhil/unified-flow-dit-c007-scene-blob-coop-v2` | Config source used when loading a raw `.safetensors` file without a sibling `config.json`. |
| `--host` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN access). |
| `--port` | `7860` | Server port. |
| `--share` | off | Create a public Gradio share URL. |
| `--no-low-vram` | off (offload ON) | Keep Lucia 2B, FLUX.2 VAE, Depth-Anything-V2, and UnifiedFlowDiT resident on GPU (recommended for 16–24+ GB VRAM). |
| `--preload` | off (lazy) | Eagerly load the selected checkpoint before launching the UI. |

---

## 3. Tabs & Recommended Settings

1. **Tab 1 — Text-to-Image (`768px` & `512px` Multi-Aspect)**
   - Supports all 8 trained native buckets (`768x768`, `896x640`, `640x896`, `960x576`, `576x960`, `512x512`, `640x448`, `448x640`) plus custom `256..1024` (step `16`).
   - **Auto-Shift** automatically uses `3.1` for `W × H ≥ 500,000` (`768px` tier) and `2.5` for `512px` tier.
   - **Recommended:** `Midpoint` sampler, `28` steps, `CFG = 5.0`, unchecked custom negative prompt (uses exact training uncond `" "`).
   - Tweaking seed, CFG, steps, shift, or sampler reuses the cached Lucia 2B prompt embedding instantaneously!

2. **Tab 2 — Interactive 3D Blob Designer & Causal Swap**
   - Place up to 3 analytical 3D primitives (`ellipsoid`, `capsule`, `box`) with live 3D clay + surviving cluster preview.
   - Cluster IDs stay automatically depth-aligned to each blob's description even if you move Blob 2 closer than Blob 1.
   - Click **Generate + Causal Swap A|B vs B|A (Bit-Identical Text!)** to render both assignments side-by-side from bit-identical Lucia 2B text embeddings (`max|cond_AB - cond_BA| == 0.0`) and identical initial noise seed — only the per-token cluster ownership swaps!
   - **Looseness guide:** `0.00` = strict 3D geometry lock, `0.72` = creative blob-to-shape morph.

3. **Tab 3 — Photo → 3D Undertone / Blob Morph Reskinning**
   - Runs Depth-Anything-V2-Small on any uploaded image:
     - **Level 0:** Exact 16-ch real-photo 3D geometry (`looseness ≈ 0.00`)
     - **Level 1:** Soft Gaussian-blurred blob envelope (`sigma = 1.0..6.0`, `looseness ≈ 0.45`)
     - **Level 2:** Analytical fitted primitive blobs (`aspect_heuristic` / `random` / `ellipsoid` / `capsule` / `box`, `looseness ≈ 0.72`)

4. **Tab 4 — Blind RGB 3D Spine Inspector**
   - Upload or drag any image to probe `UnifiedFlowDiT`'s internal Blind RGB 3D SubPredictor Head (`imprint3d_scale = 0.0`, unconditional, `t = 0.10`) and visualize predicted inverse depth, camera-space normals (`0.5 * (n + 1)`), and foreground probability mask.

---

## 4. VRAM & Precision Notes

- **Master weights & velocity readout (`patch_out`, `final_ada`) stay strictly `fp32`** regardless of the Autocast selector (`bf16`, `fp16`, `fp32`) to preserve FLUX.2 32-channel latent fidelity.
- With **Low-VRAM CPU Offload ON** (default), only one heavy module (`Lucia 2B`, `FLUX.2 VAE`, `Depth-Anything-V2`, or `UnifiedFlowDiT`) is placed on GPU at a time and multi-image batches sample sequentially (`micro_batch = 1`), fitting comfortably on `8–12 GB` consumer GPUs.
- With **Low-VRAM CPU Offload OFF** (`--no-low-vram`), all loaded models stay resident on GPU for fastest turnaround on `24 GB+` GPUs.
