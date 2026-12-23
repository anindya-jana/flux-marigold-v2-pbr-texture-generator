# FLUX.2 + Marigold V2 Native 2K PBR Studio

Generate **native `2048×2048` seamless PBR textures** and **pixel-locked botanical foliage cutout atlases** formatted directly for **Blender Node Wrangler**, powered by **ComfyUI**, **FLUX.2 [dev] 32B FP8**, **Marigold V2 20B**, **1x-PBRify**, and **BiRefNet HR Matting** — with zero 4× AI upscaler blur.

Supports **Linux (96 GB / 32 GB / 24 GB VRAM)**, **Windows + RTX 5090 (32 GB VRAM)** via DynamicVRAM offloading, and ships with **[`AGENTS.md`](AGENTS.md) + [`.agents/skills/flux-marigold-pbr/SKILL.md`](.agents/skills/flux-marigold-pbr/SKILL.md)** so AI coding agents can install, verify models, and tune parameters safely.

Includes:
- **Custom ComfyUI nodes** (`custom_nodes/flux3_pbr_utils/__init__.py`): toroidal seamless sampling/decoding, `AlbedoDetailPreserve` (Laplacian frequency separation + mask-aware luminance transfer), Marigold V2 post-processing, macro+micro normal blending, periodic FFT normal-to-16-bit displacement, BiRefNet HR matting with edge bleed, and foliage translucency generation.
- **Mobile-friendly Web Studio** (`web/`): **Text-to-Image**, **PBR Studio**, and **From Image** (upload or paste a public URL for a bark/leaf photo to extract full PBR maps), persistent SQLite history with per-item/bulk delete, and a **Clean VRAM** button.
- **25-Species Botanical Tree Batch Generator** (`scripts/generate_25_trees.py`): produces 2 distinct seamless bark sets, 4 pixel-locked leaf seasons (`summer`, `spring`, `autumn`, subtle `damaged`), 4 pixel-locked leaf cluster seasons, fruit/flower cutouts (where applicable), and 5-twig bare atlases per species — resume-safe with contact sheets.
- **Headless CLI Runners & Agent Tools** (`scripts/`): `run_pbr_cli.py`, `run_flux3_cli.py`, `check_models.py`, and `tune_params.py`.

---

## Showcase Gallery

### All 25 Tree Species Overview
*(Bark 01, Leaf Summer, Leaf Autumn, Cluster Summer, and Bare Twig Atlas — 25 botanically distinct species generated with FLUX.2 [dev] 32B + Marigold V2 20B)*

![All 25 tree species overview](assets/all_25_trees_overview.png)

### All PBR Map Types Breakdown (Native `2048×2048`)
*(Top: seamless bark with `Color`, 1:1 zoom, `2×2` tile check, `NormalGL`, 16-bit `Displacement`, and `Roughness`. Bottom: transparent foliage cutout with RGBA `Color`, `Alpha`, `NormalGL`, 16-bit `Displacement`, `Roughness`, and `Translucency`.)*

![All PBR map types breakdown](assets/pbr_maps_all_types_2k_native.png)

### Complete Single-Species Contact Sheet (`01_white_oak` — Native 2K)
![White Oak complete native 2K contact sheet](assets/01_white_oak_sheet_2k_native.png)

### Native 2K vs. Legacy 4K Upscaled (100% Zoom)
Earlier workflows generated at `1024×1024` and relied on `4x-PBRify_UpscalerDAT2_V1.pth` to reach `4096×4096`, causing painterly/blobby artifacts at close zoom. Switching to native `2048×2048` generation + true frequency-separated `AlbedoDetailPreserve` preserves genuine bark fibers, lichen, moss, and razor-sharp tertiary leaf veins — and mask-aware `luma_only` transfer for `spring`/`autumn` keeps woody twigs completely natural while cutting seasonal edit time from `~240s` to `~39s`.

#### Bark Comparison (100% Zoom)
![Old 4K upscaled vs Native 2K bark comparison](assets/zoom_compare_bark_2k_native.png)

#### Foliage & Seasonal Recolor Comparison (100% Zoom on `#808080`)
![Native 2K leaf and cluster seasonal comparison](assets/zoom_compare_leaf_2k_native.png)

### All Material Types PBR Comparison (`FLUX.3 Klein 5.6B` vs. `FLUX.2 [dev] 32B`)
*(Side-by-side comparison across `Color`, `1:1` zoom, `2×2` tile / `Alpha`, `NormalGL (+Y)`, 16-bit `Displacement`, and `Roughness` from earlier 4K material benchmarks showing why `FLUX.2 [dev]` was chosen for primary tree production.)*

| Wood Planks | Leaves Cluster |
| :---: | :---: |
| ![Wood PBR comparison](assets/compare_wood.png) | ![Leaves PBR comparison](assets/compare_leaves.png) |

| Cracked Concrete | Forest Dirt & Roots |
| :---: | :---: |
| ![Concrete PBR comparison](assets/compare_concrete.png) | ![Dirt PBR comparison](assets/compare_dirt.png) |

---

## Hardware & VRAM Profiles

| Profile | GPU / VRAM | Recommended ComfyUI Flags | `BiRefNetMatting.infer_size` | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **`high-vram-96gb`** | RTX PRO 6000 Blackwell (`96 GB`) | `--fast fp8_matrix_mult cublas_ops` | `2048` | Tested baseline (`~74.6 GB` peak, Python `3.12.3`, PyTorch `2.14.1+cu130`, CUDA `13.0`, ComfyUI `c21722a1c`). |
| **`rtx5090-32gb`** | **RTX 5090 (`32 GB`, Windows/Linux)** | `--enable-dynamic-vram --reserve-vram 2.5 --vram-headroom 1.5 --async-offload 2 --fast fp8_matrix_mult cublas_ops` | `1536` | Streams weights cleanly over DynamicVRAM. **`64 GB` system RAM recommended**; if RAM `< 48 GB`, add `--fast-disk` (`-LowRam` flag on Windows) with an NVMe SSD. |
| **`low-vram-24gb`** | `24 GB` GPU | `--enable-dynamic-vram --reserve-vram 3.0 --vram-headroom 2.0 --async-offload 2 --cache-none --fast fp8_matrix_mult cublas_ops` | `1024` | Higher offloading overhead; slower but avoids OOM. |

---

## Windows Setup & Run (RTX 5090 — 32 GB VRAM)

RTX 5090 (Blackwell `sm_120`, `32 GB` VRAM) runs the **full native `2048×2048` FLUX.2 [dev] FP8 + Marigold V2 pipeline** cleanly using ComfyUI's **DynamicVRAM** offloading (`--enable-dynamic-vram --reserve-vram 2.5 --vram-headroom 1.5 --async-offload 2 --fast fp8_matrix_mult cublas_ops`). Because `flux2_dev_fp8mixed.safetensors` is `~33.8 GB` and `qwen_image_edit_2509_int8_convrot.safetensors` is `~19.5 GB`, **`64 GB` system RAM** is recommended (if you have `32 GB` RAM, pass `-LowRam` to enable NVMe-backed `--fast-disk` streaming).

### 1. Install (PowerShell)
```powershell
git clone https://github.com/anindya-jana/flux-marigold-v2-pbr-texture.git
cd flux-marigold-v2-pbr-texture

powershell -ExecutionPolicy Bypass -File .\install_windows.ps1 `
  -ComfyDir C:\AI\ComfyUI `
  -Profile rtx5090-32gb `
  -CudaWheel cu128
```
What `install_windows.ps1` does automatically:
- Checks `git`, `python`, GPU VRAM (`nvidia-smi`), and system RAM (warns if `< 48 GB`).
- Clones `Comfy-Org/ComfyUI`, creates `.venv`, installs PyTorch CUDA wheels (`cu128` default for RTX 5090 Blackwell; `-CudaWheel cu130` also supported), installs requirements, and clones `ComfyUI-MakeSeamlessTexture`.
- Installs `custom_nodes/flux3_pbr_utils`, all workflows, the mobile Web UI (preserving any existing `history.db`), and all scripts.
- Runs `tune_params.py --vram-profile rtx5090-32gb` (sets `BiRefNetMatting.infer_size = 1536` for WDDM VRAM safety).
- Runs `check_models.py` to print a checklist of present vs. missing weights.

### 2. Place Models & Verify
Download the weights listed in [Step 2: Required Models](#step-2-download--place-required-models) into `C:\AI\ComfyUI\models\`, then verify:
```powershell
C:\AI\ComfyUI\.venv\Scripts\python.exe C:\AI\ComfyUI\check_models.py --comfy-dir C:\AI\ComfyUI
```

### 3. Start / Stop Backend + Web UI (PowerShell)
```powershell
# Start (64 GB+ RAM)
powershell -ExecutionPolicy Bypass -File C:\AI\ComfyUI\scripts\start_windows_5090.ps1 -ComfyDir C:\AI\ComfyUI -Profile rtx5090-32gb

# Start on 32 GB system RAM + fast NVMe SSD
powershell -ExecutionPolicy Bypass -File C:\AI\ComfyUI\scripts\start_windows_5090.ps1 -ComfyDir C:\AI\ComfyUI -Profile rtx5090-32gb -LowRam

# Stop cleanly (interrupts queue, stops PIDs, prints GPU status)
powershell -ExecutionPolicy Bypass -File C:\AI\ComfyUI\scripts\stop_windows.ps1
```
Then open `http://127.0.0.1:8190` on desktop or `http://<YOUR-LAN-IP>:8190` on your phone (if Windows Firewall prompts, allow TCP port `8190` on Private networks).

### 4. Run 25-Tree Batch on Windows
```powershell
C:\AI\ComfyUI\.venv\Scripts\python.exe C:\AI\ComfyUI\generate_25_trees.py --trees 1 --out-dir C:\AI\blender_trees_2k_native
C:\AI\ComfyUI\.venv\Scripts\python.exe C:\AI\ComfyUI\generate_25_trees.py --trees 1-25 --out-dir C:\AI\blender_trees_2k_native
```

---

## Linux Setup & Run

### Step 1: Install ComfyUI & Custom Nodes

```bash
# 1. Clone ComfyUI
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI

# 2. Create a virtual environment and install PyTorch + ComfyUI requirements
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# 3. Install required third-party custom node
git clone https://github.com/SparknightLLC/ComfyUI-MakeSeamlessTexture.git \
  custom_nodes/ComfyUI-MakeSeamlessTexture

# 4. Clone this repo and install nodes, workflows, web UI, and scripts into ComfyUI
cd ..
git clone https://github.com/anindya-jana/flux-marigold-v2-pbr-texture.git
cd flux-marigold-v2-pbr-texture
pip install -r requirements.txt
chmod +x install_into_comfyui.sh
./install_into_comfyui.sh ../ComfyUI
```

---

### Step 2: Download & Place Required Models

Place all model weights inside `<ComfyUI>/models/` using these exact filenames:

| Directory | File(s) | Purpose |
| :--- | :--- | :--- |
| `models/diffusion_models/` | `flux2_dev_fp8mixed.safetensors`<br>`qwen_image_edit_2509_int8_convrot.safetensors`<br>`flux3-image-klein-bf16.safetensors` *(optional)* | FLUX.2 [dev] 32B generator<br>Marigold V2 20B backbone<br>FLUX.3 Klein workflows only |
| `models/text_encoders/` | `mistral_3_small_flux2_fp8.safetensors`<br>`qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors`<br>`qwen3vl_4b_bf16.safetensors` *(optional)* | FLUX.2 text encoder<br>Local prompt upsampler<br>FLUX.3 Klein workflows only |
| `models/vae/` | `flux2-vae.safetensors`<br>`marigold_v2_albedo_vae.safetensors`<br>`marigold_v2_normals_vae.safetensors`<br>`marigold_v2_depth_log_stage2_vae.safetensors` *(optional)* | FLUX.2 VAE<br>Marigold V2 albedo VAE<br>Marigold V2 normals VAE<br>Depth prediction only |
| `models/loras/` | `marigold_v2_albedo.safetensors`<br>`marigold_v2_normals.safetensors`<br>`marigold_v2_depth_log_stage2.safetensors` *(optional)* | Marigold V2 LoRAs |
| `models/embeddings/` | `marigold_v2_albedo_conditioning.safetensors`<br>`marigold_v2_normals_conditioning.safetensors`<br>`marigold_v2_depth_conditioning.safetensors` *(optional)* | Marigold V2 embeddings |
| `models/upscale_models/PBRify/` | `1x-PBRify_NormalV3.pth`<br>`1x-PBRify_Height.pth`<br>`1x-PBRify_RoughnessV2.pth`<br>`4x-PBRify_UpscalerDAT2_V1.pth` *(optional)* | 1× micro PBR extractors<br>Legacy `*_4k_*` workflows only |
| `models/birefnet/BiRefNet_HR-matting/` | `model.safetensors`, `config.json`, `birefnet.py`, `BiRefNet_config.py` | High-res foliage matting |

Verify weights anytime with:
```bash
python3 scripts/check_models.py --comfy-dir /path/to/ComfyUI
```

---

### Step 3: Start ComfyUI Backend

From inside `<ComfyUI>`:

```bash
source .venv/bin/activate
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch \
  --fast fp8_matrix_mult cublas_ops
```

Verify the custom node loaded properly (including `luma_only` and `alpha_mask` optional inputs):

```bash
curl -s http://127.0.0.1:8188/object_info/AlbedoDetailPreserve | python3 -m json.tool
```

*(Optional background launch)*:

```bash
setsid .venv/bin/python main.py --listen 127.0.0.1 --port 8188 \
  --disable-auto-launch --fast fp8_matrix_mult cublas_ops \
  </dev/null >/tmp/comfyui_flux3_web_backend.log 2>&1 &
```

---

### Step 4: Run the Mobile Web UI

```bash
cd <ComfyUI>
./web/start_web.sh
```

The server listens on port `8190` (`0.0.0.0`) and prints both localhost and LAN URLs:
- Local browser: `http://127.0.0.1:8190`
- Phone on the same Wi-Fi / hotspot: `http://<YOUR-LAN-IP>:8190`
- Remote GPU host via SSH tunnel:
  ```bash
  ssh -N -L 127.0.0.1:8190:127.0.0.1:8190 <user>@<gpu-host>
  ```
- Stop the web server:
  ```bash
  ./web/stop_web.sh
  ```

You can also run the server directly from this repo checkout by setting `COMFYUI_DIR`:

```bash
COMFYUI_DIR=/path/to/ComfyUI ./web/start_web.sh
```

#### Web UI Tabs
1. **Generate (T2I)**: quick FLUX.3 Klein image generation with aspect-ratio presets and saved history.
2. **PBR Studio**: prompt-driven seamless materials or transparent foliage cutouts (`Color`, `Alpha`, `NormalGL`, 16-bit `Displacement`, `Roughness`, `Translucency`, `Tile2x2`), with OpenGL/DirectX normal selector and downloadable Blender ZIP.
3. **From Image**: upload a local bark/leaf photo or paste a public HTTP(S) image URL to extract PBR maps directly (blocks non-global/local IPs for SSRF safety; auto-applies EXIF orientation, square crop for bark, and 8% white padding for leaves).
4. **Clean VRAM** & **Delete / Delete All** history controls.

---

### Step 5: CLI Runners & 25-Tree Botanical Batch Generator

#### 25-Species Tree Library (Native 2K)

Run from `<ComfyUI>` (or pass `COMFYUI_DIR=/path/to/ComfyUI` if running from this repo):

```bash
# Test Tree #1 (White Oak) first
.venv/bin/python generate_25_trees.py --trees 1 --out-dir ./blender_trees_2k_native

# Generate all 25 species (resume-safe: completed assets are skipped automatically)
.venv/bin/python generate_25_trees.py --trees 1-25 --out-dir ./blender_trees_2k_native

# Resume a subset (e.g. trees 6 through 25)
.venv/bin/python generate_25_trees.py --trees 6-25 --out-dir ./blender_trees_2k_native
```

Flags:
- `--trees`: `'all'`, `'1'`, `'1,3,5'`, or `'6-25'`
- `--out-dir`: output dataset root (default: `<COMFYUI_DIR>/output/blender_trees_2k_native`)
- `--server`: ComfyUI API URL (default: `http://127.0.0.1:8188`)
- `--steps`: FLUX.2 sampling steps (default: `20`)
- `--check-iou`: briefly keep raw seasonal edits to report BiRefNet alignment IoU

**Measured speed (RTX PRO 6000 Blackwell, 20 steps):**
- Seamless bark (`bark_01` / `bark_02`, native `2048×2048`): `~96–108s` each
- Cutout master (`summer`, `fruit_flower`, `twig_atlas`, native `2048×2048`): `~98s` each
- Seasonal recolor (`spring` / `autumn`, `1024` edit + native `2048` detail transfer): `~39s` each
- Damaged variant (`damaged`, native `2048×2048`): `~245–250s` each
- Total per tree: **`~21 min`** (`~8.5 hrs` for all 25 species; `weeping_willow` and `quaking_aspen` omit `fruit_flower`)

#### Output Structure (Blender Node Wrangler Ready)

```text
blender_trees_2k_native/
├── 01_white_oak/
│   ├── bark_01/
│   │   ├── white_oak_bark_01_2k_Color.png          # 2048×2048 RGB (sRGB)
│   │   ├── white_oak_bark_01_2k_NormalGL.png       # 2048×2048 RGB (Non-Color)
│   │   ├── white_oak_bark_01_2k_Displacement.png   # 2048×2048 16-bit grayscale (Non-Color)
│   │   ├── white_oak_bark_01_2k_Roughness.png      # 2048×2048 RGB (Non-Color)
│   │   └── preview/tile_2x2.png                    # 1024×1024 seamless check
│   ├── bark_02/ ...
│   ├── leaf/{summer,spring,autumn,damaged}/
│   │   ├── white_oak_leaf_<season>_2k_Color.png        # 2048×2048 RGBA cutout (sRGB)
│   │   ├── white_oak_leaf_<season>_2k_Alpha.png        # 2048×2048 mask (Non-Color)
│   │   ├── white_oak_leaf_<season>_2k_NormalGL.png     # 2048×2048 (Non-Color)
│   │   ├── white_oak_leaf_<season>_2k_Displacement.png # 2048×2048 16-bit (Non-Color)
│   │   ├── white_oak_leaf_<season>_2k_Roughness.png    # 2048×2048 (Non-Color)
│   │   └── white_oak_leaf_<season>_2k_Translucency.png # 2048×2048 (sRGB)
│   ├── leaf_cluster/{summer,spring,autumn,damaged}/ ...
│   ├── fruit_flower/ ...
│   └── twig_atlas/ ...
├── contact_sheets/
├── all_25_trees_overview.png
└── manifest.json
```

#### Single-Material & T2I CLI Runners

```bash
# Single PBR texture set (starts/stops ComfyUI if you pass --start --stop-after)
.venv/bin/python run_pbr_cli.py --model flux2 --res 2k --seed 101 "deeply fissured oak bark"
.venv/bin/python run_pbr_cli.py --model flux2 --transparent --res 2k --seed 404 "oak leaf cluster"

# FLUX.3 Klein text-to-image
.venv/bin/python run_flux3_cli.py --seed 42 --steps 16 --resolution 3:2 "mossy old-growth forest"
```

---

## AI Agent Integration (`AGENTS.md` & `SKILL.md`)

This repo includes ready-to-use instructions and safe CLI tooling so AI coding agents (**Antigravity**, **Claude Code**, **Codex**, **Cursor**, etc.) can automatically install the stack, verify models, and change parameters without breaking workflow node links or native 2K invariants:

- **[`AGENTS.md`](AGENTS.md)**: architecture map, non-negotiable invariants (no `FluxKVCache`, no `4x-PBRify` in native 2K workflows, true frequency separation in `AlbedoDetailPreserve`), VRAM profiles, and full node-ID parameter table.
- **[`.agents/skills/flux-marigold-pbr/SKILL.md`](.agents/skills/flux-marigold-pbr/SKILL.md)**: progressive-disclosure agent skill runbook for Linux & Windows (RTX 5090 32 GB) installation, parameter tuning, lifecycle control, and troubleshooting.
- **`scripts/tune_params.py`**: safe stdlib CLI used by both humans and agents:
  ```bash
  # Show current parameters & validate all workflows
  python3 scripts/tune_params.py --comfy-dir /path/to/ComfyUI --show

  # Switch to RTX 5090 32 GB profile, OpenGL/DirectX normals, or faster steps
  python3 scripts/tune_params.py --comfy-dir /path/to/ComfyUI --vram-profile rtx5090-32gb
  python3 scripts/tune_params.py --comfy-dir /path/to/ComfyUI --steps 14 --normal-format directx
  python3 scripts/tune_params.py --comfy-dir /path/to/ComfyUI --blur-sigma-bark 4.0 --detail-strength 0.8 --translucency-strength 0.78
  ```

---

## Step 6: Import into Blender (Node Wrangler)

1. Enable **Node: Node Wrangler** in Blender (`Edit → Preferences → Add-ons`).
2. Select a **Principled BSDF** node in the Shader Editor and press **`Ctrl+Shift+T`**.
3. Multi-select all maps in a bark or foliage folder (`Color`, `NormalGL`, `Roughness`, `Displacement`, and `Alpha` for cutouts).
4. Verify color spaces:
   - **sRGB**: `Color`, `Translucency`
   - **Non-Color**: `NormalGL`, `Roughness`, `Displacement`, `Alpha`
5. For foliage cards, mix **Principled BSDF** with **Translucent BSDF** (using `Translucency` as color / factor) and connect `Alpha` so leaves glow naturally when backlit.
6. Set Material displacement mode to **Displacement Only** or **Displacement and Bump** (Cycles) to use the 16-bit `Displacement` map.

---

## Repository Structure

```text
.
├── AGENTS.md                                  # Universal AI agent guide & node parameter reference
├── .agents/skills/flux-marigold-pbr/SKILL.md  # On-demand AI agent skill runbook
├── custom_nodes/flux3_pbr_utils/__init__.py   # Custom ComfyUI nodes (seamless, AlbedoDetailPreserve, Marigold V2, BiRefNet, translucency)
├── workflows/
│   ├── flux2_dev_pbr_2k_native_api.json
│   ├── flux2_dev_pbr_2k_native_transparent_api.json
│   ├── flux2_dev_season_recolor_2k_native_api.json
│   ├── flux2_dev_season_damaged_2k_native_api.json
│   ├── custom_bark_pbr_api.json               # Photo-to-PBR (bark)
│   ├── custom_leaf_pbr_api.json               # Photo-to-PBR (leaf/cutout)
│   ├── flux2_dev_pbr_4k*.json                 # Legacy 4× upscaler workflows
│   ├── flux2_dev_season_*.json                # Legacy seasonal workflows
│   └── flux3_*.json                           # FLUX.3 Klein T2I & PBR workflows
├── web/                                       # Mobile-friendly aiohttp Web UI (cross-platform)
│   ├── server.py
│   ├── index.html
│   ├── start_web.sh
│   └── stop_web.sh
├── scripts/
│   ├── generate_25_trees.py                   # 25-species resume-safe batch generator
│   ├── run_pbr_cli.py                         # Headless single-material CLI
│   ├── run_flux3_cli.py                       # Headless FLUX.3 Klein CLI
│   ├── check_models.py                        # Cross-platform model weight checker
│   ├── tune_params.py                         # Safe workflow parameter inspector & tuner
│   ├── start_windows_5090.ps1                 # Windows RTX 5090 (32 GB) launcher
│   └── stop_windows.ps1                       # Windows clean stopper
├── assets/                                    # README gallery, 25-tree overview & PBR comparisons
├── install_into_comfyui.sh                    # Linux/macOS installer
├── install_windows.ps1                        # Windows installer (RTX 5090 32 GB default)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Troubleshooting

- **`AlbedoDetailPreserve` missing optional inputs / `400` from ComfyUI**: Restart ComfyUI after running the installer so the updated `custom_nodes/flux3_pbr_utils/__init__.py` is loaded.
- **No `4x-PBRify` upscaler in native 2K workflows**: All four `*_2k_native*` workflows omit `4x-PBRify_UpscalerDAT2_V1.pth` and `FluxKVCache` intentionally (`FluxKVCache` breaks `ReferenceLatent` pixel-locking).
- **Web UI reports `comfy_ready: false`**: Confirm ComfyUI is listening on `http://127.0.0.1:8188` and check `comfyui_flux3_web_backend.log` in `/tmp/` (Linux) or `%TEMP%` (Windows).
- **OOM on Windows RTX 5090 (32 GB)**: Lower `BiRefNetMatting.infer_size` with `tune_params.py --birefnet-size 1024`, add `-LowRam` if system RAM is `< 48 GB`, or try `-ClassicLowVram`.
- **Phone cannot reach `:8190`**: Ensure the phone and host share the same Wi-Fi/hotspot and allow TCP port `8190` in your host firewall.

## License

MIT License — see [LICENSE](LICENSE).
