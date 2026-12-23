# FLUX.2 + Marigold V2 Native 2K PBR Studio

Generate **native `2048×2048` seamless PBR textures** and **pixel-locked botanical foliage cutout atlases** formatted directly for **Blender Node Wrangler**, powered by **ComfyUI**, **FLUX.2 [dev] 32B FP8**, **Marigold V2 20B**, **1x-PBRify**, and **BiRefNet HR Matting** — with zero 4× AI upscaler blur.

Includes:
- **Custom ComfyUI nodes** (`custom_nodes/flux3_pbr_utils/__init__.py`): toroidal seamless sampling/decoding, `AlbedoDetailPreserve` (Laplacian frequency separation + mask-aware luminance transfer), Marigold V2 post-processing, macro+micro normal blending, periodic FFT normal-to-16-bit displacement, BiRefNet HR matting with edge bleed, and foliage translucency generation.
- **Mobile-friendly Web Studio** (`web/`): **Text-to-Image**, **PBR Studio**, and **From Image** (upload or paste a public URL for a bark/leaf photo to extract full PBR maps), persistent SQLite history with per-item/bulk delete, and a **Clean VRAM** button.
- **25-Species Botanical Tree Batch Generator** (`scripts/generate_25_trees.py`): produces 2 distinct seamless bark sets, 4 pixel-locked leaf seasons (`summer`, `spring`, `autumn`, subtle `damaged`), 4 pixel-locked leaf cluster seasons, fruit/flower cutouts (where applicable), and 5-twig bare atlases per species — resume-safe with contact sheets.
- **Headless CLI Runners** (`scripts/run_pbr_cli.py`, `scripts/run_flux3_cli.py`) for single PBR sets or FLUX.3 Klein image generation.

---

## Native 2K vs. Legacy 4K Upscaled

Earlier workflows generated at `1024×1024` and relied on `4x-PBRify_UpscalerDAT2_V1.pth` to reach `4096×4096`, causing painterly/blobby artifacts at close zoom. Switching to native `2048×2048` generation + true frequency-separated `AlbedoDetailPreserve` preserves genuine bark fibers, lichen, moss, and razor-sharp tertiary leaf veins — and using mask-aware `luma_only` transfer for `spring`/`autumn` keeps woody twigs completely natural while cutting seasonal edit time from ~240s to ~39s.

### Bark Comparison (100% Zoom)
![Old 4K upscaled vs Native 2K bark comparison](assets/zoom_compare_bark_2k_native.png)

### Foliage & Seasonal Recolor Comparison (100% Zoom on `#808080`)
![Native 2K leaf and cluster seasonal comparison](assets/zoom_compare_leaf_2k_native.png)

---

## Hardware & Tested Environment

| Component | Tested Configuration |
| :--- | :--- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q (`96 GB` VRAM) |
| Peak VRAM | `~74.6 GB` with FLUX.2 + Marigold V2 resident (lower-VRAM GPUs work via ComfyUI dynamic VRAM offloading, at slower speeds) |
| Python / PyTorch | Python `3.12.3`, PyTorch `2.14.1+cu130`, CUDA `13.0` |
| Key Packages | `aiohttp 3.14.5`, `Pillow 13.0.0`, `numpy 2.5.4`, `timm 1.0.32`, `transformers 5.27.0` |
| ComfyUI Commit | `c21722a1c` |

---

## Step 1: Install ComfyUI & Custom Nodes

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

## Step 2: Download & Place Required Models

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

---

## Step 3: Start ComfyUI Backend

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

## Step 4: Run the Mobile Web UI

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

### Web UI Tabs
1. **Generate (T2I)**: quick FLUX.3 Klein image generation with aspect-ratio presets and saved history.
2. **PBR Studio**: prompt-driven seamless materials or transparent foliage cutouts (`Color`, `Alpha`, `NormalGL`, 16-bit `Displacement`, `Roughness`, `Translucency`, `Tile2x2`), with OpenGL/DirectX normal selector and downloadable Blender ZIP.
3. **From Image**: upload a local bark/leaf photo or paste a public HTTP(S) image URL to extract PBR maps directly (blocks non-global/local IPs for SSRF safety; auto-applies EXIF orientation, square crop for bark, and 8% white padding for leaves).
4. **Clean VRAM** & **Delete / Delete All** history controls.

---

## Step 5: CLI Runners & 25-Tree Botanical Batch Generator

### 25-Species Tree Library (Native 2K)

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

### Output Structure (Blender Node Wrangler Ready)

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

### Single-Material & T2I CLI Runners

```bash
# Single PBR texture set (starts/stops ComfyUI if you pass --start --stop-after)
.venv/bin/python run_pbr_cli.py --model flux2 --res 2k --seed 101 "deeply fissured oak bark"
.venv/bin/python run_pbr_cli.py --model flux2 --transparent --res 2k --seed 404 "oak leaf cluster"

# FLUX.3 Klein text-to-image
.venv/bin/python run_flux3_cli.py --seed 42 --steps 16 --resolution 3:2 "mossy old-growth forest"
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
├── web/                                       # Mobile-friendly aiohttp Web UI
│   ├── server.py
│   ├── index.html
│   ├── start_web.sh
│   └── stop_web.sh
├── scripts/
│   ├── generate_25_trees.py                   # 25-species resume-safe batch generator
│   ├── run_pbr_cli.py                         # Headless single-material CLI
│   └── run_flux3_cli.py                       # Headless FLUX.3 Klein CLI
├── assets/                                    # README 100%-zoom visual comparisons
├── install_into_comfyui.sh
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Troubleshooting

- **`AlbedoDetailPreserve` missing optional inputs / `400` from ComfyUI**: Restart ComfyUI after running `./install_into_comfyui.sh` so the updated `custom_nodes/flux3_pbr_utils/__init__.py` is loaded.
- **No `4x-PBRify` upscaler in native 2K workflows**: All four `*_2k_native*` workflows omit `4x-PBRify_UpscalerDAT2_V1.pth` and `FluxKVCache` intentionally (`FluxKVCache` breaks `ReferenceLatent` pixel-locking).
- **Web UI reports `comfy_ready: false`**: Confirm ComfyUI is listening on `http://127.0.0.1:8188` and check `/tmp/comfyui_flux3_web_backend.log`.
- **Phone cannot reach `:8190`**: Ensure the phone and host share the same Wi-Fi/hotspot and allow TCP port `8190` in your host firewall.

## License

MIT License — see [LICENSE](LICENSE).
