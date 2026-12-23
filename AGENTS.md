# AGENTS.md — FLUX.2 + Marigold V2 Native 2K PBR Studio

Machine-readable guide for AI coding agents (Antigravity, Codex, Claude Code, Cursor, etc.) installing, operating, validating, and modifying parameters in this repository.

See also the on-demand skill runbook: [`.agents/skills/flux-marigold-pbr/SKILL.md`](.agents/skills/flux-marigold-pbr/SKILL.md).

## Architecture Map

| Path | Purpose |
| :--- | :--- |
| `custom_nodes/flux3_pbr_utils/__init__.py` | Custom ComfyUI nodes: `ToroidalSeamlessModelPatch`, `CircularPadLatent`, `CircularPadImage`, `CropBorderImage`, `ImageResizeSquare`, `AlbedoDetailPreserve`, `MarigoldV2PostProcess`, `NormalBlendMacroMicro`, `NormalMapFlipY`, `NormalToHeightPeriodic`, `BiRefNetMatting`, `ApplyMasterAlphaAndBleed`, `MaskPBRMapsForCutout`, `GenerateFoliageTranslucency`, `ImageTilePreview2x2`. |
| `workflows/*_2k_native*.json` | Primary zero-upscaler native `2048×2048` PBR workflows (barks, cutouts, seasonal recolor, subtle damage). |
| `workflows/custom_{bark,leaf}_pbr_api.json` | Photo/URL-to-PBR extraction workflows used by the Web UI **From Image** tab. |
| `workflows/flux2_dev_pbr_4k*.json`, `flux3_*.json` | Legacy 4× upscaler workflows and FLUX.3 Klein T2I/PBR workflows. |
| `web/server.py`, `web/index.html`, `web/start_web.sh`, `web/stop_web.sh` | Mobile-friendly `aiohttp` Web Studio (port `8190`) talking to ComfyUI (`127.0.0.1:8188`). |
| `scripts/generate_25_trees.py` | Resume-safe 25-species botanical PBR batch generator (`TREES` list defines prompts/species). |
| `scripts/run_pbr_cli.py`, `scripts/run_flux3_cli.py` | Headless single-material PBR and FLUX.3 Klein CLI runners. |
| `scripts/tune_params.py` | Safe stdlib parameter inspector/tuner for `workflows/*.json` (enforces invariants before writing). |
| `scripts/check_models.py` | Stdlib checker verifying all required and optional model weights under `<ComfyUI>/models/`. |
| `install_into_comfyui.sh` | Linux/macOS installer into an existing ComfyUI checkout. |
| `install_windows.ps1` | Windows installer with RTX 5090 (32 GB VRAM) DynamicVRAM defaults. |
| `scripts/start_windows_5090.ps1`, `scripts/stop_windows.ps1` | Windows backend + Web UI launcher and clean stopper. |

## Non-Negotiable Invariants

1. **NEVER add `FluxKVCache`** to workflows using `ReferenceLatent` (`flux2_dev_season_recolor_2k_native_api.json`, `flux2_dev_season_damaged_2k_native_api.json`). It breaks pixel-locking (alpha IoU drops from `~1.00` to `~0.68`).
2. **NEVER add `4x-PBRify_UpscalerDAT2_V1.pth`** to any `*_2k_native*` workflow. Those workflows must remain native `2048×2048` zero-upscaler.
3. **NEVER modify `AlbedoDetailPreserve` to add `(nat - nat_low)` onto unblurred `mac`**. Keep true Laplacian frequency separation (`mac_low + s * nat_high * scale + (1 - s) * mac_high`) or `luma_only` ratio transfer with `alpha_mask` normalized convolution; otherwise high-frequency contrast doubles and dark shadows clip to black.
4. **Always restart ComfyUI** after editing `custom_nodes/flux3_pbr_utils/__init__.py` and verify `GET http://127.0.0.1:8188/object_info/AlbedoDetailPreserve` includes `luma_only` and `alpha_mask` in `input.optional`.
5. **Preserve `web/history.db`** and never commit secrets, model weights (`*.safetensors`, `*.pth`), generated datasets (`blender_trees*/`), or private LAN IPs/paths.
6. **Always validate workflows** after editing any JSON (zero dangling references; run `python3 scripts/tune_params.py --workflows-dir workflows --show`).

## Hardware VRAM Profiles

| Profile | GPU / VRAM | ComfyUI Flags | `BiRefNetMatting.infer_size` |
| :--- | :--- | :--- | :--- |
| `high-vram-96gb` | RTX PRO 6000 (`96 GB`) | `--fast fp8_matrix_mult cublas_ops` | `2048` |
| `rtx5090-32gb` | RTX 5090 (`32 GB`, Windows/Linux) | `--enable-dynamic-vram --reserve-vram 2.5 --vram-headroom 1.5 --async-offload 2 --fast fp8_matrix_mult cublas_ops` *(add `--fast-disk` if RAM < 48 GB)* | `1536` |
| `low-vram-24gb` | `24 GB` GPU | `--enable-dynamic-vram --reserve-vram 3.0 --vram-headroom 2.0 --async-offload 2 --cache-none --fast fp8_matrix_mult cublas_ops` | `1024` |

Environment variables honored by all Python scripts and launchers:
- `COMFYUI_DIR` — path to ComfyUI root directory
- `COMFYUI_EXTRA_ARGS` — extra flags appended when scripts auto-launch `main.py`

## Workflow Node ID & Parameter Reference

| Node ID | Class | Key Tunable Inputs | Safe Range / Notes |
| :--- | :--- | :--- | :--- |
| `"4"` | `FluxGuidance` | `guidance` | `3.5–4.5` (default `4.0`) |
| `"5"` | `EmptyFlux2LatentImage` | `width`, `height` | `2048×2048` native (keep `1024×1024` on `recolor` workflow for fast seasonal color field) |
| `"15"` | `RandomNoise` | `noise_seed` | Any integer (overridden by scripts) |
| `"17"` | `Flux2Scheduler` | `steps`, `width`, `height` | `12–28` (default `20`; keep `width`/`height` matching node `"5"`) |
| `"74"` | `AlbedoDetailPreserve` | `blur_sigma`, `detail_strength`, `periodic`, `luma_only`, `alpha_mask` | Bark: `sigma=4.0, str=0.8, periodic=true`; Foliage: `sigma=3.5, str=0.8, periodic=false`; Recolor: `sigma=3.5, str=0.85, luma_only=true, alpha_mask=["305", 0]` |
| `"79"` | `NormalBlendMacroMicro` | `micro_strength`, `blur_sigma` | Bark `0.7`, foliage `0.65` |
| `"80"` | `NormalMapFlipY` | `flip_y` | `false` = OpenGL (Blender), `true` = DirectX (Unreal) |
| `"84"` | `NormalToHeightPeriodic` | `normal_weight`, `low_freq_reg` | Default `0.55` / `0.0004` |
| `"88"` | `BiRefNetMatting` | `infer_size`, `alpha_low_clip`, `alpha_high_clip` | `2048` (96 GB), `1536` (32 GB RTX 5090), `1024` (24 GB); must be multiple of `32` |
| `"97"` | `GenerateFoliageTranslucency` | `strength`, `vein_occlusion`, `wood_suppression` | Default `0.78 / 0.45 / 0.85` |

## Verification Commands

```bash
# Check Python syntax across all modules
python3 -m py_compile custom_nodes/flux3_pbr_utils/__init__.py web/server.py scripts/*.py

# Validate all workflow JSONs and inspect parameters
python3 scripts/tune_params.py --workflows-dir workflows --show

# Verify required model files inside ComfyUI
python3 scripts/check_models.py --comfy-dir /path/to/ComfyUI
```
