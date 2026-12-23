#!/usr/bin/env python3
"""Verify required and optional model weights exist under <ComfyUI>/models/.

Pure Python stdlib — safe to run on Linux, macOS, and Windows before starting ComfyUI.
"""
from __future__ import annotations

import argparse
import os
import sys

REQUIRED_MODELS = [
    ("diffusion_models/flux2_dev_fp8mixed.safetensors", "FLUX.2 [dev] 32B FP8 generator"),
    ("diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", "Marigold V2 20B backbone"),
    ("text_encoders/mistral_3_small_flux2_fp8.safetensors", "FLUX.2 text encoder (FP8)"),
    ("text_encoders/qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors", "Local prompt upsampler (w4a8)"),
    ("vae/flux2-vae.safetensors", "FLUX.2 VAE"),
    ("vae/marigold_v2_albedo_vae.safetensors", "Marigold V2 albedo VAE"),
    ("vae/marigold_v2_normals_vae.safetensors", "Marigold V2 normals VAE"),
    ("loras/marigold_v2_albedo.safetensors", "Marigold V2 albedo LoRA"),
    ("loras/marigold_v2_normals.safetensors", "Marigold V2 normals LoRA"),
    ("embeddings/marigold_v2_albedo_conditioning.safetensors", "Marigold V2 albedo conditioning"),
    ("embeddings/marigold_v2_normals_conditioning.safetensors", "Marigold V2 normals conditioning"),
    ("upscale_models/PBRify/1x-PBRify_NormalV3.pth", "1x-PBRify micro normal extractor"),
    ("upscale_models/PBRify/1x-PBRify_Height.pth", "1x-PBRify micro height extractor"),
    ("upscale_models/PBRify/1x-PBRify_RoughnessV2.pth", "1x-PBRify roughness extractor"),
    ("birefnet/BiRefNet_HR-matting/model.safetensors", "BiRefNet HR matting weights"),
    ("birefnet/BiRefNet_HR-matting/config.json", "BiRefNet HR matting config"),
    ("birefnet/BiRefNet_HR-matting/birefnet.py", "BiRefNet HR matting code"),
    ("birefnet/BiRefNet_HR-matting/BiRefNet_config.py", "BiRefNet HR matting config code"),
]

OPTIONAL_MODELS = [
    ("diffusion_models/flux3-image-klein-bf16.safetensors", "FLUX.3 Klein T2I/PBR workflows"),
    ("text_encoders/qwen3vl_4b_bf16.safetensors", "FLUX.3 Klein text encoder"),
    ("vae/marigold_v2_depth_log_stage2_vae.safetensors", "Marigold V2 depth VAE"),
    ("loras/marigold_v2_depth_log_stage2.safetensors", "Marigold V2 depth LoRA"),
    ("embeddings/marigold_v2_depth_conditioning.safetensors", "Marigold V2 depth conditioning"),
    ("upscale_models/PBRify/4x-PBRify_UpscalerDAT2_V1.pth", "Legacy 4x upscaler (4K workflows only)"),
]


def fmt_size(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:6.1f} {unit}" if unit != "B" else f"{int(val):6d} B"
        val /= 1024.0
    return f"{val:.1f} TB"


def resolve_comfy_dir(arg_dir: str | None) -> str:
    if arg_dir:
        return os.path.realpath(arg_dir)
    env_dir = os.environ.get("COMFYUI_DIR")
    if env_dir:
        return os.path.realpath(env_dir)
    here = os.path.dirname(os.path.realpath(__file__))
    if os.path.isfile(os.path.join(here, "main.py")):
        return here
    parent = os.path.dirname(here)
    if os.path.isfile(os.path.join(parent, "main.py")):
        return parent
    return here


def check_group(models_root: str, items: list[tuple[str, str]], label: str) -> tuple[int, int]:
    print(f"\n=== {label} ===")
    ok_count = 0
    for rel, purpose in items:
        full = os.path.join(models_root, *rel.split("/"))
        if os.path.isfile(full):
            size_str = fmt_size(os.path.getsize(full))
            print(f"  [OK]      {size_str}  {rel}  ({purpose})")
            ok_count += 1
        else:
            print(f"  [MISSING] {'':9s}  {rel}  ({purpose})")
    return ok_count, len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comfy-dir", default=None, help="Path to ComfyUI root directory (or set COMFYUI_DIR)")
    args = ap.parse_args()

    comfy_dir = resolve_comfy_dir(args.comfy_dir)
    models_root = os.path.join(comfy_dir, "models")
    print(f"Checking models under: {models_root}")

    if not os.path.isdir(models_root):
        print(f"ERROR: models directory does not exist: {models_root}", file=sys.stderr)
        return 1

    req_ok, req_total = check_group(models_root, REQUIRED_MODELS, "REQUIRED MODELS (Native 2K PBR + Trees + From Image)")
    opt_ok, opt_total = check_group(models_root, OPTIONAL_MODELS, "OPTIONAL MODELS (FLUX.3 Klein / Depth / Legacy 4K)")

    print(f"\nSummary: required {req_ok}/{req_total}, optional {opt_ok}/{opt_total}")
    if req_ok < req_total:
        print("One or more REQUIRED models are missing. Download them before running native 2K PBR workflows.")
        return 1
    print("All required models are present!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
