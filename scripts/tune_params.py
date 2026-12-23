#!/usr/bin/env python3
"""Safe parameter inspector & tuner for FLUX.2 + Marigold V2 PBR workflows.

Pure Python stdlib CLI designed for both humans and AI agents. Validates that
all node links remain intact and enforces native 2K invariants (no 4x-PBRify
and no FluxKVCache inside *_2k_native* workflows) before writing changes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

VRAM_PROFILES = {
    "high-vram-96gb": {
        "birefnet_infer_size": 2048,
        "recommended_flags": "--fast fp8_matrix_mult cublas_ops",
        "notes": "All models can stay resident (~74.6 GB peak).",
    },
    "rtx5090-32gb": {
        "birefnet_infer_size": 1536,
        "recommended_flags": "--enable-dynamic-vram --reserve-vram 2.5 --vram-headroom 1.5 --async-offload 2 --fast fp8_matrix_mult cublas_ops",
        "notes": "RTX 5090 32 GB Windows/Linux; add --fast-disk if system RAM < 48 GB.",
    },
    "low-vram-24gb": {
        "birefnet_infer_size": 1024,
        "recommended_flags": "--enable-dynamic-vram --reserve-vram 3.0 --vram-headroom 2.0 --async-offload 2 --cache-none --fast fp8_matrix_mult cublas_ops",
        "notes": "24 GB GPUs; expects slower offloading and smaller BiRefNet working size.",
    },
}

NATIVE_2K_WORKFLOWS = {
    "flux2_dev_pbr_2k_native_api.json",
    "flux2_dev_pbr_2k_native_transparent_api.json",
    "flux2_dev_season_recolor_2k_native_api.json",
    "flux2_dev_season_damaged_2k_native_api.json",
}

BARK_ADP_WORKFLOWS = {"flux2_dev_pbr_2k_native_api.json", "custom_bark_pbr_api.json"}
FOLIAGE_ADP_WORKFLOWS = {
    "flux2_dev_pbr_2k_native_transparent_api.json",
    "flux2_dev_season_recolor_2k_native_api.json",
    "flux2_dev_season_damaged_2k_native_api.json",
    "custom_leaf_pbr_api.json",
}


def resolve_workflows_dir(comfy_dir: str | None, workflows_dir: str | None) -> str:
    if workflows_dir:
        return os.path.realpath(workflows_dir)
    if comfy_dir:
        return os.path.join(os.path.realpath(comfy_dir), "workflows")
    env_dir = os.environ.get("COMFYUI_DIR")
    if env_dir:
        return os.path.join(os.path.realpath(env_dir), "workflows")
    here = os.path.dirname(os.path.realpath(__file__))
    for cand in (os.path.join(here, "workflows"), os.path.join(os.path.dirname(here), "workflows")):
        if os.path.isdir(cand):
            return cand
    raise SystemExit("ERROR: Could not locate workflows/ directory. Pass --workflows-dir or --comfy-dir.")


def validate_graph(wf_name: str, graph: dict) -> None:
    keys = set(graph.keys())
    raw = json.dumps(graph)
    if "_2k_native" in wf_name:
        if "4x-PBRify" in raw:
            raise ValueError(f"Invariant violation: 4x-PBRify found in {wf_name}")
        if "FluxKVCache" in raw:
            raise ValueError(f"Invariant violation: FluxKVCache found in {wf_name}")
    for nid, node in graph.items():
        if not isinstance(node, dict):
            continue
        for k, v in node.get("inputs", {}).items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int):
                if v[0] not in keys:
                    raise ValueError(f"Dangling reference in {wf_name}: node {nid}.{k} -> {v[0]}")


def summarize_graph(wf_name: str, graph: dict) -> str:
    parts = []
    if "4" in graph and graph["4"].get("class_type") == "FluxGuidance":
        parts.append(f"guidance={graph['4']['inputs'].get('guidance')}")
    if "5" in graph and "width" in graph["5"].get("inputs", {}):
        inp = graph["5"]["inputs"]
        parts.append(f"res={inp.get('width')}x{inp.get('height')}")
    if "17" in graph and "steps" in graph["17"].get("inputs", {}):
        parts.append(f"steps={graph['17']['inputs'].get('steps')}")
    if "74" in graph and graph["74"].get("class_type") == "AlbedoDetailPreserve":
        inp = graph["74"]["inputs"]
        parts.append(f"adp(sigma={inp.get('blur_sigma')},str={inp.get('detail_strength')},luma={inp.get('luma_only', False)})")
    if "80" in graph and graph["80"].get("class_type") == "NormalMapFlipY":
        fmt = "directx" if graph["80"]["inputs"].get("flip_y") else "opengl"
        parts.append(f"normal={fmt}")
    if "88" in graph and graph["88"].get("class_type") == "BiRefNetMatting":
        parts.append(f"birefnet={graph['88']['inputs'].get('infer_size')}")
    if "97" in graph and graph["97"].get("class_type") == "GenerateFoliageTranslucency":
        parts.append(f"transl={graph['97']['inputs'].get('strength')}")
    return f"  {wf_name:46s} " + (", ".join(parts) if parts else "(no tuned nodes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comfy-dir", default=None, help="Path to ComfyUI root directory")
    ap.add_argument("--workflows-dir", default=None, help="Path to workflows/ directory")
    ap.add_argument("--show", action="store_true", help="Print current parameters without modifying files")
    ap.add_argument("--vram-profile", choices=sorted(VRAM_PROFILES.keys()), default=None)
    ap.add_argument("--steps", type=int, default=None, help="Set FLUX.2 steps on native 2K workflows")
    ap.add_argument("--guidance", type=float, default=None, help="Set FluxGuidance on native 2K workflows")
    ap.add_argument("--normal-format", choices=("opengl", "directx"), default=None, help="Set NormalMapFlipY across PBR workflows")
    ap.add_argument("--blur-sigma-bark", type=float, default=None, help="Set AlbedoDetailPreserve blur_sigma for bark workflows")
    ap.add_argument("--blur-sigma-foliage", type=float, default=None, help="Set AlbedoDetailPreserve blur_sigma for foliage workflows")
    ap.add_argument("--detail-strength", type=float, default=None, help="Set AlbedoDetailPreserve detail_strength (0.0-1.0)")
    ap.add_argument("--birefnet-size", type=int, default=None, help="Set BiRefNetMatting infer_size")
    ap.add_argument("--translucency-strength", type=float, default=None, help="Set GenerateFoliageTranslucency strength")
    ap.add_argument("--dry-run", action="store_true", help="Validate changes without writing files")
    args = ap.parse_args()

    wf_dir = resolve_workflows_dir(args.comfy_dir, args.workflows_dir)
    paths = sorted(glob.glob(os.path.join(wf_dir, "*.json")))
    if not paths:
        print(f"ERROR: No JSON workflows found in {wf_dir}", file=sys.stderr)
        return 1

    # Validate inputs
    if args.steps is not None and not (1 <= args.steps <= 100):
        raise SystemExit("ERROR: --steps must be between 1 and 100.")
    if args.detail_strength is not None and not (0.0 <= args.detail_strength <= 1.0):
        raise SystemExit("ERROR: --detail-strength must be between 0.0 and 1.0.")
    if args.translucency_strength is not None and not (0.0 <= args.translucency_strength <= 1.5):
        raise SystemExit("ERROR: --translucency-strength must be between 0.0 and 1.5.")
    if args.birefnet_size is not None and args.birefnet_size % 32 != 0:
        raise SystemExit("ERROR: --birefnet-size must be a multiple of 32 (e.g. 1024, 1536, 2048).")

    birefnet_target = args.birefnet_size
    if args.vram_profile and birefnet_target is None:
        birefnet_target = VRAM_PROFILES[args.vram_profile]["birefnet_infer_size"]

    mutating = any([
        args.vram_profile,
        args.steps is not None,
        args.guidance is not None,
        args.normal_format is not None,
        args.blur_sigma_bark is not None,
        args.blur_sigma_foliage is not None,
        args.detail_strength is not None,
        birefnet_target is not None,
        args.translucency_strength is not None,
    ])

    if args.show or not mutating:
        print(f"Workflows in: {wf_dir}")
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                g = json.load(f)
            validate_graph(os.path.basename(p), g)
            print(summarize_graph(os.path.basename(p), g))
        if not mutating:
            print("\nTip: pass --vram-profile rtx5090-32gb, --steps 16, --normal-format directx, etc.")
        return 0

    changed_files = 0
    for p in paths:
        wf_name = os.path.basename(p)
        with open(p, "r", encoding="utf-8") as f:
            g = json.load(f)
        changed = False

        if args.steps is not None and wf_name in NATIVE_2K_WORKFLOWS and "17" in g and "steps" in g["17"].get("inputs", {}):
            if g["17"]["inputs"]["steps"] != args.steps:
                g["17"]["inputs"]["steps"] = args.steps
                changed = True

        if args.guidance is not None and wf_name in NATIVE_2K_WORKFLOWS and "4" in g and g["4"].get("class_type") == "FluxGuidance":
            if g["4"]["inputs"]["guidance"] != args.guidance:
                g["4"]["inputs"]["guidance"] = args.guidance
                changed = True

        if args.normal_format is not None and "80" in g and g["80"].get("class_type") == "NormalMapFlipY":
            flip_y = (args.normal_format == "directx")
            if g["80"]["inputs"].get("flip_y") != flip_y:
                g["80"]["inputs"]["flip_y"] = flip_y
                changed = True

        if "74" in g and g["74"].get("class_type") == "AlbedoDetailPreserve":
            inp = g["74"]["inputs"]
            if args.blur_sigma_bark is not None and wf_name in BARK_ADP_WORKFLOWS and inp.get("blur_sigma") != args.blur_sigma_bark:
                inp["blur_sigma"] = args.blur_sigma_bark
                changed = True
            if args.blur_sigma_foliage is not None and wf_name in FOLIAGE_ADP_WORKFLOWS and inp.get("blur_sigma") != args.blur_sigma_foliage:
                inp["blur_sigma"] = args.blur_sigma_foliage
                changed = True
            if args.detail_strength is not None and inp.get("detail_strength") != args.detail_strength:
                inp["detail_strength"] = args.detail_strength
                changed = True

        if birefnet_target is not None and "88" in g and g["88"].get("class_type") == "BiRefNetMatting":
            if g["88"]["inputs"].get("infer_size") != birefnet_target:
                g["88"]["inputs"]["infer_size"] = birefnet_target
                changed = True

        if args.translucency_strength is not None and "97" in g and g["97"].get("class_type") == "GenerateFoliageTranslucency":
            if g["97"]["inputs"].get("strength") != args.translucency_strength:
                g["97"]["inputs"]["strength"] = args.translucency_strength
                changed = True

        if changed:
            validate_graph(wf_name, g)
            changed_files += 1
            if args.dry_run:
                print(f"[DRY-RUN] Would update {wf_name}")
            else:
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(g, f, indent=2)
                    f.write("\n")
                print(f"[UPDATED] {summarize_graph(wf_name, g)}")

    print(f"\nDone: {changed_files} workflow(s) {'would be ' if args.dry_run else ''}updated.")
    if args.vram_profile:
        prof = VRAM_PROFILES[args.vram_profile]
        print(f"Recommended ComfyUI flags for '{args.vram_profile}':")
        print(f"  {prof['recommended_flags']}")
        print(f"Note: {prof['notes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
