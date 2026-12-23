#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-${COMFYUI_DIR:-}}"

if [[ -z "$TARGET_DIR" ]]; then
  echo "Usage: $0 <path/to/ComfyUI>" >&2
  echo "   or: COMFYUI_DIR=/path/to/ComfyUI $0" >&2
  exit 1
fi

TARGET_DIR="$(cd "$TARGET_DIR" && pwd)"
if [[ ! -f "$TARGET_DIR/main.py" ]]; then
  echo "ERROR: $TARGET_DIR does not look like a ComfyUI installation (main.py not found)." >&2
  exit 1
fi

echo "Installing FLUX.2 + Marigold V2 PBR Studio into: $TARGET_DIR"

mkdir -p "$TARGET_DIR/custom_nodes/flux3_pbr_utils" \
         "$TARGET_DIR/workflows" \
         "$TARGET_DIR/web"

cp -v "$REPO_DIR/custom_nodes/flux3_pbr_utils/__init__.py" \
      "$TARGET_DIR/custom_nodes/flux3_pbr_utils/__init__.py"

cp -v "$REPO_DIR"/workflows/*.json "$TARGET_DIR/workflows/"

# Preserve existing web/history.db and web/thumbs/ if present
cp -v "$REPO_DIR/web/server.py" \
      "$REPO_DIR/web/index.html" \
      "$REPO_DIR/web/start_web.sh" \
      "$REPO_DIR/web/stop_web.sh" \
      "$TARGET_DIR/web/"
chmod +x "$TARGET_DIR/web/start_web.sh" "$TARGET_DIR/web/stop_web.sh"

cp -v "$REPO_DIR"/scripts/*.py "$TARGET_DIR/"
chmod +x "$TARGET_DIR/generate_25_trees.py" \
         "$TARGET_DIR/run_pbr_cli.py" \
         "$TARGET_DIR/run_flux3_cli.py"

echo ""
echo "Done! Next steps:"
echo "  1. Ensure ComfyUI-MakeSeamlessTexture is cloned into $TARGET_DIR/custom_nodes/"
echo "  2. Place required models under $TARGET_DIR/models/ (see README.md)"
echo "  3. Start ComfyUI and run: $TARGET_DIR/web/start_web.sh"
