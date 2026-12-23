#!/usr/bin/env bash
set -euo pipefail

PID_FILE="/tmp/flux3_web.pid"
LOG_FILE="/tmp/flux3_web.log"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFY_ROOT="${COMFYUI_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$COMFY_ROOT/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python3)"
SERVER_PY="$SCRIPT_DIR/server.py"
PORT="${PORT:-8190}"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "FLUX 3 web server already running (pid=$OLD_PID)"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

nohup "$PYTHON_BIN" "$SERVER_PY" --host 0.0.0.0 --port "$PORT" "$@" \
  </dev/null >"$LOG_FILE" 2>&1 &
NEW_PID=$!
echo "$NEW_PID" >"$PID_FILE"

READY=0
for _ in $(seq 1 30); do
  if ! kill -0 "$NEW_PID" 2>/dev/null; then
    echo "ERROR: FLUX 3 web server exited early. Log:" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done

if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: FLUX 3 web server did not respond on port $PORT within 15s" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  exit 1
fi

echo "FLUX 3 web server started (pid=$NEW_PID, log=$LOG_FILE)"
echo "  http://127.0.0.1:${PORT}"
for ip in $(hostname -I 2>/dev/null || true); do
  if [[ "$ip" != *:* ]]; then
    echo "  http://${ip}:${PORT}"
  fi
done
