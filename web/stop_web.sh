#!/usr/bin/env bash
set -euo pipefail

PID_FILE="/tmp/flux3_web.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "FLUX 3 web server is not running (no PID file)"
  exit 0
fi

PID="$(cat "$PID_FILE" 2>/dev/null || true)"
if [[ -z "$PID" ]] || ! kill -0 "$PID" 2>/dev/null; then
  echo "FLUX 3 web server is not running (stale PID file)"
  rm -f "$PID_FILE"
  exit 0
fi

kill -TERM "$PID"
for _ in $(seq 1 30); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "FLUX 3 web server stopped (pid=$PID)"
    exit 0
  fi
  sleep 0.5
done

echo "Force-killing FLUX 3 web server (pid=$PID)"
kill -KILL "$PID" 2>/dev/null || true
rm -f "$PID_FILE"
