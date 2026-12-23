#!/usr/bin/env python3
"""Headless CLI runner for 4K Seamless & Transparent Cutout Blender PBR Textures.

Usage:
    ./run_pbr_cli.py --start --stop-after "weathered rough oak wood planks"
    ./run_pbr_cli.py --model flux2 --res 4k --seed 101 "cracked concrete"
    ./run_pbr_cli.py --transparent --res 4k --seed 404 "autumn oak leaves cluster"
"""
import argparse
import json
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

COMFY_ROOT = os.path.realpath(os.environ.get("COMFYUI_DIR") or os.path.dirname(os.path.realpath(__file__)))
VENV_PYTHON = os.path.join(
    COMFY_ROOT,
    ".venv",
    "Scripts" if os.name == "nt" else "bin",
    "python.exe" if os.name == "nt" else "python",
)
MAIN_PY = os.path.join(COMFY_ROOT, "main.py")
WORKFLOWS_DIR = os.path.join(COMFY_ROOT, "workflows")
SERVER_LOG = os.path.join(tempfile.gettempdir(), "comfyui_flux3_pbr_cli.log")

RES_SIZES = {"1k": 1024, "2k": 2048, "4k": 4096}
SAVE_NODES = {
    "90": "albedo",
    "95": "alpha",
    "91": "normal",
    "92": "displacement",
    "93": "roughness",
    "94": "tile2x2",
}
WORKFLOW_MAP = {
    ("flux3", False): "flux3_pbr_4k_api.json",
    ("flux3", True): "flux3_pbr_4k_transparent_api.json",
    ("flux2", False): "flux2_dev_pbr_4k_api.json",
    ("flux2", True): "flux2_dev_pbr_4k_transparent_api.json",
}


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:2000]}") from exc


def server_up(base):
    try:
        http_json(f"{base}/system_stats", timeout=3)
        return True
    except Exception:
        return False


def tail_log(path, lines=40):
    if not os.path.exists(path):
        return "(log missing)"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-lines:])


def start_server(base):
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    py_exe = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
    extra_args = shlex.split(os.environ.get("COMFYUI_EXTRA_ARGS", ""), posix=(os.name != "nt"))
    cmd = [py_exe, MAIN_PY, "--listen", host, "--port", str(port), "--disable-auto-launch", *extra_args]
    print(f"[pbr-cli] starting ComfyUI server on {base} (log: {SERVER_LOG})", flush=True)
    log_fh = open(SERVER_LOG, "w", encoding="utf-8")
    popen_kwargs = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    proc = subprocess.Popen(
        cmd,
        cwd=COMFY_ROOT,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        **popen_kwargs,
    )
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            log_fh.flush()
            log_fh.close()
            raise RuntimeError(f"ComfyUI exited early (rc={proc.returncode}). Log:\n{tail_log(SERVER_LOG)}")
        if server_up(base):
            print("[pbr-cli] server ready", flush=True)
            return proc, log_fh
        time.sleep(2)
    log_fh.flush()
    raise RuntimeError(f"ComfyUI did not become ready within 180s. Log:\n{tail_log(SERVER_LOG)}")


def stop_server(proc, log_fh):
    if proc is None:
        return
    if proc.poll() is None:
        print(f"[pbr-cli] stopping ComfyUI server (pid={proc.pid})", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if log_fh is not None:
        log_fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="+", help="Material description (e.g. 'weathered oak wood planks')")
    ap.add_argument("-f", "--file", default=None, help="Optional override path to PBR API workflow JSON")
    ap.add_argument("--model", choices=["flux3", "flux2"], default="flux3", help="Base diffusion generator")
    ap.add_argument("--transparent", action="store_true", help="Isolated cutout mode with RGBA transparent foliage alpha")
    ap.add_argument("--res", choices=["1k", "2k", "4k"], default="4k", help="Target PBR texture resolution")
    ap.add_argument("--normal-format", choices=["opengl", "directx"], default="opengl", help="Normal map Y convention (Blender=opengl)")
    ap.add_argument("--seed", type=int, default=-1, help="Random seed (-1 for random)")
    ap.add_argument("--steps", type=int, default=None, help="Sampling steps (default: 16 for flux3, 20 for flux2)")
    ap.add_argument("--prefix", default="pbr", help="Filename prefix (produces <prefix>_albedo, etc.)")
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    ap.add_argument("--start", action="store_true", help="Start ComfyUI if not already running")
    ap.add_argument("--stop-after", action="store_true", help="Stop ComfyUI after run if started here")
    args = ap.parse_args()

    prompt_text = " ".join(args.prompt).strip()
    if not prompt_text:
        sys.exit("ERROR: Prompt cannot be empty.")

    wf_path = args.file or os.path.join(WORKFLOWS_DIR, WORKFLOW_MAP[(args.model, bool(args.transparent))])
    with open(wf_path, "r", encoding="utf-8") as f:
        graph = json.load(f)

    seed = args.seed if args.seed >= 0 else random.randint(0, 2**31 - 1)
    default_steps = 20 if args.model == "flux2" else 16
    steps = max(4, min(50, args.steps if args.steps is not None else default_steps))
    size = RES_SIZES[args.res]

    graph["11"]["inputs"]["prompt"] = prompt_text
    graph["11"]["inputs"]["sampling_mode.seed"] = seed
    if graph.get("6", {}).get("class_type") == "SamplerCustomAdvanced":
        graph["15"]["inputs"]["noise_seed"] = seed
        graph["17"]["inputs"]["steps"] = steps
        if "28" in graph:
            graph["28"]["inputs"]["noise_seed"] = (seed + 1) & 0x7FFFFFFF
    else:
        graph["6"]["inputs"]["seed"] = seed
        graph["6"]["inputs"]["steps"] = steps
        if "25" in graph:
            graph["25"]["inputs"]["seed"] = (seed + 1) & 0x7FFFFFFF
    graph["74"]["inputs"]["size"] = size
    graph["80"]["inputs"]["flip_y"] = (args.normal_format == "directx")

    for nid, map_name in SAVE_NODES.items():
        if nid in graph:
            graph[nid]["inputs"]["filename_prefix"] = f"{args.prefix}_{map_name}"

    base = args.server.rstrip("/")
    proc = None
    log_fh = None
    try:
        if not server_up(base):
            if not args.start:
                sys.exit(f"ERROR: ComfyUI not reachable at {base} (pass --start)")
            proc, log_fh = start_server(base)

        t0 = time.time()
        resp = http_json(f"{base}/prompt", {"prompt": graph, "client_id": "flux_pbr_cli"})
        if resp.get("node_errors"):
            raise RuntimeError(f"Validation failed: {json.dumps(resp)[:1500]}")
        pid = resp.get("prompt_id")
        if not pid:
            raise RuntimeError(f"Missing prompt_id: {resp}")

        print(
            f"[pbr-cli] queued prompt_id={pid} model={args.model} transparent={args.transparent} "
            f"res={args.res} ({size}x{size}) normal={args.normal_format} seed={seed} steps={steps}",
            flush=True,
        )

        while True:
            if proc is not None and proc.poll() is not None:
                log_fh.flush()
                raise RuntimeError(f"ComfyUI died unexpectedly (rc={proc.returncode}). Log:\n{tail_log(SERVER_LOG)}")
            hist = http_json(f"{base}/history/{pid}")
            entry = hist.get(pid)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [str(m) for m in status.get("messages", [])]
                    raise RuntimeError("Execution failed:\n" + "\n".join(msgs[-15:]))
                if not status.get("completed", True) and not entry.get("outputs"):
                    time.sleep(2.0)
                    continue
                outputs = entry.get("outputs", {})
                upsampled_txt = outputs.get("13", {}).get("text")
                if isinstance(upsampled_txt, list) and upsampled_txt:
                    print(f"[pbr-cli] upsampled_prompt: {upsampled_txt[0]}", flush=True)
                elapsed = time.time() - t0
                print(f"[pbr-cli] completed in {elapsed:.2f}s", flush=True)
                for nid, map_name in SAVE_NODES.items():
                    imgs = outputs.get(nid, {}).get("images") or []
                    if imgs:
                        p = os.path.join(COMFY_ROOT, "output", imgs[0].get("subfolder", ""), imgs[0]["filename"])
                        print(f"{map_name}: {p}", flush=True)
                return
            time.sleep(2.0)
    finally:
        if args.stop_after and proc is not None:
            stop_server(proc, log_fh)
        elif log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[pbr-cli] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
