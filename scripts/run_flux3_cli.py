#!/usr/bin/env python3
"""Headless CLI runner for FLUX 3 Image Klein via ComfyUI API.

Usage:
    ./run_flux3_cli.py --start --stop-after "a red fox in fresh snow at sunrise"
    ./run_flux3_cli.py --no-upsample "Full-color outdoor photograph, ..."
    ./run_flux3_cli.py --seed 42 --steps 16 --resolution 3:2 --prefix my_test "prompt"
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

COMFY_ROOT = os.path.realpath(os.environ.get("COMFYUI_DIR") or os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(
    COMFY_ROOT,
    ".venv",
    "Scripts" if os.name == "nt" else "bin",
    "python.exe" if os.name == "nt" else "python",
)
MAIN_PY = os.path.join(COMFY_ROOT, "main.py")
WORKFLOWS_DIR = os.path.join(COMFY_ROOT, "workflows")
DEFAULT_UPSAMPLED = os.path.join(WORKFLOWS_DIR, "flux3_klein_t2i_upsampled_api.json")
DEFAULT_DIRECT = os.path.join(WORKFLOWS_DIR, "flux3_klein_t2i_api.json")
SERVER_LOG = os.path.join(tempfile.gettempdir(), "comfyui_flux3_cli.log")

RESOLUTIONS = {
    "1:1": (1024, 1024),
    "3:2": (1152, 768),
    "2:3": (768, 1152),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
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
        return "(log file missing)"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.readlines()
    return "".join(content[-lines:])


def start_server(base):
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8188
    py_exe = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
    extra_args = shlex.split(os.environ.get("COMFYUI_EXTRA_ARGS", ""), posix=(os.name != "nt"))
    cmd = [
        py_exe,
        MAIN_PY,
        "--listen",
        host,
        "--port",
        str(port),
        "--disable-auto-launch",
        *extra_args,
    ]
    print(f"[flux3-cli] starting ComfyUI server on {base} (log: {SERVER_LOG})", flush=True)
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
            raise RuntimeError(
                f"ComfyUI server exited early (rc={proc.returncode}). Log tail:\n{tail_log(SERVER_LOG)}"
            )
        if server_up(base):
            print("[flux3-cli] server ready", flush=True)
            return proc, log_fh
        time.sleep(2)
    log_fh.flush()
    raise RuntimeError(f"ComfyUI server did not become ready within 180s. Log tail:\n{tail_log(SERVER_LOG)}")


def stop_server(proc, log_fh):
    if proc is None:
        return
    if proc.poll() is None:
        print(f"[flux3-cli] stopping ComfyUI server (pid={proc.pid})", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if log_fh is not None:
        log_fh.close()


def nodes_of_class(graph, cls):
    return [nid for nid, node in graph.items() if isinstance(node, dict) and node.get("class_type") == cls]


def link_source(graph, node_id, key):
    src = graph[node_id]["inputs"].get(key)
    return src[0] if isinstance(src, list) and src else None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("prompt", nargs="*", help="Prompt text")
    ap.add_argument("-f", "--file", help="Path to ComfyUI API workflow JSON")
    ap.add_argument(
        "--no-upsample",
        action="store_true",
        help="Use direct workflow without Qwen3.5 prompt upsampler",
    )
    ap.add_argument("--seed", type=int, default=-1, help="Random seed (-1 for random)")
    ap.add_argument("--steps", type=int, help="Sampling steps (default: workflow value, 16)")
    ap.add_argument("--cfg", type=float, help="CFG scale (default: workflow value, 1.0)")
    ap.add_argument("--resolution", choices=sorted(RESOLUTIONS), help="Preset resolution")
    ap.add_argument("--width", type=int, help="Output width (multiple of 16)")
    ap.add_argument("--height", type=int, help="Output height (multiple of 16)")
    ap.add_argument("--prefix", help="SaveImage filename prefix")
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    ap.add_argument("--start", action="store_true", help="Start ComfyUI server if not already running")
    ap.add_argument(
        "--stop-after",
        action="store_true",
        help="Stop the ComfyUI server after completion (only if started by this invocation)",
    )
    args = ap.parse_args()

    wf_path = args.file or (DEFAULT_DIRECT if args.no_upsample else DEFAULT_UPSAMPLED)
    with open(wf_path, "r", encoding="utf-8") as f:
        graph = json.load(f)

    ks_ids = nodes_of_class(graph, "KSampler")
    if not ks_ids:
        sys.exit(f"ERROR: No KSampler node found in {wf_path}")
    ks_id = ks_ids[0]
    ksi = graph[ks_id]["inputs"]

    seed = args.seed if args.seed >= 0 else random.randint(0, 2**31 - 1)
    ksi["seed"] = seed
    if args.steps is not None:
        ksi["steps"] = args.steps
    if args.cfg is not None:
        ksi["cfg"] = args.cfg

    tg_ids = nodes_of_class(graph, "TextGenerateV2")
    for tg_id in tg_ids:
        if "sampling_mode.seed" in graph[tg_id]["inputs"]:
            graph[tg_id]["inputs"]["sampling_mode.seed"] = seed

    lat_ids = nodes_of_class(graph, "EmptyFlux2LatentImage") or nodes_of_class(graph, "EmptyLatentImage")
    ms_ids = nodes_of_class(graph, "ModelSamplingFlux")

    target_w = None
    target_h = None
    if args.resolution:
        target_w, target_h = RESOLUTIONS[args.resolution]
    if args.width is not None:
        target_w = args.width
    if args.height is not None:
        target_h = args.height

    if target_w is not None or target_h is not None:
        for lat_id in lat_ids:
            if target_w is not None:
                graph[lat_id]["inputs"]["width"] = target_w
            if target_h is not None:
                graph[lat_id]["inputs"]["height"] = target_h
        for ms_id in ms_ids:
            if target_w is not None:
                graph[ms_id]["inputs"]["width"] = target_w
            if target_h is not None:
                graph[ms_id]["inputs"]["height"] = target_h

    prompt_text = " ".join(args.prompt).strip()
    if not prompt_text:
        sys.exit("ERROR: Prompt text is required.")

    if tg_ids and not args.no_upsample:
        graph[tg_ids[0]]["inputs"]["prompt"] = prompt_text
    else:
        pos_id = link_source(graph, ks_id, "positive")
        if not pos_id:
            sys.exit("ERROR: Could not locate positive prompt node linked to KSampler.")
        graph[pos_id]["inputs"]["text"] = prompt_text

    if args.prefix:
        for sv_id in nodes_of_class(graph, "SaveImage"):
            graph[sv_id]["inputs"]["filename_prefix"] = args.prefix

    base = args.server.rstrip("/")
    proc = None
    log_fh = None
    try:
        if not server_up(base):
            if not args.start:
                sys.exit(f"ERROR: ComfyUI server is not reachable at {base} (pass --start to launch it).")
            proc, log_fh = start_server(base)

        t0 = time.time()
        resp = http_json(f"{base}/prompt", {"prompt": graph, "client_id": "flux3_cli"})
        pid = resp.get("prompt_id")
        if not pid:
            raise RuntimeError(f"Prompt submission did not return prompt_id: {resp}")

        if lat_ids:
            w = graph[lat_ids[0]]["inputs"].get("width", "?")
            h = graph[lat_ids[0]]["inputs"].get("height", "?")
            dim = f"{w}x{h}"
        else:
            dim = "?"
        mode = "upsampled" if (tg_ids and not args.no_upsample) else "direct"
        print(
            f"[flux3-cli] queued prompt_id={pid} mode={mode} seed={seed} steps={ksi['steps']} cfg={ksi['cfg']} dim={dim}",
            flush=True,
        )

        while True:
            if proc is not None and proc.poll() is not None:
                log_fh.flush()
                raise RuntimeError(
                    f"ComfyUI server died unexpectedly (rc={proc.returncode}). Log tail:\n{tail_log(SERVER_LOG)}"
                )
            hist = http_json(f"{base}/history/{pid}")
            entry = hist.get(pid)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [str(m) for m in status.get("messages", [])]
                    raise RuntimeError("Execution failed:\n" + "\n".join(msgs[-15:]))
                if not status.get("completed", True) and not entry.get("outputs"):
                    time.sleep(1.5)
                    continue
                outs = []
                for node_out in entry.get("outputs", {}).values():
                    if "text" in node_out and isinstance(node_out["text"], list):
                        for txt in node_out["text"]:
                            print(f"[flux3-cli] text_output: {txt}", flush=True)
                    for img in node_out.get("images", []) or []:
                        outs.append(os.path.join(COMFY_ROOT, "output", img.get("subfolder", ""), img["filename"]))
                if not outs:
                    raise RuntimeError(f"Execution completed without saved image outputs: {entry}")
                elapsed = time.time() - t0
                print(f"[flux3-cli] completed in {elapsed:.2f}s", flush=True)
                for p in outs:
                    print(p, flush=True)
                return
            time.sleep(1.5)
    finally:
        if args.stop_after and proc is not None:
            stop_server(proc, log_fh)
        elif log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[flux3-cli] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
