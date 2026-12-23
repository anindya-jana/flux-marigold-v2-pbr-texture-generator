#!/usr/bin/env python3
"""Mobile-friendly local web server for FLUX 3 / FLUX.2 [dev] Blender PBR Studio via ComfyUI."""
import argparse
import asyncio
from datetime import datetime, timezone
import io
import ipaddress
import json
import logging
import mimetypes
import os
import random
import re
import shlex
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
import zipfile

from aiohttp import WSMsgType, web
import aiohttp
import numpy as np
from PIL import Image, ImageOps

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOG = logging.getLogger("flux3-web")
mimetypes.add_type("image/webp", ".webp")

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
COMFY_ROOT = os.path.realpath(os.environ.get("COMFYUI_DIR") or os.path.dirname(WEB_DIR))
DB_PATH = os.path.join(WEB_DIR, "history.db")
THUMBS_DIR = os.path.join(WEB_DIR, "thumbs")
OUTPUT_DIR = os.path.join(COMFY_ROOT, "output")
INPUT_DIR = os.path.join(COMFY_ROOT, "input")
WORKFLOWS_DIR = os.path.join(COMFY_ROOT, "workflows")
MAX_CUSTOM_IMAGE_BYTES = 25 * 1024 * 1024
CUSTOM_WORKFLOW_MAP = {
    "bark": "custom_bark_pbr_api.json",
    "leaf": "custom_leaf_pbr_api.json",
}
VENV_PYTHON = os.path.join(
    COMFY_ROOT,
    ".venv",
    "Scripts" if os.name == "nt" else "bin",
    "python.exe" if os.name == "nt" else "python",
)
MAIN_PY = os.path.join(COMFY_ROOT, "main.py")
COMFY_LOG_PATH = os.path.join(tempfile.gettempdir(), "comfyui_flux3_web_backend.log")

RESOLUTIONS = {
    "1:1": (1024, 1024),
    "3:4": (864, 1152),
    "4:3": (1152, 864),
    "9:16": (768, 1344),
    "16:9": (1344, 768),
    "2:3": (768, 1152),
    "3:2": (1152, 768),
}
SIZE_TO_ASPECT = {v: k for k, v in RESOLUTIONS.items()}
PBR_RES_SIZES = {"4k": 4096, "2k": 2048, "1k": 1024}
SUPPORTED_MODELS = ("flux3", "flux2")
PBR_SAVE_NODES = {
    "90": "albedo",
    "95": "alpha",
    "91": "normal",
    "92": "displacement",
    "93": "roughness",
    "98": "translucency",
    "94": "tile2x2",
}
PBR_MAP_NAMES = ("albedo", "alpha", "normal", "displacement", "roughness", "translucency", "tile2x2")
PBR_WORKFLOW_MAP = {
    ("flux3", False): "flux3_pbr_4k_api.json",
    ("flux3", True): "flux3_pbr_4k_transparent_api.json",
    ("flux2", False): "flux2_dev_pbr_4k_api.json",
    ("flux2", True): "flux2_dev_pbr_4k_transparent_api.json",
}
BLENDER_MAP_SUFFIX = {
    "albedo": "Color",
    "alpha": "Alpha",
    "normal": "NormalGL",
    "displacement": "Displacement",
    "roughness": "Roughness",
    "translucency": "Translucency",
    "tile2x2": "Tile2x2",
}

TRANSPARENT_UPSAMPLE_APPEND = (
    "\n\nTRANSPARENT STUDIO ISOLATION OVERRIDE:\n"
    "- Isolate the complete subject cleanly inside the central 75% of the frame with a generous unbroken pure matte white (#FFFFFF) margin on all four borders.\n"
    "- Zero cast shadows, zero contact shadows, zero drop shadows, zero vignette or background texture.\n"
    "- Flat shadowless studio lighting with crisp unblurred silhouettes edge-to-edge.\n"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_material_slug(prompt: str, row_id: int) -> str:
    words = re.findall(r"[a-z0-9]+", (prompt or "").lower())[:5]
    slug = "_".join(words)
    return slug or f"material_{row_id}"


def safe_output_path(filename: str, output_dir: str = OUTPUT_DIR) -> str:
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or filename in (".", "..")
    ):
        raise ValueError(f"Unsafe filename: {filename!r}")
    root_real = os.path.realpath(output_dir)
    target = os.path.realpath(os.path.join(root_real, filename))
    if not target.startswith(root_real + os.sep):
        raise ValueError(f"Path escapes output dir: {filename!r}")
    return target


async def _validate_global_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL must be a valid http:// or https:// address")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host = parsed.hostname
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"No DNS records found for {host!r}")
    for info in infos:
        ip_str = info[4][0]
        ip = ipaddress.ip_address(ip_str)
        if not ip.is_global:
            raise ValueError(f"Blocked non-public target IP {ip_str}")
    return url


async def fetch_remote_image_bytes(session: aiohttp.ClientSession, url: str) -> bytes:
    current = (url or "").strip()
    if len(current) > 2048:
        raise ValueError("Image URL is too long")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; BlenderPBRStudio/1.0)"}
    timeout = aiohttp.ClientTimeout(total=25)
    for _ in range(6):
        await _validate_global_url(current)
        async with session.get(current, allow_redirects=False, headers=headers, timeout=timeout) as resp:
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    raise ValueError("Redirect missing Location header")
                current = urllib.parse.urljoin(current, loc)
                continue
            if resp.status != 200:
                raise ValueError(f"Image URL returned HTTP {resp.status}")
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > MAX_CUSTOM_IMAGE_BYTES:
                raise ValueError("Remote image exceeds 25 MiB limit")
            chunks = []
            total = 0
            async for chunk in resp.content.iter_chunked(65536):
                total += len(chunk)
                if total > MAX_CUSTOM_IMAGE_BYTES:
                    raise ValueError("Remote image exceeds 25 MiB limit")
                chunks.append(chunk)
            data = b"".join(chunks)
            if not data:
                raise ValueError("Downloaded image is empty")
            return data
    raise ValueError("Too many redirects while fetching image URL")


def prepare_custom_input_image(raw_bytes: bytes, material_type: str, dst_path: str) -> None:
    if not raw_bytes:
        raise ValueError("Empty image data")
    if len(raw_bytes) > MAX_CUSTOM_IMAGE_BYTES:
        raise ValueError("Image exceeds 25 MiB limit")
    with Image.open(io.BytesIO(raw_bytes)) as im_raw:
        im = ImageOps.exif_transpose(im_raw)
        w, h = im.size
        if w < 16 or h < 16:
            raise ValueError(f"Image is too small ({w}x{h})")
        if material_type == "bark":
            rgb = im.convert("RGB")
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            cropped = rgb.crop((left, top, left + side, top + side))
            out = cropped.resize((1024, 1024), Image.Resampling.LANCZOS)
        else:
            # Composite alpha over pure #FFFFFF and pad with ~8% white border so BiRefNet gets clean edges
            if "A" in im.getbands():
                rgba = im.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
            else:
                rgb = im.convert("RGB")
            max_side = max(w, h)
            pad_canvas = int(round(max_side / 0.84))
            canvas = Image.new("RGB", (pad_canvas, pad_canvas), (255, 255, 255))
            canvas.paste(rgb, ((pad_canvas - w) // 2, (pad_canvas - h) // 2))
            out = canvas.resize((1024, 1024), Image.Resampling.LANCZOS)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        out.save(dst_path, format="PNG")


async def query_gpu_memory() -> dict | None:
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
        if proc.returncode != 0 or not stdout:
            return None
        first_line = stdout.decode("utf-8", errors="ignore").strip().splitlines()[0]
        used_s, total_s = [p.strip() for p in first_line.split(",")[:2]]
        return {"used_mb": int(float(used_s)), "total_mb": int(float(total_s))}
    except Exception:
        return None


def tail_file(path: str, lines: int = 35) -> str:
    if not os.path.exists(path):
        return "(no log)"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-lines:])


class HistoryStore:
    def __init__(self, db_path: str, thumbs_dir: str = THUMBS_DIR, output_dir: str = OUTPUT_DIR):
        self.db_path = db_path
        self.thumbs_dir = thumbs_dir
        self.output_dir = output_dir
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        os.makedirs(self.thumbs_dir, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                upsampled_prompt TEXT,
                mode TEXT NOT NULL,
                seed INTEGER NOT NULL,
                steps INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                aspect_ratio TEXT NOT NULL,
                filename TEXT NOT NULL,
                duration_sec REAL,
                created_at TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'image',
                maps_json TEXT,
                model TEXT NOT NULL DEFAULT 'flux3',
                transparent INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(generations)").fetchall()}
        if "kind" not in cols:
            self.conn.execute("ALTER TABLE generations ADD COLUMN kind TEXT NOT NULL DEFAULT 'image'")
        if "maps_json" not in cols:
            self.conn.execute("ALTER TABLE generations ADD COLUMN maps_json TEXT")
        if "model" not in cols:
            self.conn.execute("ALTER TABLE generations ADD COLUMN model TEXT NOT NULL DEFAULT 'flux3'")
        if "transparent" not in cols:
            self.conn.execute("ALTER TABLE generations ADD COLUMN transparent INTEGER NOT NULL DEFAULT 0")
        self.conn.commit()
        self.backfill_if_empty()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        keys = set(row.keys())
        raw_maps = row["maps_json"] if "maps_json" in keys else None
        maps = None
        if raw_maps:
            try:
                maps = json.loads(raw_maps)
            except Exception:
                maps = None
        return {
            "id": row["id"],
            "prompt": row["prompt"],
            "upsampled_prompt": row["upsampled_prompt"],
            "mode": row["mode"],
            "seed": row["seed"],
            "steps": row["steps"],
            "width": row["width"],
            "height": row["height"],
            "aspect_ratio": row["aspect_ratio"],
            "filename": row["filename"],
            "duration_sec": row["duration_sec"],
            "created_at": row["created_at"],
            "kind": row["kind"] if "kind" in keys else "image",
            "maps": maps,
            "model": row["model"] if "model" in keys else "flux3",
            "transparent": bool(row["transparent"]) if "transparent" in keys else False,
        }

    def backfill_if_empty(self):
        count = self.conn.execute("SELECT COUNT(*) FROM generations").fetchone()[0]
        if count > 0 or not os.path.isdir(self.output_dir):
            return
        all_pngs = {
            name for name in os.listdir(self.output_dir)
            if name.lower().endswith(".png") and os.path.isfile(os.path.join(self.output_dir, name))
        }
        grouped_siblings: set[str] = set()
        entries = []
        for name in all_pngs:
            if "_albedo_" in name:
                for m in ("alpha", "normal", "displacement", "roughness", "translucency", "tile2x2"):
                    sib = name.replace("_albedo_", f"_{m}_", 1)
                    if sib in all_pngs:
                        grouped_siblings.add(sib)
        for name in all_pngs:
            if name in grouped_siblings:
                continue
            full = os.path.join(self.output_dir, name)
            entries.append((os.path.getmtime(full), name, full))
        entries.sort(key=lambda x: x[0])

        for mtime, name, full in entries:
            has_alpha = False
            try:
                with Image.open(full) as im:
                    width, height = im.size
                    has_alpha = "A" in im.getbands()
                    raw_prompt = im.info.get("prompt")
            except Exception as exc:
                LOG.warning("Skipping unreadable PNG %s during backfill: %s", name, exc)
                continue

            prompt_text = name
            mode = "direct"
            model_name = "flux3"
            seed = 0
            steps = 16
            if raw_prompt:
                try:
                    pgraph = json.loads(raw_prompt)
                    if isinstance(pgraph, dict):
                        n1 = pgraph.get("1", {})
                        if isinstance(n1, dict) and "flux2" in str(n1.get("inputs", {}).get("unet_name", "")).lower():
                            model_name = "flux2"
                        n11 = pgraph.get("11", {})
                        n3 = pgraph.get("3", {})
                        n6 = pgraph.get("6", {})
                        n15 = pgraph.get("15", {})
                        n17 = pgraph.get("17", {})
                        if isinstance(n11, dict) and n11.get("class_type") == "TextGenerateV2":
                            mode = "upsampled"
                            val = n11.get("inputs", {}).get("prompt")
                            if isinstance(val, str) and val.strip():
                                prompt_text = val.strip()
                        elif isinstance(n3, dict):
                            mode = "direct"
                            val = n3.get("inputs", {}).get("text")
                            if isinstance(val, str) and val.strip():
                                prompt_text = val.strip()
                        if isinstance(n6, dict) and n6.get("class_type") == "SamplerCustomAdvanced":
                            seed = int(n15.get("inputs", {}).get("noise_seed", 0) or 0)
                            steps = int(n17.get("inputs", {}).get("steps", 20) or 20)
                        elif isinstance(n6, dict):
                            seed = int(n6.get("inputs", {}).get("seed", 0) or 0)
                            steps = int(n6.get("inputs", {}).get("steps", 16) or 16)
                except Exception:
                    pass

            kind = "image"
            maps_json = None
            aspect = SIZE_TO_ASPECT.get((width, height), f"{width}x{height}")
            transparent = has_alpha
            if "_albedo_" in name:
                maps = {"albedo": name}
                for m in ("alpha", "normal", "displacement", "roughness", "translucency", "tile2x2"):
                    sib = name.replace("_albedo_", f"_{m}_", 1)
                    if sib in all_pngs:
                        maps[m] = sib
                if "alpha" in maps:
                    transparent = True
                if len(maps) > 1:
                    kind = "pbr"
                    maps_json = json.dumps(maps)
                    aspect = {4096: "4K", 2048: "2K", 1024: "1K"}.get(width, f"{width}x{height}")

            created_at = (
                datetime.fromtimestamp(mtime, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            self.conn.execute(
                """
                INSERT INTO generations (
                    prompt, upsampled_prompt, mode, seed, steps,
                    width, height, aspect_ratio, filename, duration_sec, created_at,
                    kind, maps_json, model, transparent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt_text, None, mode, seed, steps,
                    width, height, aspect, name, None, created_at,
                    kind, maps_json, model_name, int(transparent),
                ),
            )
        self.conn.commit()
        LOG.info("Backfilled %d existing PNG/PBR set(s) into history.db", len(entries))

    def insert(
        self,
        *,
        prompt: str,
        upsampled_prompt: str | None,
        mode: str,
        seed: int,
        steps: int,
        width: int,
        height: int,
        aspect_ratio: str,
        filename: str,
        duration_sec: float | None,
        kind: str = "image",
        maps: dict | None = None,
        model: str = "flux3",
        transparent: bool = False,
    ) -> dict:
        created_at = utc_now_iso()
        maps_json = json.dumps(maps) if maps else None
        cur = self.conn.execute(
            """
            INSERT INTO generations (
                prompt, upsampled_prompt, mode, seed, steps,
                width, height, aspect_ratio, filename, duration_sec, created_at,
                kind, maps_json, model, transparent
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prompt,
                upsampled_prompt,
                mode,
                seed,
                steps,
                width,
                height,
                aspect_ratio,
                filename,
                round(duration_sec, 2) if duration_sec is not None else None,
                created_at,
                kind,
                maps_json,
                model,
                int(bool(transparent)),
            ),
        )
        self.conn.commit()
        return self.get(cur.lastrowid)

    def get(self, row_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM generations WHERE id = ?", (row_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM generations").fetchone()[0])

    def list(self, q: str = "", limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
        q_clean = q.strip()
        if q_clean:
            like = f"%{q_clean}%"
            total = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM generations WHERE prompt LIKE ? OR COALESCE(upsampled_prompt, '') LIKE ?",
                    (like, like),
                ).fetchone()[0]
            )
            rows = self.conn.execute(
                """
                SELECT * FROM generations
                WHERE prompt LIKE ? OR COALESCE(upsampled_prompt, '') LIKE ?
                ORDER BY id DESC LIMIT ? OFFSET ?
                """,
                (like, like, limit, offset),
            ).fetchall()
        else:
            total = self.count()
            rows = self.conn.execute(
                "SELECT * FROM generations ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows], total

    @staticmethod
    def _collect_row_filenames(filename: str, maps_json: str | None) -> set[str]:
        names = {filename} if filename else set()
        if maps_json:
            try:
                parsed = json.loads(maps_json)
                if isinstance(parsed, dict):
                    names.update(v for v in parsed.values() if isinstance(v, str) and v)
            except Exception:
                pass
        return names

    def _referenced_filenames(self) -> set[str]:
        refs: set[str] = set()
        for r in self.conn.execute("SELECT filename, maps_json FROM generations").fetchall():
            refs.update(self._collect_row_filenames(r["filename"], r["maps_json"]))
        return refs

    def _remove_row_thumbs(self, row_id: int):
        candidates = [
            os.path.join(self.thumbs_dir, f"{row_id}.jpg"),
            os.path.join(self.thumbs_dir, f"{row_id}.webp"),
        ]
        for m in PBR_MAP_NAMES:
            candidates.append(os.path.join(self.thumbs_dir, f"{row_id}_{m}_1k.jpg"))
            candidates.append(os.path.join(self.thumbs_dir, f"{row_id}_{m}_1k.webp"))
        for p in candidates:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def delete(self, row_id: int) -> bool:
        row = self.conn.execute(
            "SELECT filename, maps_json FROM generations WHERE id = ?", (row_id,)
        ).fetchone()
        if not row:
            return False
        candidates = self._collect_row_filenames(row["filename"], row["maps_json"])
        self.conn.execute("DELETE FROM generations WHERE id = ?", (row_id,))
        self.conn.commit()

        self._remove_row_thumbs(row_id)
        still_used = self._referenced_filenames()
        for fname in candidates - still_used:
            try:
                img_path = safe_output_path(fname, self.output_dir)
                if os.path.exists(img_path):
                    os.remove(img_path)
            except Exception as exc:
                LOG.warning("Could not delete image %s: %s", fname, exc)
        return True

    def delete_all(self) -> int:
        rows = self.conn.execute("SELECT id, filename, maps_json FROM generations").fetchall()
        if not rows:
            return 0
        self.conn.execute("DELETE FROM generations")
        self.conn.commit()

        all_files: set[str] = set()
        for row in rows:
            self._remove_row_thumbs(row["id"])
            all_files.update(self._collect_row_filenames(row["filename"], row["maps_json"]))
        for fname in all_files:
            try:
                img_path = safe_output_path(fname, self.output_dir)
                if os.path.exists(img_path):
                    os.remove(img_path)
            except Exception as exc:
                LOG.warning("Could not delete image %s: %s", fname, exc)
        return len(rows)

    def _ensure_cached_image(self, src_filename: str, base_no_ext: str, max_dim: int, quality: int) -> str:
        webp_path = f"{base_no_ext}.webp"
        jpg_path = f"{base_no_ext}.jpg"
        if os.path.exists(webp_path):
            return webp_path
        if os.path.exists(jpg_path):
            return jpg_path
        src_path = safe_output_path(src_filename, self.output_dir)
        if not os.path.exists(src_path):
            raise FileNotFoundError(src_path)
        with Image.open(src_path) as im:
            if im.mode.startswith("I"):
                arr = np.asarray(im, dtype=np.float32)
                scale = 65535.0 if arr.max() > 255.0 else 255.0
                arr8 = np.clip(arr / scale * 255.0, 0.0, 255.0).astype(np.uint8)
                out_im = Image.fromarray(arr8, mode="L").convert("RGB")
                out_im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                tmp_path = f"{jpg_path}.{uuid.uuid4().hex}.tmp"
                out_im.save(tmp_path, format="JPEG", quality=quality, optimize=True)
                os.replace(tmp_path, jpg_path)
                return jpg_path
            if "A" in im.getbands():
                out_im = im.convert("RGBA")
                out_im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                tmp_path = f"{webp_path}.{uuid.uuid4().hex}.tmp"
                out_im.save(tmp_path, format="WEBP", quality=quality, method=4)
                os.replace(tmp_path, webp_path)
                return webp_path
            out_im = im.convert("RGB")
            out_im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            tmp_path = f"{jpg_path}.{uuid.uuid4().hex}.tmp"
            out_im.save(tmp_path, format="JPEG", quality=quality, optimize=True)
            os.replace(tmp_path, jpg_path)
            return jpg_path

    def ensure_thumb(self, row_id: int, filename: str) -> str:
        base = os.path.join(self.thumbs_dir, f"{row_id}")
        return self._ensure_cached_image(filename, base, 480, 82)

    def ensure_map_preview(self, row_id: int, map_name: str, filename: str) -> str:
        base = os.path.join(self.thumbs_dir, f"{row_id}_{map_name}_1k")
        return self._ensure_cached_image(filename, base, 1024, 86)


class FluxBackend:
    def __init__(self, store: HistoryStore, comfy_host: str, comfy_port: int, idle_unload_sec: int):
        self.store = store
        self.comfy_host = comfy_host
        self.comfy_port = comfy_port
        self.comfy_base = f"http://{comfy_host}:{comfy_port}"
        self.comfy_ws_base = f"ws://{comfy_host}:{comfy_port}"
        self.idle_unload_sec = idle_unload_sec

        self.comfy_proc: subprocess.Popen | None = None
        self.comfy_log_fh = None
        self.models_loaded = False
        self.last_activity_ts = time.monotonic()

        self.jobs: dict[str, dict] = {}
        self.active_job_id: str | None = None
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.session: aiohttp.ClientSession | None = None
        self.worker_task: asyncio.Task | None = None
        self.idle_task: asyncio.Task | None = None

    async def start(self):
        self.session = aiohttp.ClientSession()
        self.worker_task = asyncio.create_task(self._worker_loop())
        self.idle_task = asyncio.create_task(self._idle_unload_loop())

    async def stop(self):
        for t in (self.worker_task, self.idle_task):
            if t:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        if self.session:
            await self.session.close()
        self._stop_comfy_proc()

    def _stop_comfy_proc(self):
        if self.comfy_proc is not None and self.comfy_proc.poll() is None:
            LOG.info("Stopping ComfyUI backend (pid=%d)", self.comfy_proc.pid)
            self.comfy_proc.terminate()
            try:
                self.comfy_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.comfy_proc.kill()
                self.comfy_proc.wait(timeout=5)
        self.comfy_proc = None
        if self.comfy_log_fh is not None:
            try:
                self.comfy_log_fh.close()
            except Exception:
                pass
            self.comfy_log_fh = None

    async def comfy_ready(self) -> bool:
        try:
            async with self.session.get(
                f"{self.comfy_base}/system_stats", timeout=aiohttp.ClientTimeout(total=2)
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    async def ensure_comfy_running(self, job: dict):
        if await self.comfy_ready():
            return
        job["stage"] = "starting"
        self._stop_comfy_proc()
        py_exe = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable
        extra_args = shlex.split(os.environ.get("COMFYUI_EXTRA_ARGS", ""), posix=(os.name != "nt"))
        cmd = [
            py_exe,
            MAIN_PY,
            "--listen",
            self.comfy_host,
            "--port",
            str(self.comfy_port),
            "--disable-auto-launch",
            *extra_args,
        ]
        LOG.info("Launching ComfyUI backend on %s (log: %s)", self.comfy_base, COMFY_LOG_PATH)
        self.comfy_log_fh = open(COMFY_LOG_PATH, "w", encoding="utf-8")
        popen_kwargs = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        self.comfy_proc = subprocess.Popen(
            cmd,
            cwd=COMFY_ROOT,
            stdout=self.comfy_log_fh,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.comfy_proc.poll() is not None:
                self.comfy_log_fh.flush()
                raise RuntimeError(
                    f"ComfyUI exited early (rc={self.comfy_proc.returncode}). Log:\n{tail_file(COMFY_LOG_PATH)}"
                )
            if await self.comfy_ready():
                LOG.info("ComfyUI backend ready")
                return
            await asyncio.sleep(1.0)
        raise RuntimeError(f"ComfyUI did not become ready within 180s. Log:\n{tail_file(COMFY_LOG_PATH)}")

    @staticmethod
    def build_workflow(
        *,
        prompt: str,
        aspect_ratio: str,
        upsample: bool,
        model: str = "flux3",
        transparent: bool = False,
        steps: int = 16,
        seed: int = 42,
    ) -> tuple[dict, int, int]:
        wf_file = "flux3_klein_t2i_upsampled_api.json" if upsample else "flux3_klein_t2i_api.json"
        wf_path = os.path.join(WORKFLOWS_DIR, wf_file)
        with open(wf_path, "r", encoding="utf-8") as f:
            graph = json.load(f)

        width, height = RESOLUTIONS[aspect_ratio]
        graph["5"]["inputs"]["width"] = width
        graph["5"]["inputs"]["height"] = height
        graph["9"]["inputs"]["filename_prefix"] = "flux3_web"

        if upsample:
            graph["11"]["inputs"]["prompt"] = prompt
            graph["11"]["inputs"]["sampling_mode.seed"] = seed
            if transparent:
                graph["11"]["inputs"]["system_prompt"] = (
                    graph["11"]["inputs"].get("system_prompt", "") + TRANSPARENT_UPSAMPLE_APPEND
                )
            graph["13"] = {
                "class_type": "PreviewAny",
                "_meta": {"title": "Capture Upsampled Prompt"},
                "inputs": {"source": ["11", 0]},
            }
        else:
            effective_prompt = prompt
            if transparent:
                effective_prompt = (
                    f"{prompt}, isolated centered cleanly inside the frame with wide unbroken pure solid matte white (#FFFFFF) margins on all four sides, "
                    "zero cast shadows, flat even studio lighting, tack-sharp cutout edges"
                )
            graph["3"]["inputs"]["text"] = effective_prompt

        if model == "flux2":
            graph.pop("12", None)
            graph["1"] = {
                "class_type": "UNETLoader",
                "_meta": {"title": "Load FLUX.2 [dev] FP8"},
                "inputs": {"unet_name": "flux2_dev_fp8mixed.safetensors", "weight_dtype": "default"},
            }
            graph["2"] = {
                "class_type": "CLIPLoader",
                "_meta": {"title": "Mistral 3 Small 24B FP8 (FLUX.2)"},
                "inputs": {"clip_name": "mistral_3_small_flux2_fp8.safetensors", "type": "flux2", "device": "default"},
            }
            graph["4"] = {
                "class_type": "FluxGuidance",
                "_meta": {"title": "FluxGuidance (4.0)"},
                "inputs": {"conditioning": ["3", 0], "guidance": 4.0},
            }
            graph["14"] = {
                "class_type": "BasicGuider",
                "_meta": {"title": "FLUX.2 BasicGuider"},
                "inputs": {"model": ["1", 0], "conditioning": ["4", 0]},
            }
            graph["15"] = {
                "class_type": "RandomNoise",
                "_meta": {"title": "FLUX.2 Noise"},
                "inputs": {"noise_seed": seed},
            }
            graph["16"] = {
                "class_type": "KSamplerSelect",
                "_meta": {"title": "Euler Sampler"},
                "inputs": {"sampler_name": "euler"},
            }
            graph["17"] = {
                "class_type": "Flux2Scheduler",
                "_meta": {"title": "FLUX.2 Scheduler"},
                "inputs": {"steps": steps, "width": width, "height": height},
            }
            graph["6"] = {
                "class_type": "SamplerCustomAdvanced",
                "_meta": {"title": "FLUX.2 Sample"},
                "inputs": {
                    "noise": ["15", 0],
                    "guider": ["14", 0],
                    "sampler": ["16", 0],
                    "sigmas": ["17", 0],
                    "latent_image": ["5", 0],
                },
            }
        else:
            if "12" in graph:
                graph["12"]["inputs"]["width"] = width
                graph["12"]["inputs"]["height"] = height
            graph["6"]["inputs"]["seed"] = seed
            graph["6"]["inputs"]["steps"] = steps

        if transparent:
            graph["19"] = {
                "class_type": "BiRefNetMatting",
                "_meta": {"title": "BiRefNet HR Matting (Transparent RGBA)"},
                "inputs": {
                    "image": ["8", 0],
                    "model_dir": "BiRefNet_HR-matting",
                    "infer_size": 2048,
                    "fg_refine": True,
                    "alpha_low_clip": 0.05,
                    "alpha_high_clip": 0.98,
                },
            }
            graph["9"]["inputs"]["images"] = ["19", 0]

        return graph, width, height

    @staticmethod
    def build_pbr_workflow(
        *,
        prompt: str,
        resolution: str,
        normal_format: str = "opengl",
        model: str = "flux3",
        transparent: bool = False,
        steps: int = 16,
        seed: int = 42,
    ) -> tuple[dict, int, int]:
        wf_name = PBR_WORKFLOW_MAP[(model, bool(transparent))]
        wf_path = os.path.join(WORKFLOWS_DIR, wf_name)
        with open(wf_path, "r", encoding="utf-8") as f:
            graph = json.load(f)

        size = PBR_RES_SIZES[resolution]
        graph["11"]["inputs"]["prompt"] = prompt
        graph["11"]["inputs"]["sampling_mode.seed"] = seed
        if "200" in graph:
            graph["200"]["inputs"]["seed"] = seed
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
        graph["80"]["inputs"]["flip_y"] = (normal_format == "directx")
        for nid, map_name in PBR_SAVE_NODES.items():
            if nid in graph:
                graph[nid]["inputs"]["filename_prefix"] = f"flux3_web_pbr_{map_name}"
        return graph, size, size

    @staticmethod
    def build_custom_pbr_workflow(
        *,
        input_filename: str,
        material_type: str,
        resolution: str,
        normal_format: str = "opengl",
    ) -> tuple[dict, int, int]:
        wf_name = CUSTOM_WORKFLOW_MAP[material_type]
        wf_path = os.path.join(WORKFLOWS_DIR, wf_name)
        with open(wf_path, "r", encoding="utf-8") as f:
            graph = json.load(f)
        size = PBR_RES_SIZES[resolution]
        graph["300"]["inputs"]["image"] = input_filename
        graph["74"]["inputs"]["size"] = size
        graph["80"]["inputs"]["flip_y"] = (normal_format == "directx")
        for nid, map_name in PBR_SAVE_NODES.items():
            if nid in graph:
                graph[nid]["inputs"]["filename_prefix"] = f"custom_web_pbr_{map_name}"
        return graph, size, size

    def enqueue(
        self,
        *,
        prompt: str,
        aspect_ratio: str,
        upsample: bool,
        steps: int,
        seed: int,
        kind: str = "image",
        resolution: str = "4k",
        normal_format: str = "opengl",
        model: str = "flux3",
        transparent: bool = False,
        custom_input_file: str | None = None,
        material_type: str | None = None,
        source_mode: str | None = None,
    ) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "step": 0,
            "max_steps": steps,
            "prompt": prompt,
            "aspect_ratio": resolution.upper() if kind == "pbr" else aspect_ratio,
            "upsample": upsample,
            "steps": steps,
            "seed": seed,
            "kind": kind,
            "resolution": resolution,
            "normal_format": normal_format,
            "model": model,
            "transparent": bool(transparent),
            "custom_input_file": custom_input_file,
            "material_type": material_type,
            "source_mode": source_mode,
            "started_monotonic": None,
            "finished_elapsed": None,
            "error": None,
            "result": None,
        }
        self.jobs[job_id] = job
        self.queue.put_nowait(job_id)
        if len(self.jobs) > 200:
            for k in list(self.jobs.keys())[:-100]:
                if k != self.active_job_id and self.jobs[k]["status"] in ("done", "error"):
                    self.jobs.pop(k, None)
        return job

    def public_job(self, job: dict | None) -> dict | None:
        if not job:
            return None
        if job["finished_elapsed"] is not None:
            elapsed = job["finished_elapsed"]
        elif job["started_monotonic"] is not None:
            elapsed = round(time.monotonic() - job["started_monotonic"], 2)
        else:
            elapsed = 0.0
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "stage": job["stage"],
            "step": job["step"],
            "max_steps": job["max_steps"],
            "elapsed_sec": elapsed,
            "prompt": job["prompt"],
            "aspect_ratio": job["aspect_ratio"],
            "upsample": job["upsample"],
            "steps": job["steps"],
            "seed": job["seed"],
            "kind": job["kind"],
            "resolution": job["resolution"],
            "normal_format": job["normal_format"],
            "model": job["model"],
            "transparent": job["transparent"],
            "error": job["error"],
            "result": job["result"],
        }

    async def free_memory(self) -> dict:
        if self.active_job_id is not None or not self.queue.empty():
            raise RuntimeError("BUSY")
        before = await query_gpu_memory()
        ready = await self.comfy_ready()
        if ready:
            async with self.session.post(
                f"{self.comfy_base}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"ComfyUI /free returned HTTP {resp.status}")
            before_used = before["used_mb"] if before else None
            deadline = time.monotonic() + 3.0
            last_used = before_used
            stable_ticks = 0
            while time.monotonic() < deadline:
                await asyncio.sleep(0.35)
                cur = await query_gpu_memory()
                if not cur:
                    break
                cur_used = cur["used_mb"]
                if before_used is not None and cur_used < before_used - 256:
                    if last_used is not None and abs(cur_used - last_used) <= 64:
                        stable_ticks += 1
                        if stable_ticks >= 2:
                            break
                elif before_used is not None and not self.models_loaded and abs(cur_used - before_used) <= 64:
                    stable_ticks += 1
                    if stable_ticks >= 2:
                        break
                last_used = cur_used
        self.models_loaded = False
        after = await query_gpu_memory()
        before_mb = before["used_mb"] if before else None
        after_mb = after["used_mb"] if after else None
        total_mb = (after or before or {}).get("total_mb")
        freed_mb = (
            max(0, before_mb - after_mb)
            if (before_mb is not None and after_mb is not None)
            else None
        )
        return {
            "ok": True,
            "comfy_ready": ready,
            "before_mb": before_mb,
            "after_mb": after_mb,
            "freed_mb": freed_mb,
            "total_mb": total_mb,
        }

    async def _fetch_history_entry(self, prompt_id: str) -> dict | None:
        async with self.session.get(
            f"{self.comfy_base}/history/{prompt_id}",
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            return data.get(prompt_id)

    async def _run_job(self, job: dict):
        job["status"] = "running"
        job["started_monotonic"] = time.monotonic()
        await self.ensure_comfy_running(job)

        is_pbr = job["kind"] == "pbr"
        is_custom = bool(job.get("custom_input_file"))
        if is_custom:
            graph, width, height = self.build_custom_pbr_workflow(
                input_filename=job["custom_input_file"],
                material_type=job["material_type"] or "bark",
                resolution=job["resolution"],
                normal_format=job["normal_format"],
            )
        elif is_pbr:
            graph, width, height = self.build_pbr_workflow(
                prompt=job["prompt"],
                resolution=job["resolution"],
                normal_format=job["normal_format"],
                model=job["model"],
                transparent=job["transparent"],
                steps=job["steps"],
                seed=job["seed"],
            )
        else:
            graph, width, height = self.build_workflow(
                prompt=job["prompt"],
                aspect_ratio=job["aspect_ratio"],
                upsample=job["upsample"],
                model=job["model"],
                transparent=job["transparent"],
                steps=job["steps"],
                seed=job["seed"],
            )

        client_id = uuid.uuid4().hex
        job["stage"] = "marigold" if is_custom else ("upsampling" if (is_pbr or job["upsample"]) else "encoding")
        current_node = None
        entry = None

        async with self.session.ws_connect(
            f"{self.comfy_ws_base}/ws?clientId={client_id}", heartbeat=20
        ) as ws:
            async with self.session.post(
                f"{self.comfy_base}/prompt",
                json={"prompt": graph, "client_id": client_id},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                resp_body = await resp.json()
                if resp.status != 200 or resp_body.get("node_errors"):
                    raise RuntimeError(f"ComfyUI rejected prompt: {json.dumps(resp_body)[:1000]}")
                pid = resp_body.get("prompt_id")
                if not pid:
                    raise RuntimeError(f"Missing prompt_id from ComfyUI: {resp_body}")

            while True:
                if self.comfy_proc is not None and self.comfy_proc.poll() is not None:
                    raise RuntimeError(
                        f"ComfyUI exited unexpectedly (rc={self.comfy_proc.returncode}). Log:\n{tail_file(COMFY_LOG_PATH)}"
                    )
                try:
                    msg = await ws.receive(timeout=2.0)
                    if msg.type == WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        mtype = payload.get("type")
                        data = payload.get("data") or {}

                        if mtype == "executing" and data.get("prompt_id") == pid:
                            node = data.get("node")
                            current_node = node
                            if node is None:
                                break
                            if is_pbr:
                                n_int = int(node) if str(node).isdigit() else -1
                                if node in ("10", "11", "13"):
                                    job["stage"] = "upsampling"
                                elif node in ("1", "2", "3", "4", "5", "6", "7", "8", "12", "14", "15", "16", "17", "200"):
                                    job["stage"] = "sampling"
                                elif node in ("18", "28", "29", "201", "202") or (20 <= n_int <= 27):
                                    job["stage"] = "seamless"
                                elif 30 <= n_int <= 59:
                                    job["stage"] = "marigold"
                                elif 70 <= n_int <= 87:
                                    job["stage"] = "upscaling_4k"
                                elif node in ("88", "89", "97"):
                                    job["stage"] = "matting" if job["transparent"] else "upscaling_4k"
                                elif 90 <= n_int <= 98 and node != "97":
                                    job["stage"] = "saving"
                            else:
                                if node in ("10", "11"):
                                    job["stage"] = "upsampling"
                                elif node in ("1", "2", "3", "4", "12", "14", "15", "16", "17"):
                                    job["stage"] = "encoding"
                                elif node == "6":
                                    job["stage"] = "sampling"
                                elif node in ("7", "8", "13"):
                                    job["stage"] = "decoding"
                                elif node == "19":
                                    job["stage"] = "matting"
                                elif node == "9":
                                    job["stage"] = "saving"
                        elif mtype == "progress" and (
                            data.get("prompt_id") == pid or data.get("prompt_id") is None
                        ):
                            node = data.get("node") or current_node
                            if node == "6":
                                job["stage"] = "sampling"
                                job["step"] = int(data.get("value", job["step"]))
                                job["max_steps"] = int(data.get("max", job["max_steps"]))
                            elif is_pbr and node == "25":
                                job["stage"] = "seamless"
                                job["step"] = int(data.get("value", job["step"]))
                                job["max_steps"] = int(data.get("max", job["max_steps"]))
                        elif mtype == "execution_error" and data.get("prompt_id") == pid:
                            raise RuntimeError(
                                data.get("exception_message") or f"ComfyUI execution error: {data}"
                            )
                    elif msg.type in (WSMsgType.CLOSED, WSMsgType.ERROR):
                        break
                except asyncio.TimeoutError:
                    pass

                cand = await self._fetch_history_entry(pid)
                if cand:
                    st = cand.get("status", {})
                    if st.get("status_str") == "error":
                        msgs = [str(m) for m in st.get("messages", [])]
                        raise RuntimeError("Execution failed:\n" + "\n".join(msgs[-10:]))
                    if st.get("completed") or cand.get("outputs"):
                        entry = cand
                        break

        if entry is None:
            for _ in range(15):
                entry = await self._fetch_history_entry(pid)
                if entry:
                    break
                await asyncio.sleep(0.5)

        if not entry:
            raise RuntimeError("Generation completed without history entry")

        status = entry.get("status", {})
        if status.get("status_str") == "error":
            msgs = [str(m) for m in status.get("messages", [])]
            raise RuntimeError("Execution failed:\n" + "\n".join(msgs[-10:]))

        outputs = entry.get("outputs", {})
        maps = None
        if is_pbr:
            maps = {}
            for nid, map_name in PBR_SAVE_NODES.items():
                imgs = outputs.get(nid, {}).get("images") or []
                if imgs and imgs[0].get("filename"):
                    maps[map_name] = imgs[0]["filename"]
            filename = maps.get("albedo")
            if not filename:
                raise RuntimeError(f"No PBR albedo image produced: {outputs}")
        else:
            filename = None
            for node_out in outputs.values():
                imgs = node_out.get("images") or []
                if imgs:
                    filename = imgs[0].get("filename")
                    if filename:
                        break
            if not filename:
                raise RuntimeError(f"No output image produced: {outputs}")

        upsampled_prompt = None
        n13 = outputs.get("13", {})
        if isinstance(n13, dict):
            txt = n13.get("text")
            if isinstance(txt, list) and txt:
                upsampled_prompt = str(txt[0]).strip()
            elif isinstance(txt, str) and txt.strip():
                upsampled_prompt = txt.strip()

        elapsed = round(time.monotonic() - job["started_monotonic"], 2)
        if is_custom:
            mode = job.get("source_mode") or "upload"
        else:
            mode = "upsampled" if (is_pbr or job["upsample"]) else "direct"
        row = self.store.insert(
            prompt=job["prompt"],
            upsampled_prompt=upsampled_prompt,
            mode=mode,
            seed=job["seed"],
            steps=job["steps"],
            width=width,
            height=height,
            aspect_ratio=job["aspect_ratio"],
            filename=filename,
            duration_sec=elapsed,
            kind=job["kind"],
            maps=maps,
            model=job["model"],
            transparent=job["transparent"],
        )
        await asyncio.to_thread(self.store.ensure_thumb, row["id"], filename)
        if is_pbr and maps:
            for m_name, m_fname in maps.items():
                await asyncio.to_thread(self.store.ensure_map_preview, row["id"], m_name, m_fname)
        self.models_loaded = True
        self.last_activity_ts = time.monotonic()

        job["finished_elapsed"] = elapsed
        job["step"] = job["max_steps"]
        job["stage"] = "done"
        job["status"] = "done"
        job["result"] = row
        LOG.info(
            "Job %s finished in %.2fs -> %s (id=%d model=%s transparent=%s)",
            job["job_id"], elapsed, filename, row["id"], job["model"], job["transparent"],
        )

    async def _worker_loop(self):
        while True:
            job_id = await self.queue.get()
            job = self.jobs.get(job_id)
            if not job:
                self.queue.task_done()
                continue
            self.active_job_id = job_id
            try:
                await self._run_job(job)
            except Exception as exc:
                LOG.exception("Job %s failed", job_id)
                if job["started_monotonic"] is not None:
                    job["finished_elapsed"] = round(time.monotonic() - job["started_monotonic"], 2)
                job["status"] = "error"
                job["stage"] = "error"
                job["error"] = str(exc)
            finally:
                custom_fname = job.get("custom_input_file")
                if custom_fname:
                    try:
                        cpath = safe_output_path(custom_fname, INPUT_DIR)
                        if os.path.exists(cpath):
                            os.remove(cpath)
                    except Exception:
                        pass
                self.active_job_id = None
                self.last_activity_ts = time.monotonic()
                self.queue.task_done()

    async def _idle_unload_loop(self):
        while True:
            await asyncio.sleep(30)
            if (
                self.idle_unload_sec > 0
                and self.active_job_id is None
                and self.queue.empty()
                and self.models_loaded
                and (time.monotonic() - self.last_activity_ts >= self.idle_unload_sec)
            ):
                if await self.comfy_ready():
                    try:
                        async with self.session.post(
                            f"{self.comfy_base}/free",
                            json={"unload_models": True, "free_memory": True},
                            timeout=aiohttp.ClientTimeout(total=10),
                        ) as resp:
                            LOG.info("Idle VRAM unload requested -> HTTP %d", resp.status)
                        self.models_loaded = False
                    except Exception as exc:
                        LOG.warning("Idle unload failed: %s", exc)
                else:
                    self.models_loaded = False


def create_app(
    comfy_host: str,
    comfy_port: int,
    idle_unload_sec: int,
    *,
    db_path: str = DB_PATH,
    thumbs_dir: str = THUMBS_DIR,
    output_dir: str = OUTPUT_DIR,
) -> web.Application:
    store = HistoryStore(db_path, thumbs_dir=thumbs_dir, output_dir=output_dir)
    backend = FluxBackend(store, comfy_host, comfy_port, idle_unload_sec)
    routes = web.RouteTableDef()

    @routes.get("/")
    async def index(request):
        return web.FileResponse(
            os.path.join(WEB_DIR, "index.html"),
            headers={"Cache-Control": "no-cache"},
        )

    @routes.get("/api/status")
    async def api_status(request):
        ready, gpu = await asyncio.gather(backend.comfy_ready(), query_gpu_memory())
        active = backend.jobs.get(backend.active_job_id) if backend.active_job_id else None
        return web.json_response(
            {
                "comfy_ready": ready,
                "models_loaded": backend.models_loaded,
                "active_job": backend.public_job(active),
                "queue_size": backend.queue.qsize(),
                "history_count": store.count(),
                "gpu_used_mb": gpu["used_mb"] if gpu else None,
                "gpu_total_mb": gpu["total_mb"] if gpu else None,
            }
        )

    @routes.post("/api/free")
    async def api_free(request):
        try:
            result = await backend.free_memory()
        except RuntimeError as exc:
            if str(exc) == "BUSY":
                return web.json_response(
                    {"error": "Cannot clean GPU memory while a generation is running or queued"},
                    status=409,
                )
            return web.json_response({"error": str(exc)}, status=502)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response(result)

    @routes.post("/api/generate")
    async def api_generate(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "JSON object expected"}, status=400)

        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return web.json_response({"error": "Prompt cannot be empty"}, status=400)
        if len(prompt) > 4000:
            return web.json_response({"error": "Prompt exceeds 4000 characters"}, status=400)

        kind = str(body.get("kind") or "image").lower()
        if kind not in ("image", "pbr"):
            return web.json_response({"error": f"Unsupported kind {kind!r}"}, status=400)

        model = str(body.get("model") or "flux3").lower()
        if model not in SUPPORTED_MODELS:
            return web.json_response({"error": f"Unsupported model {model!r}"}, status=400)

        transparent = bool(body.get("transparent", False))
        aspect_ratio = str(body.get("aspect_ratio") or "1:1")
        resolution = str(body.get("resolution") or "4k").lower()
        normal_format = str(body.get("normal_format") or "opengl").lower()

        if kind == "pbr":
            if resolution not in PBR_RES_SIZES:
                return web.json_response(
                    {"error": f"Unsupported PBR resolution {resolution!r}"}, status=400
                )
            if normal_format not in ("opengl", "directx"):
                return web.json_response(
                    {"error": f"Unsupported normal_format {normal_format!r}"}, status=400
                )
            upsample = True
        else:
            if aspect_ratio not in RESOLUTIONS:
                return web.json_response(
                    {"error": f"Unsupported aspect_ratio {aspect_ratio!r}"}, status=400
                )
            upsample = bool(body.get("upsample", True))

        default_steps = 20 if model == "flux2" else 16
        try:
            steps = int(body.get("steps") if body.get("steps") is not None else default_steps)
        except (TypeError, ValueError):
            return web.json_response({"error": "steps must be an integer"}, status=400)
        steps = max(4, min(50, steps))

        raw_seed = body.get("seed")
        if raw_seed is None or raw_seed == "":
            seed = random.randint(0, 2**31 - 1)
        else:
            try:
                seed = int(raw_seed)
            except (TypeError, ValueError):
                return web.json_response({"error": "seed must be an integer"}, status=400)
            if seed < 0:
                seed = random.randint(0, 2**31 - 1)

        job = backend.enqueue(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            upsample=upsample,
            steps=steps,
            seed=seed,
            kind=kind,
            resolution=resolution,
            normal_format=normal_format,
            model=model,
            transparent=transparent,
        )
        return web.json_response({"job_id": job["job_id"], "status": job["status"]}, status=202)

    @routes.post("/api/pbr/from-image")
    async def api_pbr_from_image(request):
        ctype = (request.content_type or "").lower()
        file_bytes = None
        image_url = ""
        material_type = "bark"
        resolution = "4k"
        normal_format = "opengl"
        label = ""
        orig_name = ""

        if ctype.startswith("multipart/"):
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                name = part.name or ""
                if name == "file":
                    orig_name = part.filename or "upload.png"
                    chunks = []
                    total = 0
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_CUSTOM_IMAGE_BYTES:
                            return web.json_response({"error": "Uploaded image exceeds 25 MiB limit"}, status=413)
                        chunks.append(chunk)
                    file_bytes = b"".join(chunks)
                elif name == "image_url":
                    image_url = (await part.text()).strip()
                elif name == "material_type":
                    material_type = (await part.text()).strip().lower()
                elif name == "resolution":
                    resolution = (await part.text()).strip().lower()
                elif name == "normal_format":
                    normal_format = (await part.text()).strip().lower()
                elif name in ("label", "prompt"):
                    label = (await part.text()).strip()
        else:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Expected multipart/form-data or JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "JSON object expected"}, status=400)
            image_url = str(body.get("image_url") or "").strip()
            material_type = str(body.get("material_type") or "bark").strip().lower()
            resolution = str(body.get("resolution") or "4k").strip().lower()
            normal_format = str(body.get("normal_format") or "opengl").strip().lower()
            label = str(body.get("label") or body.get("prompt") or "").strip()

        if material_type not in CUSTOM_WORKFLOW_MAP:
            return web.json_response({"error": f"Unsupported material_type {material_type!r}; use 'bark' or 'leaf'"}, status=400)
        if resolution not in PBR_RES_SIZES:
            return web.json_response({"error": f"Unsupported PBR resolution {resolution!r}"}, status=400)
        if normal_format not in ("opengl", "directx"):
            return web.json_response({"error": f"Unsupported normal_format {normal_format!r}"}, status=400)

        source_mode = None
        if file_bytes:
            raw_bytes = file_bytes
            source_mode = "upload"
        elif image_url:
            try:
                raw_bytes = await fetch_remote_image_bytes(backend.session, image_url)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)
            except Exception as exc:
                return web.json_response({"error": f"Failed to fetch image URL: {exc}"}, status=502)
            source_mode = "url"
        else:
            return web.json_response({"error": "Provide either an image file upload or an image_url"}, status=400)

        input_fname = f"custom_web_{uuid.uuid4().hex[:12]}.png"
        input_path = os.path.join(INPUT_DIR, input_fname)
        try:
            await asyncio.to_thread(prepare_custom_input_image, raw_bytes, material_type, input_path)
        except Exception as exc:
            if os.path.exists(input_path):
                try:
                    os.remove(input_path)
                except OSError:
                    pass
            return web.json_response({"error": f"Invalid image file: {exc}"}, status=400)

        if not label:
            if orig_name:
                base = os.path.splitext(os.path.basename(orig_name))[0].replace("_", " ").replace("-", " ").strip()
                label = f"Custom {material_type}: {base}" if base else f"Custom {material_type} PBR"
            elif image_url:
                url_base = os.path.splitext(os.path.basename(urllib.parse.urlparse(image_url).path))[0]
                label = f"Custom {material_type}: {url_base}" if url_base else f"Custom {material_type} PBR"
            else:
                label = f"Custom {material_type} PBR"
        label = label[:200]

        job = backend.enqueue(
            prompt=label,
            aspect_ratio=resolution.upper(),
            upsample=False,
            steps=1,
            seed=0,
            kind="pbr",
            resolution=resolution,
            normal_format=normal_format,
            model="custom",
            transparent=(material_type == "leaf"),
            custom_input_file=input_fname,
            material_type=material_type,
            source_mode=source_mode,
        )
        return web.json_response({"job_id": job["job_id"], "status": job["status"]}, status=202)

    @routes.get("/api/job/{job_id}")
    async def api_job(request):
        job_id = request.match_info["job_id"]
        job = backend.jobs.get(job_id)
        if not job:
            return web.json_response({"error": "Job not found"}, status=404)
        return web.json_response(backend.public_job(job))

    @routes.get("/api/history")
    async def api_history(request):
        q = request.query.get("q", "")
        try:
            limit = max(1, min(200, int(request.query.get("limit", "50"))))
            offset = max(0, int(request.query.get("offset", "0")))
        except ValueError:
            return web.json_response({"error": "Invalid limit or offset"}, status=400)
        items, total = store.list(q=q, limit=limit, offset=offset)
        return web.json_response({"items": items, "total": total})

    @routes.get("/api/image/{id}")
    async def api_image(request):
        try:
            row_id = int(request.match_info["id"])
        except ValueError:
            return web.json_response({"error": "Invalid id"}, status=400)
        row = store.get(row_id)
        if not row:
            return web.json_response({"error": "Not found"}, status=404)
        try:
            img_path = safe_output_path(row["filename"], store.output_dir)
        except ValueError:
            return web.json_response({"error": "Invalid file path"}, status=400)
        if not os.path.isfile(img_path):
            return web.json_response({"error": "Image file missing on disk"}, status=404)
        headers = {"Cache-Control": "public, max-age=86400"}
        if request.query.get("download") == "1":
            headers["Content-Disposition"] = f'attachment; filename="{row["filename"]}"'
        return web.FileResponse(img_path, headers=headers)

    @routes.get("/api/thumb/{id}")
    async def api_thumb(request):
        try:
            row_id = int(request.match_info["id"])
        except ValueError:
            return web.json_response({"error": "Invalid id"}, status=400)
        row = store.get(row_id)
        if not row:
            return web.json_response({"error": "Not found"}, status=404)
        try:
            thumb_path = await asyncio.to_thread(store.ensure_thumb, row_id, row["filename"])
        except FileNotFoundError:
            return web.json_response({"error": "Image file missing on disk"}, status=404)
        except ValueError:
            return web.json_response({"error": "Invalid file path"}, status=400)
        ctype = "image/webp" if thumb_path.endswith(".webp") else "image/jpeg"
        return web.FileResponse(
            thumb_path,
            headers={"Cache-Control": "public, max-age=86400", "Content-Type": ctype},
        )

    @routes.get("/api/pbr/{id}/bundle.zip")
    async def api_pbr_bundle(request):
        try:
            row_id = int(request.match_info["id"])
        except ValueError:
            return web.json_response({"error": "Invalid id"}, status=400)
        row = store.get(row_id)
        if not row or not row.get("maps"):
            return web.json_response({"error": "PBR material not found"}, status=404)

        maps = row["maps"]
        slug = make_material_slug(row.get("prompt", ""), row_id)
        res_label = str(row.get("aspect_ratio") or "4k").lower()
        entries: list[tuple[str, str]] = []
        for map_name in PBR_MAP_NAMES:
            fname = maps.get(map_name)
            if not fname:
                continue
            try:
                fpath = safe_output_path(fname, store.output_dir)
            except ValueError:
                continue
            if os.path.isfile(fpath):
                if map_name == "tile2x2":
                    arcname = "preview/tile_2x2.png"
                else:
                    suffix = BLENDER_MAP_SUFFIX[map_name]
                    arcname = f"{slug}_{res_label}_{suffix}.png"
                entries.append((arcname, fpath))
        if not entries:
            return web.json_response({"error": "No PBR map files found on disk"}, status=404)

        def build_zip() -> str:
            fd, tmp_zip = tempfile.mkstemp(prefix=f"pbr_{row_id}_", suffix=".zip")
            os.close(fd)
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                for arcname, fpath in entries:
                    zf.write(fpath, arcname=arcname)
            return tmp_zip

        tmp_zip = await asyncio.to_thread(build_zip)
        dl_name = f"{slug}_{res_label}_blender_pbr.zip"
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "application/zip",
                "Content-Disposition": f'attachment; filename="{dl_name}"',
                "Content-Length": str(os.path.getsize(tmp_zip)),
            },
        )
        try:
            await resp.prepare(request)
            with open(tmp_zip, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    await resp.write(chunk)
            await resp.write_eof()
        finally:
            try:
                os.remove(tmp_zip)
            except OSError:
                pass
        return resp

    @routes.get("/api/pbr/{id}/{map_name}")
    async def api_pbr_map(request):
        try:
            row_id = int(request.match_info["id"])
        except ValueError:
            return web.json_response({"error": "Invalid id"}, status=400)
        map_name = request.match_info["map_name"]
        if map_name not in PBR_MAP_NAMES:
            return web.json_response({"error": f"Unknown map {map_name!r}"}, status=400)
        row = store.get(row_id)
        if not row or not row.get("maps") or map_name not in row["maps"]:
            return web.json_response({"error": "PBR map not found"}, status=404)
        fname = row["maps"][map_name]
        try:
            img_path = safe_output_path(fname, store.output_dir)
        except ValueError:
            return web.json_response({"error": "Invalid file path"}, status=400)
        if not os.path.isfile(img_path):
            return web.json_response({"error": "Map file missing on disk"}, status=404)
        if request.query.get("preview") == "1":
            prev_path = await asyncio.to_thread(store.ensure_map_preview, row_id, map_name, fname)
            ctype = "image/webp" if prev_path.endswith(".webp") else "image/jpeg"
            return web.FileResponse(
                prev_path,
                headers={"Cache-Control": "public, max-age=86400", "Content-Type": ctype},
            )
        headers = {"Cache-Control": "public, max-age=86400"}
        if request.query.get("download") == "1":
            slug = make_material_slug(row.get("prompt", ""), row_id)
            res_label = str(row.get("aspect_ratio") or "4k").lower()
            suffix = BLENDER_MAP_SUFFIX[map_name]
            headers["Content-Disposition"] = f'attachment; filename="{slug}_{res_label}_{suffix}.png"'
        return web.FileResponse(img_path, headers=headers)

    @routes.delete("/api/history/{id}")
    async def api_delete(request):
        try:
            row_id = int(request.match_info["id"])
        except ValueError:
            return web.json_response({"error": "Invalid id"}, status=400)
        if not store.delete(row_id):
            return web.json_response({"error": "Not found"}, status=404)
        return web.json_response({"deleted": True})

    @routes.delete("/api/history")
    async def api_delete_all(request):
        deleted_count = store.delete_all()
        return web.json_response({"deleted": True, "count": deleted_count})

    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.add_routes(routes)
    app["store"] = store
    app["backend"] = backend

    async def on_startup(_app):
        await backend.start()

    async def on_cleanup(_app):
        await backend.stop()
        store.conn.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main():
    ap = argparse.ArgumentParser(description="FLUX 3 mobile web server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--comfy-host", default="127.0.0.1")
    ap.add_argument("--comfy-port", type=int, default=8188)
    ap.add_argument("--idle-unload-sec", type=int, default=300)
    args = ap.parse_args()

    app = create_app(args.comfy_host, args.comfy_port, args.idle_unload_sec)
    web.run_app(app, host=args.host, port=args.port, print=lambda msg: LOG.info("%s", msg))


if __name__ == "__main__":
    main()
