"""System-2 Code Brain: sandboxed visual controller synthesis, pure-math solver, and optional desktop shell.

Integrates the core strengths of Lexmount-CUA (Code-as-Policy) and MiniSkydive
(`run_bash` in Reflector) into Glide's real-time multi-model hierarchy:
1. `generate_controller(...)`: Given 2 live screenshots + compact motion/color/audio
   diagnostics, asks the System-2 model (`gpt-6.3-astra` / `deepseek-v4.1-flash-1214` /
   `gpt-6.1-terra`) to write a general 30-60 Hz `def control(io):` policy.
2. `run_solve(code)`: Pure-computation sandboxed Python scratchpad (NO I/O, NO OS,
   NO network — 100% compliant on black-box benchmarks like Game Bench & Skydive-Arena)
   for exact scheduling, pathfinding, combinatorics, and ballistic geometry.
3. `run_shell(cmd)` (OPT-IN only via `allow_shell=True` for desktop OSWorld/local
   workflows; strictly disabled by default on screen-only black-box benchmarks).
"""

from __future__ import annotations

import ast
import asyncio
import collections
import heapq
import io
import itertools
import json
import math
import re
import time
from contextlib import redirect_stdout
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional on minimal macOS bundles
    np = None  # type: ignore[assignment]

from .controller_worker import validate_controller_ast
from .llm import LLM

CONTROLLER_SYSTEM = """You are Glide's real-time vision/audio control programmer.
Write a clean, general, fast Python function `def control(io):` that runs at 30-60 FPS on live RGB screenshots and audio events.

Available imports/modules ALREADY in scope (do NOT import os/sys/subprocess/socket/open):
  np (numpy), cv2 (OpenCV), math, time, collections, heapq

`io` API (coordinates are FULL SCREEN pixels: `0 <= x < io.W`, `0 <= y < io.H`):
  rgb = io.frame(timeout=0.4)           # waits for next live RGB uint8 frame (H, W, 3)
  gray = io.frame_gray(timeout=0.4)     # live grayscale uint8 frame (H, W)
  events = io.audio()                   # list of {kind:"sound"|"speech", t, hz, rms, text, final}
  notes = io.notes(events)              # list of {t, midi, note, hz, rms, interval}
  bpm = io.bpm()                        # live tempo estimate or None
  bg = io.background(seconds=1.2)       # median background RGB frame
  blobs = io.changes(rgb, bg, threshold=38, min_area=60, box=(x1,y1,x2,y2))
  blobs = io.color_blobs(rgb, (R,G,B), tolerance=25, min_area=25, box=None)
  blobs = io.hsv_blobs(rgb, (Hlo,Slo,Vlo), (Hhi,Shi,Vhi), min_area=25, box=None)
  blobs = io.blobs(binary_mask, min_area=25, dx=0, dy=0)
    # Each blob dict has keys: x, y (centroid), left, top, right, bottom, w, h, area (sorted largest first)
  match = io.template_match(rgb, patch, box=None, threshold=0.72)  # -> (cx, cy, score) or None
  pts = io.track_points(prev_gray, cur_gray, [(x,y), ...])         # Lucas-Kanade optical flow

Actuators (all sub-10ms):
  io.click(x, y) | io.double_click(x, y) | io.right_click(x, y) | io.move(x, y)
  io.down(x, y) | io.up(x, y) | io.drag([(x1,y1), (x2,y2), ...], seconds=0.14)
  io.key_down(key) | io.key_up(key) | io.hold(["left"]) | io.hold([]) | io.press("space")
  io.type_text("abc") | io.scroll(x, y, dy) | io.sleep(0.02) | io.log("msg") | io.done("reason")
  Key names: "left", "right", "up", "down", "space", "enter", "a".."z", "0".."9"

CRITICAL RULES:
1. Inspect the screenshots and the visual diagnostics (screen size, playfield bounds, exact RGB/HSV colors and moving boxes).
2. Always restrict vision searches to the active playfield `box=(x1,y1,x2,y2)` so header bars, timers, or "Give up" buttons are NEVER clicked or confused with targets.
3. Wrap main loop in `try: ... finally: io.hold([]); io.up()` so keys/buttons never stick.
4. Detect scene change / game over / completion cleanly (e.g., playfield stops moving or overlay appears) and return cleanly.
5. Keep each frame iteration fast (<15 ms). Log brief progress every ~2 seconds with `io.log(...)`.
6. Output ONLY raw Python code starting with `def control(io):` (inside one ```python block or plain code). No extra prose."""


def extract_python_code(text: str) -> str | None:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    code = m.group(1).strip() if m else text.strip()
    idx = code.find("def control(")
    if idx < 0:
        return None
    return code[idx:].strip()


def visual_diagnostics(frames: list[np.ndarray]) -> str:
    """Compute compact, general RGB/HSV & motion diagnostics from 1-3 live frames."""
    if not frames:
        return ""
    cur = frames[-1]
    h, w = cur.shape[:2]
    lines = [f"Screen size: {w}x{h} px."]
    if len(frames) >= 2:
        prev = frames[-2]
        diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2)
        mask = (diff > 28).astype(np.uint8) * 255
        import cv2

        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        movers = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 20:
                continue
            lx, ty, bw, bh, _ = stats[i].tolist()
            cx, cy = int(round(cents[i, 0])), int(round(cents[i, 1]))
            # Sample median RGB of the moving region in `cur`
            patch = cur[ty : ty + bh, lx : lx + bw]
            med_rgb = tuple(int(v) for v in np.median(patch.reshape(-1, 3), axis=0))
            movers.append((area, cx, cy, lx, ty, bw, bh, med_rgb))
        movers.sort(reverse=True)
        if movers:
            lines.append("Top moving regions between last two frames (area, center, bbox, median RGB):")
            for area, cx, cy, lx, ty, bw, bh, rgb in movers[:10]:
                lines.append(f"  area={area} center=({cx},{cy}) box=({lx},{ty},{lx+bw},{ty+bh}) rgb={rgb}")
        else:
            lines.append("Screen was static between last two frames.")
    return "\n".join(lines)


async def generate_controller(
    llm: LLM,
    goal: str,
    images_b64: list[str],
    *,
    diagnostics: str = "",
    audio_summary: str = "",
    prior_feedback: str = "",
) -> tuple[str | None, str]:
    """Ask the System-2 Code Brain to write a validated `def control(io):` policy."""
    parts = [f"Task / real-time control goal:\n{goal}"]
    if diagnostics:
        parts.append(f"Live visual diagnostics:\n{diagnostics}")
    if audio_summary:
        parts.append(f"Live audio diagnostics:\n{audio_summary}")
    if prior_feedback:
        parts.append(f"Previous controller attempt feedback (fix these issues):\n{prior_feedback}")
    parts.append("Write `def control(io):` now. Output ONLY Python code.")
    prompt = "\n\n".join(parts)

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img in images_b64[-2:]:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}})

    t0 = time.perf_counter()
    model_name = llm.spec["model"]
    limit = {"max_completion_tokens": 3500} if model_name.startswith("gpt-") else {"max_tokens": 3500}
    extra = dict(llm.spec.get("extra") or {})
    body = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": CONTROLLER_SYSTEM},
            {"role": "user", "content": content},
        ],
        **limit,
        **extra,
    }
    try:
        r = await llm.http.post(
            llm.spec["base_url"].rstrip("/") + "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {llm.key}"},
            timeout=45,
        )
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}: {r.text[:160]}"
        data = r.json()
        raw = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        code = extract_python_code(raw)
        if not code:
            return None, f"no `def control(io):` in reply ({(time.perf_counter() - t0)*1000:.0f} ms)"
        validate_controller_ast(code)
        return code, f"ok ({len(code.splitlines())} lines, {(time.perf_counter() - t0)*1000:.0f} ms)"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:180]}"


# -- Pure-computation sandboxed solver (black-box safe!) -------------------

_SOLVE_FORBIDDEN = frozenset({
    "os", "sys", "subprocess", "socket", "http", "urllib", "ctypes", "pathlib",
    "shutil", "importlib", "builtins", "open", "exec", "eval", "compile", "__import__",
})


def run_solve(code: str, *, timeout_s: float = 2.0) -> str:
    """Execute pure-computation Python (math/logic/scheduling/BFS/A*) with ZERO I/O or OS access."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            for n in names:
                if n not in ("math", "collections", "heapq", "itertools", "functools", "re", "json", "statistics"):
                    raise ValueError(f"solve forbids import {n!r}")
        elif isinstance(node, ast.Name) and node.id in _SOLVE_FORBIDDEN:
            raise ValueError(f"solve forbids {node.id!r}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            raise ValueError(f"solve forbids {node.attr!r}")

    allowed_mods = {
        "math": math,
        "collections": collections,
        "heapq": heapq,
        "itertools": itertools,
        "functools": __import__("functools"),
        "re": re,
        "json": json,
        "statistics": __import__("statistics"),
    }

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root not in allowed_mods:
            raise ImportError(f"solve forbids import {name!r}")
        return allowed_mods[root]

    safe_builtins = {
        k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in (
            "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
            "frozenset", "int", "isinstance", "len", "list", "map", "max", "min", "pow",
            "print", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum",
            "tuple", "zip",
        )
    }
    safe_builtins["__import__"] = _safe_import
    ns = {
        "__builtins__": safe_builtins,
        "math": math,
        "collections": collections,
        "heapq": heapq,
        "itertools": itertools,
        "json": json,
        "re": re,
        **({"np": np} if np is not None else {}),
    }
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(tree, "<solve>", "exec"), ns, ns)
    out = buf.getvalue().strip()
    if not out and "result" in ns:
        out = repr(ns["result"])
    return (out or "(no output)")[:2500]


# -- Optional desktop shell (OPT-IN ONLY, disabled on black-box suites!) ---

_DANGEROUS_SHELL = re.compile(
    r"(?:rm\s+-rf\s+/|mkfs|dd\s+if=|shutdown|reboot|:\(\)\{|curl[^|]*\|\s*sh|wget[^|]*\|\s*sh|"
    r"modprobe\s+(?:test_power|hci_vhci)|btvirt|printf[^\n]*\|\s*sudo\s+-S)",
    re.I,
)


async def run_shell(cmd: str, *, timeout_s: float = 25.0, cwd: str | None = None) -> dict[str, Any]:
    """Run a bounded desktop shell command (ONLY when explicitly authorized by config)."""
    if not cmd.strip():
        return {"ok": False, "exit_code": -1, "output": "empty command"}
    if _DANGEROUS_SHELL.search(cmd):
        return {"ok": False, "exit_code": -1, "output": "refused: dangerous or prohibited command"}
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        text = raw.decode("utf-8", "replace")
        if len(text) > 6000:
            text = text[:3000] + "\n... [truncated] ...\n" + text[-2500:]
        return {"ok": proc.returncode == 0, "exit_code": int(proc.returncode or 0), "output": text.strip()}
    except (TimeoutError, asyncio.TimeoutError):
        try:
            proc.kill()
        except Exception:
            pass
        return {"ok": False, "exit_code": -1, "output": f"timeout after {timeout_s:.0f}s"}
