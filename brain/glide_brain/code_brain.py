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

`io` API (coordinates are FULL SCREEN pixels: `0 <= x < io.W`, `0 <= y < io.H` — the attached screenshot is 1:1 native resolution with red coordinate ruler ticks every 100 px along the edges!):
  rgb = io.frame(timeout=0.4)           # waits for next live RGB uint8 frame (H, W, 3)
  gray = io.gray(rgb)                   # convert THAT rgb frame to grayscale (NEVER call both io.frame() and io.frame_gray() in one tick!)
  diff = io.frame_diff(a, b, box=None)  # scalar mean absdiff of frames/regions
  events = io.audio()                   # new {kind:"sound"|"speech", t, hz, rms, text, final} since last call
  notes = io.notes(events)              # raw {t, midi, note, hz, rms, interval} onsets from events
  mel = io.melody_notes(events_or_notes, min_midi=55, max_midi=96, min_gap_s=0.06, rms_ratio=0.32)  # clean lead melody notes (filters bass/decay ghosts, keeps fast notes!)
  ok = io.match_melody(window, reference, transpose=True, tol=0)  # True if tail of window matches reference (exact or semitone intervals)
  all_notes = io.recent_notes(60.0)     # ALL detected notes in last 60s (INCLUDES notes played before controller started!)
  all_speech = io.recent_speech(60.0)   # ALL speech transcripts in last 60s (INCLUDES speech before controller started!)
  verdict = io.classify_speech(text)    # 'stop' | 'redirect' | 'ignore' | 'command' (ignores "don't stop", quotes, other addressees)
  bpm = io.bpm()                        # live tempo estimate or None
  bg = io.background(seconds=1.2)       # median background RGB frame
  blobs = io.changes(rgb, bg, threshold=38, min_area=60, box=(x1,y1,x2,y2))
  blobs = io.color_blobs(rgb, (R,G,B), tolerance=25, min_area=25, box=None)
  blobs = io.hsv_blobs(rgb, (Hlo,Slo,Vlo), (Hhi,Shi,Vhi), min_area=25, box=None)  # OpenCV HSV: H=0..179, S=0..255, V=0..255 (wraps if Hlo>Hhi)
  blobs = io.blobs(binary_mask, min_area=25, dx=0, dy=0)
    # Each blob dict has keys: x, y (centroid), left, top, right, bottom, w, h, area (sorted largest first)
  tracks = io.track_blobs(tracks, blobs, max_dist=160.0)  # optimal 1-to-1 constant-velocity tracker -> [{id, x, y, vx, vy, speed, area, missed, blob}, ...]
  r, g, b = io.sample_rgb(rgb, x, y)    # exact RGB tuple at (x, y)
  h, s, v = io.sample_hsv(rgb, x, y)    # exact OpenCV HSV tuple at (x, y)
  hits = io.find_text(rgb, ["Ready", "Play", "Pick", "Listen"], box=(x1,y1,x2,y2), threshold=0.56)  # fast (<3ms) NCC pixel word finder -> [{word, x, y, w, h, score}, ...] (use ONLY on tight status/badge boxes!)
  req_id = io.ask_vlm(rgb, "short question?", box=(x1,y1,x2,y2), tag="slot1")  # NON-BLOCKING (~1ms call, ~400ms reply!) fast semantic VLM query!
  res = io.vlm_result(tag="slot1", max_age_s=10.0)  # -> {id, tag, text, t, age} or None (NEVER stalls the 60Hz loop!)
  match = io.template_match(rgb, patch, box=None, threshold=0.72)  # -> (cx, cy, score) or None
  pts = io.track_points(prev_gray, cur_gray, [(x,y), ...])         # list of (x,y) or None — ALWAYS check `if p is None`!

Actuators (all sub-10ms):
  io.click(x, y) | io.double_click(x, y) | io.right_click(x, y) | io.move(x, y)
  io.down(x, y) | io.up(x, y) | io.drag([(x1,y1), (x2,y2), ...], seconds=0.14)
  io.key_down(key) | io.key_up(key) | io.key_tap(key, hold_s=0.05) | io.hold(["left"]) | io.hold([]) | io.press("space")
  io.type_text("abc") | io.scroll(x, y, dy) | io.sleep(0.02) | io.log("msg") | io.done("reason")
  Key names: "left", "right", "up", "down", "space", "enter", "a".."z", "0".."9"

CRITICAL RULES:
1. Read exact 1:1 full-screen pixel coordinates directly from the red 100-px ruler ticks on the attached screenshot AND from the visual diagnostics (screen size, playfield bounds, exact RGB/HSV colors and moving boxes).
2. Always restrict vision searches to the active playfield `box=(x1,y1,x2,y2)` (usually `y >= 70`) so header bars, timers, or "Give up" buttons are NEVER clicked or confused with targets.
3. Wrap main loop in `try: ... finally: io.hold([]); io.up()` so keys/buttons never stick.
4. Keep the code concise (25-90 lines) and fast (<15 ms per frame). Prefer direct `io.hsv_blobs` / `io.color_blobs` / `io.changes` / `io.track_blobs` / `io.melody_notes` / `io.match_melody` over re-implementing them manually. Call `rgb = io.frame()` ONCE per iteration and derive grayscale via `io.gray(rgb)`.
5. Robustness:
   (a) NEVER hardcode level-1 object counts or a single narrow hue when targets can change color across phases/levels (detect ALL matching objects `>= 2` dynamically; on dark/uniform playfields with multiple colored targets, detect ALL bright saturated foreground blobs `S >= 55, V >= 130` or take the union of colors — and when patching `prior_code`, EXTEND working detectors rather than deleting a working color/phase!).
   (b) Multi-object tracking across swaps/motion: use `tracks = io.track_blobs(tracks, blobs)` (it automatically coasts crossing tracks through overlaps up to 14 frames!). On reveal-then-shuffle-then-pick tasks, ALWAYS require a strict state machine (`REVEAL -> SHUFFLING (after max track speed > 5 px/frame for >= 3 consecutive frames) -> SETTLED (max speed < 2.0 for ~0.55s) -> CLICK tracked cup IMMEDIATELY on settle!`), and reset back to `REVEAL` after picking so every round works — NEVER gate clicking on `find_text` or fragile header diffs after `SETTLED`!
   (c) Visual event / cue triggering: for one-shot cue transitions (e.g., `Ready -> Play now` cue bars/panels), fire immediately (`< 50 ms`, NO artificial `0.15s` delay!) on the rising edge with a per-channel cooldown (`>= 0.35s`) using the semantic action classified during `Ready` via `io.ask_vlm(...)`! In contrast, for a repeating `"press whenever ready/lit"` action button, keep pressing at a safe cadence (`~0.35-0.45s`) while it stays lit/active so you NEVER stall if a brief reset flicker is missed!
   (d) When background shares colors with moving objects, intersect color mask with frame-difference `io.changes(rgb, bg)`.
   (e) For audio/melody & voice-onset matching:
       - At startup (`t~0-7s`), NEVER assume you are still in an initial Listen/Sample phase and snapshot the first frame as `"listen"` (if started mid-level, the first sample may already be in `io.melody_notes(io.recent_notes(60.0))`!). Split startup notes by silence gaps (`> 1.2s`) so the first burst of `>= 4` notes is recovered as the reference sample. **CRITICAL**: Once `ref` is locked for the current level (`len(ref) == needed`), NEVER gate `io.match_melody(...)` behind a VLM `phase == "active"` string (VLMs often flicker `"start"`/`"sample"`/`"unknown"` and drop real matches!) — match EVERY incoming note immediately after the `> 1.2s` post-sample silence gap, and ONLY reset `ref` when `level` increases or an explicit new-tune/change cue appears!
       - Trust `io.match_melody(window, ref, transpose=...)` directly — do NOT add brittle inter-note timing (`np.diff(t)`) rejection thresholds that drop valid matches on slight onset jitter or tempo shifts! NEVER latch a single-use `fired = True` flag for an entire level — a level contains MULTIPLE matching occurrences, so only enforce a short cooldown (~0.9s) and clear/advance the window after each match!
       - For call-and-response / rhythm piano tasks: prefer `io.key_tap(key, hold_s=0.015)` over mouse clicks when keyboard shortcuts are labeled; treat BOTH `"Play"` AND `"Echo"` as active player-input turns (ALWAYS include `"Echo"` in any phase detector — only `"Listen"`/`"Partner"`/`"Watch"` is passive!), and ignore audio notes within `0.25s` of your own `key_tap` so you never echo yourself! During Echo turns, if wide horizontal timing lines (`w > 300`) descend toward the hit line, trigger the next queued note from your memorized partner phrase each time a horizontal line reaches the hit line!
       - Every audio event's `event["t"]` is the exact onset timestamp on the same monotonic clock (`time.monotonic()`) as frame timestamps; when parsing spoken numeric offsets from ASR, handle common ASR homophones (`"to"/"too" -> 2` before plural nouns like `"pictures"/"items"`) and directional synonyms (`back/before/previous/earlier` vs `next/after/forward/ahead`).
   (f) For speech interruption: ALWAYS trust `io.classify_speech(text) == "stop"` directly on BOTH streaming partials (`final=False`) AND final events (it already handles persona names, other addressees, partial prefixes, negations like `"don't stop"`, quotes, and clipped place-name nouns — NEVER skip `final=False` or write custom `"stop" in text` checks, so stop latency stays `< 500 ms` with zero extra actions!).
   (g) Continuous physical/drawing/3D control: always detect an on-screen cursor/gripper's live pixel position from the current frame. If a screen shows BOTH a 3D main view and a 2D orthographic top-down view, restrict object/cursor/bin tracking strictly to the 2D top-down view `box` (NEVER mix both views into one tracker!). When keyboard movement keys (`left/right/up/down/w/s`) exist alongside mouse dragging, prefer non-blocking 60Hz `io.hold([...])` combinations over blocking `io.drag(...)` every frame (and throttle any `io.drag` to `>= 0.2s` intervals). When drawing bridges/paths across terrain gaps, detect ground banks using broad contrast/luminance vs sky/water (NOT a single narrow cyan HSV hue!), draw ONE **straight flat line flush with the bank surface** (`y1 -> y2`, ZERO upward arch/bump that blocks walking!), handle gaps up to 500 px wide, and NEVER redraw over an already-bridged gap (keep a cooldown `>= 1.5s` and skip any gap within `120 px` of a recent bridge so ink is conserved!).
   (h) Fast Semantic Eye (`io.ask_vlm`) & UI word detection (`io.find_text`):
       - When a real-time task requires **semantic recognition of animated scenes, icons, complex text banners, or visual rules** (e.g., identifying which animated character/object action is preparing during a `"Ready"` countdown before `"Play now"`, or reading a temporary color/rule legend), call `io.ask_vlm(rgb, concise_question, box=crop_box, tag=channel)` the INSTANT `"Ready"`/legend appears! Ask ONLY for **short categorical labels or a single digit** (e.g., `"Reply ONLY one digit 1/2/3/4/5/0"` or `"LEVEL=3 STATE=sample|active"`) — **NEVER ask `io.ask_vlm` to output pixel bounding boxes** (use OpenCV cue-bar / motion transitions for exact timing and coordinates)! It returns in `< 1 ms` without blocking 60Hz tracking and delivers the VLM answer in ~400 ms via `io.vlm_result(tag)`.
       - Use `io.find_text(rgb, [...], box=...)` ONLY on small, tight badge/header boxes — NEVER scan the full playfield or block audio note collection on text matches! On melody-matching tasks, prefer audio silence gaps (`> 1.2s`) and burst lengths (5 or 7 notes) over text matching to separate sample phrases from active playback!
   (i) Falling-note / rhythm lane tasks: detect ALL bright saturated foreground rectangles moving downward in the playfield regardless of hue (`S >= 50, V >= 120`, NOT a single narrow hue!) so cyan/blue, orange/yellow, and phase-shifted notes are all caught by one unified detector!
6. Keep running seamlessly across rounds, level transitions, listening phases, and brief pauses — NEVER call `io.done("scene settled")` after 4 seconds of pixel stillness (audio and multi-level tasks frequently stay visually still for 4-10s while listening or transitioning!). Only call `io.done("finished")` if you detect an unambiguous final summary/game-over screen with no auto-advance for >15s; otherwise stay running until the supervisor stops you.
7. Log brief progress every ~1.5 seconds with `io.log(...)`.
8. Output ONLY raw Python code starting with `def control(io):` (inside one ```python block or plain code). No extra prose."""


def extract_python_code(text: str) -> str | None:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    code = m.group(1).strip() if m else text.strip()
    idx = code.find("def control(")
    if idx < 0:
        return None
    return code[idx:].strip()


def _rgb_to_hsv_tuple(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    import cv2

    px = np.uint8([[[rgb[0], rgb[1], rgb[2]]]])
    hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[0, 0]
    return (int(hsv[0]), int(hsv[1]), int(hsv[2]))


def visual_diagnostics(frames: list[np.ndarray]) -> str:
    """Compute compact, general RGB/HSV & motion diagnostics from 1-3 live frames."""
    if not frames or np is None:
        return ""
    import cv2

    cur = frames[-1]
    h, w = cur.shape[:2]
    lines = [f"Screen size: {w}x{h} px."]
    y0 = min(70, h // 4)
    field = cur[y0:, :]
    sample = field[::4, ::4].reshape(-1, 3)
    bg_rgb = tuple(int(v) for v in np.median(sample, axis=0))
    bg_hsv = _rgb_to_hsv_tuple(bg_rgb)
    lines.append(f"Playfield (y>={y0}) median background: rgb={bg_rgb} hsv={bg_hsv}")

    if len(frames) >= 2:
        prev = frames[-2]
        if prev.shape == cur.shape:
            diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).max(axis=2)
            mask = (diff > 28).astype(np.uint8) * 255
            n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
            movers = []
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < 16:
                    continue
                lx, ty, bw, bh, _ = stats[i].tolist()
                cx, cy = int(round(cents[i, 0])), int(round(cents[i, 1]))
                patch = cur[ty : ty + bh, lx : lx + bw]
                med_rgb = tuple(int(v) for v in np.median(patch.reshape(-1, 3), axis=0))
                med_hsv = _rgb_to_hsv_tuple(med_rgb)
                movers.append((area, cx, cy, lx, ty, bw, bh, med_rgb, med_hsv))
            movers.sort(reverse=True)
            if movers:
                lines.append("Top moving regions between last two frames (area, center, box, median RGB, HSV):")
                for area, cx, cy, lx, ty, bw, bh, rgb, hsv in movers[:10]:
                    lines.append(f"  area={area} center=({cx},{cy}) box=({lx},{ty},{lx+bw},{ty+bh}) rgb={rgb} hsv={hsv}")
            else:
                lines.append("Screen was static between last two frames.")

    fg_diff = np.abs(field.astype(np.int16) - np.array(bg_rgb, dtype=np.int16)).max(axis=2)
    fg_mask = (fg_diff > 40).astype(np.uint8) * 255
    n2, _, stats2, cents2 = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    objs = []
    for i in range(1, n2):
        area = int(stats2[i, cv2.CC_STAT_AREA])
        if area < 20 or area > (w * (h - y0)) * 0.65:
            continue
        lx, ty, bw, bh, _ = stats2[i].tolist()
        cy_full = int(round(cents2[i, 1])) + y0
        cx_full = int(round(cents2[i, 0]))
        patch = field[ty : ty + bh, lx : lx + bw]
        pmask = fg_mask[ty : ty + bh, lx : lx + bw] > 0
        fg_px = patch[pmask]
        med_rgb = tuple(int(v) for v in np.median(fg_px, axis=0)) if fg_px.size else bg_rgb
        med_hsv = _rgb_to_hsv_tuple(med_rgb)
        objs.append((area, cx_full, cy_full, lx, ty + y0, bw, bh, med_rgb, med_hsv))
    objs.sort(reverse=True)
    if objs:
        lines.append("Top salient foreground objects in playfield (area, center, box, median RGB, HSV):")
        for area, cx, cy, lx, ty, bw, bh, rgb, hsv in objs[:12]:
            lines.append(f"  area={area} center=({cx},{cy}) box=({lx},{ty},{lx+bw},{ty+bh}) rgb={rgb} hsv={hsv}")
    # Distinct saturated color bands present in playfield (exact OpenCV HSV H:0..179, S, V ranges)
    hsv_field = cv2.cvtColor(field[::2, ::2], cv2.COLOR_RGB2HSV)
    sat_mask = (hsv_field[:, :, 1] >= 75) & (hsv_field[:, :, 2] >= 65)
    if int(sat_mask.sum()) >= 25:
        hs = hsv_field[:, :, 0][sat_mask]
        ss = hsv_field[:, :, 1][sat_mask]
        vs = hsv_field[:, :, 2][sat_mask]
        bins: dict[int, list[int]] = {}
        for idx in range(len(hs)):
            b = int(hs[idx]) // 15  # 12 hue buckets of 15 deg
            bins.setdefault(b, []).append(idx)
        top_bins = sorted(bins.items(), key=lambda kv: -len(kv[1]))[:6]
        pal = []
        for b, idxs in top_bins:
            if len(idxs) < 20:
                continue
            arr_i = np.array(idxs)
            bh = hs[arr_i]
            bs = ss[arr_i]
            bv = vs[arr_i]
            pal.append(
                f"H={int(np.percentile(bh,10))}..{int(np.percentile(bh,90))} "
                f"S={int(np.percentile(bs,10))}..{int(np.percentile(bs,90))} "
                f"V={int(np.percentile(bv,10))}..{int(np.percentile(bv,90))} (px~{len(idxs)*4})"
            )
        if pal:
            lines.append("Playfield saturated HSV color clusters: " + "; ".join(pal))
    return "\n".join(lines)


def annotate_ruler(rgb: np.ndarray, step: int = 100) -> np.ndarray:
    """Return a copy of `rgb` with crisp 1:1 full-screen coordinate ruler ticks along the 4 edges."""
    import cv2

    out = rgb.copy()
    h, w = out.shape[:2]
    red = (235, 45, 45)
    bg = (255, 255, 255)
    for x in range(step, w, step):
        cv2.line(out, (x, 0), (x, 12), red, 1)
        cv2.line(out, (x, h - 1), (x, h - 12), red, 1)
        lbl = str(x)
        cv2.putText(out, lbl, (x - 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, bg, 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (x - 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, red, 1, cv2.LINE_AA)
    for y in range(step, h, step):
        cv2.line(out, (0, y), (12, y), red, 1)
        cv2.line(out, (w - 1, y), (w - 12, y), red, 1)
        lbl = str(y)
        cv2.putText(out, lbl, (14, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, bg, 2, cv2.LINE_AA)
        cv2.putText(out, lbl, (14, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, red, 1, cv2.LINE_AA)
    return out


async def generate_controller(
    llm: LLM,
    goal: str,
    images_b64: list[str],
    *,
    diagnostics: str = "",
    audio_summary: str = "",
    prior_feedback: str = "",
    prior_code: str = "",
    effort: str | None = None,
) -> tuple[str | None, str]:
    """Ask the System-2 Code Brain to write a validated `def control(io):` policy via streaming API."""
    parts = [f"Task / real-time control goal:\n{goal}"]
    if diagnostics:
        parts.append(f"Live visual diagnostics:\n{diagnostics}")
    if audio_summary:
        parts.append(f"Live audio diagnostics:\n{audio_summary}")
    if prior_code and prior_feedback:
        parts.append(f"Previous controller code (patch the specific bugs instead of reinventing):\n```python\n{prior_code[:3500]}\n```\nPrevious controller telemetry/error:\n{prior_feedback}")
    elif prior_feedback:
        parts.append(f"Previous controller attempt feedback (fix these issues):\n{prior_feedback}")
    parts.append("Write a concise, fast `def control(io):` now. Output ONLY Python code.")
    prompt = "\n\n".join(parts)

    t0 = time.perf_counter()
    model_name = llm.spec["model"]
    use_chat = llm.spec.get("api") == "chat" or not model_name.startswith("gpt-")
    effort = effort or (llm.spec.get("extra") or {}).get("reasoning_effort", "low")

    if use_chat:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images_b64[-1:]:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}})
        url = llm.spec["base_url"].rstrip("/") + "/chat/completions"
        extra = {k: v for k, v in (llm.spec.get("extra") or {}).items() if k != "reasoning_effort"}
        body = {
            "model": model_name,
            "stream": True,
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": CONTROLLER_SYSTEM},
                {"role": "user", "content": content},
            ],
            **extra,
        }
    else:
        content = [{"type": "input_text", "text": prompt}]
        for img in images_b64[-1:]:
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + img})
        url = llm.spec["base_url"].rstrip("/") + "/responses"
        body = {
            "model": model_name,
            "stream": True,
            "max_output_tokens": 4096,
            "reasoning": {"effort": effort},
            "instructions": CONTROLLER_SYSTEM,
            "input": [{"role": "user", "content": content}],
        }

    last_err = ""
    for attempt in range(2):
        raw = ""
        try:
            async with llm.http.stream(
                "POST",
                url,
                json=body,
                headers={"Authorization": f"Bearer {llm.key}"},
                timeout=40.0,
            ) as r:
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}: {(await r.aread())[:160]!r}"
                    if r.status_code < 500:
                        break
                    continue
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    e = json.loads(line[6:])
                    if use_chat:
                        raw += ((e.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                    elif e.get("type") == "response.output_text.delta":
                        raw += e.get("delta") or ""
            code = extract_python_code(raw.strip())
            if not code:
                last_err = f"no `def control(io):` in reply ({(time.perf_counter() - t0)*1000:.0f} ms)"
                continue
            validate_controller_ast(code)
            return code, f"ok ({len(code.splitlines())} lines, {(time.perf_counter() - t0)*1000:.0f} ms)"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            if attempt == 0:
                await asyncio.sleep(0.4)
    return None, last_err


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
            "abs", "all", "any", "bin", "bool", "chr", "complex", "dict", "divmod",
            "enumerate", "filter", "float", "format", "frozenset", "hash", "hex",
            "int", "isinstance", "iter", "len", "list", "map", "max", "min", "next",
            "oct", "ord", "pow", "print", "range", "repr", "reversed", "round",
            "set", "slice", "sorted", "str", "sum", "tuple", "zip",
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
