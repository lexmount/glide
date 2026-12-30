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
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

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
  mm = io.melody_matcher(length=5, transpose=False, gap_s=1.2, cooldown_s=0.9)  # stateful streaming melody reference + matcher! Call `mm.update(events)` -> True on match; `mm.reset(length=7, transpose=True)` on level/tune change!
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
  tracks = io.track_blobs(tracks, blobs, max_dist=160.0, y_weight=1.0)  # optimal 1-to-1 constant-velocity occlusion-safe tracker (set y_weight=2.5 for horizontal-row 2.5D crossings!) -> [{id, x, y, vx, vy, speed (px/frame), vx_s, vy_s, speed_s (px/sec), area, missed, blob}, ...]
  gaps = io.terrain_gaps(rgb, box=(30, 340, io.W-30, 695))  # general bottom-up bright/icy terrain bank & sloped-gap detector -> [{x1, y1, x2, y2, bank_l_x1, bank_r_x2, w, covered, coverage, banks}, ...]
  bars = io.horizontal_bars(rgb, box=(30, 110, io.W-30, 260))  # solid amber/green horizontal cue/progress bars (centered-bar safe!) -> [{x, y, left, right, w, h, color:"amber"|"green", slot:0|1}, ...]
  hit, frac, py = io.row_sweep(prev_gray, cur_gray, box=(x1, y1, x2, y2), diff_thresh=10, col_frac=0.22)  # wide horizontal timing-line/sweep detector (pair with rising-edge flag!)
  cur = io.ring_cursor(rgb, box=(x1, y1, x2, y2), lock_box=None, holding_hint=None)  # MORPH_CLOSE hollow-crosshair tracker (cyan/green + gold holding!) -> {x, y, w, h, area, green_px, cyan_px, gold_px, locked, holding} or None
  r, g, b = io.sample_rgb(rgb, x, y)    # exact RGB tuple at (x, y)
  h, s, v = io.sample_hsv(rgb, x, y)    # exact OpenCV HSV tuple at (x, y)
  hits = io.find_text(rgb, ["Ready", "Play", "Pick", "Listen"], box=(x1,y1,x2,y2), threshold=0.56)  # fast (<3ms) NCC pixel word finder -> [{word, x, y, w, h, score}, ...] (use ONLY on tight status/badge boxes!)
  req_id = io.ask_vlm(rgb, "short question?", box=(x1,y1,x2,y2), tag="slot1", prev_rgb=earlier_rgb)  # NON-BLOCKING (~1ms call, ~500ms reply!) fast semantic VLM query! Passing `prev_rgb` (~0.35s earlier frame) auto-compensates camera scroll and draws bright magenta focus boxes around locally moving objects!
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
4. Keep the code concise (35-75 lines — NEVER bloat code with "final results" / `io.done()` detection!) and fast (<15 ms per frame). Prefer direct `io.hsv_blobs` / `io.color_blobs` / `io.changes` / `io.track_blobs` / `io.melody_notes` / `io.match_melody` over re-implementing them manually. Call `rgb = io.frame()` ONCE per iteration and derive grayscale via `io.gray(rgb)`.
5. General robustness patterns:
   (a) Dynamic target detection: NEVER hardcode level-1 object counts or a single narrow hue when targets can change color or count across phases. Detect matching foreground blobs dynamically using generous HSV saturation/value margins from the attached visual diagnostics, and when patching `prior_code`, extend working detectors rather than deleting a working color/phase. When background shares colors with moving targets, intersect the color mask with frame-difference `io.changes(rgb, bg)`.
   (b) Multi-object tracking across motion and occlusion: use `tracks = io.track_blobs(tracks, blobs)` (velocities `vx_s`, `vy_s`, `speed_s` are in px/sec; tracks coast across brief overlaps with `missed > 0`). Prefer compact, non-overlapping anchor features on moving objects when wide silhouettes merge during fast crossings, look up a locked target in `tracks` (not only currently visible detections) so coasting preserves its ID, and wait for visible objects to settle below a stillness threshold before clicking or resetting between rounds.
   (c) Visual cue & rhythm timing: use `io.horizontal_bars(...)` or `io.row_sweep(...)` for fast bar/lane rising-edge detection (<1 ms), debounce state transitions cleanly, and calibrate screen geometry (active lanes, hit lines, or bounding boxes) dynamically from the live frame rather than relying on hardcoded coordinates.
   (d) Audio/melody & speech responsiveness: use `io.melody_matcher(...)` with `io.melody_notes(io.recent_notes(...))` for note-sequence tracking; align `event["t"]` with `time.monotonic()`; trust `io.classify_speech(text) == "stop"` on both streaming partials and finals for immediate halt.
   (e) Continuous drawing & closed-loop servoing: use `io.terrain_gaps(...)` for side-scrolling gap detection and `io.ring_cursor(...)` for cursor/reticle servoing, keeping drag trajectories smooth and anchored cleanly onto solid surfaces, and verifying closed-loop state transitions (open/closed/holding or on-target alignment) from live frames before committing release/drop actions.
   (f) Fast Semantic Eye (`io.ask_vlm`) & UI word detection (`io.find_text`): NEVER call `io.ask_vlm` or `io.find_text` inside high-frequency motion loops when color/geometry suffices (<1 ms). Reserve `io.ask_vlm` strictly for semantic content or static rule/status text cropped tightly to the relevant region, requesting only short categorical labels or digits (never pixel coordinates), and stop re-querying once the current cue/rule is resolved.
6. Keep running seamlessly across rounds, level transitions, listening phases, and brief pauses — do NOT write end-of-session boilerplate or call `io.done(...)` prematurely; the parent supervisor inspects the screen periodically and stops the worker when the task is truly complete.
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
        shown = objs[:14]
        lower_y = int(h * 0.72)
        seen_ids = {id(o) for o in shown}
        for o in objs[14:]:
            if o[2] >= lower_y and id(o) not in seen_ids:
                shown.append(o)
                seen_ids.add(id(o))
                if len(shown) >= 18:
                    break
        for area, cx, cy, lx, ty, bw, bh, rgb, hsv in shown:
            lines.append(f"  area={area} center=({cx},{cy}) box=({lx},{ty},{lx+bw},{ty+bh}) rgb={rgb} hsv={hsv}")
    # Also summarize salient pills/badges in top header strip (y < 85) so level/status crops stay tight
    hdr_h = min(85, h // 4)
    if hdr_h >= 24:
        hdr = cur[:hdr_h, :]
        hdr_bg = tuple(int(v) for v in np.median(hdr[::2, ::4].reshape(-1, 3), axis=0))
        hdr_diff = np.abs(hdr.astype(np.int16) - np.array(hdr_bg, dtype=np.int16)).max(axis=2)
        hdr_mask = (hdr_diff > 32).astype(np.uint8) * 255
        nh, _, sh, ch = cv2.connectedComponentsWithStats(hdr_mask, connectivity=8)
        hpills = []
        for i in range(1, nh):
            area = int(sh[i, cv2.CC_STAT_AREA])
            if area < 40 or area > (w * hdr_h) * 0.5:
                continue
            lx, ty, bw, bh, _ = sh[i].tolist()
            patch = hdr[ty : ty + bh, lx : lx + bw]
            pmask = hdr_mask[ty : ty + bh, lx : lx + bw] > 0
            fg_px = patch[pmask]
            med_rgb = tuple(int(v) for v in np.median(fg_px, axis=0)) if fg_px.size else hdr_bg
            hpills.append((area, lx, ty, lx + bw, ty + bh, med_rgb, _rgb_to_hsv_tuple(med_rgb)))
        hpills.sort(reverse=True)
        if hpills:
            lines.append(
                "Top header bar (y<85) salient badges: "
                + "; ".join(f"box=({lx},{ty},{rx},{by}) rgb={rgb} hsv={hsv}" for _, lx, ty, rx, by, rgb, hsv in hpills[:6])
            )
    # Also surface thin horizontal colored progress/cue bars in upper stage band (y=85..280)
    band_y1, band_y2 = min(85, h // 4), min(280, int(h * 0.40))
    if band_y2 - band_y1 >= 30:
        bhsv = cv2.cvtColor(cur[band_y1:band_y2, :], cv2.COLOR_RGB2HSV)
        bmask = ((bhsv[:, :, 1] >= 55) & (bhsv[:, :, 2] >= 125)).astype(np.uint8) * 255
        nb, _, sb, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
        bars = []
        for i in range(1, nb):
            lx, ty, bw, bh, area = sb[i].tolist()
            if bw >= 22 and 3 <= bh <= 28 and bw >= bh * 2.2 and area >= 50:
                patch = bhsv[ty : ty + bh, lx : lx + bw]
                pmask = bmask[ty : ty + bh, lx : lx + bw] > 0
                pxs = patch[pmask]
                mh = tuple(int(v) for v in np.median(pxs, axis=0)) if pxs.size else (0, 0, 0)
                bars.append((area, lx, ty + band_y1, lx + bw, ty + bh + band_y1, mh))
        bars.sort(reverse=True)
        if bars:
            lines.append(
                "Upper stage thin colored horizontal bars (y=85..280): "
                + "; ".join(f"box=({lx},{ty},{rx},{by}) hsv={mh}" for _, lx, ty, rx, by, mh in bars[:6])
            )
    # Distinct colored HSV bands in playfield (both vivid S>=75 and pastel/tinted cards S=20..74, V>=120)
    hsv_field = cv2.cvtColor(field[::2, ::2], cv2.COLOR_RGB2HSV)
    for label, smask in (
        ("Playfield vivid HSV clusters", (hsv_field[:, :, 1] >= 75) & (hsv_field[:, :, 2] >= 65)),
        ("Playfield pastel/tinted HSV clusters", (hsv_field[:, :, 1] >= 20) & (hsv_field[:, :, 1] < 75) & (hsv_field[:, :, 2] >= 120)),
    ):
        if int(smask.sum()) < 25:
            continue
        hs = hsv_field[:, :, 0][smask]
        ss = hsv_field[:, :, 1][smask]
        vs = hsv_field[:, :, 2][smask]
        bins: dict[int, list[int]] = {}
        for idx in range(len(hs)):
            b = int(hs[idx]) // 15
            bins.setdefault(b, []).append(idx)
        top_bins = sorted(bins.items(), key=lambda kv: -len(kv[1]))[:6]
        pal = []
        for b, idxs in top_bins:
            if len(idxs) < 25:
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
            lines.append(f"{label}: " + "; ".join(pal))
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
        for img in images_b64[-2:]:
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
        for img in images_b64[-2:]:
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


# -- OS-level process sandboxing helpers (macOS Seatbelt + Linux rlimits) ---

def _sb_escape(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def macos_sandbox_cmd(
    cmd: list[str],
    *,
    allow_read_files: Iterable[str] = (),
    allow_read_dirs: Iterable[str] = (),
) -> list[str]:
    """Wrap `cmd` in macOS `sandbox-exec` denying network, writes, fork/exec, and user files."""
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        return cmd
    exe_paths = {str(Path(sys.executable)), str(Path(sys.executable).resolve())}
    if cmd:
        exe_paths.add(str(Path(cmd[0])))
        try:
            exe_paths.add(str(Path(cmd[0]).resolve()))
        except OSError:
            pass
    dir_paths = set()
    for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *allow_read_dirs):
        if not p:
            continue
        dir_paths.add(str(Path(p)))
        try:
            dir_paths.add(str(Path(p).resolve()))
        except OSError:
            pass
    file_paths = set()
    for p in allow_read_files:
        if not p:
            continue
        file_paths.add(str(Path(p)))
        try:
            file_paths.add(str(Path(p).resolve()))
        except OSError:
            pass

    sys_read_dirs = (
        "/System/Library",
        "/System/Cryptexes/OS",
        "/System/Volumes/Preboot/Cryptexes/OS",
        "/usr/lib",
        "/usr/share",
        "/Library/Apple",
        "/private/var/db/dyld",
        "/private/var/db/timezone",
    )
    sys_read_lits = ("/", "/dev/null", "/dev/urandom", "/dev/random", "/dev/zero")

    allow_exec = " ".join(f'(literal "{_sb_escape(p)}")' for p in sorted(exe_paths))
    read_subpaths = " ".join(f'(subpath "{_sb_escape(p)}")' for p in sorted(set(sys_read_dirs) | dir_paths))
    read_lits = " ".join(f'(literal "{_sb_escape(p)}")' for p in sorted(set(sys_read_lits) | file_paths))
    # Strict allowlist (`deny default`): blocks network, file writes, process fork/exec,
    # cross-process signals, and all filesystem reads outside the Python runtime, OS shared
    # libraries, and explicitly passed IPC files — including any `glide.conf` inside `/Applications`.
    profile = (
        "(version 1)"
        "(deny default)"
        f"(allow process-exec {allow_exec})"
        "(allow process-info* (target self))"
        "(allow signal (target self))"
        "(allow sysctl-read)"
        "(allow file-read-metadata)"
        f"(allow file-read-data {read_subpaths} {read_lits})"
        f"(allow file-map-executable {read_subpaths})"
        '(allow file-write-data (literal "/dev/null"))'
        '(deny file-read-data (regex #"/[Gg][Ll][Ii][Dd][Ee]\\.[Cc][Oo][Nn][Ff]$") (regex #"/\\.[Ee][Nn][Vv]$"))'
    )
    return ["/usr/bin/sandbox-exec", "-p", profile, *cmd]


# -- Pure-computation sandboxed solver (black-box safe!) -------------------

_SOLVE_FORBIDDEN = frozenset({
    "os", "sys", "subprocess", "socket", "http", "urllib", "ctypes", "pathlib",
    "shutil", "importlib", "builtins", "open", "exec", "eval", "compile", "__import__",
    "codecs", "io", "inspect", "gc", "signal", "resource", "pty", "fcntl",
})
_SOLVE_FORBIDDEN_ATTRS = frozenset({
    "codecs", "builtins", "sys", "os", "modules", "popen", "system", "open",
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt",
    "genfromtxt", "fromfile", "tofile", "memmap", "ctypeslib",
    "gi_frame", "cr_frame", "ag_frame", "f_back", "f_globals", "f_locals", "f_builtins",
})

_SOLVE_CHILD_BOOTSTRAP = r"""
import ast, collections, functools, heapq, io, itertools, json, math, re, statistics, sys, types
from contextlib import redirect_stdout

try:
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    cpu_lim = max(1, int(float(sys.argv[1]) + 1.0))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
except Exception:
    pass

try:
    import pyseccomp as _sc
    _g = _sc.SyscallFilter(defaction=_sc.ALLOW)
    for _name in ("socket", "socketpair", "connect", "clone", "clone3", "fork", "vfork", "execve", "execveat", "io_uring_setup"):
        try:
            _g.add_rule(_sc.ERRNO(1), _name)
        except Exception:
            pass
    _g.load()
except Exception:
    pass

def _ns(mod, names):
    return types.SimpleNamespace(**{k: getattr(mod, k) for k in names if hasattr(mod, k)})

_safe_math = _ns(math, [k for k in dir(math) if not k.startswith("_")])
_safe_collections = _ns(collections, ("deque", "Counter", "defaultdict", "OrderedDict", "namedtuple", "ChainMap"))
_safe_heapq = _ns(heapq, ("heappush", "heappop", "heappushpop", "heapify", "heapreplace", "merge", "nlargest", "nsmallest"))
_safe_itertools = _ns(itertools, [k for k in dir(itertools) if not k.startswith("_")])
_safe_functools = _ns(functools, ("lru_cache", "cache", "reduce", "partial", "cmp_to_key"))
_safe_re = _ns(re, ("search", "match", "fullmatch", "findall", "finditer", "sub", "subn", "split", "compile", "escape", "I", "M", "S", "X", "IGNORECASE", "MULTILINE", "DOTALL"))
_safe_json = _ns(json, ("loads", "dumps"))
_safe_statistics = _ns(statistics, ("mean", "fmean", "median", "median_low", "median_high", "mode", "multimode", "pstdev", "pvariance", "stdev", "variance", "quantiles"))

_allowed_mods = {
    "math": _safe_math,
    "collections": _safe_collections,
    "heapq": _safe_heapq,
    "itertools": _safe_itertools,
    "functools": _safe_functools,
    "re": _safe_re,
    "json": _safe_json,
    "statistics": _safe_statistics,
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".")[0]
    if root not in _allowed_mods:
        raise ImportError(f"solve forbids import {name!r}")
    return _allowed_mods[root]

import builtins as _b
_safe_builtins = {
    k: getattr(_b, k)
    for k in (
        "abs", "all", "any", "bin", "bool", "chr", "complex", "dict", "divmod",
        "enumerate", "filter", "float", "format", "frozenset", "hash", "hex",
        "int", "isinstance", "iter", "len", "list", "map", "max", "min", "next",
        "oct", "ord", "pow", "print", "range", "repr", "reversed", "round",
        "set", "slice", "sorted", "str", "sum", "tuple", "zip",
        "Exception", "ValueError", "KeyError", "IndexError", "TypeError", "ZeroDivisionError",
    )
}
_safe_builtins["__import__"] = _safe_import

_code = sys.stdin.read()
_tree = ast.parse(_code)
_space = {
    "__builtins__": _safe_builtins,
    "math": _safe_math,
    "collections": _safe_collections,
    "heapq": _safe_heapq,
    "itertools": _safe_itertools,
    "functools": _safe_functools,
    "json": _safe_json,
    "re": _safe_re,
    "statistics": _safe_statistics,
}
_buf = io.StringIO()
with redirect_stdout(_buf):
    exec(compile(_tree, "<solve>", "exec"), _space, _space)
_out = _buf.getvalue().strip()
if not _out and "result" in _space:
    _out = repr(_space["result"])
sys.stdout.write((_out or "(no output)")[:2500])
"""


def _validate_solve_ast(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            for n in names:
                if n not in ("math", "collections", "heapq", "itertools", "functools", "re", "json", "statistics"):
                    raise ValueError(f"solve forbids import {n!r}")
        elif isinstance(node, ast.Name) and node.id in _SOLVE_FORBIDDEN:
            raise ValueError(f"solve forbids {node.id!r}")
        elif isinstance(node, ast.Attribute) and (
            (node.attr.startswith("__") and node.attr.endswith("__")) or node.attr in _SOLVE_FORBIDDEN_ATTRS
        ):
            raise ValueError(f"solve forbids {node.attr!r}")


def _solve_cmd(timeout_s: float) -> list[str]:
    base = [sys.executable, "-I", "-c", _SOLVE_CHILD_BOOTSTRAP, str(float(timeout_s))]
    return macos_sandbox_cmd(base)


def run_solve(code: str, *, timeout_s: float = 2.0) -> str:
    """Execute pure-computation Python in an OS-sandboxed subprocess killed cleanly on timeout."""
    _validate_solve_ast(code)
    cmd = _solve_cmd(timeout_s)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    try:
        out, err = proc.communicate(input=code, timeout=max(0.2, float(timeout_s)))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise TimeoutError(f"solve timed out after {timeout_s:.1f}s")
    if proc.returncode != 0:
        msg = (err or out or f"exit {proc.returncode}").strip().splitlines()
        raise RuntimeError(msg[-1][:300] if msg else f"solve failed (exit {proc.returncode})")
    return (out.strip() or "(no output)")[:2500]


async def run_solve_async(code: str, *, timeout_s: float = 2.5) -> str:
    """Async OS-sandboxed pure-computation solver with guaranteed process termination on timeout."""
    _validate_solve_ast(code)
    cmd = _solve_cmd(timeout_s)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    try:
        raw_out, raw_err = await asyncio.wait_for(
            proc.communicate(input=code.encode("utf-8")),
            timeout=max(0.2, float(timeout_s)),
        )
    except (TimeoutError, asyncio.TimeoutError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        await proc.wait()
        raise TimeoutError(f"solve timed out after {timeout_s:.1f}s")
    out = raw_out.decode("utf-8", "replace").strip()
    err = raw_err.decode("utf-8", "replace").strip()
    if proc.returncode != 0:
        lines = (err or out or f"exit {proc.returncode}").splitlines()
        raise RuntimeError(lines[-1][:300] if lines else f"solve failed (exit {proc.returncode})")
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
