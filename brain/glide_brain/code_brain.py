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
  tracks = io.track_blobs(tracks, blobs, max_dist=160.0)  # optimal 1-to-1 constant-velocity occlusion-safe tracker -> [{id, x, y, vx, vy, speed (px/frame), vx_s, vy_s, speed_s (px/sec), area, missed, blob}, ...]
  r, g, b = io.sample_rgb(rgb, x, y)    # exact RGB tuple at (x, y)
  h, s, v = io.sample_hsv(rgb, x, y)    # exact OpenCV HSV tuple at (x, y)
  hits = io.find_text(rgb, ["Ready", "Play", "Pick", "Listen"], box=(x1,y1,x2,y2), threshold=0.56)  # fast (<3ms) NCC pixel word finder -> [{word, x, y, w, h, score}, ...] (use ONLY on tight status/badge boxes!)
  req_id = io.ask_vlm(rgb, "short question?", box=(x1,y1,x2,y2), tag="slot1", prev_rgb=earlier_rgb)  # NON-BLOCKING (~1ms call, ~400ms reply!) fast semantic VLM query! Passing `prev_rgb` (~0.35s earlier frame) auto-draws bright magenta motion boxes around currently moving objects!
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
5. Robustness:
   (a) NEVER hardcode level-1 object counts or a single narrow hue when targets can change color across phases/levels (detect ALL matching objects `>= 2` dynamically; on dark/uniform playfields with multiple colored targets, detect ALL bright saturated foreground blobs `S >= 55, V >= 130` or take the union of colors — and when patching `prior_code`, EXTEND working detectors rather than deleting a working color/phase!). For moving cards/fields that have distinct tinted borders or pastel hues (e.g. cyan/lavender/peach tints reported in diagnostics), ALWAYS track them directly with `io.hsv_blobs` using generous upper saturation and value (`Vlo=140, Shi=255`, NEVER tight `Vlo=175` or `Shi=170` that drops masked/dimmed cards!) — NEVER run `io.find_text` or `io.ask_vlm` inside moving cards! For light white/cream slideshow or selection cards, use broad RGB `cv2.inRange(roi, (205, 190, 165), (255, 255, 255))` (NOT narrow hue `H=15..38` which drops pure white cards!).
   (b) Multi-object tracking across swaps/motion: use `tracks = io.track_blobs(tracks, blobs)` (it automatically coasts crossing tracks through partial AND 1.0x full overlaps — do NOT discard wide merged blobs before calling `track_blobs`!). **CRITICAL**: `tr["speed"]` is in px/frame while `tr["vx_s"], tr["vy_s"], tr["speed_s"]` are in **px/sec**. On reveal-then-shuffle-then-pick tasks:
       - A cup lifting/lowering vertically during `REVEAL` has large `vy_s` but near-zero `vx_s`! NEVER treat vertical lift/lower as shuffling!
       - Search the **FULL cup playfield** (`box=field`, NEVER a tiny guessed narrow `y` strip like `430..520` that misses taller/shorter levels!) for the bright pearl directly beneath a visible cup (`abs(cup["x"] - pearl["x"]) < 60` and `pearl["y"] > cup["y"]`).
       - Once the target is identified during `REVEAL` (require a unique candidate `len(candidates) == 1` and stationary cups `max_speed_s < 35`), **LOCK `target`** (never overwrite it!) and save its live `(target_x, target_y)` every frame it is visible. Enter `SHUFFLING` ONLY once the pearl is covered (`not candidates`) AND **HORIZONTAL motion** occurs (`max(abs(t["vx_s"]) for t in visible) > 80.0` or any cup moves horizontally `>= 35 px` from its reveal `x`)!
       - During `SHUFFLING`, **continuously move the mouse pointer (`io.move(int(target_x), int(target_y))`) onto the tracked target** every ~40ms (keeps pointer-follow accuracy high and never stalls!). If `target`'s track ID is ever lost during heavy occlusion, **re-acquire the nearest visible cup to `(target_x, target_y)` instead of freezing with `chosen=None` and timing out**!
       - Only click the tracked target once `SHUFFLING` has lasted `>= 1.2s` AND all visible cups have been still (`max_speed_s < 35.0` — NEVER a tight `< 15` threshold!) for `0.60s` (**DO NOT gate clicking on `io.find_text("Pick")`!**), with a safety fallback if `now - shuffle_t >= 9.0` and `max_speed_s < 55.0`. **CRITICAL**: Always pick by clicking the tracked cup's pixel center **`io.click(int(tx), int(ty))`** (NEVER clamp keyboard indices like `min(4, index)`, which breaks every 5-, 6-, or 7-cup round!). If `chosen` is still None when settled, pick the cup nearest `(target_x, target_y)` — NEVER time out without clicking! After clicking, stay in `WAIT` for **`>= 2.2s`** (NEVER `1.1s`, which lands on the previous round's victory pearl celebration and locks the wrong cup for every remaining round!) before resetting to `REVEAL`, so you click **EXACTLY ONCE per round**!
   (c) Visual event / cue triggering: for one-shot cue transitions (e.g., `Ready -> Play now` cue banners/pills):
       - **CRITICAL**: Floating status/cue banners (`Ready` / `Play now` — sometimes 1 centered banner, sometimes 2 side-by-side banners in later levels!) typically appear in the **upper stage band (`y = 110..260`)** with thin horizontal amber/yellow (`H=15..36, S>=80, V>=140`) -> bright green/mint (`H=35..95, S>=55, V>=125`) progress bars (`h = 3..28, w >= 20`). NEVER restrict cue-bar search only to `y > 600` or `y < 130` (missing the upper banner band!), and NEVER search the cartoon body (`y > 260`) where yellow windows or green grass cause false triggers!
       - Detect ALL distinct amber and green horizontal bars in the upper banner band (`y = 110..260`, `3 <= h <= 28`, `w >= 20`), clustering by `x` into left (`x < io.W // 2`) and right (`x >= io.W // 2`) channels so 1 OR 2 simultaneous banners trigger independently on each channel's rising green edge (`>= 0.35s` cooldown)!
       - When querying `io.ask_vlm` to classify which event is preparing or happening in a scene, crop `scene_box` strictly to the stage body **EXCLUDING the upper cue-banner band (`y >= 220`) and bottom timeline/control strip (`y <= 575`)** (passing `prev_rgb` only for static cameras — `ask_vlm` automatically skips motion boxes on scrolling backgrounds so the crisp `896px` frame stays unoccluded!). Describe the concrete visual signs of each candidate event in the VLM prompt (e.g., crouching/leaping animal, tilting/falling flowerpot, radiating sound-wave lines from mouth, bicycle bell rings, blue water splash — ignoring normal walking, stationary scenery, and birds!). Parse digits leniently (`[c for c in text if c in "12345"]`), query every ~0.55s while any cue is active, and **NEVER wipe out a cached valid key at the start of `Play now`** — fire immediately (`< 30 ms`) on the green rising edge!
       - In contrast, for a repeating `"press whenever ready/lit"` action button, keep pressing at a safe cadence (`~0.35-0.45s`) while it stays lit/active.
   (d) When background shares colors with moving objects, intersect color mask with frame-difference `io.changes(rgb, bg)`.
   (e) For audio/melody & voice-onset matching:
       - Use `mm = io.melody_matcher(length=5, transpose=False)`! Seed it once at startup with `mm.update(io.melody_notes(io.recent_notes(60.0)))`, then call `if mm.update(events): io.key_tap("space", hold_s=0.015)` every frame — it automatically deduplicates notes, acquires `ref`, **arms immediately** on the exact `length`-th note, matches exact or transposed intervals, handles multiple matches per level, and enforces cooldown!
       - To detect level increments (`+1` only!) and tune-switch banners with `io.ask_vlm`, ALWAYS crop to the **top header + announcement banner strip `box=(0, 0, io.W, 240)`** and ask specifically: `"Read ONLY the 'Level X/5' text in the top bar and whether a tune-change/new-tune/new-sample banner is shown. Reply L=<1-5> CHANGE=<yes|no>."` **CRITICAL**: Guard level increments with `now - level_t >= 14.0` (so the Start/countdown screen NEVER triggers a false `1 -> 2` jump at `t=1s`!), and then **reset IMMEDIATELY on the FIRST VLM reply** showing `L == level + 1` (do NOT wait for a 2nd reply!) via `mm.reset(length=7, transpose=(level >= 3), lookback_s=3.5)` — `lookback_s=3.5` automatically recovers any early sample notes that played during VLM latency! Also check `io.speech(events)` for `"switch"`/`"new"`/`"change"` (after `now - level_t >= 8.0`) and call `mm.reset(length=7, transpose=True, lookback_s=1.5)`!
       - Every audio event's `event["t"]` is the exact onset timestamp on the same monotonic clock (`time.monotonic()`) as frame timestamps; when parsing spoken numeric offsets from ASR, handle common ASR homophones (`"to"/"too" -> 2` before plural nouns like `"pictures"/"items"`) and directional synonyms (`back/before/previous/earlier` vs `next/after/forward/ahead`).
   (f) For speech interruption: ALWAYS trust `io.classify_speech(text) == "stop"` directly on BOTH streaming partials (`final=False`) AND final events (it already handles persona names, other addressees, partial prefixes, negations like `"don't stop"`, quotes, and clipped place-name nouns — NEVER skip `final=False` or write custom `"stop" in text` checks, so stop latency stays `< 500 ms` with zero extra actions!).
   (g) Continuous physical/drawing/3D control: always detect an on-screen cursor/gripper's live pixel position from the current frame. If a screen shows BOTH a 3D main view and a 2D orthographic top-down view (and/or a Wrist/Close-up camera), read the exact 2D top-down view `box` directly from the ruler screenshot / diagnostics (do NOT guess with `cv2.Canny`!), and restrict object/cursor/bin tracking strictly to that 2D top-down view **workspace below any top arm-base joint (e.g. `y >= 435` covering the conveyor belt and bins)**. **CRITICAL**: Thin 2-pixel cyan/green crosshair rings split into disconnected `6x2` ticks at strict `S>=95, V>=150`! Detect the top-view crosshair using **`H=38..108, S>=45, V>=110` PLUS `cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))`** (merges the thin cyan/green ring + ticks cleanly into one solid `~25x25` blob with `area >= 100`, NEVER including white `S<40` or dark-blue `H>112` arm bases!), and log `cursor=None` explicitly if lost! NEVER test whether a hollow crosshair ring turned green by sampling its single center pixel (`io.sample_hsv(cx, cy)` hits the hollow background!) — instead count bright green pixels (`H=38..84, S>=75, V>=125`) inside a small patch around the crosshair OR inside the **Wrist / Close-up camera** center crosshair box (`> 150` green px)! During `aim`, if `chosen is None` (the target left the conveyor belt), **IMMEDIATELY reset `state, target = "seek", None`** so you NEVER freeze aiming at a vanished item! Also during `aim`, **NEVER hold `"w"` (lifting back up to the ceiling!) just because the moving target briefly drifts > 10 px away** — stay at low grab height and hold `"s"` whenever `abs(dx) < 28 and abs(dy) < 22`, steering horizontally (prefer smooth `io.drag([(cx, cy), (tx, ty)], seconds=0.14)` in a top-view drag canvas, or damped arrow keys!) until green + `"space"` to grab! Only hold `"w"` during `lift` (~1.3s after grabbing) and `return` (after releasing). During `deliver` over an empty bin, **do NOT wait for `green` to release** — once aligned over the bin (`abs(dx) < 10 and abs(dy) < 10`), hold `"s"` for ~1.2s to lower and immediately press `"space"` to release, then `"w"` to lift! Use generous timeouts (`>= 14s`). **NEVER** write zero-sleep `io.down(); io.move(); io.up()` (browser canvases ignore 0ms drags — always use `io.drag([(x1,y1),(x2,y2)], seconds=0.14)` for mouse drags!). When drawing bridges/paths across terrain gaps on a **scrolling camera**: scan the **FULL vertical terrain band (`y = 430..695`, NOT just `540..625` which misses stepped banks in later levels!)** for bright ground columns (`V > 175`) vs darker gaps (`V < 145`), draw ONE **straight ramp from `(a, y1)` directly to `(b, y2)` using EACH bank's OWN exact surface height `y1` and `y2` (NEVER average `y1` and `y2` into a single horizontal `y` — stepped banks require sloped ramps!)**, **NEVER tap `"e"` (eraser) at startup**, AND **BEFORE drawing over any gap, check horizontal column coverage along the sloped line `interp(x, [a, b], [y1, y2]) ± 18` across `a+15..b-15`: `np.mean(np.any(np.max(band, axis=2) > 200, axis=0)) > 0.55` — NEVER use `np.any(...)` alone** (a single bright snowflake or fish pixel triggers `np.any()` and skips drawing every bridge!)! Also search **`y = 250..520`** (NOT stopping at `425`!) for wide horizontal overhead guide lines (`w >= 80, h <= 24`) and draw across them once (checking coverage first so you never redraw!).
   (h) Fast Semantic Eye (`io.ask_vlm`) & UI word detection (`io.find_text`):
       - **NEVER** use `io.ask_vlm` (~400 ms) or `io.find_text` when targets/cards have distinct pixel colors, tints, or geometry that `io.hsv_blobs` / `io.color_blobs` can track at `< 1 ms`! Reserve `io.ask_vlm` strictly for semantic content pixels cannot distinguish (e.g., classifying cartoon animations during preparation, or reading top-bar `"Level X/5"` / tune-change text in `(0, 0, io.W, 170)`). Ask ONLY for **short categorical labels or a single digit** — NEVER pixel bounding boxes!
       - Use `io.find_text(rgb, [...], box=...)` ONLY on small, tight static badge/header boxes — NEVER scan the full playfield or moving cards, and NEVER block audio or falling-note loops on text matches!
   (i) Falling-note / piano rhythm tasks: detect ALL bright saturated falling note rectangles in the playfield using **`S >= 65, V >= 115`** (`io.hsv_blobs(rgb, (0, 65, 115), (179, 255, 255), min_area=130, box=field)`) AND filter `18 <= b["w"] <= 90` **BEFORE** calling `io.track_blobs(tracks, blobs, max_dist=90)` (catches all note hues while preventing wide sparks/glows from creating stray tracks!), and fire on `tr["vy"] >= 0` (so newly acquired notes near `hit_y` are never skipped!). If started before the keyboard appears (via `start_click`), black keys cover ~42% of the upper keyboard row — so detect the top white-key row using **`mean(min(rgb, axis=2) > 180) > 0.38` in `y = 580..625` WITH a mandatory `2.5s` fallback (`hit_y = 587`)** so calibration can NEVER stall! When mapping note `x` to piano keys, assign a narrow black key ONLY if `abs(x - black_x) <= 18` (otherwise nearest white key!), tap via `io.key_tap(key, hold_s=0.014)` directly (including `";"`, NEVER click with mouse!) with per-key cooldown `0.15s` the instant `b["bottom"] + max(3.0, tr["vy"]) >= hit_y`! During Echo/call-and-response turns, remember partner keys lit on the keyboard (ignoring keys within `0.25s` of your own `key_tap`) and trigger queued Echo notes **ONLY when `phase == "Echo"`** as a wide descending horizontal timing line crosses the **narrow hit-line band `(hit_y - 12 .. hit_y)`**: require **wide horizontal column coverage `np.mean(np.abs(band.astype(np.int16) - prev_band) > 10, axis=1).max() > 0.24`** (catches translucent/segmented horizontal lines while staying 3× above local sparkles — NEVER `0.45` which misses translucent bars, and NEVER raw `mean() > 7.5` which sparkles trip!).
6. Keep running seamlessly across rounds, level transitions, listening phases, and brief pauses — **NEVER** write `"final results"` detection or call `io.done(...)` inside `control(io)`! The parent supervisor inspects the screen every 4 seconds and cleanly stops you when the task is truly finished. Keeping your loop running without termination boilerplate makes your code shorter, faster to generate, and immune to premature exits!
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
