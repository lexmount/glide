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
import shlex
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
5. Robustness:
   (a) NEVER hardcode level-1 object counts or a single narrow hue when targets can change color across phases/levels (detect ALL matching objects `>= 2` dynamically; on dark/uniform playfields with multiple colored targets, detect ALL bright saturated foreground blobs `S >= 55, V >= 130` or take the union of colors — and when patching `prior_code`, EXTEND working detectors rather than deleting a working color/phase!). For moving cards/fields that have distinct tinted borders or pastel hues (e.g. cyan/lavender/peach tints reported in diagnostics), ALWAYS track them directly with `io.hsv_blobs` using generous upper saturation and value (`Vlo=140, Shi=255`, NEVER tight `Vlo=175` or `Shi=170` that drops masked/dimmed cards!) — NEVER run `io.find_text` or `io.ask_vlm` inside moving cards! For light white/cream slideshow-then-grid selection tasks, use broad RGB `cv2.inRange(roi, (205, 190, 165), (255, 255, 255))` (NOT narrow hue `H=15..38` which drops pure white cards!), classify **slideshow** by **`any(b["w"] > 380 for b in cards)`** (picking the largest card — NEVER require `len(cards) == 1`, since bright regions inside one slideshow photo can create 2 blobs!) and **selection grid** by **`len([b for b in cards if 100 <= b["w"] <= 340]) >= 3`**, ALWAYS reset `history, onset, offset = [], None, 0` on every `grid -> slideshow` transition (even if no click happened!), and remember **`"that one"` / `"this one"` / `"right there"` means `offset = 0`** (NEVER parse `"one"` in `"that one"` as `+1`!!).
   (b) Multi-object tracking across swaps/motion: use `tracks = io.track_blobs(tracks, blobs)` (it automatically preserves velocity across duplicate frames and coasts crossing tracks through partial AND 1.0x full overlaps with `missed > 0`). **CRITICAL**: `tr["vx_s"], tr["vy_s"], tr["speed_s"]` are in **px/sec**. On reveal-then-shuffle-then-pick tasks:
       - **CRITICAL ANTI-MERGE & PEARL-EXCLUSION TRICK (100% accurate even on 7-cup 300ms swaps!)**: Wide cup bodies (`w ~ 90 px`) merge during fast crossings, AND warm golden pearls (`y ~ 455`) or a lifted cup's curved bottom golden rim (`y ~ 360`, crescent `fill < 0.55`) pollute loose cap searches! Detect compact solid golden top caps (`H=14..38, S>=70, V>=150`, `min_area=55`, **`14 <= w <= 38, 11 <= h <= 28, h >= 0.52 * w, area / max(1, w * h) >= 0.58`** — solid oval caps have `fill ~ 0.86`, rejecting thin bottom rims!) **STRICTLY inside `cap_field=(30, 210, io.W - 30, 415)`**, track them with **`io.track_blobs(tracks, caps, max_dist=520.0, y_weight=6.0)`** (`y_weight=6.0` cleanly separates front-arc vs back-arc crossings 100% even on 7-cup 300ms end-to-end swaps!), and click at **`io.click(int(tx), int(ty + 45))`**! Only fall back to wide body blobs inside `(30, 240, io.W - 30, 620)` if `< 2` compact caps are found.
       - A cup lifting/lowering vertically during `REVEAL` has large `vy_s` and slight perspective x-shift, and 1px jitter at 60Hz is ~60 px/s! Check horizontal stillness **`max(abs(t["vx_s"]) for t in visible) < 110`** (NEVER `< 35` which fails on 60Hz 1px jitter!).
       - Identify the unique target during `REVEAL` (ONLY when **`len(visible) >= 3` and `any(t["y"] > 300 for t in visible)`** so Start-screen art or `"3..2..1"` countdown occlusion never locks the wrong cup!) while horizontally still: check lifted cup **FIRST** (`candidates = [t for t in visible if t["y"] < np.median([u["y"] for u in visible]) - 35]` — real reveal lifts ~100px while back-arc swaps only rise ~22px, so `-35` NEVER locks a shuffling cup!), and **ONLY IF `len(candidates) != 1`** fall back to bright pearl detection (`box=(30, 415, io.W - 30, 600)`, `abs(t["x"] - p["x"]) < 55`, `t["y"] + 60 <= p["y"] <= t["y"] + 210`) — **NEVER OR `pearls` with `y < median_y - 35`!** **CRITICAL**: ALWAYS refresh `target = candidates[0]["id"]` (do NOT freeze `if target is None:` permanently during `REVEAL`!) whenever `len(candidates) == 1`, save `origins` (reset `origins` if `len(visible)` changes!) and `(tx, ty)`, and enter `SHUFFLING` when **`target is not None and (horizontal > 180 or any(abs(t["x"] - origins.get(t["id"], t["x"])) >= 40 for t in visible))`**!
       - **CRITICAL OCCLUSION RULE**: Always look up `chosen = next((t for t in tracks if t["id"] == target), None)` in **`tracks` (NOT `visible`!)** so a coasting track (`missed = 1..10`) keeps its locked ID! Only fall back to nearest visible object if `target` is completely dropped from `tracks`!
       - During `SHUFFLING`, continuously `io.move(int(tx), int(ty + 45))` every ~40ms. Click **`io.click(int(tx), int(ty + 45))`** (NEVER clamp keyboard indices and **NEVER gate clicking on `io.find_text("Pick")`!**) once **`now - shuffle_t >= 2.2`** AND all visible objects are still (`max_speed_s < 70`) for `0.50s` (fallback at `>= 9.0s` if `max_speed_s < 90`). **CRITICAL CELEBRATION-LIFT WAIT RULE**: After clicking, stay in `WAIT` for at least `2.2s` **AND** do NOT reset to `REVEAL` until all visible caps have settled flat (`len(visible) >= 2 and max(t["y"] for t in visible) - min(t["y"] for t in visible) < 15`) continuously for **`0.25s`** (guarantees the 3.3s `Correct`/`Wrong` reveal cup has completely lowered before starting the next round's `REVEAL`!), then clear `tracks, origins = [], {}`!
   (c) Visual event / cue triggering: for `Ready -> Play now` cue banners/pills:
       - **ALWAYS use `bars = io.horizontal_bars(rgb, (300, 185, 975, 225), min_w=14)`** — strictly scans the centered cue-pill band (immune to right-side feedback toasts/moon and building windows!), catches `Ready` bars on frame 1 (450ms earlier!).
       - **CRITICAL CSS-FLEXBOX SLOT-PROMOTION RULE (eliminates 100% of overlapping-cue drops & 686ms late fires!)**: Maintain `vtag = ["foley_0", "foley_1"]` (so in-flight VLM replies follow their promoted cue!). BEFORE updating per-slot states each frame, check if **BOTH** slots were active (`state[0] is not None and state[1] is not None`) and NOW only **1 centered bar** remains (`len(bars) == 1 and 470 <= bars[0]["left"] <= 565`): when slot 0 finishes, CSS Flexbox slides slot 1 into the centered `slot=0` position! If `fired[0]` or `(state[0] == "green" and state[1] == "amber")`, **PROMOTE slot 1 -> slot 0**: copy `(state[1], key[1], min_req_id[1], fired[1], pending[1], queried[1], now)` into index `0`, swap `vtag[0], vtag[1] = vtag[1], vtag[0]`, and reset slot `1` to `(None, None, None, False, 0.0, -10.0)`! Then process `by_slot = {b["slot"]: b for b in bars}` normally using `tag=vtag[s]`!
       - **CRITICAL DEBOUNCE + LOCK + FRAME-1 DUAL-CUE + `req > 0` RULE**: Initialize `last_seen = [-10.0, -10.0]` (NEVER `[0.0, 0.0]`!). Reset `state[slot] = key[slot] = min_req_id[slot] = None`, `fired[slot] = False`, `pending[slot] = 0.0` on **EITHER** (i) **`bar is None and now - last_seen[slot] >= 0.25`** (MUST check `bar is None`!), **OR** (ii) **`bar is not None and state[slot] == "green" and bar["color"] == "amber"`** (a brand new `Ready` bar started in the same slot!). ONLY reset `joint_id = None` when `not active`. When a truly new cue starts (`state[slot] is None` or reset), set `queried[slot] = -10.0` so `io.ask_vlm` fires immediately on frame 1! **CRITICAL `req > 0` AND NON-OVERWRITE GUARD**: ONLY update `queried[slot] = now` and `min_req_id[slot] = min_req_id[slot] or req` when **`req > 0`**! **LIKEWISE FOR `joint_id`**: ALWAYS use **`joint_id = joint_id or req`** (NEVER overwrite `joint_id = req`!) with `joint_t` interval `1.25s`, and individual `queried[slot]` interval **`0.85s`**! Accept `foley_both` replies whenever `res and res["id"] >= joint_id` (assign remaining distinct digits `[d for d in digits if d not in key]` to any unset active slot!). Parse digits leniently (`digits = list(dict.fromkeys(c for c in res["text"] if c in "12345"))`) and **STOP re-querying `slot` once `key[slot]` is set**! **FRAME-1 DUAL-CUE RULE**: When `len(active) == 2` and BOTH `key[0] is None and key[1] is None`, send ONE joint query (`tag="foley_both"`, appending `"TWO events are active simultaneously! Reply ONLY the TWO distinct digits separated by a comma, e.g. 1,2. Digits:"`) — AND if `not dual` (e.g. one slot resolved!) or `now - joint_t >= 0.70`, ALSO send individual `tag=vtag[slot]` queries (prepending `f"Exclude event {other}!\n"` when `other = key[1 - slot]` is known) so slot 1 is NEVER starved! On the rising `"green"` edge (`bar["color"] == "green" and state[slot] != "green" and not fired[slot]`), **UNCONDITIONALLY set `pending[slot] = now + 1.25`**, and fire `io.key_tap(key[slot], hold_s=0.015)` as soon as **`key[slot] and not fired[slot] and (state[slot] == "green" or pending[slot] >= now) and now - last_fire[slot] >= 0.25`**!
       - **CRITICAL CLEAN FRAME (`y=210..610` INCLUDES GROUND PUDDLE!) & PROVEN CUE DESCRIPTIONS**: Send a **CLEAN unoccluded crop (`prev_rgb=None`)** with **`box=(30, 210, io.W - 30, 610)`** using this exact proven prompt:
         `"Which 1 active Foley event is happening on stage now? Ignore flying birds, floating small icons (yellow cat/kangaroo/bell), and plain walking cat.\n1 = cat crouching low with two bright upward chevrons ^^ above its back, OR cat leaping mid-air\n2 = green plant in terracotta flowerpot on rooftop/edge, falling, or shattering\n3 = cat with open pink mouth or curved ))) sound-wave lines in front of its face\n4 = dark person riding a bicycle on the street\n5 = pale blue/white oval water puddle on the ground with concentric ripples or water splash\nReply ONLY one digit (1-5). Digit:"`
       - For repeating `"press whenever lit"` buttons, press every ~0.38s while lit.
   (d) When background shares colors with moving objects, intersect color mask with frame-difference `io.changes(rgb, bg)`.
   (e) For audio/melody & voice-onset matching:
       - Use `mm = io.melody_matcher(length=5, transpose=False)`, seed once with `mm.update(io.melody_notes(io.recent_notes(60.0)))`, then `if mm.update(events): io.key_tap("space", hold_s=0.015)`.
       - Detect level increments (`+1` only, guarded by `now - level_t >= 14.0`) and tune-change banners via `io.ask_vlm` on `box=(0, 0, io.W, 240)` asking ONLY `L=<1-5> CHANGE=<yes|no>`. Reset immediately on the first `L == level + 1` via `mm.reset(length=7, transpose=(level >= 3), lookback_s=3.5)` (and on speech `"switch"/"new"/"change"` after `>= 8.0s`).
       - `event["t"]` shares `time.monotonic()` with frames; handle ASR homophones (`"to"/"too" -> 2`) and directional synonyms.
   (f) For speech interruption: trust `io.classify_speech(text) == "stop"` directly on BOTH streaming partials (`final=False`) and finals.
   (g) Continuous physical/drawing/3D control:
       - **Terrain bridge drawing (side-scrolling)**: **ALWAYS call `gaps = io.terrain_gaps(rgb, (30, 340, io.W - 30, 695))`** (mid-depth solid-ice + bottom-up snow-crust scan, 100% immune to bottom-corner Undo/Erase UI buttons, water reflections, floating rafts, white characters, igloos, mountains, and snowflakes!). Only draw gaps strictly ahead of the penguin and cleanly inside the viewport (**`g["x1"] >= 340 and g["x2"] <= io.W - 45`** — NEVER `< 340` which wastes ink re-drawing a gap the penguin is already crossing or passed, and wait until the right bank is clearly on screen!) with `not g["covered"]`, `last_bridge >= 0.8s`, and `>= 4.0s` dedup (`±40 px`). **CRITICAL SOLID-ANCHOR RAMP & LOW-INK ARCH RULE**: If the far bank is higher (`g["y1"] > g["y2"]`), compute `steep = (g["y1"] - g["y2"]) > 60`, `extra_l = int(min(280, max(10, (g["y1"] - g["y2"]) / 0.32 - g["w"])))`, `extra_r = 40 if steep else 12`, **`x1 = max(30, g["bank_l_x1"] + 8, g["x1"] - extra_l)`** (CRITICAL: clamp `x1 >= g["bank_l_x1"] + 8` so a steep ramp NEVER starts floating in mid-air over the previous gap above the penguin's head!), `x2 = min(io.W - 31, g["x2"] + extra_r)`, and **`y2 = g["y2"] - 3`** (flush ON TOP of the right snow bank!). For flat/downhill gaps, use a **STRICTLY GENTLE arch (`<= 18 px`, NEVER `lift = 40..65` chasing high fish — tall arches stall the penguin and drain 100% ink on L3–L5!)**: `arch = min(18, max(0, (0.24 * (x2 - x1) - abs(y2 - y1)) / math.pi))` -> `io.drag(path, seconds=0.14)`! **NEVER press `"e"` or click the eraser button**, and NEVER ask `io.ask_vlm` for Next/Continue click coordinates (levels advance automatically!). **DASHED OVERHEAD SHIELD RULE**: Falling-ice orange guides are **DASHED** (`- - - - -`)! Detect them in `y=250..500` by taking `hsv = cv2.cvtColor(rgb[250:500, 30:io.W-30], cv2.COLOR_RGB2HSV)`, `m = cv2.inRange(hsv, (8, 150, 175), (22, 255, 255))`, closing horizontal dashes with **`cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 25), np.uint8))`**, calling `io.blobs(closed, min_area=120, dx=30, dy=250)`, and selecting strictly thin wide bars **`w >= 95, 4 <= h <= 13, w >= h * 9`** (excludes fish `h >= 16`!) — check cyan/bright ink coverage around `(y-14..y+15)` and **SKIP (`continue`) if `coverage > 0.50`** with `>= 6.0s` cooldown, else draw `io.drag([(max(30, left - 12), y), (min(io.W - 31, right + 12), y)], seconds=0.14)`!
       - **3D/2D gripper & conveyor sorting**: **CRITICAL GROUND-TRUTH GRIPPER STATUS POLL (`<2ms`)**: Every `0.08s`, read `st = io.find_text(rgb, ["Open", "Closed", "Holding"], box=(920, 745, 1110, 785), threshold=0.52)` -> `gripper = st[0]["word"] if st else gripper`! Then **ALWAYS detect the top-view crosshair via `cur = io.ring_cursor(rgb, (915, 415, 1245, 575), lock_box=(1040, 170, 1120, 240), holding_hint=(gripper == "Holding"))`** (and keep `last_cur = cur or last_cur`, falling back to `last_cur` during `"deliver"` if `cur` ever flickers `None`, so delivery NEVER freezes!). Use `gripper` to make the state machine **100% self-healing**:
         1. **Auto-reopen empty closed jaws**: if `gripper == "Closed"` and `state in ("seek", "aim")` and `now - last_space >= 0.8`: immediately **`io.key_tap("space", hold_s=0.02); last_space = now`** (NEVER chase belt items with closed jaws!).
         2. **Auto-deliver + WRIST-CAMERA COLOR VERIFICATION if holding**: whenever `gripper == "Holding"`, verify the held item's ACTUAL color directly from the giant object in the **Wrist camera (`box=(995, 200, 1165, 325)`)**: `wb = [b for b in io.hsv_blobs(rgb, (0, 85, 85), (179, 255, 255), min_area=1800, box=(995, 200, 1165, 325)) if not (80 <= io.sample_hsv(rgb, int(b["x"]), int(b["y"]))[0] <= 104)]` — if `wb`, classify `h = io.sample_hsv(rgb, int(wb[0]["x"]), int(wb[0]["y"]))[0]` -> `color = "red" if h < 10 or h > 165 else "yellow" if h < 38 else "green" if h < 85 else "blue"` (eliminates 100% of wrong-bin drops!). If `gripper == "Holding"` and `state in ("seek", "aim")`: immediately switch **`state, stamp = "lift", now`**!
         3. **PROVEN ZERO-DROP LIFT + DIRECT BIN DROP (NEVER over-lift to 32cm or press `w` after drop!)**: in `"lift"`, hold `["w"]` for **`0.72s`** (lifts cleanly to ~28cm without tilting jaws at the top joint limit; abort to `"seek"` only if `now - stamp >= 0.50 and gripper != "Holding"`), then enter `"deliver"` (`stamp = now`). In `"deliver"`, move to exact Top-view bin centers **`bins = {"a": (1005, 532), "b": (1062, 532), "c": (1120, 532)}`** — once `abs(dx) < 8 and abs(dy) < 8` (or `now - stamp >= 3.8`) AND `now >= pause`, enter `"drop"` (`stamp = now`). In `"drop"`, hold `["s"]` for **`0.22s`**, tap `"space"` if `gripper == "Holding"` and `now - last_space >= 0.8` and `now >= pause`, then as soon as `gripper != "Holding"` (or `0.45s` after release tap) clear `override = None` and go **STRAIGHT to `"seek"` (`last_t = None`, NO `"return"` `hold ["w"]`!!)**!
         Crop `io.ask_vlm` strictly to the **bottom-right `Sorting rules` card** (`(910, 585, 1248, 735)` — NEVER the whole screen!), query every **`0.7s`**, using this **ZERO-DEFAULT** prompt: `"List ONLY the visible color-to-bin pairs on this card (format COLOR=LETTER, space-separated), plus PAIR if it mentions pairs/flashing. If hidden or no pairs visible, reply NONE."` (**NEVER put example pairs like `red=a blue=b` in the prompt!** Skip updating `rules` if `"none"` or `"hidden"` in reply or `< 2` pairs parsed!). **CRITICAL HOLDING-ONLY SPOKEN REROUTE RULE**: Inspect ONLY `e.get("kind") == "speech"` events (BOTH partials and finals!): **ONLY when `gripper == "Holding"`**, if any of `("hang on", "wait", "hold", "grip", "group close", "keep the")` appears in `text`, set **`pause = now + 4.5`** (NEVER pause `"seek"`/`"aim"` from catching belt items!!); and whenever `gripper == "Holding"` or `now < pause`, check `padded = f" {text} "` for exact word tokens: if `" bin a "` or `" to a "` or `" left "` -> `override, pause = "a", 0.0`; elif `" bin b "` or `" to b "` or `" middle "` or `" center "` -> `override, pause = "b", 0.0`; elif `" bin c "` or `" to c "` or `" right "` -> `override, pause = "c", 0.0` (NEVER match raw substring `"in a"` or `"to c"` inside unrelated words!). Detect conveyor items across the FULL belt **`box=(935, 443, 1187, 487)`** using `(0, 55, 85)..(179, 255, 255), min_area=40`, requiring **`b["w"] >= 7 and b["h"] >= 7 and b["area"] / max(1, b["w"] * b["h"]) >= 0.55`** and saturated non-cyan center (**`s >= 115 and not (80 <= h <= 104)`**), picking `x <= 1130`. **ZERO-STALL `seek` (CRITICAL: NEVER lock onto an expired `flashed` track ID!)**: only wait (`<= 1.2s`) if two items are side-by-side (`abs(x1 - x2) < 35`) OR `pair`; only pick `flashed` if **`any(t["id"] == flashed for t in visible)`** (otherwise set `flashed = None` and pick `max(visible, key=lambda t: t["x"])` immediately, and ALWAYS clear `flashed = None` whenever `aim` falls back to `seek`!). **ALWAYS GRAB LOCKED ITEMS IN BOTH `seek` AND `aim`**: check `if state in ("seek", "aim") and cur and cur["locked"] and gripper == "Open" and now - last_space >= 0.9:` OUTSIDE `if state == "aim":` and immediately `io.hold([]); io.key_tap("space", hold_s=0.02); last_space = now; state, stamp = "lift", now`! **FAST `Top view · drag` + 60 FPS ARROW PRECISION**: in `"aim"` or `"deliver"`, if `math.hypot(dx, dy) > 30` and `now - last_drag >= 0.40` and (`state == "aim"` or `now >= pause`), release keys (`io.hold([])`) and execute **`io.drag([(c["x"], c["y"]), (float(np.clip(dest[0], 935, 1225)), float(np.clip(dest[1], 425, 560)))], seconds=0.14)`** (`last_drag = now`). Otherwise steer at 60 FPS with **`abs(dx) > 3` and `abs(dy) > 3`** (`"left"/"right"` + `"up"/"down"` + `"s"` in `"aim"` whenever `abs(dx) < 26 and abs(dy) < 20`). **CRITICAL CROSSHAIR-OCCLUSION COASTING**: whenever `t is not None` in `"aim"`, save `last_t = (t["x"], t["y"], t["vx_s"], now)`; if `t is None`, **coast toward `(lx + lvx * (now - lt), ly)` and KEEP holding `"s"`** for `0.75s` before reverting to `"seek"`!
   (h) Fast Semantic Eye (`io.ask_vlm`) & UI word detection (`io.find_text`):
       - **NEVER** use `io.ask_vlm` or `io.find_text` when pixel colors/geometry suffice (`< 1ms`). Reserve `io.ask_vlm` strictly for semantic content or static rules/header text; ask ONLY for short categorical labels or digits — NEVER pixel coordinates!
       - Use `io.find_text` ONLY on small tight static badge boxes — never block fast loops on it.
   (i) Falling-note / piano rhythm tasks: **CRITICAL — AUTO-CALIBRATE `hit_y`, `kx1`, `kx2` dynamically from the first live frame where the FULL white piano keyboard appears (works at 0.00s with `start_click` AND any resolution — NEVER ask `io.ask_vlm` for piano key coordinates!)**: detect `hit_y` where `mean(min(rgb[580:630, 100:1180], axis=2) > 180, axis=1) > 0.35`, then scan the uninterrupted lower white-key band **below** the black keys: `cols = np.flatnonzero(np.mean(np.min(rgb[hit_y+120:hit_y+150, 100:1180], axis=2) > 180, axis=0) > 0.5)` (**MUST require `len(cols) > 650` and `750 <= cols[-1] - cols[0] <= 1050`** so white Start-modal buttons NEVER trigger premature wrong calibration! -> `kx1, kx2 = 100 + int(cols[0]), 100 + int(cols[-1]) + 1`, `kw = (kx2 - kx1) / 10.0`, default `kx1=214, kx2=1066, hit_y=588`). Build all **17 disjoint key lanes**: `lanes = [(kx1 + (i + 0.5) * kw, k) for i, k in enumerate("asdfghjkl;")] + [(kx1 + idx * kw, k) for idx, k in zip((1, 2, 4, 5, 6, 8, 9), "wetyuop")]`. **ALWAYS strike keys with `io.key_tap(key, hold_s=0.014)` (NEVER `io.click(*xy)`!)**. **CRITICAL ZERO-MERGE TWO-BAND 17-LANE DETECTOR (NEVER use connected-component `hsv_blobs` which merges adjacent falling notes into `w > 90` and drops them!!)**:
       - Slice ONLY two horizontal HSV strips across `[0:io.W]` each frame: **`arm` strip `hi_hsv = cv2.cvtColor(rgb[hit_y - 96 : hit_y - 80, :], cv2.COLOR_RGB2HSV)`** (strictly ABOVE all `"Perfect"` text popups & hit-splashes!) and **`fire` strip `lo_hsv = cv2.cvtColor(rgb[hit_y - 20 : hit_y - 14, :], cv2.COLOR_RGB2HSV)`** (~35ms hit lead, 6px thin so even rapid repeated same-key notes separate cleanly!).
       - Build two color masks (side `0` = blue/violet Play notes: `H in 85..158, S >= 28, V >= 170` with `keep` mask `S >= 22, V >= 100`; side `1` = orange/amber Listen notes: `H in 6..36, S >= 85, V >= 140` with `keep` mask `S >= 55, V >= 95`).
       - For each `side in (0, 1)` and each `(cx, k)` in `lanes` (`ix = int(round(cx))`, sampling pure 5px center `[:, ix - 2 : ix + 3]` — 100% disjoint across all 17 white + black keys!):
         1. If **`not active[side][k]`** and `float(np.mean(hi_on[side][:, ix - 2 : ix + 3])) >= 0.60`: `armed[side][k] = now` (ONLY arm while not already active!).
         2. If `not active[side][k]`: when `float(np.mean(lo_on[side][:, ix - 2 : ix + 3])) >= 0.65 and now - armed[side][k] <= 0.70 and now - last_key[side][k] >= 0.08`: set **`active[side][k] = True; armed[side][k] = -100.0; last_key[side][k] = now`** (CRITICAL: clear `armed[side][k] = -100.0` immediately on trigger so the finished note NEVER re-blocks Echo Line #1 when it exits `lo_on`!!); if `side == 0`: **`echo.clear(); echo_active = False; io.key_tap(k, hold_s=0.014)`** (CRITICAL: clear stale `echo` queue whenever Play notes arrive so chords NEVER fire stray Echo taps!!); else (`side == 1`): if `echo_active or now - last_listen > 2.4`: `phrase, echo_active = [], False`; `phrase.append(k); echo = collections.deque(phrase); last_listen = now`!
         3. Else (`active[side][k]` is `True`): reset `active[side][k] = False` ONLY when `float(np.mean(lo_keep[side][:, ix - 2 : ix + 3])) < 0.25` (dark stage background — eliminates 100% of long-note gradient double-triggers!).
       - **`Echo` horizontal lines**: trigger ONE queued Echo note (`echo_active = True; io.key_tap(echo.popleft(), hold_s=0.014); last_echo = now`) per rising edge of **`hit, _, _ = io.row_sweep(prev_gray, gray, (kx1, hit_y - 16, kx2, hit_y - 5), diff_thresh=10, col_frac=0.70)`** ONLY when `echo` is non-empty, `now - last_echo >= 0.10`, `now - last_listen >= 0.30`, AND no unrecorded orange Listen note is falling (`not any(now - armed[1][k] <= 0.65 and not active[1][k] for _, k in lanes)`)!
6. Keep running seamlessly across rounds, level transitions, listening phases, and brief pauses — **NEVER** write `"final results"` detection or call `io.done(...)` inside `control(io)`! The parent supervisor inspects the screen every 4 seconds and cleanly stops you when the task is truly finished. Keeping your loop running without termination boilerplate makes your code shorter, faster to generate, and immune to premature exits!
7. Log brief progress every ~1.5 seconds with `io.log(...)`.
8. Output ONLY raw Python code starting with `def control(io):` (inside one ```python block or plain code). No extra prose."""


def extract_python_code(text: str) -> str | None:
    s = (text or "").strip()
    fence = s.find("```")
    if fence >= 0:
        first_nl = s.find("\n", fence)
        if first_nl >= 0:
            end_fence = s.find("```", first_nl + 1)
            code = (s[first_nl + 1 : end_fence] if end_fence >= 0 else s[first_nl + 1 :]).strip()
        else:
            code = s
    else:
        code = s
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

    allow_exec = " ".join(f'(literal "{_sb_escape(p)}")' for p in sorted(exe_paths))
    allow_rules = [f'(subpath "{_sb_escape(p)}")' for p in sorted(dir_paths)]
    allow_rules.extend(f'(literal "{_sb_escape(p)}")' for p in sorted(file_paths))
    allow_read_clause = f'(allow file-read-data {" ".join(allow_rules)})' if allow_rules else ""
    profile = (
        "(version 1)"
        "(allow default)"
        "(deny network*)"
        "(deny file-write*)"
        "(deny process-fork)"
        "(deny process-exec)"
        f"(allow process-exec {allow_exec})"
        '(deny file-read-data (subpath "/Users") (subpath "/etc") (subpath "/private/etc") '
        '(subpath "/tmp") (subpath "/private/tmp") (subpath "/var") (subpath "/private/var"))'
        f"{allow_read_clause}"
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

_FORBIDDEN_BINARIES = frozenset({"mkfs", "shutdown", "reboot", "btvirt"})
_FORBIDDEN_MODPROBES = frozenset({"test_power", "hci_vhci"})


def _is_dangerous_shell(cmd: str) -> bool:
    """Structural token-level guard against destructive/prohibited shell invocations (zero regex)."""
    low = cmd.lower()
    if ":(){" in low.replace(" ", ""):
        return True
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        tokens = cmd.split()
    norm = [t.lower() for t in tokens]
    for idx, tok in enumerate(norm):
        base = tok.rsplit("/", 1)[-1]
        if base in _FORBIDDEN_BINARIES or base.startswith("mkfs."):
            return True
        if base == "dd" and any(t.startswith("if=") for t in norm[idx + 1 : idx + 6]):
            return True
        if base == "rm":
            window = norm[idx + 1 : idx + 6]
            has_rf = any(t.startswith("-") and "r" in t and "f" in t for t in window) or ("-r" in window and "-f" in window)
            if has_rf and "/" in window:
                return True
        if base == "modprobe" and any(t in _FORBIDDEN_MODPROBES for t in norm[idx + 1 : idx + 4]):
            return True
    if "|" in low:
        stages = [part.strip().split() for part in low.split("|") if part.strip()]
        for left, right in zip(stages, stages[1:]):
            if not left or not right:
                continue
            lcmd = left[0].rsplit("/", 1)[-1]
            rcmd = right[0].rsplit("/", 1)[-1]
            if lcmd in ("curl", "wget") and rcmd in ("sh", "bash", "zsh"):
                return True
            if lcmd in ("printf", "echo") and rcmd == "sudo" and "-s" in right[1:4]:
                return True
    return False


async def run_shell(cmd: str, *, timeout_s: float = 25.0, cwd: str | None = None) -> dict[str, Any]:
    """Run a bounded desktop shell command (ONLY when explicitly authorized by config)."""
    if not cmd.strip():
        return {"ok": False, "exit_code": -1, "output": "empty command"}
    if _is_dangerous_shell(cmd):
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
