"""Sandboxed 30-60 Hz visual/acoustic reactive controller worker process.

Spawned by `controller.py` as an isolated script (`python -I controller_worker.py
FRAMES CODE [--restrict] [--live-audio]`). Reads live frames directly from the
shared mmap ring buffer (`SharedFrameReader`) and emits mouse/keyboard requests
as newline-delimited JSON on stdout. The parent verifies scene continuity,
safety bounds (`off_limits`), and executes OS input.

Includes general, zero-task-specific vision/audio primitives on `io`:
- `io.frame(timeout=0.5)` -> live RGB numpy array `(H, W, 3)`
- `io.audio()` / `io.notes(events)` / `io.speech(events)` / `io.bpm()`
- `io.background()`, `io.changes(rgb, bg)`, `io.blobs(mask)`, `io.color_blobs(...)`,
  `io.hsv_blobs(...)`, `io.template_match(rgb, patch)`, `io.optical_flow(...)`
- `io.click`, `io.double_click`, `io.right_click`, `io.move`, `io.down`, `io.up`,
  `io.drag`, `io.key_down`, `io.key_up`, `io.press`, `io.hold`, `io.type_text`,
  `io.sleep`, `io.log`, `io.done`
"""

from __future__ import annotations

import ast
import base64
import collections
import heapq
import itertools
import json
import math
import operator
import os
import sys
import threading
import time
import traceback

# Ensure sibling modules can be imported even under `python -I`.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import cv2  # noqa: E402
    cv2.setNumThreads(1)
except ImportError:  # pragma: no cover - optional on minimal macOS bundles
    cv2 = None  # type: ignore[assignment]

try:
    import numpy as np  # noqa: E402
except ImportError:  # pragma: no cover - optional on minimal macOS bundles
    np = None  # type: ignore[assignment]

if __package__:
    from .audio_dsp import AudioFeedReader, NoteDetector  # noqa: E402
    from .ring import SharedFrameReader  # noqa: E402
else:
    from audio_dsp import AudioFeedReader, NoteDetector  # noqa: E402
    from ring import SharedFrameReader  # noqa: E402

# Block dangerous imports/calls even before seccomp so macOS/non-root stays safe too.
_FORBIDDEN_MODULES = frozenset({
    "os", "sys", "subprocess", "socket", "http", "urllib", "ctypes", "pathlib",
    "shutil", "importlib", "builtins", "multiprocessing", "signal", "fcntl",
    "pty", "resource", "webbrowser", "httpx", "requests", "websockets",
})
_FORBIDDEN_NAMES = frozenset({"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals"})


def _hungarian_min_cost(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Exact O(n^3) minimum-cost bipartite assignment (handles rectangular matrices)."""
    nrows = len(cost)
    ncols = len(cost[0]) if nrows else 0
    if nrows == 0 or ncols == 0:
        return []
    transposed = nrows > ncols
    if transposed:
        mat = [[cost[r][c] for r in range(nrows)] for c in range(ncols)]
        n, m = ncols, nrows
    else:
        mat = cost
        n, m = nrows, ncols
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = 1e18
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row = mat[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r, c = p[j] - 1, j - 1
            out.append((c, r) if transposed else (r, c))
    return out


_ACTUATOR_METHODS = frozenset({
    "click", "double_click", "right_click", "move", "down", "drag",
    "key_down", "key_tap", "press", "hold", "type_text", "scroll",
})


def has_actuator_calls(source: str) -> bool:
    """True if `def control(io):` actually invokes at least one non-cleanup actuator on `io`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            if name not in _ACTUATOR_METHODS:
                continue
            if name == "hold" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)) and not node.args[0].elts:
                continue
            return True
    return False


def validate_controller_ast(source: str) -> None:
    """Reject unsafe constructs in model-generated controller code before execution."""
    tree = ast.parse(source)
    has_control = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "control":
            has_control = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    raise ValueError(f"forbidden import: {root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_MODULES:
                raise ValueError(f"forbidden import: {root}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise ValueError(f"forbidden builtin: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in ("__len__", "__iter__", "__getitem__"):
                raise ValueError(f"forbidden dunder attribute: {node.attr}")
    if not has_control:
        raise ValueError("controller code must define `def control(io):`")


class IO:
    def __init__(
        self,
        frames: SharedFrameReader,
        *,
        live_audio: bool = False,
        audio_path: str | None = None,
        agent_names: tuple[str, ...] = (),
    ) -> None:
        self._frames = frames
        self._seen = 0
        self._said = 0
        self._observed: float | None = None
        self.W = frames.width
        self.H = frames.height
        _, t0, _ = frames.latest()
        self.time = t0 or time.time()
        self._audio = AudioFeedReader(audio_path, live=live_audio, lookback_s=45.0)
        self._notes = NoteDetector()
        if self._audio.enabled and self._audio.history_events:
            self._notes.read(self._audio.history_events)
        self._agent_names = agent_names
        self._wake_audio = False
        self._held_keys: set[str] = set()
        self._melody_rms: collections.deque[float] = collections.deque(maxlen=40)
        self._melody_last_t = -1e9
        self._melody_last_midi = -1
        self._melody_last_rms = 0.0
        self._track_next_id = 1
        self._text_tmpl_cache: dict[str, list[tuple[np.ndarray, float]]] = {}
        self._vlm_lock = threading.Lock()
        self._vlm_results: dict[str, dict] = {}
        self._vlm_last_ask: dict[str, float] = {}
        self._vlm_seq = 0
        self._vlm_reader_started = False
        self._speech_cond = threading.Condition()
        self._speech_results: dict[int, str] = {}
        self._speech_cache: dict[tuple[str, tuple[str, ...]], str] = {}
        self._last_move: tuple[float, float, float] = (-1e9, -1e9, -1e9)

    def melody_matcher(
        self,
        length: int = 5,
        *,
        transpose: bool = False,
        gap_s: float = 1.2,
        cooldown_s: float = 0.9,
    ) -> "MelodyMatcher":
        """Create a stateful streaming melody reference + live matcher (exact or transposition-invariant)."""
        return MelodyMatcher(self, length=length, transpose=transpose, gap_s=gap_s, cooldown_s=cooldown_s)

    # -- Sensors -----------------------------------------------------------

    def audio(self) -> list[dict]:
        self._wake_audio = self._audio.live and self._audio.enabled
        return self._audio.read()

    def notes(self, events: list[dict]) -> list[dict]:
        return self._notes.read(events)

    def bpm(self) -> float | None:
        self._audio.sync()
        return self._audio.detector.bpm() or self._notes.bpm()

    def intervals(self, last_n: int = 12) -> list[int]:
        self._audio.sync()
        return self._audio.detector.intervals(last_n) or self._notes.intervals(last_n)

    def recent_notes(self, seconds: float = 60.0, min_rms: float = 0.0) -> list[dict]:
        """All detected notes (including pre-start lookback and live events) within the last `seconds`."""
        self._audio.sync()
        notes = list(self._audio.detector.recent_notes) or list(self._notes.recent_notes)
        if not notes:
            return []
        cutoff = notes[-1]["t"] - float(seconds)
        return [n for n in notes if n["t"] >= cutoff and float(n.get("rms") or 0.0) >= float(min_rms)]

    def recent_speech(self, seconds: float = 60.0) -> list[dict]:
        """All speech utterances (including pre-start lookback and live events) within the last `seconds`."""
        self._audio.sync()
        items = self._audio.recent_speech(60)
        if not items:
            return []
        last_t = next((e["t"] for e in reversed(items) if isinstance(e.get("t"), (int, float))), None)
        if last_t is None:
            return items
        cutoff = last_t - float(seconds)
        return [e for e in items if not isinstance(e.get("t"), (int, float)) or e["t"] >= cutoff]

    def classify_speech(self, text: str, agent_names: tuple[str, ...] | list[str] | None = None, *, timeout: float = 2.2) -> str:
        """Semantic interruption verdict via parent SemanticGate IPC ('stop' | 'redirect' | 'ignore' | 'command')."""
        cleaned = (text or "").strip()
        if not cleaned:
            return "ignore"
        names = tuple(str(n).strip().lower() for n in (agent_names or self._agent_names) if str(n).strip())
        cache_key = (cleaned, names)
        cached = self._speech_cache.get(cache_key)
        if cached is not None:
            return cached
        self._ensure_vlm_reader()
        with self._vlm_lock:
            self._vlm_seq += 1
            req_id = self._vlm_seq
        self._send("speech_classify", id=req_id, text=cleaned, agent_names=list(names))
        deadline = time.monotonic() + max(0.2, float(timeout))
        with self._speech_cond:
            while req_id not in self._speech_results:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    # Prune any abandoned stale results; never cache a timeout fallback.
                    if len(self._speech_results) > 64:
                        for old_id in list(self._speech_results)[:32]:
                            self._speech_results.pop(old_id, None)
                    return "stop"
                self._speech_cond.wait(timeout=rem)
            entry = self._speech_results.pop(req_id, ("stop", False))
        verdict, cacheable = entry if isinstance(entry, tuple) else (str(entry), True)
        if cacheable:
            if len(self._speech_cache) > 128:
                self._speech_cache.clear()
            self._speech_cache[cache_key] = verdict
        return verdict

    @staticmethod
    def speech(events: list[dict]) -> list[dict]:
        return [e for e in events if e.get("kind") == "speech"]

    def frame(self, timeout: float = 0.5) -> np.ndarray:
        wake = self._audio.ready if self._wake_audio else None
        self._wake_audio = False
        self._frames.wait(self._seen, timeout, wake=wake)
        seq, self.time, rgb = self._frames.latest()
        if seq > self._seen:
            self._observed = time.monotonic()
        self._seen = seq
        return rgb

    def frame_gray(self, timeout: float = 0.5) -> np.ndarray:
        return cv2.cvtColor(self.frame(timeout), cv2.COLOR_RGB2GRAY)

    def screen(self, timeout: float = 0.5) -> np.ndarray:
        """Alias for `io.frame(timeout)`."""
        return self.frame(timeout)

    @staticmethod
    def gray(rgb: np.ndarray) -> np.ndarray:
        """Convert an already-fetched RGB frame to grayscale without waiting for another frame."""
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def frame_diff(self, a: np.ndarray, b: np.ndarray, box=None) -> float:
        """Mean absolute pixel difference between two frames (optionally within `box=(x1,y1,x2,y2)`)."""
        if box is not None:
            clipped = self._clip_box(a, box)
            if clipped is None:
                return 0.0
            l, t, r, bot = clipped
            a, b = a[t:bot, l:r], b[t:bot, l:r]
        if a.size == 0 or a.shape != b.shape:
            return 0.0
        return float(cv2.absdiff(a, b).mean())

    def melody_notes(
        self,
        events_or_notes: list[dict],
        *,
        min_midi: int = 55,
        max_midi: int = 96,
        min_gap_s: float = 0.06,
        rms_ratio: float = 0.32,
    ) -> list[dict]:
        """Extract clean lead-melody note onsets (filters low bass/quiet decay ghosts while preserving fast pitch changes)."""
        if not events_or_notes:
            return []
        raw = (
            self._notes.read(events_or_notes)
            if "kind" in events_or_notes[0]
            else list(events_or_notes)
        )
        out: list[dict] = []
        for n in raw:
            midi = n.get("midi")
            t = n.get("t")
            if midi is None or t is None:
                continue
            m = int(round(float(midi)))
            tf = float(t)
            rms = float(n.get("rms") or 0.0)
            if m < min_midi or m > max_midi:
                continue
            if rms > 0 and self._melody_rms:
                med = float(np.median(list(self._melody_rms)))
                if rms < rms_ratio * med:
                    continue
            dt = tf - self._melody_last_t
            if m == self._melody_last_midi:
                # Drop same-pitch decay/reverb re-triggers within 0.24s when noticeably softer (or any <0.15s).
                if dt < 0.15 or (dt < 0.24 and rms > 0 and self._melody_last_rms > 0 and rms < 0.75 * self._melody_last_rms):
                    continue
            elif dt < min_gap_s:
                continue
            if rms > 0:
                self._melody_rms.append(rms)
            self._melody_last_t = tf
            self._melody_last_midi = m
            self._melody_last_rms = rms
            out.append({**n, "midi": m, "t": tf, "rms": rms})
        return out

    @staticmethod
    def match_melody(window, reference, *, transpose: bool = True, tol: int = 0) -> bool:
        """Return True if the tail of `window` matches `reference` (exact pitches or semitone intervals)."""
        ref = [int(round(x["midi"])) if isinstance(x, dict) else int(round(x)) for x in reference]
        win = [int(round(x["midi"])) if isinstance(x, dict) else int(round(x)) for x in window]
        if not ref or len(win) < len(ref):
            return False
        tail = win[-len(ref):]
        if not transpose:
            return all(abs(a - b) <= tol for a, b in zip(tail, ref))
        if len(ref) < 2:
            return True
        w_iv = [b - a for a, b in zip(tail, tail[1:])]
        r_iv = [b - a for a, b in zip(ref, ref[1:])]
        return all(abs(a - b) <= tol for a, b in zip(w_iv, r_iv))

    def track_blobs(
        self,
        tracks: list[dict],
        blobs: list[dict],
        *,
        max_dist: float = 160.0,
        max_missed: int = 18,
        y_weight: float = 1.0,
    ) -> list[dict]:
        """Constant-velocity multi-object tracker with optimal minimum-cost assignment and occlusion coasting."""
        now = time.monotonic()
        if not tracks:
            out = []
            for b in sorted(blobs, key=lambda q: (q["x"], q["y"])):
                tid = self._track_next_id
                self._track_next_id += 1
                out.append({
                    "id": tid, "x": float(b["x"]), "y": float(b["y"]),
                    "vx": 0.0, "vy": 0.0, "speed": 0.0,
                    "vx_s": 0.0, "vy_s": 0.0, "pvx_s": 0.0, "pvy_s": 0.0,
                    "speed_s": 0.0, "t": now, "_mv_t": now,
                    "area": int(b.get("area", 0)), "missed": 0, "blob": b,
                })
            return out

        # Preserve per-step velocity (vx, vy) & avoid double-coasting when a 60Hz capture loop
        # observes 1-3 unchanged 15-30Hz rendered frames — EVEN when 1+ tracks are occluded
        # (len(blobs) < len(tracks))! Compare against per-tracker `_pb` (previous raw blobs)
        # so duplicate frames NEVER double-coast occluded tracks past their crossing!
        prev_pb = tracks[0].get("_pb")
        vis_prev = [tr for tr in tracks if tr.get("missed", 0) == 0]
        is_dup = False
        if blobs and isinstance(prev_pb, list) and len(blobs) == len(prev_pb):
            is_dup = all(
                min(math.hypot(b["x"] - px, b["y"] - py) for px, py in prev_pb) < 0.8
                for b in blobs
            )
        elif blobs and len(blobs) == len(vis_prev):
            is_dup = all(
                min(math.hypot(b["x"] - tr["x"], b["y"] - tr["y"]) for tr in vis_prev) < 0.8
                for b in blobs
            )
        if is_dup:
            last_mv = max((float(tr.get("_mv_t", tr.get("t", now))) for tr in tracks), default=now)
            dup_n = max((int(tr.get("_dup", 0)) for tr in tracks), default=0) + 1
            decay_v = (dup_n >= 4) or (now - last_mv > 0.08)
            settled = []
            for tr in tracks:
                nvx = tr.get("vx", 0.0) * (0.55 if decay_v else 1.0)
                nvy = tr.get("vy", 0.0) * (0.55 if decay_v else 1.0)
                npvx_s = float(tr.get("pvx_s", 0.0)) * (0.55 if decay_v else 1.0)
                npvy_s = float(tr.get("pvy_s", 0.0)) * (0.55 if decay_v else 1.0)
                nvx_s = float(tr.get("vx_s", 0.0)) * 0.60
                nvy_s = float(tr.get("vy_s", 0.0)) * 0.60
                settled.append({
                    **tr, "vx": nvx, "vy": nvy, "speed": math.hypot(nvx, nvy),
                    "pvx_s": npvx_s, "pvy_s": npvy_s,
                    "vx_s": nvx_s, "vy_s": nvy_s, "speed_s": math.hypot(nvx_s, nvy_s),
                    "t": now, "_dup": dup_n,
                })
            if settled and prev_pb is not None:
                settled[0]["_pb"] = prev_pb
            return settled

        yw = max(0.2, float(y_weight))
        # Time-normalized constant-velocity prediction (accurate across variable 15-60Hz frame intervals).
        preds = []
        for tr in tracks:
            dt_p = max(0.008, min(0.15, now - float(tr.get("t", now))))
            pvx_s = float(tr.get("pvx_s", 0.0))
            pvy_s = float(tr.get("pvy_s", 0.0))
            if pvx_s != 0.0 or pvy_s != 0.0:
                preds.append((tr["x"] + pvx_s * dt_p * 0.85, tr["y"] + pvy_s * dt_p * 0.50))
            else:
                preds.append((tr["x"] + tr.get("vx", 0.0) * 0.85, tr["y"] + tr.get("vy", 0.0) * 0.45))
        # When fewer blobs are detected than active tracks, omit merged/occluded blobs (either
        # oversized OR lying within true physical overlap range of >=2 predicted tracks) so
        # crossing tracks coast smoothly by constant velocity without flipping IDs.
        active_areas = sorted(tr.get("area", 0) for tr in tracks if tr.get("missed", 0) == 0 and tr.get("area", 0) > 0)
        active_ws = sorted(
            int((tr.get("blob") or {}).get("w", 0))
            for tr in tracks
            if tr.get("missed", 0) == 0 and (tr.get("blob") or {}).get("w", 0) > 0
        )
        med_area = active_areas[len(active_areas) // 2] if len(active_areas) >= 2 else 0
        med_w = active_ws[len(active_ws) // 2] if len(active_ws) >= 2 else 0
        ambig_r = max(med_w * 0.95, 22.0) if med_w > 0 else 45.0
        match_blobs = blobs
        if len(blobs) < len(tracks) and (med_area > 0 or len(tracks) >= 2):
            filtered = []
            for b in blobs:
                oversized = (med_area > 0 and int(b.get("area", 0)) > med_area * 1.45) or (
                    med_w > 0 and int(b.get("w", 0)) > med_w * 1.40
                )
                near_preds = sum(1 for px, py in preds if math.hypot(b["x"] - px, b["y"] - py) <= ambig_r)
                if oversized or near_preds >= 2:
                    continue
                filtered.append(b)
            if filtered or len(blobs) <= 2:
                match_blobs = filtered
        nt, nb = len(tracks), len(match_blobs)
        matched_t: dict[int, int] = {}
        matched_b: set[int] = set()

        if nt > 0 and nb > 0:
            gates = [max_dist * (1.0 + 0.12 * min(int(tr.get("missed", 0)), 6)) for tr in tracks]
            big = 1e6
            # Pad with dummy columns/rows at cost `big` so exact Hungarian maximizes
            # in-gate match count first, then minimizes total weighted prediction error,
            # in O(n^3) (<0.1 ms even for 10+ objects, avoiding O(n!) stalls at 60 FPS!).
            raw_cost = [
                [math.hypot(match_blobs[j]["x"] - preds[i][0], (match_blobs[j]["y"] - preds[i][1]) * yw) for j in range(nb)]
                for i in range(nt)
            ]
            euclid = [
                [math.hypot(match_blobs[j]["x"] - preds[i][0], match_blobs[j]["y"] - preds[i][1]) for j in range(nb)]
                for i in range(nt)
            ]
            if nt <= 32 and nb <= 32:
                gated = [
                    [raw_cost[i][j] if euclid[i][j] <= gates[i] else big for j in range(nb)]
                    for i in range(nt)
                ]
                for i, j in _hungarian_min_cost(gated):
                    if euclid[i][j] <= gates[i]:
                        matched_t[i] = j
                        matched_b.add(j)
            else:
                edges = sorted((raw_cost[i][j], i, j) for i in range(nt) for j in range(nb) if euclid[i][j] <= gates[i])
                for _, i, j in edges:
                    if i not in matched_t and j not in matched_b:
                        matched_t[i] = j
                        matched_b.add(j)

        next_tracks: list[dict] = []
        for i, tr in enumerate(tracks):
            dt = max(0.008, min(0.25, now - float(tr.get("t", now))))
            if i in matched_t:
                b = match_blobs[matched_t[i]]
                nx, ny = float(b["x"]), float(b["y"])
                dx, dy = nx - tr["x"], ny - tr["y"]
                step_scale = 1.0 / float(tr.get("missed", 0) + 1)
                sdx, sdy = dx * step_scale, dy * step_scale
                pvx, pvy = tr.get("vx", 0.0), tr.get("vy", 0.0)
                if pvx == 0.0 and pvy == 0.0:
                    vx, vy = sdx, sdy
                else:
                    vx = 0.75 * sdx + 0.25 * pvx
                    vy = 0.75 * sdy + 0.25 * pvy
                # Smooth speed_s with an EMA + 1.2px quantization deadband so ±0.5px 60 FPS
                # centroid jitter averages to ~0 px/s when stationary while reacting in <50ms!
                inst_vx_s = 0.0 if abs(dx) < 1.2 else (dx / dt)
                inst_vy_s = 0.0 if abs(dy) < 1.2 else (dy / dt)
                old_pvx_s = float(tr.get("pvx_s", 0.0))
                old_pvy_s = float(tr.get("pvy_s", 0.0))
                pvx_s = inst_vx_s if old_pvx_s == 0.0 else (0.78 * inst_vx_s + 0.22 * old_pvx_s)
                pvy_s = inst_vy_s if old_pvy_s == 0.0 else (0.78 * inst_vy_s + 0.22 * old_pvy_s)
                pvx_smooth, pvy_smooth = float(tr.get("vx_s", 0.0)), float(tr.get("vy_s", 0.0))
                vx_s = 0.40 * inst_vx_s + 0.60 * pvx_smooth
                vy_s = 0.40 * inst_vy_s + 0.60 * pvy_smooth
                next_tracks.append({
                    "id": tr["id"], "x": nx, "y": ny, "vx": vx, "vy": vy,
                    "speed": math.hypot(vx, vy),
                    "pvx_s": pvx_s, "pvy_s": pvy_s,
                    "vx_s": vx_s, "vy_s": vy_s, "speed_s": math.hypot(vx_s, vy_s), "t": now, "_mv_t": now, "_dup": 0,
                    "area": int(b.get("area", 0)), "missed": 0, "blob": b,
                })
            elif tr.get("missed", 0) + 1 <= max_missed:
                m_next = tr.get("missed", 0) + 1
                damp_x = 0.96 if m_next <= 6 else 0.86
                damp_y = 0.55 if m_next <= 6 else 0.40
                nvx, nvy = tr.get("vx", 0.0) * damp_x, tr.get("vy", 0.0) * damp_y
                old_pvx_s = float(tr.get("pvx_s", 0.0))
                old_pvy_s = float(tr.get("pvy_s", 0.0))
                if old_pvx_s != 0.0 or old_pvy_s != 0.0:
                    nx = max(0.0, min(float(self.W - 1), tr["x"] + old_pvx_s * min(dt, 0.15)))
                    ny = max(0.0, min(float(self.H - 1), tr["y"] + old_pvy_s * min(dt, 0.15) * damp_y))
                    npvx_s, npvy_s = old_pvx_s * damp_x, old_pvy_s * damp_y
                    vx_s, vy_s = npvx_s, npvy_s
                else:
                    nx = max(0.0, min(float(self.W - 1), tr["x"] + tr.get("vx", 0.0)))
                    ny = max(0.0, min(float(self.H - 1), tr["y"] + nvy))
                    npvx_s, npvy_s = nvx / dt, nvy / dt
                    vx_s, vy_s = npvx_s, npvy_s
                next_tracks.append({
                    **tr, "x": nx, "y": ny, "vx": nvx, "vy": nvy,
                    "speed": math.hypot(nvx, nvy),
                    "pvx_s": npvx_s, "pvy_s": npvy_s,
                    "vx_s": vx_s, "vy_s": vy_s, "speed_s": math.hypot(vx_s, vy_s), "t": now, "_mv_t": now, "_dup": 0,
                    "missed": m_next,
                })

        for j, b in enumerate(match_blobs):
            if j not in matched_b:
                tid = self._track_next_id
                self._track_next_id += 1
                next_tracks.append({
                    "id": tid, "x": float(b["x"]), "y": float(b["y"]),
                    "vx": 0.0, "vy": 0.0, "speed": 0.0,
                    "pvx_s": 0.0, "pvy_s": 0.0,
                    "vx_s": 0.0, "vy_s": 0.0, "speed_s": 0.0, "t": now, "_mv_t": now,
                    "area": int(b.get("area", 0)), "missed": 0, "blob": b,
                })
        if next_tracks:
            next_tracks[0]["_pb"] = [(float(b["x"]), float(b["y"])) for b in blobs]
        return next_tracks

    # -- General Computer-Vision Helpers -----------------------------------

    def background(self, seconds: float = 1.2) -> np.ndarray:
        if seconds == 1.2 and self._frames.history is not None:
            return self._frames.history.copy()
        frames = []
        gap = max(0.0, min(seconds, 4.0)) / 6
        for i in range(7):
            if i:
                time.sleep(gap)
            frames.append(cv2.resize(self.frame(0.3), (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA))
        samples = np.stack(frames, axis=-1)
        med = np.median(samples, axis=-1).astype(np.uint8)
        return cv2.resize(med, (self.W, self.H))

    def _clip_box(self, rgb: np.ndarray, box=None) -> tuple[int, int, int, int] | None:
        """Clamp box coordinates to valid non-empty image bounds `[0..w] x [0..h]`."""
        h, w = rgb.shape[:2]
        if box is None:
            return (0, 0, w, h) if w > 0 and h > 0 else None
        x0, y0, x1, y1 = (int(v) for v in box)
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    def changes(self, rgb: np.ndarray, background: np.ndarray, threshold: int = 38, min_area: int = 60, box=None) -> list[dict]:
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return []
        left, top, right, bottom = clipped
        diff = cv2.absdiff(rgb[top:bottom, left:right], background[top:bottom, left:right])
        mask = (diff.max(axis=2) > int(threshold)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return self._regions(mask, min_area, left, top)

    def color_blobs(self, rgb: np.ndarray, color, tolerance: int = 25, min_area: int = 25, box=None) -> list[dict]:
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return []
        left, top, right, bottom = clipped
        channels = tuple(int(c) for c in color[:3])
        tol = int(tolerance)
        lo = tuple(max(0, c - tol) for c in channels)
        hi = tuple(min(255, c + tol) for c in channels)
        mask = cv2.inRange(rgb[top:bottom, left:right], lo, hi)
        return self._regions(mask, min_area, left, top)

    def hsv_blobs(self, rgb: np.ndarray, low, high, min_area: int = 25, box=None) -> list[dict]:
        """Find connected components matching HSV range (OpenCV H:0..179, S:0..255, V:0..255). Handles red wraparound."""
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return []
        left, top, right, bottom = clipped
        hsv = cv2.cvtColor(rgb[top:bottom, left:right], cv2.COLOR_RGB2HSV)
        lo = tuple(int(v) for v in low[:3])
        hi = tuple(int(v) for v in high[:3])
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, lo, hi)
        else:
            mask = cv2.inRange(hsv, (lo[0], lo[1], lo[2]), (179, hi[1], hi[2])) | cv2.inRange(hsv, (0, lo[1], lo[2]), (hi[0], hi[1], hi[2]))
        return self._regions(mask, min_area, left, top)

    def blobs(self, mask: np.ndarray, min_area: int = 25, dx: int = 0, dy: int = 0) -> list[dict]:
        return self._regions(mask, min_area, dx, dy)

    @staticmethod
    def _text_silhouette(mask: np.ndarray) -> tuple[np.ndarray, float] | None:
        pts = cv2.findNonZero(mask)
        if pts is None:
            return None
        x, y, w, h = cv2.boundingRect(pts)
        if w < 6 or h < 7:
            return None
        tight = mask[y : y + h, x : x + w]
        fill = float(np.count_nonzero(tight)) / float(w * h)
        # Real text strokes occupy ~12%-60% of their tight bounding box; reject solid bars/icons/noise.
        if not (0.10 <= fill <= 0.62):
            return None
        small = cv2.resize(tight.astype(np.float32) / 255.0, (96, 28), interpolation=cv2.INTER_AREA)
        smooth = cv2.GaussianBlur(small, (3, 3), 0.7)
        smooth -= float(smooth.mean())
        norm = float(np.linalg.norm(smooth))
        if norm < 1e-4:
            return None
        return (smooth / norm), w / float(h)

    def _word_templates(self, word: str) -> list[tuple[np.ndarray, float]]:
        key = word.strip().lower()
        cached = self._text_tmpl_cache.get(key)
        if cached is not None:
            return cached
        forms = dict.fromkeys((word.strip(), word.strip().lower(), word.strip().capitalize(), word.strip().upper()))
        out: list[tuple[np.ndarray, float]] = []
        for form in forms:
            if not form:
                continue
            for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
                for thick in (1, 2):
                    canvas = np.zeros((56, max(120, len(form) * 26 + 24)), dtype=np.uint8)
                    cv2.putText(canvas, form, (4, 40), font, 0.85, 255, thick, cv2.LINE_AA)
                    sil = self._text_silhouette(canvas)
                    if sil is not None:
                        out.append(sil)
        self._text_tmpl_cache[key] = out
        return out

    def find_text(
        self,
        rgb: np.ndarray,
        words: list[str] | tuple[str, ...],
        box=None,
        threshold: float = 0.56,
    ) -> list[dict]:
        """Fast (<3ms) pure-pixel word finder in `rgb[box]` using zero-mean normalized cross-correlation (low FP)."""
        if not words or cv2 is None or np is None:
            return []
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return []
        left, top, right, bottom = clipped
        crop = rgb[top:bottom, left:right]
        if crop.size == 0:
            return []
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        med = float(np.median(gray))
        masks = []
        if med < 175:
            masks.append((gray > max(150, int(med + 50))).astype(np.uint8) * 255)
        if med > 80:
            masks.append((gray < min(105, int(med - 50))).astype(np.uint8) * 255)
        has_phrase = any(" " in str(w).strip() for w in words)
        join_w = 10 if has_phrase else 5
        join_k = np.ones((2, join_w), np.uint8)
        vocab = [(w, self._word_templates(w)) for w in words if str(w).strip()]
        hits: list[dict] = []
        seen_pos: list[tuple[str, float, float]] = []
        for fg in masks:
            joined = cv2.dilate(fg, join_k)
            contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                if not (8 <= h <= 46 and 14 <= w <= 340):
                    continue
                sil = self._text_silhouette(fg[y : y + h, x : x + w])
                if sil is None:
                    continue
                feat, ratio = sil
                best_sc, best_w = 0.0, None
                for word, tmpls in vocab:
                    for target, aspect in tmpls:
                        ar_diff = abs(math.log(max(ratio, 1e-3) / max(aspect, 1e-3)))
                        if ar_diff > 0.24:
                            continue
                        ncc = float(np.sum(feat * target)) - 0.15 * ar_diff
                        if ncc > best_sc:
                            best_sc, best_w = ncc, word
                if best_w is not None and best_sc >= threshold:
                    cx, cy = left + x + w / 2.0, top + y + h / 2.0
                    if any(pw == best_w.lower() and abs(px - cx) < 16 and abs(py - cy) < 12 for pw, px, py in seen_pos):
                        continue
                    seen_pos.append((best_w.lower(), cx, cy))
                    hits.append({
                        "word": best_w,
                        "x": round(cx, 1),
                        "y": round(cy, 1),
                        "w": int(w),
                        "h": int(h),
                        "score": round(best_sc, 3),
                    })
        hits.sort(key=lambda d: -d["score"])
        return hits

    def _ensure_vlm_reader(self) -> None:
        if self._vlm_reader_started:
            return
        self._vlm_reader_started = True

        def _loop() -> None:
            try:
                for line in sys.stdin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(msg, dict) and msg.get("kind") == "speech_classify":
                        rid = int(msg.get("id") or 0)
                        verdict = str(msg.get("verdict") or "stop")
                        cacheable = bool(msg.get("cacheable", True))
                        with self._speech_cond:
                            self._speech_results[rid] = (verdict, cacheable)
                            if len(self._speech_results) > 128:
                                for old_id in list(self._speech_results)[:64]:
                                    self._speech_results.pop(old_id, None)
                            self._speech_cond.notify_all()
                    elif isinstance(msg, dict) and "tag" in msg:
                        with self._vlm_lock:
                            self._vlm_results[str(msg["tag"])] = {
                                "id": msg.get("id", 0),
                                "tag": str(msg["tag"]),
                                "text": str(msg.get("text") or "").strip(),
                                "t": time.monotonic(),
                            }
            except Exception:
                pass

        t = threading.Thread(target=_loop, daemon=True)
        t.start()

    def ask_vlm(
        self,
        rgb: np.ndarray,
        prompt: str,
        *,
        box=None,
        tag: str = "default",
        min_interval_s: float = 0.12,
        prev_rgb: np.ndarray | None = None,
    ) -> int:
        """Non-blocking (~1ms) async fast-VLM visual query! Poll result via `io.vlm_result(tag)`.

        When `prev_rgb` (an earlier RGB frame) is provided, automatically highlights the top
        moving regions inside `box` with crisp magenta bounding boxes so a single-frame VLM
        immediately sees which objects are currently animating or changing.
        """
        if cv2 is None or np is None:
            return 0
        self._ensure_vlm_reader()
        tag_s = str(tag or "default")
        now = time.monotonic()
        if now - self._vlm_last_ask.get(tag_s, -1e9) < float(min_interval_s):
            return 0
        left, top, right, bottom = (0, 0, self.W, self.H) if box is None else map(int, box)
        crop = rgb[top:bottom, left:right]
        if crop.size == 0:
            return 0
        if prev_rgb is not None and prev_rgb.shape == rgb.shape:
            prev_crop = prev_rgb[top:bottom, left:right]
            ch, cw = crop.shape[:2]
            # Compensate for global camera panning/scrolling via fast phase correlation
            # so locally animating objects still stand out cleanly without false boxes on scenery.
            aligned_prev = prev_crop
            margin_x, margin_y = 0, 0
            if cw >= 64 and ch >= 64:
                sw, sh = max(32, cw // 4), max(32, ch // 4)
                g0 = cv2.resize(cv2.cvtColor(prev_crop, cv2.COLOR_RGB2GRAY), (sw, sh)).astype(np.float32)
                g1 = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (sw, sh)).astype(np.float32)
                (sdx, sdy), resp = cv2.phaseCorrelate(g0, g1)
                dx, dy = float(sdx) * (cw / float(sw)), float(sdy) * (ch / float(sh))
                shift = math.hypot(dx, dy)
                if resp > 0.15 and 0.6 <= shift <= 72.0:
                    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                    aligned_prev = cv2.warpAffine(prev_crop, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    margin_x = min(cw // 4, int(abs(dx)) + 6)
                    margin_y = min(ch // 4, int(abs(dy)) + 6)
            diff = np.abs(crop.astype(np.int16) - aligned_prev.astype(np.int16)).max(axis=2)
            if margin_x > 0:
                diff[:, :margin_x] = 0
                diff[:, cw - margin_x :] = 0
            if margin_y > 0:
                diff[:margin_y, :] = 0
                diff[ch - margin_y :, :] = 0
            # Only annotate local motion boxes when residual changed area is local (<8% of crop).
            if float(np.mean(diff > 20)) < 0.08:
                mmask = (diff > 24).astype(np.uint8) * 255
                k = np.ones((7, 7), np.uint8)
                mmask = cv2.morphologyEx(mmask, cv2.MORPH_CLOSE, k)
                n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(mmask, connectivity=8)
                movers = []
                for i in range(1, n_cc):
                    lx, ty, bw, bh, area = stats_cc[i].tolist()
                    if area < 60 or area > ch * cw * 0.45:
                        continue
                    # Skip thin UI progress bars, timeline scrubbers, or 1D border slivers.
                    if bw < 16 or bh < 16 or (bw > bh * 6 and bh < 24):
                        continue
                    movers.append((area, lx, ty, lx + bw, ty + bh))
                if movers:
                    movers.sort(reverse=True)
                    crop = crop.copy()
                    for _, lx, ty, rx, by in movers[:3]:
                        cv2.rectangle(crop, (max(0, lx - 4), max(0, ty - 4)), (min(cw - 1, rx + 4), min(ch - 1, by + 4)), (255, 0, 255), 2)
        h, w = crop.shape[:2]
        if max(w, h) > 896:
            scale = 896.0 / float(max(w, h))
            crop = cv2.resize(crop, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return 0
        self._vlm_seq += 1
        self._vlm_last_ask[tag_s] = now
        self._send(
            "vlm_ask",
            id=self._vlm_seq,
            tag=tag_s,
            prompt=str(prompt)[:600],
            image=base64.b64encode(buf.tobytes()).decode("ascii"),
        )
        return self._vlm_seq

    def vlm_result(self, tag: str = "default", *, max_age_s: float = 12.0) -> dict | None:
        """Return latest async fast-VLM reply `{id, tag, text, t, age}` for `tag`, or None."""
        with self._vlm_lock:
            res = self._vlm_results.get(str(tag or "default"))
        if not res:
            return None
        age = time.monotonic() - res["t"]
        if age > float(max_age_s):
            return None
        return {**res, "age": round(age, 3)}

    def sample_rgb(self, rgb: np.ndarray, x: float, y: float) -> tuple[int, int, int]:
        h, w = rgb.shape[:2]
        ix = max(0, min(w - 1, int(round(x))))
        iy = max(0, min(h - 1, int(round(y))))
        px = rgb[iy, ix]
        return (int(px[0]), int(px[1]), int(px[2]))

    def sample_hsv(self, rgb: np.ndarray, x: float, y: float) -> tuple[int, int, int]:
        r, g, b = self.sample_rgb(rgb, x, y)
        hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0, 0]
        return (int(hsv[0]), int(hsv[1]), int(hsv[2]))

    def terrain_gaps(
        self,
        rgb: np.ndarray,
        box=None,
        *,
        min_bank_w: int = 45,
        min_gap_w: int = 35,
        max_gap_w: int = 480,
        bright_v: int = 175,
        ice_lo=(80, 35, 145),
        ice_hi=(120, 255, 255),
        bridge_v: int = 185,
    ) -> list[dict]:
        """General 2D horizontal surface segment and gap detector using parameterized HSV + brightness bands."""
        if cv2 is None or np is None:
            return []
        default_box = (30, int(self.H * 0.42), max(60, self.W - 30), int(self.H * 0.87))
        clipped = self._clip_box(rgb, default_box if box is None else box)
        if clipped is None:
            return []
        x0, y0, x1, y1 = clipped
        roi = rgb[y0:y1, x0:x1]
        if roi.size == 0:
            return []
        rh, rw = roi.shape[:2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        solid = cv2.inRange(hsv, tuple(map(int, ice_lo)), tuple(map(int, ice_hi))) > 0
        bright = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= int(bright_v))
        ground = solid | bright
        # Relative vertical sampling bands (scales cleanly with any ROI height rather than fixed pixel offsets).
        band_a0, band_a1 = int(rh * 0.72), int(rh * 0.88)
        band_b0, band_b1 = int(rh * 0.58), int(rh * 0.78)
        bot_start = int(rh * 0.65)
        cols = (
            (np.mean(solid[band_a0:band_a1, :], axis=0) > 0.70)
            | (np.mean(solid[band_b0:band_b1, :], axis=0) > 0.75)
        ) if rh >= 40 else np.zeros(rw, dtype=bool)
        if not np.any(cols):
            cols = np.mean(solid[bot_start:, :], axis=0) > 0.35
        if not np.any(cols):
            cols = np.mean(ground[bot_start:, :], axis=0) > 0.35
        cols = cv2.morphologyEx(cols.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8))[0] > 0
        edges = np.diff(np.r_[False, cols, False].astype(np.int8))
        banks = [
            (int(x0 + a), int(x0 + b))
            for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])
            if (b - a) >= int(min_bank_w)
        ]

        def _surface_at(sx: int) -> int:
            u = max(0, min(rw - 1, sx - x0))
            lo_u, hi_u = max(0, u - 5), min(rw, u + 6)
            row_solid = np.mean(solid[:, lo_u:hi_u], axis=1) > 0.40
            if not np.any(row_solid):
                row_solid = np.mean(ground[:, lo_u:hi_u], axis=1) > 0.45
            solid_rows = np.flatnonzero(row_solid)
            if not len(solid_rows):
                return int(y0 + rh * 0.60)
            r = int(solid_rows[-1])
            last_solid = r
            air = 0
            while r >= 0:
                if row_solid[r]:
                    last_solid = r
                    air = 0
                else:
                    air += 1
                    if air >= 8:
                        break
                r -= 1
            top = last_solid
            row_bright = np.mean(bright[:, lo_u:hi_u], axis=1) > 0.45
            max_cap = max(8, int(rh * 0.12))
            for rr in range(last_solid - 1, max(-1, last_solid - max_cap), -1):
                if row_bright[rr] or row_solid[rr]:
                    top = rr
                else:
                    break
            return max(y0, int(y0 + top))

        def _bank_surface(b_left: int, b_right: int, near_right: bool) -> int:
            span = max(1, b_right - b_left)
            # Scale-invariant horizontal sampling offsets proportional to segment span.
            fracs = (0.15, 0.32, 0.50, 0.68) if span >= 40 else ((0.25, 0.50) if span >= 16 else (0.50,))
            offs = [max(2, min(span - 2, int(round(span * f)))) for f in fracs]
            samples = [
                _surface_at(max(b_left + 2, b_right - o) if near_right else min(b_right - 2, b_left + o))
                for o in offs
            ]
            return int(round(float(np.percentile(samples, 70))))

        out: list[dict] = []
        for left, right in zip(banks, banks[1:]):
            gap_w = right[0] - left[1]
            if not (int(min_gap_w) <= gap_w <= int(max_gap_w)):
                continue
            overlap = max(4, min(14, int(round(gap_w * 0.12))))
            a = max(x0, left[1] - overlap)
            b = min(x1 - 1, right[0] + overlap)
            ya = _bank_surface(left[0], left[1], near_right=True)
            yb = _bank_surface(right[0], right[1], near_right=False)
            xs = np.arange(a + overlap, b - overlap + 1, dtype=int)
            if len(xs) >= 6:
                ys = np.interp(xs, [a, b], [ya, yb]).astype(int)
                box_h = max(1, y1 - y0)
                y_cap = min(self.H - 1, max(y0 + 1, y1 - max(1, int(round(box_h * 0.08)))))
                up = max(4, int(round(box_h * 0.35)))
                down = max(2, int(round(box_h * 0.16)))
                yy = np.clip(ys[None, :] + np.arange(-up, down + 1)[:, None], y0, y_cap)
                r_sub = rgb[yy, xs[None, :]]
                core = (
                    (r_sub[:, :, 2] >= max(220, int(bridge_v)))
                    & (r_sub[:, :, 1] >= max(210, int(bridge_v)))
                    & (r_sub[:, :, 0] >= int(bridge_v))
                )
                cov = float(np.mean(np.any(core, axis=0)))
            else:
                cov = 1.0
            out.append({
                "x1": int(a), "y1": int(ya), "x2": int(b), "y2": int(yb),
                "bank_l_x1": int(left[0]), "bank_r_x2": int(right[1]),
                "w": int(gap_w), "covered": bool(cov > 0.60), "coverage": round(cov, 3),
                "banks": len(banks),
            })
        return out

    def row_sweep(
        self,
        prev_gray: np.ndarray | None,
        cur_gray: np.ndarray,
        box,
        *,
        diff_thresh: int = 10,
        col_frac: float = 0.22,
    ) -> tuple[bool, float, int]:
        """General wide horizontal line/sweep detector inside `box`: returns `(triggered, max_col_frac, peak_y)`."""
        if np is None or cur_gray is None:
            return (False, 0.0, 0)
        clipped = self._clip_box(cur_gray, box)
        if clipped is None:
            return (False, 0.0, 0)
        x1, y1, x2, y2 = clipped
        b = cur_gray[y1:y2, x1:x2]
        if b.size == 0:
            return (False, 0.0, y1)
        b_gray = b.max(axis=2) if b.ndim == 3 else b
        ctx_y1, ctx_y2 = max(0, y1 - 32), min(cur_gray.shape[0], y2 + 32)
        ctx = cur_gray[ctx_y1:ctx_y2, x1:x2]
        ctx_gray = ctx.max(axis=2) if ctx.ndim == 3 else ctx
        bg = float(np.percentile(ctx_gray, 25))
        p40 = np.percentile(b_gray, 40, axis=1)
        exc = p40 - bg
        exc_i = int(np.argmax(exc))
        if float(exc[exc_i]) >= 22.0:
            line_frac = float(np.mean(b_gray[exc_i] >= bg + 16.0))
            if line_frac >= max(0.55, float(col_frac)):
                return (True, round(line_frac, 3), int(y1 + exc_i))
        if prev_gray is None:
            return (False, 0.0, y1)
        a = prev_gray[y1:y2, x1:x2]
        if a.shape != b.shape:
            return (False, 0.0, y1)
        if a.ndim == 3:
            diff = np.abs(b.astype(np.int16) - a.astype(np.int16)).max(axis=2)
        else:
            diff = np.abs(b.astype(np.int16) - a.astype(np.int16))
        fracs = np.mean(diff > int(diff_thresh), axis=1)
        idx = int(np.argmax(fracs))
        best = float(fracs[idx])
        return (best >= float(col_frac), round(best, 3), int(y1 + idx))

    def ring_cursor(
        self,
        rgb: np.ndarray,
        box,
        *,
        hsv_lo=(38, 45, 110),
        hsv_hi=(108, 255, 255),
        close_k: int = 7,
        min_area: int = 90,
        max_dim: int = 42,
        lock_box=None,
        holding_hint: bool | None = None,
    ) -> dict | None:
        """General closed-contour reticle/cursor tracker supporting optional secondary state ROI."""
        if cv2 is None or np is None:
            return None
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        k = max(3, int(close_k))
        kernel = np.ones((k, k), np.uint8)

        def _find(lo, hi, area_min):
            m = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_CLOSE, kernel)
            return [
                b for b in self._regions(m, int(area_min), x1, y1)
                if 10 <= b["w"] <= int(max_dim)
                and 10 <= b["h"] <= int(max_dim)
                and 0.45 <= (b["w"] / float(max(1, b["h"]))) <= 2.2
            ]

        state_mode = None
        green_px = cyan_px = gold_px = 0
        if lock_box is not None:
            lclip = self._clip_box(rgb, lock_box)
            patch_area = 1
            if lclip is not None:
                lx1, ly1, lx2, ly2 = lclip
                patch = rgb[ly1:ly2, lx1:lx2]
                if patch.size:
                    patch_area = max(1, patch.shape[0] * patch.shape[1])
                    phsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
                    green_px = int(np.count_nonzero(cv2.inRange(phsv, (42, 85, 140), (88, 255, 255))))
                    cyan_px = int(np.count_nonzero(cv2.inRange(phsv, (89, 85, 140), (102, 255, 255))))
                    gold_px = int(np.count_nonzero(cv2.inRange(phsv, (14, 60, 130), (38, 255, 255))))
            # Scale-invariant area fractions so 12x12 and 24x24 status ROIs classify identically.
            green_frac = green_px / float(patch_area)
            cyan_frac = cyan_px / float(patch_area)
            gold_frac = gold_px / float(patch_area)
            holding = bool(holding_hint) if holding_hint is not None else (gold_frac >= 0.011 and cyan_frac < 0.07)
            locked = (not holding) and (green_frac >= 0.06) and (cyan_frac < 0.07) and (green_px > cyan_px * 2.0)
            state_mode = "gold" if holding else ("green" if locked else "cyan")

        found_gold = False
        if state_mode == "gold":
            cands = _find((14, 45, 130), (37, 255, 255), max(70, int(min_area) - 15))
            if not cands:
                # General merged-ring fallback: remove large solid filled connected components
                # (fill_ratio >= 0.72 and area >= 800) so a hollow ring touching a thin edge wins
                # anywhere in the ROI without any coordinate-based border stripping.
                raw_m = cv2.inRange(hsv, (14, 45, 130), (37, 255, 255))
                n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_m, connectivity=8)
                filtered = np.zeros_like(raw_m)
                for ci in range(1, n_cc):
                    area = int(stats[ci, cv2.CC_STAT_AREA])
                    bw = int(stats[ci, cv2.CC_STAT_WIDTH])
                    bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
                    fill = area / float(max(1, bw * bh))
                    if not (area >= 800 and fill >= 0.72):
                        filtered[labels == ci] = 255
                gmask = (filtered > 0).astype(np.float32)
                dens = cv2.boxFilter(gmask, -1, (19, 19), normalize=False)
                _, max_v, _, max_loc = cv2.minMaxLoc(dens)
                if max_v >= 45.0:
                    cx, cy = float(x1 + max_loc[0]), float(y1 + max_loc[1])
                    cands = [{
                        "x": cx, "y": cy,
                        "left": int(cx - 10), "top": int(cy - 10),
                        "right": int(cx + 10), "bottom": int(cy + 10),
                        "w": 20, "h": 20, "area": int(round(max_v)),
                    }]
            found_gold = bool(cands)
        elif state_mode == "cyan":
            cands = _find((82, 45, 110), (106, 255, 255), min_area)
            if not cands:
                cands = _find(tuple(map(int, hsv_lo)), tuple(map(int, hsv_hi)), min_area)
        else:
            cands = _find(tuple(map(int, hsv_lo)), tuple(map(int, hsv_hi)), min_area)
            if not cands:
                cands = _find((14, 45, 130), (37, 255, 255), max(70, int(min_area) - 15))
                found_gold = bool(cands)
        if not cands:
            return None
        c = cands[0]
        if lock_box is None:
            cx, cy = int(round(c["x"])), int(round(c["y"]))
            lx1, ly1 = max(0, cx - 18), max(0, cy - 18)
            lx2, ly2 = min(self.W, cx + 19), min(self.H, cy + 19)
            patch = rgb[ly1:ly2, lx1:lx2]
            if patch.size:
                phsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
                green_px = int(np.count_nonzero(cv2.inRange(phsv, (42, 80, 130), (80, 255, 255))))
                cyan_px = int(np.count_nonzero(cv2.inRange(phsv, (84, 70, 130), (100, 255, 255))))
                gold_px = int(np.count_nonzero(cv2.inRange(phsv, (14, 60, 130), (38, 255, 255))))
            locked = (green_px >= 25) and (green_px > cyan_px * 1.5)
            holding = found_gold or ((gold_px >= 20) and (gold_px > cyan_px * 1.5))
        return {**c, "green_px": green_px, "cyan_px": cyan_px, "gold_px": gold_px, "locked": bool(locked), "holding": bool(holding)}

    def horizontal_bars(
        self,
        rgb: np.ndarray,
        box,
        *,
        min_w: int = 14,
        max_h: int = 20,
        min_fill: float = 0.65,
        slots: int = 2,
        colors: tuple[tuple[str, tuple[int, int, int], tuple[int, int, int]], ...] = (
            ("amber", (14, 75, 140), (36, 255, 255)),
            ("green", (38, 55, 125), (95, 255, 255)),
        ),
    ) -> list[dict]:
        """General solid horizontal indicator/progress bar detector inside `box`, bucketed by spatial slot."""
        if cv2 is None or np is None:
            return []
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return []
        x1, y1, x2, y2 = clipped
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        raw: list[dict] = []
        for cname, lo, hi in colors:
            mask = cv2.inRange(hsv, lo, hi)
            for b in self._regions(mask, max(24, int(min_w) * 2), x1, y1):
                fill = b["area"] / float(max(1, b["w"] * b["h"]))
                if (
                    b["w"] >= int(min_w)
                    and 3 <= b["h"] <= int(max_h)
                    and b["w"] >= b["h"] * 2.4
                    and fill >= float(min_fill)
                    and b["bottom"] < y2 - 2
                    and b["top"] > y1 + 1
                ):
                    raw.append({**b, "color": cname, "fill": round(fill, 2)})
        if not raw:
            return []
        n_slots = max(1, int(slots))
        xs = [b["x"] for b in raw]
        span = max(xs) - min(xs)
        roi_w = max(1, x2 - x1)
        for b in raw:
            if n_slots > 1 and len(raw) >= 2 and span >= roi_w * 0.18:
                pos_norm = (b["x"] - min(xs)) / max(1.0, span)
                b["slot"] = min(n_slots - 1, max(0, int(round(pos_norm * (n_slots - 1)))))
            else:
                b["slot"] = min(n_slots - 1, max(0, int((b["x"] - x1) * n_slots // roi_w)))
        raw.sort(key=lambda b: (b["slot"], b["x"]))
        return raw

    @staticmethod
    def _regions(mask: np.ndarray, min_area: int, dx: int, dy: int) -> list[dict]:
        n, _, stats, centre = cv2.connectedComponentsWithStats(
            np.asarray(mask).astype(np.uint8, copy=False), connectivity=8
        )
        found = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            left, top, width, height, _ = stats[i].tolist()
            left += dx
            top += dy
            found.append({
                "x": float(centre[i, 0]) + dx,
                "y": float(centre[i, 1]) + dy,
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
                "w": width,
                "h": height,
                "area": area,
            })
        return sorted(found, key=lambda b: -b["area"])

    def template_match(self, rgb: np.ndarray, patch: np.ndarray, *, box=None, threshold: float = 0.72) -> tuple[float, float, float] | None:
        """Return `(cx, cy, score)` of best template match inside `box` (or full screen)."""
        clipped = self._clip_box(rgb, box)
        if clipped is None:
            return None
        left, top, right, bottom = clipped
        region = rgb[top:bottom, left:right]
        ph, pw = patch.shape[:2]
        if region.shape[0] < ph or region.shape[1] < pw:
            return None
        scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < threshold:
            return None
        return float(left + x + pw / 2.0), float(top + y + ph / 2.0), float(best)

    @staticmethod
    def track_points(prev_gray: np.ndarray, cur_gray: np.ndarray, points: list[tuple[float, float]]) -> list[tuple[float, float] | None]:
        """Lucas-Kanade optical flow update for a list of (x, y) points (ideal for multi-object tracking)."""
        if not points:
            return []
        p0 = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, p0, None, winSize=(21, 21), maxLevel=3)
        out: list[tuple[float, float] | None] = []
        for i in range(len(points)):
            if st is not None and st[i][0] == 1:
                out.append((float(p1[i][0][0]), float(p1[i][0][1])))
            else:
                out.append(None)
        return out

    # -- Actuators ---------------------------------------------------------

    def _send(self, op: str, **args) -> None:
        if op in ("move", "down", "up", "key_down", "type", "scroll"):
            args.update(frame=self._seen, observed=self._observed, sent=time.monotonic())
        sys.stdout.write(json.dumps({"op": op, **args}, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def move(self, x: float, y: float, *, force: bool = False) -> None:
        fx, fy = float(x), float(y)
        now = time.monotonic()
        lx, ly, lt = self._last_move
        if not force:
            dt = now - lt
            if dt < 0.018 or (dt < 0.05 and math.hypot(fx - lx, fy - ly) < 2.0):
                return
        self._last_move = (fx, fy, now)
        self._send("move", x=fx, y=fy)

    def down(self, x: float | None = None, y: float | None = None, button: int = 1) -> None:
        if x is not None and y is not None:
            self.move(x, y, force=True)
        self._send("down", button=int(button))

    def up(self, x: float | None = None, y: float | None = None, button: int = 1) -> None:
        if x is not None and y is not None:
            self.move(x, y, force=True)
        self._send("up", button=int(button))

    def click(self, x: float, y: float, seconds: float = 0.018) -> None:
        self.down(x, y)
        time.sleep(max(0.005, min(0.2, seconds)))
        self.up()

    def double_click(self, x: float, y: float) -> None:
        self.click(x, y)
        time.sleep(0.04)
        self.click(x, y)

    def right_click(self, x: float, y: float) -> None:
        self.down(x, y, button=3)
        time.sleep(0.02)
        self.up(button=3)

    def drag(self, points: list[tuple[float, float]], seconds: float = 0.14) -> None:
        if len(points) < 2:
            return
        pts = list(points)
        if len(pts) == 2 and seconds >= 0.04:
            (x0, y0), (x1, y1) = pts[0], pts[1]
            steps = max(2, min(12, int(round(seconds / 0.016))))
            pts = [(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps) for i in range(steps + 1)]
        self.down(*pts[0])
        step_s = max(0.004, seconds / max(1, len(pts) - 1))
        for p in pts[1:]:
            time.sleep(step_s)
            self.move(*p, force=True)
        time.sleep(0.015)
        self.up()

    def scroll(self, x: float, y: float, dy: int) -> None:
        self._send("scroll", x=float(x), y=float(y), dy=int(dy))

    def key_down(self, key: str) -> None:
        k = str(key)
        self._held_keys.add(k)
        self._send("key_down", key=k)

    def key_up(self, key: str) -> None:
        k = str(key)
        self._held_keys.discard(k)
        self._send("key_up", key=k)

    def hold(self, keys: list[str] | str) -> None:
        want = {keys} if isinstance(keys, str) else {str(k) for k in keys if str(k)}
        for k in list(self._held_keys - want):
            self.key_up(k)
        for k in want:
            if k not in self._held_keys:
                self.key_down(k)

    def press(self, key: str, seconds: float = 0.03) -> None:
        self.key_down(key)
        time.sleep(max(0.008, min(0.5, seconds)))
        self.key_up(key)

    def key_tap(self, key: str, hold_s: float = 0.05) -> None:
        self.press(key, seconds=hold_s)

    def type_text(self, text: str) -> None:
        self._send("type", text=str(text))

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, min(5.0, float(seconds))))

    def log(self, *what) -> None:
        self._said += 1
        if self._said < 4000:
            sys.stderr.write(" ".join(map(str, what)).replace("\n", " ")[:300] + "\n")
            sys.stderr.flush()

    def done(self, reason: str = "completed") -> None:
        self.log(f"DONE: {reason}")
        raise SystemExit(0)


class MelodyMatcher:
    """General streaming melody reference acquirer and live exact/transposed matcher."""

    def __init__(
        self,
        io_obj: IO,
        *,
        length: int = 5,
        transpose: bool = False,
        gap_s: float = 1.2,
        cooldown_s: float = 0.9,
    ) -> None:
        self._io = io_obj
        self.length = max(2, int(length))
        self.transpose = bool(transpose)
        self.gap_s = float(gap_s)
        self.cooldown_s = float(cooldown_s)
        self.ref: list[dict] = []
        self.window: list[dict] = []
        self.armed = False
        self.matches = 0
        self._last_t = -1e9
        self._last_fire = -1e9
        self._history: collections.deque[dict] = collections.deque(maxlen=64)

    def reset(
        self,
        *,
        length: int | None = None,
        transpose: bool | None = None,
        lookback_s: float = 3.5,
        now: float | None = None,
    ) -> None:
        if length is not None:
            self.length = max(2, int(length))
        if transpose is not None:
            self.transpose = bool(transpose)
        self.ref = []
        self.window = []
        self.armed = False
        # Recover early notes of the new sample that already played during VLM level-detection latency:
        # combine our clean note history with any brand-new notes from io.recent_notes(lookback_s),
        # keep ONLY the latest burst (after any >gap_s silence) AND ONLY if it is genuinely fresh
        # (wall-clock age <= 1.8s so notes from a previous level 4s ago are NEVER re-seeded!).
        if lookback_s and lookback_s > 0:
            cur_now = time.monotonic() if now is None else float(now)
            raw = self._io.recent_notes(float(lookback_s))
            unseen = [n for n in raw if float(n.get("t", 0.0)) > self._last_t + 1e-6]
            if unseen:
                for n in self._io.melody_notes(unseen):
                    nt = float(n.get("t", 0.0))
                    self._history.append({**n, "_wall": cur_now})
                    self._last_t = max(self._last_t, nt)
            if self._history:
                latest_t = float(self._history[-1].get("t", 0.0))
                cutoff = latest_t - float(lookback_s)
                recent = [n for n in self._history if float(n.get("t", 0.0)) >= cutoff]
                recent.sort(key=lambda n: float(n.get("t", 0.0)))
                burst: list[dict] = []
                for n in recent:
                    t = float(n.get("t", 0.0))
                    if burst and (t - float(burst[-1]["t"])) > self.gap_s:
                        burst = []
                    burst.append(n)
                # Only recover a PARTIAL newly-started burst (1 <= len < length): a full >=length
                # burst in the lookback buffer is almost certainly the previous level's tail phrase!
                if 1 <= len(burst) < self.length and (cur_now - float(burst[-1].get("_wall", cur_now))) <= 1.8:
                    self.ref = burst[: self.length]
                    self._last_t = max(self._last_t, float(burst[-1]["t"]))

    def update(self, events_or_notes: list[dict], *, now: float | None = None) -> bool:
        """Feed live audio events or filtered notes; returns True on the exact tick a match completes."""
        if not events_or_notes:
            return False
        notes = (
            self._io.melody_notes(events_or_notes)
            if isinstance(events_or_notes[0], dict) and "kind" in events_or_notes[0]
            else list(events_or_notes)
        )
        if not notes:
            return False
        notes.sort(key=lambda n: float(n.get("t", 0.0)))
        cur_now = time.monotonic() if now is None else float(now)
        matched = False
        for n in notes:
            t = float(n.get("t", 0.0))
            if t <= self._last_t + 1e-6:
                continue
            gap = t - self._last_t if self._last_t > -1e8 else 0.0
            self._last_t = t
            self._history.append({**n, "_wall": cur_now})
            if not self.armed:
                if gap > self.gap_s and 0 < len(self.ref) < self.length:
                    self.ref = []
                self.ref.append(n)
                if len(self.ref) >= self.length:
                    self.ref = self.ref[: self.length]
                    self.armed = True
                    self.window = []
                continue
            self.window.append(n)
            if len(self.window) > self.length:
                self.window = self.window[-self.length :]
            if (
                len(self.window) == self.length
                and (cur_now - self._last_fire) >= self.cooldown_s
                and self._io.match_melody(self.window, self.ref, transpose=self.transpose)
            ):
                self._last_fire = cur_now
                self.matches += 1
                self.window = []
                matched = True
        return matched


def _apply_seccomp() -> None:
    try:
        import pyseccomp as seccomp  # type: ignore

        guard = seccomp.SyscallFilter(defaction=seccomp.ALLOW)
        for sc in (
            "socket", "socketpair", "connect", "clone", "clone3", "fork",
            "vfork", "execve", "execveat", "io_uring_setup",
        ):
            try:
                guard.add_rule(seccomp.ERRNO(1), sc)
            except Exception:
                pass
        guard.load()
    except ImportError:
        pass


def main() -> int:
    frames_path = sys.argv[1]
    code_path = sys.argv[2]
    live_audio = "--live-audio" in sys.argv
    restrict = "--restrict" in sys.argv
    audio_path = None
    agent_names: tuple[str, ...] = ()
    for i, arg in enumerate(sys.argv):
        if arg == "--audio-feed" and i + 1 < len(sys.argv):
            audio_path = sys.argv[i + 1]
        elif arg == "--agent-names" and i + 1 < len(sys.argv):
            agent_names = tuple(x.strip().lower() for x in sys.argv[i + 1].split(",") if x.strip())

    source = open(code_path, encoding="utf-8").read()
    validate_controller_ast(source)

    io = IO(SharedFrameReader(frames_path), live_audio=live_audio, audio_path=audio_path, agent_names=agent_names)
    # Start stdin IPC reader thread BEFORE seccomp restricts thread creation on Linux.
    io._ensure_vlm_reader()
    if restrict:
        _apply_seccomp()

    import functools
    import itertools
    import statistics
    import types

    try:
        import resource
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except Exception:
        pass

    _BLOCKED_ATTRS = frozenset({
        "codecs", "builtins", "sys", "os", "modules", "popen", "system", "open",
        "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt",
        "genfromtxt", "fromfile", "tofile", "memmap", "ctypeslib",
        "imread", "imwrite", "imreadmulti", "imwritemulti", "VideoCapture",
        "VideoWriter", "FileStorage",
    })

    class _SafeModuleProxy:
        def __init__(self, mod, name: str):
            self._mod = mod
            self._name = name

        def __getattr__(self, attr: str):
            if (attr.startswith("__") and attr.endswith("__")) or attr in _BLOCKED_ATTRS:
                raise AttributeError(f"{self._name} forbids attribute {attr!r}")
            return getattr(self._mod, attr)

    def _ns(mod, names):
        return types.SimpleNamespace(**{k: getattr(mod, k) for k in names if hasattr(mod, k)})

    safe_math = _ns(math, [k for k in dir(math) if not k.startswith("_")])
    safe_time = _ns(time, ("monotonic", "perf_counter", "time", "sleep"))
    safe_collections = _ns(collections, ("deque", "Counter", "defaultdict", "OrderedDict", "namedtuple", "ChainMap"))
    safe_heapq = _ns(heapq, ("heappush", "heappop", "heappushpop", "heapify", "heapreplace", "merge", "nlargest", "nsmallest"))
    safe_itertools = _ns(itertools, [k for k in dir(itertools) if not k.startswith("_")])
    safe_functools = _ns(functools, ("lru_cache", "cache", "reduce", "partial", "cmp_to_key"))
    safe_json = _ns(json, ("loads", "dumps"))
    safe_statistics = _ns(statistics, ("mean", "fmean", "median", "median_low", "median_high", "mode", "multimode", "pstdev", "pvariance", "stdev", "variance", "quantiles"))
    safe_np = _SafeModuleProxy(np, "numpy") if np is not None else None
    safe_cv2 = _SafeModuleProxy(cv2, "cv2") if cv2 is not None else None

    allowed_mods = {
        "math": safe_math,
        "time": safe_time,
        "collections": safe_collections,
        "heapq": safe_heapq,
        "itertools": safe_itertools,
        "functools": safe_functools,
        "json": safe_json,
        "statistics": safe_statistics,
        **({"numpy": safe_np, "np": safe_np} if safe_np is not None else {}),
        **({"cv2": safe_cv2} if safe_cv2 is not None else {}),
    }

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root not in allowed_mods:
            raise ImportError(f"controller forbids import {name!r}")
        return allowed_mods[root]

    safe_builtins = {
        k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in (
            "abs", "all", "any", "bin", "bool", "bytearray", "bytes", "callable", "chr",
            "classmethod", "complex", "dict", "divmod", "enumerate", "filter", "float",
            "format", "frozenset", "getattr", "hasattr", "hash", "hex", "id", "int",
            "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min",
            "next", "object", "oct", "ord", "pow", "property", "range", "repr",
            "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod",
            "str", "sum", "super", "tuple", "type", "zip",
            "AssertionError", "AttributeError", "Exception", "IndexError", "KeyError",
            "LookupError", "OverflowError", "RuntimeError", "StopIteration",
            "SystemExit", "TypeError", "ValueError", "ZeroDivisionError", "print",
        )
    }
    safe_builtins["print"] = io.log
    safe_builtins["__import__"] = _safe_import
    space = {
        "__builtins__": safe_builtins,
        "__name__": "controller",
        "np": safe_np,
        "cv2": safe_cv2,
        "math": safe_math,
        "time": safe_time,
        "collections": safe_collections,
        "heapq": safe_heapq,
        "itertools": safe_itertools,
        "functools": safe_functools,
        "json": safe_json,
        "statistics": safe_statistics,
    }
    try:
        exec(compile(source, "<controller>", "exec"), space, space)
        fn = space.get("control")
        if not callable(fn):
            raise RuntimeError("controller missing callable `control(io)`")
        fn(io)
    except SystemExit:
        pass
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        io.hold([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
