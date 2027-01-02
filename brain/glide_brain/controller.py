"""Parent supervisor for sandboxed 30-60 Hz `VisionController` policies.

Bridges `controller_worker.py` with Glide's `Hands` (both `LinuxHands` and macOS
`Hands`) so a model-generated reactive policy can run at 30-60 FPS while:
- Enforcing `off_limits` regions (e.g., Give Up / Reset / destructive controls),
- Dropping stale actions across sudden scene cuts (`same_scene` check),
- Automatically releasing every held key and mouse button on stop/crash/timeout,
- Reporting compact live telemetry (FPS, action count, logs, errors) to `Precise`.
"""

from __future__ import annotations

import asyncio
import collections
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .code_brain import macos_sandbox_cmd
from .controller_worker import validate_controller_ast
from .ring import SharedFrameReader, SharedFrameWriter
from .text_utils import (
    DISALLOWED_HOLD_KEYS,
    clear_scoped_target,
    has_ambiguous_scope_guard,
    is_paste_hold,
    is_quit_hold,
    parse_strict_int,
    record_scoped_target,
    resolve_scoped_target,
    text_triggers_paste_with_held,
    text_triggers_quit_with_held,
)

WORKER = Path(__file__).with_name("controller_worker.py")
STALE_S = 0.6


class VisionController:
    """Runs one sandboxed `def control(io):` reactive policy with safe supervision."""

    def __init__(
        self,
        front: Any,
        code: str,
        goal: str,
        *,
        shared_frames_path: str | None = None,
        audio_feed_path: str | None = None,
        agent_names: tuple[str, ...] = (),
        task_context: str = "",
        lease: tuple[str, int] | None = None,
        user_uid: int | None = None,
        start_armed: bool = True,
        log=print,
    ) -> None:
        validate_controller_ast(code)
        self.front = front
        self.hands = front.hands
        self.code = code
        self.do = goal[:400]
        self.log = log
        self.user_uid = user_uid
        self.audio_feed_path = audio_feed_path
        self.agent_names = tuple(str(n).strip().lower() for n in agent_names if str(n).strip())
        self.task_context = task_context or goal[:500]
        self._lease = lease
        self._owns_frames = shared_frames_path is None
        self._tmpdir = tempfile.TemporaryDirectory(prefix="glide-ctrl-")
        self.code_path = Path(self._tmpdir.name) / "ctrl.py"
        self.frames_path = shared_frames_path or str(Path(self._tmpdir.name) / "frames.bin")
        self._local_writer: SharedFrameWriter | None = None
        self._screen_reader: SharedFrameReader | None = None
        self._pump_task: asyncio.Task | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.logs: collections.deque[str] = collections.deque(maxlen=40)
        self._recent_acts: collections.deque[tuple[float, str]] = collections.deque(maxlen=200)
        self.acts = 0
        self.last_act_t = 0.0
        self.looks = 0
        self.gone = 0
        self.stuck = 0
        self.last_seen = None
        self.started_at = 0.0
        self.exit_code: int | None = None
        self.backend_refused: bool = False
        self.backend_error: str = ""
        self.held_keys: set[str] = set()
        self.mouse_down = False
        self._right_down = False
        self._down_frame: int = 0
        self._down_t: float = 0.0
        self._down_observed: float = 0.0
        self._pt_per_px: float = 1.0
        self._pt_per_px_y: float = 1.0
        self._origin_x: float = 0.0
        self._origin_y: float = 0.0
        self._transform: tuple[float, float, float, float] | None = None
        self._frame_transforms: collections.OrderedDict[int, tuple[float, float, float, float]] = collections.OrderedDict()
        self._cursor_xy: tuple[float, float] = (0.0, 0.0)
        self._mac_drag_pts: list[list[float]] = []
        self.off_limits: dict[tuple, list[float]] = {}
        self.kept_off: collections.Counter = collections.Counter()
        self.act: dict[str, Any] = {"type": "controller", "do": self.do}
        self._stop = asyncio.Event()
        self._armed = asyncio.Event()
        if start_armed:
            self._armed.set()
        self._vlm_sem = asyncio.Semaphore(6)
        self._vlm_tasks: set[asyncio.Task] = set()
        self._audio_prewarm_task: asyncio.Task | None = None
        self._stdin_lock = asyncio.Lock()

    def set_off_limits(self, off_limits: dict[tuple, list[float]]) -> None:
        self.off_limits = dict(off_limits)

    def same(self, act: dict) -> bool:
        return act.get("type") in ("controller", "keep") and not act.get("code")

    def relocate(self, obs: dict) -> None:
        return None

    def _is_off_limits(self, x: float, y: float) -> str | None:
        for (_, name, _), (cx, cy, w, h) in self.off_limits.items():
            if abs(x - cx) <= w / 2 + 4 and abs(y - cy) <= h / 2 + 4:
                return str(name)
        return None

    def stop(self) -> None:
        """Immediately halt the controller subprocess and frame pump (<1 ms, synchronous)."""
        self._stop.set()
        if self._pump_task and not self._pump_task.done():
            self._pump_task.cancel()
        if self._audio_prewarm_task and not self._audio_prewarm_task.done():
            self._audio_prewarm_task.cancel()
        for t in list(self._vlm_tasks):
            if not t.done():
                t.cancel()
        if self.process and self.process.returncode is None:
            try:
                self.process.terminate()
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass

    @staticmethod
    def _fresh_ts(ts: Any, now: float, max_age: float, max_future: float = 1.0) -> bool:
        """Fail-closed timestamp validator rejecting missing, non-finite (NaN/inf), non-positive, stale, or future values."""
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            return False
        v = float(ts)
        if not math.isfinite(v) or v <= 0.0:
            return False
        age = now - v
        return -max_future <= age <= max_age

    def _to_screen(self, x: float, y: float, frame_seq: int | None = None) -> tuple[float, float] | None:
        """Map controller frame pixels into global screen points using the observed frame's bound transform.

        Fails closed (returns None) when a macOS frame-pump frame_seq has been evicted from
        `_frame_transforms` so an action targeting an old display can NEVER fall back to a new display.
        """
        if isinstance(frame_seq, int) and frame_seq > 0:
            tf = self._frame_transforms.get(frame_seq)
            if tf is None and self._frame_transforms:
                return None
        else:
            tf = None
        if tf is None:
            tf = self._transform
        if tf is not None:
            ox, oy, sx, sy = tf
            return (ox + float(x) * sx, oy + float(y) * sy)
        return (self._origin_x + float(x) * self._pt_per_px, self._origin_y + float(y) * self._pt_per_px)

    def arm(self) -> None:
        """Allow worker actuation once pre-launch validation and start_click succeed."""
        self._armed.set()

    def _can_act(self) -> bool:
        if self._stop.is_set():
            return False
        if getattr(self.front, "_audio_stopped", False) and not getattr(self.front, "continuous", False):
            return False
        arbiter = getattr(self.front, "arbiter", None)
        if self._lease is not None and arbiter is not None and not arbiter.valid(*self._lease):
            return False
        return True

    def _actuation_allowed(self) -> bool:
        return self._armed.is_set() and self._can_act()

    def _set_transform_from_shot(
        self, shot: dict, src_w: int, src_h: int, dst_w: int, dst_h: int, *, frame_seq: int | None = None
    ) -> None:
        """Atomically compute `(origin_x, origin_y, sx, sy)` and bind it to `frame_seq`."""
        ox = float(shot.get("origin_x") if shot.get("origin_x") is not None else self._origin_x)
        oy = float(shot.get("origin_y") if shot.get("origin_y") is not None else self._origin_y)
        base_k = float(shot.get("pt_per_px") or self._pt_per_px or 1.0)
        disp_w = float(shot.get("display_w") or (src_w * base_k))
        disp_h = float(shot.get("display_h") or (src_h * base_k))
        sx = disp_w / float(max(1, dst_w))
        sy = disp_h / float(max(1, dst_h))
        tf = (ox, oy, sx, sy)
        self._origin_x, self._origin_y = ox, oy
        self._pt_per_px, self._pt_per_px_y = sx, sy
        self._transform = tf
        if isinstance(frame_seq, int) and frame_seq > 0:
            self._frame_transforms[frame_seq] = tf
            while len(self._frame_transforms) > 64:
                self._frame_transforms.popitem(last=False)

    async def _ensure_frame_stream(self) -> None:
        if not self._owns_frames and Path(self.frames_path).is_file():
            self._screen_reader = SharedFrameReader(self.frames_path)
            return
        # Fallback frame pump for backends without a native 60 FPS SharedFrameWriter (e.g., macOS HTTP Hands).
        import base64
        import cv2
        import numpy as np

        shot = await self.hands.call("/screenshot", {"max_width": 1280, "quality": 0.7})
        raw = base64.b64decode(shot["image"])
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("initial screenshot decode failed")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._local_writer = SharedFrameWriter(self.frames_path, w, h)
        seq0 = self._local_writer.write(rgb, time.time())
        self._set_transform_from_shot(shot, w, h, w, h, frame_seq=seq0)
        self._screen_reader = SharedFrameReader(self.frames_path)

        async def pump() -> None:
            while not self._stop.is_set():
                t0 = time.monotonic()
                try:
                    s = await self.hands.call("/screenshot", {"max_width": w, "quality": 0.6})
                    if s.get("image"):
                        arr = cv2.imdecode(np.frombuffer(base64.b64decode(s["image"]), np.uint8), cv2.IMREAD_COLOR)
                        if arr is not None and arr.size > 0:
                            src_h, src_w = arr.shape[:2]
                            out_arr = cv2.resize(arr, (w, h)) if (src_w != w or src_h != h) else arr
                            # Bind transform BEFORE publishing seq so worker NEVER sees a frame without its transform!
                            next_seq = self._local_writer.seq + 1
                            self._set_transform_from_shot(s, src_w, src_h, w, h, frame_seq=next_seq)
                            self._local_writer.write(cv2.cvtColor(out_arr, cv2.COLOR_BGR2RGB), time.time())
                except Exception:
                    pass
                # Adaptive ~30+ FPS pacing instead of unconditional 50 ms post-capture sleep.
                rem = 0.030 - (time.monotonic() - t0)
                await asyncio.sleep(max(0.004, rem))

        self._pump_task = asyncio.create_task(pump())

    async def run(self) -> None:
        self.started_at = time.perf_counter()
        self.last_act_t = self.started_at
        self.code_path.write_text(self.code, encoding="utf-8")
        self.code_path.chmod(0o644)
        await self._ensure_frame_stream()

        cmd = [sys.executable, "-I", str(WORKER), self.frames_path, str(self.code_path), "--restrict"]
        if self.audio_feed_path:
            cmd.extend(["--live-audio", "--audio-feed", self.audio_feed_path])
        if self.agent_names:
            cmd.extend(["--agent-names", ",".join(self.agent_names)])

        allow_files = [self.frames_path, str(self.code_path)]
        if self.audio_feed_path:
            allow_files.append(self.audio_feed_path)
        cmd = macos_sandbox_cmd(
            cmd,
            allow_read_files=allow_files,
            allow_read_dirs=[str(WORKER.parent)],
        )

        kwargs: dict[str, Any] = {}
        if self.user_uid is not None:
            kwargs.update(user=self.user_uid, group=self.user_uid, extra_groups=[])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=4 * 1024 * 1024,
            env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            **kwargs,
        )
        # Re-check stop/lease immediately after spawn so takeover during subprocess startup
        # never leaves an orphaned worker running!
        if self._stop.is_set() or not self._can_act():
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            await self._cleanup()
            return
        self.process = proc
        t_out = asyncio.create_task(self._read_stdout())
        t_err = asyncio.create_task(self._read_stderr())
        if self.audio_feed_path and getattr(self.front, "semantic_gate", None) is not None:
            self._audio_prewarm_task = asyncio.create_task(self._prewarm_audio_feed())
        try:
            self.exit_code = await self.process.wait()
            await asyncio.gather(t_out, t_err, return_exceptions=True)
            if self.exit_code != 0:
                self.stuck = 3
            if self.mouse_down:
                self.backend_refused = True
                self.backend_error = "truncated mouse sequence without matching up"
                self.logs.append(self.backend_error)
                x11_rel = getattr(self.hands, "input", None)
                if x11_rel is not None:
                    try:
                        x11_rel.button(False, 1)
                    except Exception:
                        pass
                self.mouse_down = False
                self._mac_drag_pts = []
        except asyncio.CancelledError:
            await self._shutdown()
            raise
        finally:
            t_out.cancel()
            t_err.cancel()
            if self._audio_prewarm_task:
                self._audio_prewarm_task.cancel()
            await asyncio.shield(self._cleanup())

    async def _prewarm_audio_feed(self) -> None:
        """Tail `audio_feed_path` and pre-classify new speech into SemanticGate's cache."""
        from .audio_dsp import AudioFeedReader

        gate = getattr(self.front, "semantic_gate", None)
        if not self.audio_feed_path or gate is None:
            return
        reader = AudioFeedReader(self.audio_feed_path)
        reader.sync()
        reader.read()  # advance to live tail
        while not self._stop.is_set():
            try:
                reader.sync()
                events = reader.read()
                for ev in events:
                    if ev.get("kind") != "speech":
                        continue
                    text = str(ev.get("text") or "").strip()
                    if not text:
                        continue
                    kwargs: dict[str, Any] = {
                        "active_task": self.task_context,
                        "last_spoken": getattr(self.front, "last_said", ""),
                    }
                    if self.agent_names:
                        kwargs["agent_names"] = self.agent_names
                    t = asyncio.create_task(gate.classify_turn(text, **kwargs))
                    self._vlm_tasks.add(t)
                    t.add_done_callback(self._vlm_tasks.discard)
            except Exception as exc:
                self.logs.append(f"audio prewarm err: {str(exc)[:80]}")
            await asyncio.sleep(0.05)

    async def _read_stderr(self) -> None:
        assert self.process and self.process.stderr
        async for raw in self.process.stderr:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                self.logs.append(line[:240])
                self.log(f"controller log: {line[:180]}")

    async def _read_stdout(self) -> None:
        assert self.process and self.process.stdout
        x11_in = getattr(self.hands, "input", None)
        obs_c0 = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
        start_has_pid = "pid" in obs_c0
        start_ctrl_pid = int(obs_c0.get("pid") or 0) if start_has_pid else (0 if "app" in obs_c0 else int(getattr(self.front, "work_pid", 0) or 0))
        start_ctrl_app = str(obs_c0.get("app") or "").strip().lower()
        self._down_pid = 0
        self._right_down = False
        self.dispatched_pids: set[int] = set()
        valid_worker_ops = frozenset({
            "move", "down", "up", "key_down", "key_up", "type", "scroll", "vlm_ask", "speech_classify",
        })

        def _live_ctrl_pid() -> int:
            o_cur = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
            if "pid" in o_cur:
                return int(o_cur.get("pid") or 0)
            if "app" in o_cur:
                return 0
            return int(getattr(self.front, "work_pid", 0) or 0)

        def _live_ctrl_app() -> str:
            o_cur = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
            return str(o_cur.get("app") or "").strip().lower()

        def _check_ctrl_pid_ok() -> bool:
            cur_p = _live_ctrl_pid()
            cur_a = _live_ctrl_app()
            pid_mismatch = (
                (
                    start_ctrl_pid > 0
                    and (
                        (cur_p > 0 and cur_p != start_ctrl_pid)
                        or (cur_p == 0 and (not start_ctrl_app or cur_a != start_ctrl_app))
                    )
                )
                or (
                    start_ctrl_pid == 0
                    and cur_p > 0
                    and (start_has_pid or bool(start_ctrl_app))
                )
            )
            app_mismatch = bool(start_ctrl_app) and bool(cur_a) and cur_a != start_ctrl_app
            if start_ctrl_pid == 0 and start_ctrl_app and cur_a != start_ctrl_app:
                app_mismatch = True
            if pid_mismatch or app_mismatch:
                self.backend_refused = True
                if pid_mismatch:
                    self.backend_error = f"refused: frontmost pid changed ({start_ctrl_pid} -> {cur_p})"
                else:
                    self.backend_error = f"refused: frontmost app changed ({start_ctrl_app!r} -> {cur_a!r})"
                self.logs.append(self.backend_error)
                if x11_in is not None and self.mouse_down:
                    try:
                        x11_in.button(False, 1)
                    except Exception:
                        pass
                    self.mouse_down = False
                return False
            return True

        def _check_act_ok(res_a: Any, disp_pid: int = 0) -> bool:
            if isinstance(res_a, dict) and (res_a.get("ok") is False or res_a.get("error")):
                self.backend_refused = True
                self.backend_error = str(res_a.get("error") or "backend action refused")[:160]
                self.logs.append(f"backend refused: {self.backend_error}")
                return False
            rec_pid = disp_pid if disp_pid > 0 else _live_ctrl_pid()
            if rec_pid > 0:
                self.dispatched_pids.add(rec_pid)
            return True

        try:
            async for raw in self.process.stdout:
                try:
                    cmd = json.loads(raw)
                except ValueError:
                    if raw.strip():
                        self.backend_refused = True
                        self.backend_error = "malformed worker command JSON"
                        self.logs.append(self.backend_error)
                    continue
                if not isinstance(cmd, dict):
                    self.backend_refused = True
                    self.backend_error = "non-object worker command JSON"
                    self.logs.append(self.backend_error)
                    continue
                op = cmd.get("op")
                if not isinstance(op, str) or op not in valid_worker_ops:
                    self.backend_refused = True
                    self.backend_error = f"invalid worker op: {op!r}"
                    self.logs.append(self.backend_error)
                    continue
                frame = cmd.get("frame")
                sent = cmd.get("sent")
                observed = cmd.get("observed")
                # Respect parent speech gate, stop state, and arbiter lease FIRST (before freshness check)
                # so an action held behind the speech gate is re-validated against the live scene afterward!
                if op in ("move", "down", "up", "key_down", "key_up", "type", "scroll"):
                    gate = getattr(self.front, "_audio_gate", None)
                    while gate is not None and not gate.is_set():
                        await gate.wait()
                    if not self._actuation_allowed():
                        if op == "up" and self.mouse_down:
                            self.mouse_down = False
                            self._mac_drag_pts = []
                        continue
                # Drop actions that sat stale in the pipe (or behind the speech gate), or clicks/keypresses
                # after an abrupt scene cut (never drop mid-drag moves or release of an already-held X11 button).
                if self._screen_reader and op in ("move", "down", "key_down", "scroll", "type"):
                    now_m_chk = time.monotonic()
                    max_age = 1.5 if (op == "move" and self.mouse_down) else STALE_S
                    if not self._fresh_ts(sent, now_m_chk, max_age):
                        self.gone += 1
                        continue
                    if not self._fresh_ts(observed, now_m_chk, max_age + 0.35):
                        self.gone += 1
                        continue
                    if (op == "down" and not self.mouse_down) or op in ("key_down", "type"):
                        if not isinstance(frame, int) or frame <= 0 or not self._screen_reader.same_scene(frame):
                            self.gone += 1
                            continue
                try:
                    if op == "move":
                        x, y = float(cmd["x"]), float(cmd["y"])
                        if x11_in is not None:
                            if not _check_ctrl_pid_ok():
                                continue
                            pre_mv_pid = _live_ctrl_pid()
                            x11_in.move(x, y)
                            if pre_mv_pid > 0:
                                self.dispatched_pids.add(pre_mv_pid)
                        else:
                            mapped = self._to_screen(x, y, frame_seq=frame if isinstance(frame, int) else None)
                            if mapped is None:
                                self.gone += 1
                                continue
                            px, py = mapped
                            self._cursor_xy = (px, py)
                            if self.mouse_down:
                                self._mac_drag_pts.append([px, py])
                            else:
                                if not self._actuation_allowed():
                                    continue
                                if not _check_ctrl_pid_ok():
                                    continue
                                c_pid_mv = _live_ctrl_pid()
                                hov_op: dict[str, Any] = {"op": "hover", "x": px, "y": py, "quick": True}
                                if (start_ctrl_pid or c_pid_mv) > 0:
                                    hov_op["expect_pid"] = start_ctrl_pid or c_pid_mv
                                if not _check_act_ok(await self.hands.act(hov_op), c_pid_mv):
                                    continue
                        self.acts += 1
                        now_m = time.perf_counter()
                        self.last_act_t = now_m
                        self.front.t_last_act = now_m
                        if not self._recent_acts or (now_m - self._recent_acts[-1][0]) >= 0.4:
                            self._recent_acts.append((now_m, "move"))
                    elif op == "down":
                        btn = int(cmd.get("button", 1))
                        if x11_in is not None:
                            if not _check_ctrl_pid_ok():
                                continue
                            cx, cy = x11_in.cursor
                            if hit := self._is_off_limits(cx, cy):
                                self.kept_off[hit] += 1
                                continue
                            pre_dn_pid = _live_ctrl_pid()
                            x11_in.button(True, btn)
                            if pre_dn_pid > 0:
                                self.dispatched_pids.add(pre_dn_pid)
                            if btn == 1:
                                self.mouse_down = True
                            elif btn == 3:
                                self._right_down = True
                        else:
                            if cmd.get("x") is not None and cmd.get("y") is not None:
                                mapped = self._to_screen(
                                    float(cmd["x"]), float(cmd["y"]),
                                    frame_seq=frame if isinstance(frame, int) else None,
                                )
                                if mapped is None:
                                    self.gone += 1
                                    continue
                                self._cursor_xy = mapped
                            cx, cy = self._cursor_xy
                            if hit := self._is_off_limits(cx, cy):
                                self.kept_off[hit] += 1
                                continue
                            if not _check_ctrl_pid_ok():
                                continue
                            if btn == 3:
                                if not self._actuation_allowed():
                                    continue
                                c_pid_rt = _live_ctrl_pid()
                                rt_op: dict[str, Any] = {"op": "right", "x": cx, "y": cy, "quick": True}
                                if (start_ctrl_pid or c_pid_rt) > 0:
                                    rt_op["expect_pid"] = start_ctrl_pid or c_pid_rt
                                if not _check_act_ok(await self.hands.act(rt_op), c_pid_rt):
                                    continue
                                self._right_down = True
                            else:
                                self._down_pid = start_ctrl_pid or _live_ctrl_pid()
                                self.mouse_down = True
                                self._down_frame = int(frame) if isinstance(frame, int) else 0
                                self._down_t = float(sent) if isinstance(sent, (int, float)) and math.isfinite(float(sent)) and float(sent) > 0.0 else 0.0
                                self._down_observed = float(observed) if isinstance(observed, (int, float)) and math.isfinite(float(observed)) and float(observed) > 0.0 else 0.0
                                self._mac_drag_pts = [[cx, cy]]
                        self.acts += 1
                        self.last_act_t = time.perf_counter()
                        self._recent_acts.append((self.last_act_t, "click"))
                        self.front.t_last_act = self.last_act_t
                    elif op == "up":
                        btn = int(cmd.get("button", 1))
                        if x11_in is not None:
                            if btn == 1 and not self.mouse_down:
                                self.backend_refused = True
                                self.backend_error = "malformed worker up op without active mouse down"
                                self.logs.append(self.backend_error)
                                continue
                            if btn == 3 and not self._right_down:
                                self.backend_refused = True
                                self.backend_error = "malformed worker right-up op without active right down"
                                self.logs.append(self.backend_error)
                                continue
                            if btn not in (1, 3):
                                self.backend_refused = True
                                self.backend_error = f"invalid mouse button in up op: {btn}"
                                self.logs.append(self.backend_error)
                                continue
                            x11_in.button(False, btn)
                            if btn == 1:
                                self.mouse_down = False
                            elif btn == 3:
                                self._right_down = False
                        else:
                            if btn == 1 and not self.mouse_down:
                                self.backend_refused = True
                                self.backend_error = "malformed worker up op without active mouse down"
                                self.logs.append(self.backend_error)
                                continue
                            if btn == 3:
                                if self._right_down:
                                    self._right_down = False
                                else:
                                    self.backend_refused = True
                                    self.backend_error = "malformed worker right-up op without active right down"
                                    self.logs.append(self.backend_error)
                                continue
                            if btn != 1:
                                self.backend_refused = True
                                self.backend_error = f"invalid mouse button in up op: {btn}"
                                self.logs.append(self.backend_error)
                                continue
                            if btn == 1 and self.mouse_down:
                                self.mouse_down = False
                                if cmd.get("x") is not None and cmd.get("y") is not None:
                                    up_seq = frame if isinstance(frame, int) and frame > 0 else self._down_frame
                                    mapped = self._to_screen(float(cmd["x"]), float(cmd["y"]), frame_seq=up_seq)
                                    if mapped is None:
                                        self._mac_drag_pts = []
                                        self.gone += 1
                                        continue
                                    px, py = mapped
                                    self._cursor_xy = (px, py)
                                    self._mac_drag_pts.append([px, py])
                                pts = self._mac_drag_pts
                                self._mac_drag_pts = []
                                is_drag = len(pts) >= 2 and (abs(pts[-1][0] - pts[0][0]) + abs(pts[-1][1] - pts[0][1])) >= 4.0
                                # On macOS the physical click or drag fires on `up`: fail closed if either
                                # `down` OR `up` timestamps (finite, positive, non-future, fresh) or scene are invalid!
                                if self._screen_reader is not None:
                                    now_up = time.monotonic()
                                    age_lim = 1.5 if is_drag else STALE_S
                                    if (
                                        not self._fresh_ts(sent, now_up, age_lim)
                                        or not self._fresh_ts(observed, now_up, age_lim + 0.35)
                                        or not self._fresh_ts(self._down_t, now_up, age_lim)
                                        or not self._fresh_ts(self._down_observed, now_up, age_lim + 0.35)
                                    ):
                                        self.gone += 1
                                        continue
                                    if self._down_frame <= 0 or not self._screen_reader.same_scene(self._down_frame):
                                        self.gone += 1
                                        continue
                                if not self._actuation_allowed():
                                    continue
                                if not _check_ctrl_pid_ok():
                                    continue
                                c_pid_up = _live_ctrl_pid()
                                exp_pid_up = self._down_pid or start_ctrl_pid or c_pid_up
                                if exp_pid_up > 0 and c_pid_up > 0 and c_pid_up != exp_pid_up:
                                    self.backend_refused = True
                                    self.backend_error = f"refused: frontmost pid changed ({exp_pid_up} -> {c_pid_up})"
                                    continue
                                if is_drag:
                                    dg_op: dict[str, Any] = {"op": "drag", "path": pts}
                                    if exp_pid_up > 0:
                                        dg_op["expect_pid"] = exp_pid_up
                                    _check_act_ok(await self.hands.act(dg_op), c_pid_up)
                                else:
                                    cx, cy = self._cursor_xy
                                    if hit := self._is_off_limits(cx, cy):
                                        self.kept_off[hit] += 1
                                        continue
                                    ck_op: dict[str, Any] = {"op": "click", "x": cx, "y": cy, "quick": True}
                                    if exp_pid_up > 0:
                                        ck_op["expect_pid"] = exp_pid_up
                                    _check_act_ok(await self.hands.act(ck_op), c_pid_up)
                    elif op == "key_down":
                        k = str(cmd["key"])
                        if not _check_ctrl_pid_ok():
                            continue
                        x11_held = set(getattr(x11_in, "held_keys", ()) or ()) if x11_in is not None else set()
                        all_held_kd = (
                            self.held_keys
                            | set(getattr(self.front, "_held_keys", ()) or ())
                            | set(getattr(self.front, "_s1_held_keys", ()) or ())
                            | x11_held
                        )
                        is_disallowed_kd = (
                            k.strip().lower() in DISALLOWED_HOLD_KEYS
                            or (x11_in is not None and hasattr(x11_in, "_is_disallowed_hold_key") and x11_in._is_disallowed_hold_key(k))
                            or (x11_in is not None and hasattr(x11_in, "_is_quit_keycode_with_held") and x11_in._is_quit_keycode_with_held(k, all_held_kd))
                            or is_quit_hold([k], all_held_kd, linux_quit=(x11_in is not None))
                        )
                        if is_disallowed_kd:
                            self.backend_refused = True
                            self.backend_error = f"disallowed hold key {k!r}"
                            self.log(f"controller: refused disallowed hold key {k!r}")
                            continue
                        prev_ctrl_held = set(all_held_kd)
                        # Snapshot frontmost PID/app BEFORE awaiting hands.act so an observation change
                        # during acknowledgement attaches paste protection to the dispatched PID!
                        # Respect explicit `pid=0` OR PID-less `"app"` observation (never inherit a
                        # previous app's stale `work_pid` when `obs` names another app without `pid`!).
                        c_obs = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
                        if "pid" in c_obs:
                            c_pid = int(c_obs.get("pid") or 0)
                        elif "app" in c_obs:
                            c_pid = 0
                        else:
                            c_pid = int(getattr(self.front, "work_pid", 0) or 0)
                        c_app = str(c_obs.get("app") or "").strip().lower()
                        if x11_in is not None:
                            try:
                                x11_in.key_down(k)
                            except Exception as exc_xkd:
                                self.backend_refused = True
                                self.backend_error = f"disallowed hold key {k!r}: {exc_xkd}"
                                self.log(f"controller: x11 key_down rejected {k!r}: {exc_xkd}")
                                continue
                            self.held_keys.add(k)
                            if c_pid > 0:
                                self.dispatched_pids.add(c_pid)
                            ok_kd = True
                            uncertain_kd = False
                        else:
                            if not self._actuation_allowed():
                                continue
                            cand_held = sorted(self.held_keys | {k})
                            hold_op_kd: dict[str, Any] = {"op": "hold", "keys": cand_held}
                            if (start_ctrl_pid or c_pid) > 0:
                                hold_op_kd["expect_pid"] = start_ctrl_pid or c_pid
                            try:
                                res_h = await self.hands.act(hold_op_kd)
                            except Exception as exc_h:
                                res_h = {"ok": False, "error": f"{type(exc_h).__name__}: {exc_h}", "uncertain_execution": True}
                            uncertain_kd = isinstance(res_h, dict) and bool(res_h.get("uncertain_execution"))
                            ok_kd = _check_act_ok(res_h, c_pid)
                            if ok_kd or uncertain_kd:
                                self.held_keys.add(k)
                        if (ok_kd or uncertain_kd):
                            if hasattr(self.front, "_held_gen"):
                                self.front._held_gen = int(getattr(self.front, "_held_gen", 0)) + 1
                            if hasattr(self.front, "_s1_hold_gen"):
                                self.front._s1_hold_gen = int(getattr(self.front, "_s1_hold_gen", 0)) + 1
                            if (
                            is_paste_hold([k], prev_ctrl_held)
                            or is_paste_hold(sorted(self.held_keys | x11_held), prev_ctrl_held)
                            or (x11_in is not None and hasattr(x11_in, "_is_paste_keycode_with_held") and x11_in._is_paste_keycode_with_held(k, prev_ctrl_held))
                        ):
                                if hasattr(self.front, "_s1_mark_paste_unverified"):
                                    self.front._s1_mark_paste_unverified((c_pid, c_app))
                                if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                                    self.front._unverified_paste_by_pid = {}
                                if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                                    self.front._unverified_paste_by_app = {}
                                self.front._last_type_target = record_scoped_target(
                                    c_pid,
                                    c_app,
                                    {"id": None, "unverified": True, "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting"},
                                    self.front._unverified_paste_by_pid,
                                    self.front._unverified_paste_by_app,
                                )
                                clear_scoped_target(c_pid, c_app, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                        if not ok_kd:
                            continue
                        self.acts += 1
                        self.last_act_t = time.perf_counter()
                        self._recent_acts.append((self.last_act_t, f"key({k})"))
                        self.front.t_last_act = self.last_act_t
                    elif op == "key_up":
                        raw_ku = cmd.get("key")
                        if not isinstance(raw_ku, str) or not raw_ku:
                            self.backend_refused = True
                            self.backend_error = "malformed worker key_up op: missing key"
                            self.logs.append(self.backend_error)
                            continue
                        k = raw_ku
                        if k not in self.held_keys:
                            self.backend_refused = True
                            self.backend_error = f"malformed worker key_up op for unheld key: {k!r}"
                            self.logs.append(self.backend_error)
                            continue
                        if x11_in is not None:
                            x11_in.key_up(k)
                            self.held_keys.discard(k)
                        else:
                            if not self._actuation_allowed():
                                continue
                            cand_rel = sorted(self.held_keys - {k})
                            res_u = await self.hands.act({"op": "hold", "keys": cand_rel})
                            if not _check_act_ok(res_u):
                                continue
                            self.held_keys.discard(k)
                    elif op == "type":
                        raw_text_c = cmd.get("text")
                        if not isinstance(raw_text_c, str) or not raw_text_c:
                            self.backend_refused = True
                            self.backend_error = "malformed worker type op: missing or empty text"
                            self.logs.append(self.backend_error)
                            continue
                        text = raw_text_c
                        if text:
                            if not _check_ctrl_pid_ok():
                                continue
                            c_obs_t = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
                            if "pid" in c_obs_t:
                                c_pid_t = int(c_obs_t.get("pid") or 0)
                            elif "app" in c_obs_t:
                                c_pid_t = 0
                            else:
                                c_pid_t = int(getattr(self.front, "work_pid", 0) or 0)
                            c_app_t = str(c_obs_t.get("app") or "").strip().lower()
                            has_paste_lock = (
                                resolve_scoped_target(
                                    c_pid_t,
                                    c_app_t,
                                    getattr(self.front, "_unverified_paste_by_pid", None),
                                    getattr(self.front, "_unverified_paste_by_app", None),
                                )
                                is not None
                            )
                            if not has_paste_lock and hasattr(self.front, "_s1_is_paste_unverified"):
                                has_paste_lock = bool(self.front._s1_is_paste_unverified(c_pid_t, c_app_t))
                            if not has_paste_lock:
                                lt_c = getattr(self.front, "_last_type_target", None)
                                if isinstance(lt_c, dict) and lt_c.get("unverified"):
                                    lt_pid = int(lt_c.get("pid") or 0)
                                    lt_app = str(lt_c.get("app") or "").strip().lower()
                                    if (c_pid_t > 0 and lt_pid == c_pid_t) or (lt_pid == 0 and (not lt_app or not c_app_t or lt_app == c_app_t)):
                                        has_paste_lock = True
                            x11_held_t = set(getattr(x11_in, "held_keys", ()) or ()) if x11_in is not None else set()
                            all_held_t = (
                                self.held_keys
                                | set(getattr(self.front, "_held_keys", ()) or ())
                                | set(getattr(self.front, "_s1_held_keys", ()) or ())
                                | x11_held_t
                            )
                            triggers_ctrl_paste = text_triggers_paste_with_held(text, all_held_t)
                            if text_triggers_quit_with_held(text, all_held_t, linux_quit=(x11_in is not None)):
                                self.backend_refused = True
                                self.backend_error = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                                self.log("controller: refused typing 'q' while quit modifier is held")
                                continue
                            has_nl_t = "\n" in text or "\r" in text
                            if has_nl_t and (has_paste_lock or triggers_ctrl_paste):
                                self.backend_refused = True
                                self.backend_error = "refused newline typing while unverified paste lock is active"
                                self.log("controller: refused newline typing while unverified paste lock is active")
                                continue
                            vt_ctrl = resolve_scoped_target(
                                c_pid_t,
                                c_app_t,
                                getattr(self.front, "_verified_target_by_pid", None),
                                getattr(self.front, "_verified_target_by_app", None),
                            )
                            if vt_ctrl is None and hasattr(self.front, "_s1_get_verified_target"):
                                vt_ctrl = self.front._s1_get_verified_target(c_pid_t, c_app_t)
                            if has_nl_t and (
                                has_ambiguous_scope_guard(
                                    c_pid_t,
                                    c_app_t,
                                    getattr(self.front, "_unverified_paste_by_pid", None),
                                    getattr(self.front, "_unverified_paste_by_app", None),
                                    getattr(self.front, "_verified_target_by_pid", None),
                                    getattr(self.front, "_verified_target_by_app", None),
                                )
                                or (
                                    hasattr(self.front, "_s1_has_foreign_guard_when_scope_ambiguous")
                                    and self.front._s1_has_foreign_guard_when_scope_ambiguous(c_pid_t, c_app_t)
                                )
                            ):
                                self.backend_refused = True
                                self.backend_error = "refused: cannot verify frontmost application before guarded submission"
                                self.log("controller: refused newline typing under ambiguous application scope")
                                continue
                            if has_nl_t and isinstance(vt_ctrl, dict) and (vt_ctrl.get("unverified") or vt_ctrl.get("focus_lost")):
                                self.backend_refused = True
                                self.backend_error = str(vt_ctrl.get("reason") or "refused newline typing while target field is unverified")
                                continue
                            if x11_in is not None:
                                if has_nl_t and isinstance(vt_ctrl, dict):
                                    self.backend_refused = True
                                    self.backend_error = "refused: cannot verify focused field/value on Linux X11 before guarded submission"
                                    continue
                                x11_in.type_text(text)
                                if c_pid_t > 0:
                                    self.dispatched_pids.add(c_pid_t)
                                ok_ct = True
                                uncertain_ct = False
                            else:
                                if not self._actuation_allowed():
                                    continue
                                type_op_c: dict[str, Any] = {"op": "type", "text": text, "keys": True}
                                eff_t_pid = start_ctrl_pid or c_pid_t
                                if eff_t_pid > 0:
                                    type_op_c["expect_pid"] = eff_t_pid
                                if has_nl_t and isinstance(vt_ctrl, dict):
                                    vt_fid_c = vt_ctrl.get("id") if vt_ctrl.get("id") is not None else vt_ctrl.get("focus_id")
                                    if vt_fid_c is not None:
                                        type_op_c["expect_focus_id"] = vt_fid_c
                                    type_op_c["expect_focused_type"] = True
                                    if isinstance(vt_ctrl.get("value"), str) and not vt_ctrl.get("secure"):
                                        type_op_c["expect_focus_value"] = vt_ctrl["value"]
                                        if vt_ctrl.get("truncated"):
                                            type_op_c["expect_focus_truncated"] = True
                                try:
                                    res_t = await self.hands.act(type_op_c)
                                except Exception as exc_t:
                                    res_t = {"ok": False, "error": f"{type(exc_t).__name__}: {exc_t}", "uncertain_execution": True}
                                uncertain_ct = isinstance(res_t, dict) and bool(res_t.get("uncertain_execution") or res_t.get("pasted"))
                                ok_ct = _check_act_ok(res_t, c_pid_t)
                            if (ok_ct or uncertain_ct) and triggers_ctrl_paste:
                                if hasattr(self.front, "_s1_mark_paste_unverified"):
                                    self.front._s1_mark_paste_unverified((c_pid_t, c_app_t))
                                if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                                    self.front._unverified_paste_by_pid = {}
                                if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                                    self.front._unverified_paste_by_app = {}
                                self.front._last_type_target = record_scoped_target(
                                    c_pid_t,
                                    c_app_t,
                                    {"id": None, "unverified": True, "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting"},
                                    self.front._unverified_paste_by_pid,
                                    self.front._unverified_paste_by_app,
                                )
                                clear_scoped_target(c_pid_t, c_app_t, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                            if not ok_ct:
                                continue
                            self.acts += 1
                            self.last_act_t = time.perf_counter()
                            self.front.t_last_act = self.last_act_t
                    elif op == "vlm_ask":
                        t = asyncio.create_task(self._handle_vlm_ask(cmd))
                        self._vlm_tasks.add(t)
                        t.add_done_callback(self._vlm_tasks.discard)
                    elif op == "speech_classify":
                        t = asyncio.create_task(self._handle_speech_classify(cmd))
                        self._vlm_tasks.add(t)
                        t.add_done_callback(self._vlm_tasks.discard)
                    elif op == "scroll":
                        if "dy" not in cmd:
                            self.backend_refused = True
                            self.backend_error = "missing required integer 'dy' field"
                            continue
                        dy_c, dy_c_err = parse_strict_int(cmd.get("dy"), field="dy", min_val=-300, max_val=300)
                        if dy_c_err or dy_c is None:
                            self.backend_refused = True
                            self.backend_error = dy_c_err or "invalid scroll dy"
                            continue
                        dy = dy_c
                        if dy == 0:
                            continue
                        if not _check_ctrl_pid_ok():
                            continue
                        c_obs_s = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
                        if "pid" in c_obs_s:
                            c_pid_s = int(c_obs_s.get("pid") or 0)
                        elif "app" in c_obs_s:
                            c_pid_s = 0
                        else:
                            c_pid_s = int(getattr(self.front, "work_pid", 0) or 0)
                        eff_s_pid = start_ctrl_pid or c_pid_s
                        if x11_in is not None:
                            scroll_op_x: dict[str, Any] = {"op": "scroll", "x": float(cmd["x"]), "y": float(cmd["y"]), "dy": dy}
                            if eff_s_pid > 0:
                                scroll_op_x["expect_pid"] = eff_s_pid
                            if not _check_act_ok(await self.hands.act(scroll_op_x), c_pid_s):
                                continue
                        else:
                            if not self._actuation_allowed():
                                continue
                            mapped = self._to_screen(
                                float(cmd["x"]), float(cmd["y"]),
                                frame_seq=frame if isinstance(frame, int) else None,
                            )
                            if mapped is None:
                                self.gone += 1
                                continue
                            px, py = mapped
                            scroll_op_c: dict[str, Any] = {"op": "scroll", "x": px, "y": py, "dy": dy}
                            if eff_s_pid > 0:
                                scroll_op_c["expect_pid"] = eff_s_pid
                            if not _check_act_ok(await self.hands.act(scroll_op_c), c_pid_s):
                                continue
                        self.acts += 1
                except Exception as exc:
                    self.backend_refused = True
                    self.backend_error = f"dispatch err: {exc}"[:160]
                    self.logs.append(f"dispatch err: {exc}"[:120])
        except Exception as exc:
            self.backend_refused = True
            self.backend_error = f"stdout reader err: {type(exc).__name__}: {exc}"[:160]
            self.logs.append(f"stdout reader err: {type(exc).__name__}: {exc}"[:140])
            self.log(f"controller stdout reader error: {type(exc).__name__}: {exc}")

    async def _handle_vlm_ask(self, cmd: dict) -> None:
        req_id = int(cmd.get("id") or 0)
        tag = str(cmd.get("tag") or "default")
        prompt = str(cmd.get("prompt") or "")
        image = str(cmd.get("image") or "")
        if not prompt or not image:
            return
        async with self._vlm_sem:
            if self._stop.is_set():
                return
            text = ""
            # Prefer ultra-fast non-reasoning VLM (checker/reflex ~350-500ms), falling back to vision LLM.
            models = [m for m in (getattr(self.front, "checker", None), getattr(self.front, "vision", None)) if m is not None]
            for llm in models:
                try:
                    text = await llm.quick_vision(prompt, image, max_tokens=64, timeout=6.5)
                    if text:
                        break
                except Exception as exc:
                    self.logs.append(f"vlm_ask err: {str(exc)[:80]}")
            if not self._stop.is_set() and self.process and self.process.stdin and not self.process.stdin.is_closing():
                try:
                    payload = (json.dumps({"id": req_id, "tag": tag, "text": text}, ensure_ascii=False) + "\n").encode("utf-8")
                    async with self._stdin_lock:
                        self.process.stdin.write(payload)
                        await self.process.stdin.drain()
                except Exception:
                    pass

    async def _handle_speech_classify(self, cmd: dict) -> None:
        req_id = int(cmd.get("id") or 0)
        text = str(cmd.get("text") or "").strip()
        raw_names = cmd.get("agent_names") or self.agent_names
        names = tuple(str(n).strip().lower() for n in raw_names if str(n).strip())
        verdict = "ignore"
        cacheable = True
        if text:
            gate = getattr(self.front, "semantic_gate", None)
            if gate is not None:
                try:
                    kwargs: dict[str, Any] = {
                        "active_task": self.task_context,
                        "last_spoken": getattr(self.front, "last_said", ""),
                    }
                    if names:
                        kwargs["agent_names"] = names
                    turn_v = await asyncio.wait_for(gate.classify_turn(text, **kwargs), timeout=1.7)
                    verdict = turn_v.interruption_kind
                    cacheable = not turn_v.uncertain
                except Exception as exc:
                    self.logs.append(f"speech_classify err: {str(exc)[:80]}")
                    verdict = "stop"
                    cacheable = False
            else:
                verdict = "command"
        if not self._stop.is_set() and self.process and self.process.stdin and not self.process.stdin.is_closing():
            try:
                payload = (
                    json.dumps(
                        {"kind": "speech_classify", "id": req_id, "verdict": verdict, "cacheable": cacheable},
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")
                async with self._stdin_lock:
                    self.process.stdin.write(payload)
                    await self.process.stdin.drain()
            except Exception:
                pass

    async def _shutdown(self) -> None:
        for t in list(self._vlm_tasks):
            t.cancel()
        self._vlm_tasks.clear()
        if self.process and self.process.returncode is None:
            try:
                self.process.terminate()
                await asyncio.wait_for(self.process.wait(), timeout=1.0)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass

    async def _cleanup(self) -> None:
        self._stop.set()
        for t in list(self._vlm_tasks):
            t.cancel()
        if self._vlm_tasks:
            await asyncio.gather(*self._vlm_tasks, return_exceptions=True)
            self._vlm_tasks.clear()
        if self._pump_task:
            self._pump_task.cancel()
            await asyncio.gather(self._pump_task, return_exceptions=True)
            self._pump_task = None
        if self._audio_prewarm_task:
            self._audio_prewarm_task.cancel()
            await asyncio.gather(self._audio_prewarm_task, return_exceptions=True)
            self._audio_prewarm_task = None
        # Re-check lease ownership BEFORE EVERY individual release call so a mid-cleanup
        # ownership transfer during `hold([])` can NEVER send `release` into a replacement drag!
        arbiter = getattr(self.front, "arbiter", None)

        def _still_owns() -> bool:
            return arbiter is None or (self._lease is not None and arbiter.valid(*self._lease))

        x11_in = getattr(self.hands, "input", None)
        if _still_owns():
            if x11_in is not None:
                try:
                    x11_in.release_all()
                except Exception as exc_rel:
                    self.backend_refused = True
                    self.backend_error = f"cleanup release failed: {exc_rel}"[:160]
                    if self.held_keys:
                        if isinstance(getattr(self.front, "_s1_held_keys", None), set):
                            self.front._s1_held_keys |= {str(k).strip().lower() for k in self.held_keys if str(k).strip()}
                        if isinstance(getattr(self.front, "_held_keys", None), set):
                            self.front._held_keys |= {str(k).strip().lower() for k in self.held_keys if str(k).strip()}
            else:
                if self.held_keys and _still_owns():
                    try:
                        res_ch = await self.hands.act({"op": "hold", "keys": []})
                        if isinstance(res_ch, dict) and (res_ch.get("ok") is False or res_ch.get("error")):
                            self.backend_refused = True
                            self.backend_error = str(res_ch.get("error") or "cleanup hold release refused")[:160]
                            if isinstance(getattr(self.front, "_s1_held_keys", None), set):
                                self.front._s1_held_keys |= {str(k).strip().lower() for k in self.held_keys if str(k).strip()}
                            if isinstance(getattr(self.front, "_held_keys", None), set):
                                self.front._held_keys |= {str(k).strip().lower() for k in self.held_keys if str(k).strip()}
                    except Exception as exc_ch:
                        self.backend_refused = True
                        self.backend_error = f"cleanup hold release failed: {exc_ch}"[:160]
                        if isinstance(getattr(self.front, "_s1_held_keys", None), set):
                            self.front._s1_held_keys |= {str(k).strip().lower() for k in self.held_keys if str(k).strip()}
                        if isinstance(getattr(self.front, "_held_keys", None), set):
                            self.front._held_keys |= {str(k).strip().lower() for k in self.held_keys if str(k).strip()}
                if self.mouse_down and _still_owns():
                    try:
                        res_cm = await self.hands.act({"op": "release"})
                        if isinstance(res_cm, dict) and (res_cm.get("ok") is False or res_cm.get("error")):
                            self.backend_refused = True
                            self.backend_error = str(res_cm.get("error") or "cleanup mouse release refused")[:160]
                    except Exception as exc_cm:
                        self.backend_refused = True
                        self.backend_error = f"cleanup mouse release failed: {exc_cm}"[:160]
        self.held_keys.clear()
        self.mouse_down = False
        if self._screen_reader:
            self._screen_reader.close()
            self._screen_reader = None
        if self._local_writer:
            self._local_writer.close()
            self._local_writer = None
        try:
            self._tmpdir.cleanup()
        except Exception:
            pass

    def report(self) -> str:
        now = time.perf_counter()
        dt = max(0.1, now - self.started_at) if self.started_at else 0.1
        idle_s = max(0.0, now - (self.last_act_t or self.started_at or now))
        recent = [op for t, op in self._recent_acts if now - t <= 8.0]
        last_ops = ", ".join(recent[-4:]) if recent else "none"
        tail = " | ".join(list(self.logs)[-5:]) or "(no logs)"
        status = f"exited({self.exit_code})" if self.exit_code is not None else "running"
        return (
            f"controller [{status}, {dt:.1f}s, idle {idle_s:.1f}s]: {self.acts} total actions "
            f"({len(recent)} in last 8s, last: {last_ops}), {self.gone} stale dropped. "
            f"Recent logs: {tail}"
        )
