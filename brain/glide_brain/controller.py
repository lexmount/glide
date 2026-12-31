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
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .code_brain import has_os_sandbox, macos_sandbox_cmd
from .controller_worker import validate_controller_ast
from .ring import SharedFrameReader, SharedFrameWriter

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
        user_uid: int | None = None,
        work_pid: int | None = None,
        own_pid: int | None = None,
        log=print,
    ) -> None:
        if not has_os_sandbox():
            raise RuntimeError("controller requires an OS sandbox (macOS sandbox-exec or Linux pyseccomp)")
        validate_controller_ast(code)
        self.front = front
        self.hands = front.hands
        self.code = code
        self.do = goal[:400]
        self.log = log
        self.user_uid = user_uid
        self.work_pid = int(
            work_pid
            if work_pid is not None
            else (getattr(front, "work_pid", 0) or (getattr(front, "obs", None) or {}).get("pid") or 0)
        )
        self.own_pid = int(own_pid if own_pid is not None else (getattr(front, "own_pid", 0) or 0))
        self.front_changed: str = ""
        self._last_front_check: float = 0.0
        self._front_watch_task: asyncio.Task | None = None
        self.audio_feed_path = audio_feed_path
        self.agent_names = tuple(agent_names)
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
        self.held_keys: set[str] = set()
        self.mouse_down = False
        self._pt_per_px: float = 1.0
        self._origin_x: float = 0.0
        self._origin_y: float = 0.0
        self._cursor_xy: tuple[float, float] = (0.0, 0.0)
        self._mac_drag_pts: list[list[float]] = []
        self.off_limits: dict[tuple, list[float]] = {}
        self.kept_off: collections.Counter = collections.Counter()
        self.act: dict[str, Any] = {"type": "controller", "do": self.do}
        self._stop = asyncio.Event()
        self._vlm_sem = asyncio.Semaphore(6)
        self._vlm_tasks: set[asyncio.Task] = set()
        self._stdin_lock = asyncio.Lock()

    def set_off_limits(self, off_limits: dict[tuple, list[float]]) -> None:
        self.off_limits = dict(off_limits)

    def same(self, act: dict) -> bool:
        return act.get("type") in ("controller", "keep") and not act.get("code")

    def relocate(self, obs: dict) -> None:
        return None

    def _to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Map worker frame pixels -> global screen points (honoring window/display origin)."""
        return (
            self._origin_x + float(x) * self._pt_per_px,
            self._origin_y + float(y) * self._pt_per_px,
        )

    async def _front_ok(self, *, force: bool = False) -> bool:
        """Stop immediately if another app came to the front instead of `self.work_pid`."""
        if self._stop.is_set() or self.front_changed:
            return False
        call = getattr(self.hands, "call", None)
        if not self.work_pid or not callable(call):
            return True
        now = time.perf_counter()
        if not force and (now - self._last_front_check) < 0.20:
            return True
        self._last_front_check = now
        try:
            r = await asyncio.wait_for(call("/front"), timeout=0.6)
        except Exception:
            return True
        if not isinstance(r, dict):
            return True
        fpid = int(r.get("pid") or 0)
        if fpid and fpid != self.work_pid and fpid != self.own_pid:
            app_name = str(r.get("app") or f"pid {fpid}")
            self.front_changed = app_name
            self.logs.append(f"stopped: {app_name} came to front (pid={fpid}, expected={self.work_pid})")
            self.log(f"controller stopping: {app_name} (pid={fpid}) came to front (expected pid={self.work_pid})")
            self._stop.set()
            await self._shutdown()
            return False
        return True

    def _is_off_limits(self, x: float, y: float) -> str | None:
        for (_, name, _), (cx, cy, w, h) in self.off_limits.items():
            if abs(x - cx) <= w / 2 + 4 and abs(y - cy) <= h / 2 + 4:
                return str(name)
        return None

    async def _ensure_frame_stream(self) -> None:
        if not self._owns_frames and Path(self.frames_path).is_file():
            self._screen_reader = SharedFrameReader(self.frames_path)
            return
        # Fallback frame pump for backends without a native 60 FPS SharedFrameWriter (e.g., macOS HTTP Hands).
        import base64
        import cv2
        import numpy as np

        shot = await self.hands.call("/screenshot", {"max_width": 1280, "quality": 0.7})
        self._pt_per_px = float(shot.get("pt_per_px") or 1.0)
        self._origin_x = float(shot.get("origin_x") or 0.0)
        self._origin_y = float(shot.get("origin_y") or 0.0)
        raw = base64.b64decode(shot["image"])
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._local_writer = SharedFrameWriter(self.frames_path, w, h)
        self._local_writer.write(rgb, time.time())
        self._screen_reader = SharedFrameReader(self.frames_path)

        async def pump() -> None:
            while not self._stop.is_set():
                try:
                    s = await self.hands.call("/screenshot", {"max_width": w, "quality": 0.6})
                    if s.get("image"):
                        if s.get("pt_per_px") is not None:
                            self._pt_per_px = float(s["pt_per_px"])
                        if s.get("origin_x") is not None:
                            self._origin_x = float(s["origin_x"])
                        if s.get("origin_y") is not None:
                            self._origin_y = float(s["origin_y"])
                        arr = cv2.imdecode(np.frombuffer(base64.b64decode(s["image"]), np.uint8), cv2.IMREAD_COLOR)
                        if arr is not None:
                            if arr.shape[1] != w or arr.shape[0] != h:
                                arr = cv2.resize(arr, (w, h))
                            self._local_writer.write(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), time.time())
                except Exception:
                    pass
                await asyncio.sleep(0.05)

        self._pump_task = asyncio.create_task(pump())

    async def run(self) -> None:
        if not has_os_sandbox():
            raise RuntimeError("controller requires an OS sandbox (macOS sandbox-exec or Linux pyseccomp)")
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

        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=4 * 1024 * 1024,
            env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            **kwargs,
        )
        t_out = asyncio.create_task(self._read_stdout())
        t_err = asyncio.create_task(self._read_stderr())
        if self.work_pid and callable(getattr(self.hands, "call", None)):
            async def _watch_front() -> None:
                while not self._stop.is_set():
                    if not await self._front_ok(force=True):
                        return
                    await asyncio.sleep(0.25)

            self._front_watch_task = asyncio.create_task(_watch_front())
        try:
            self.exit_code = await self.process.wait()
            await asyncio.gather(t_out, t_err, return_exceptions=True)
            if self.exit_code != 0 and not self.front_changed:
                self.stuck = 3
        except asyncio.CancelledError:
            await self._shutdown()
            raise
        finally:
            t_out.cancel()
            t_err.cancel()
            await asyncio.shield(self._cleanup())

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
        try:
            async for raw in self.process.stdout:
                try:
                    cmd = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(cmd, dict):
                    continue
                op = cmd.get("op")
                frame = cmd.get("frame")
                sent = cmd.get("sent")
                observed = cmd.get("observed")
                # Drop actions that sat stale in the pipe, or clicks/keypresses after an abrupt scene cut
                # (never drop mid-drag moves or intentional multi-step actuator sequences after io.sleep()).
                if self._screen_reader and op in ("move", "down", "key_down"):
                    ref_t = sent if isinstance(sent, float) else observed
                    max_age = 1.5 if (op == "move" and self.mouse_down) else STALE_S
                    if isinstance(ref_t, float) and (time.monotonic() - ref_t) > max_age:
                        self.gone += 1
                        continue
                    if op in ("down", "key_down") and not self.mouse_down and isinstance(frame, int) and frame > 0:
                        if not self._screen_reader.same_scene(frame):
                            self.gone += 1
                            continue
                try:
                    if op in ("move", "down", "up", "key_down", "type", "scroll"):
                        if not await self._front_ok(force=(op in ("down", "key_down", "type"))):
                            break
                    if op == "move":
                        x, y = float(cmd["x"]), float(cmd["y"])
                        if x11_in is not None:
                            x11_in.move(x, y)
                        else:
                            px, py = self._to_screen(x, y)
                            self._cursor_xy = (px, py)
                            if self.mouse_down:
                                self._mac_drag_pts.append([px, py])
                            else:
                                await self.hands.act({"op": "hover", "x": px, "y": py, "quick": True})
                        self.acts += 1
                        now_m = time.perf_counter()
                        self.last_act_t = now_m
                        self.front.t_last_act = now_m
                        if not self._recent_acts or (now_m - self._recent_acts[-1][0]) >= 0.4:
                            self._recent_acts.append((now_m, "move"))
                    elif op == "down":
                        btn = int(cmd.get("button", 1))
                        if x11_in is not None:
                            cx, cy = x11_in.cursor
                            if hit := self._is_off_limits(cx, cy):
                                self.kept_off[hit] += 1
                                continue
                            x11_in.button(True, btn)
                            if btn == 1:
                                self.mouse_down = True
                        else:
                            if cmd.get("x") is not None and cmd.get("y") is not None:
                                self._cursor_xy = self._to_screen(float(cmd["x"]), float(cmd["y"]))
                            cx, cy = self._cursor_xy
                            if hit := self._is_off_limits(cx, cy):
                                self.kept_off[hit] += 1
                                continue
                            if btn == 3:
                                await self.hands.act({"op": "right", "x": cx, "y": cy, "quick": True})
                            else:
                                self.mouse_down = True
                                self._mac_drag_pts = [[cx, cy]]
                        self.acts += 1
                        self.last_act_t = time.perf_counter()
                        self._recent_acts.append((self.last_act_t, "click"))
                        self.front.t_last_act = self.last_act_t
                    elif op == "up":
                        btn = int(cmd.get("button", 1))
                        if x11_in is not None:
                            if btn == 1 and not self.mouse_down:
                                continue
                            x11_in.button(False, btn)
                            if btn == 1:
                                self.mouse_down = False
                        else:
                            if btn == 1 and self.mouse_down:
                                self.mouse_down = False
                                if cmd.get("x") is not None and cmd.get("y") is not None:
                                    px, py = self._to_screen(float(cmd["x"]), float(cmd["y"]))
                                    self._cursor_xy = (px, py)
                                    self._mac_drag_pts.append([px, py])
                                pts = self._mac_drag_pts
                                self._mac_drag_pts = []
                                if len(pts) >= 2 and (abs(pts[-1][0] - pts[0][0]) + abs(pts[-1][1] - pts[0][1])) >= 4.0:
                                    await self.hands.act({"op": "drag", "path": pts})
                                else:
                                    cx, cy = self._cursor_xy
                                    await self.hands.act({"op": "click", "x": cx, "y": cy, "quick": True})
                    elif op == "key_down":
                        k = str(cmd["key"])
                        if x11_in is not None:
                            x11_in.key_down(k)
                        else:
                            self.held_keys.add(k)
                            payload = {"op": "hold", "keys": sorted(self.held_keys)}
                            if self.work_pid:
                                payload["expect_pid"] = self.work_pid
                            res = await self.hands.act(payload)
                            if isinstance(res, dict) and res.get("ok") is False and "in front" in str(res.get("error") or "").lower():
                                self.front_changed = str(res.get("error") or "another app")
                                self._stop.set()
                                await self._shutdown()
                                break
                        self.held_keys.add(k)
                        self.acts += 1
                        self.last_act_t = time.perf_counter()
                        self._recent_acts.append((self.last_act_t, f"key({k})"))
                        self.front.t_last_act = self.last_act_t
                    elif op == "key_up":
                        k = str(cmd["key"])
                        if k not in self.held_keys:
                            continue
                        self.held_keys.discard(k)
                        if x11_in is not None:
                            x11_in.key_up(k)
                        else:
                            await self.hands.act({"op": "hold", "keys": sorted(self.held_keys)})
                    elif op == "type":
                        text = str(cmd.get("text") or "")
                        if text:
                            if x11_in is not None:
                                x11_in.type_text(text)
                            else:
                                payload = {"op": "type", "text": text, "keys": True}
                                if self.work_pid:
                                    payload["expect_pid"] = self.work_pid
                                res = await self.hands.act(payload)
                                if isinstance(res, dict) and res.get("ok") is False and "in front" in str(res.get("error") or "").lower():
                                    self.front_changed = str(res.get("error") or "another app")
                                    self._stop.set()
                                    await self._shutdown()
                                    break
                            self.acts += 1
                            self.last_act_t = time.perf_counter()
                            self.front.t_last_act = self.last_act_t
                    elif op == "vlm_ask":
                        t = asyncio.create_task(self._handle_vlm_ask(cmd))
                        self._vlm_tasks.add(t)
                        t.add_done_callback(self._vlm_tasks.discard)
                    elif op == "scroll":
                        dy = int(cmd.get("dy") or -3)
                        if x11_in is not None:
                            x11_in.scroll(dy, float(cmd["x"]), float(cmd["y"]))
                        else:
                            px, py = self._to_screen(float(cmd["x"]), float(cmd["y"]))
                            await self.hands.act({"op": "scroll", "x": px, "y": py, "dy": dy})
                        self.acts += 1
                except Exception as exc:
                    self.logs.append(f"dispatch err: {exc}"[:120])
        except Exception as exc:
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
        if self._front_watch_task:
            self._front_watch_task.cancel()
            await asyncio.gather(self._front_watch_task, return_exceptions=True)
            self._front_watch_task = None
        if self._pump_task:
            self._pump_task.cancel()
            await asyncio.gather(self._pump_task, return_exceptions=True)
            self._pump_task = None
        x11_in = getattr(self.hands, "input", None)
        if x11_in is not None:
            try:
                x11_in.release_all()
            except Exception:
                pass
        else:
            if self.held_keys:
                try:
                    await self.hands.act({"op": "hold", "keys": []})
                except Exception:
                    pass
            if self.mouse_down:
                try:
                    await self.hands.act({"op": "release"})
                except Exception:
                    pass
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
